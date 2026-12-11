"""Explicit joint/further distillation entrypoint using pinned original sources.

``check CONFIG`` validates placeholders without importing ML libraries or
opening models/audio. ``train CONFIG`` is an explicit execution command. Native
Trainer checkpoints carry stage/config/provenance; step-boundary lifecycle files
are a separate format. Worker/prefetch exact resume is not claimed.
"""
import argparse
from copy import deepcopy
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile


_CHECKPOINT_FIELDS = {'path', 'sha256', 'role', 'purpose'}


def _hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _path(base, value):
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def validate_config(config):
    """Return unresolved paths; no imports, model allocation, or audio reads."""
    expected = {'schema_version', 'stage', 'purpose', 'upstream_root', 'source_lock',
                'output_dir', 'seed', 'teacher', 'student', 'distillation', 'pruning_units',
                'prior', 'parameter_scope', 'optimization', 'data', 'trainer', 'resume_checkpoint'}
    if not isinstance(config, dict) or set(config) != expected or config['schema_version'] != 1:
        raise ValueError('Invalid training configuration schema/keys')
    if config['stage'] not in {'joint_pruning', 'further_distilled'}:
        raise ValueError('Only joint_pruning and further_distilled stages are implemented')
    if config['purpose'] not in {'diagnostic', 'scientific'}:
        raise ValueError('Explicit diagnostic/scientific purpose required')
    for key in ('teacher', 'student'):
        if not isinstance(config[key], dict) or set(config[key]) != _CHECKPOINT_FIELDS:
            raise ValueError(f'{key} requires path, sha256, role and purpose')
    required = {
        'distillation': {'layers', 'mode', 'projection_groups', 'projection_init',
                         'layer_reduction', 'loss_weights'},
        'optimization': {'learning_rate', 'weight_decay', 'warmup_updates', 'max_updates',
                         'reg_learning_rate', 'target_sparsity', 'sparsity_warmup_updates'},
        'data': {'train', 'validation', 'mixture', 'loader', 'sample_only'},
        'trainer': {'accelerator', 'devices', 'precision', 'accumulate_grad_batches',
                    'gradient_clip_val', 'log_every_n_steps', 'deterministic'},
    }
    for key, fields in required.items():
        if not isinstance(config[key], dict) or set(config[key]) != fields:
            raise ValueError(f'Invalid {key} fields; expected {sorted(fields)}')
    distill = config['distillation']
    if distill['layers'] != [5, 14, 24] or distill['mode'] != 'layer2layer':
        raise ValueError('Paper Eq1 uses aligned layer2layer features at layers 5/14/24')
    if distill['layer_reduction'] not in {'sum', 'mean'}:
        raise ValueError('Explicit sum/mean layer reduction required')
    if not isinstance(distill['loss_weights'], dict) or set(distill['loss_weights']) != {'l2', 'l1', 'cos', 'cos_type'}:
        raise ValueError('Explicit original loss weights and cosine convention required')
    loader = config['data']['loader']
    if not isinstance(loader, dict) or set(loader) != {'batch_size', 'shuffle', 'drop_last', 'num_workers', 'pin_memory'}:
        raise ValueError('Invalid DataLoader settings')
    if type(config['data']['sample_only']) is not bool:
        raise ValueError('Explicit sample_only policy required')
    if config['data']['sample_only'] and config['purpose'] != 'diagnostic':
        raise ValueError('Sample-only path checks cannot be a scientific training run')
    for split in ('train', 'validation'):
        if not isinstance(config['data'][split], list) or not config['data'][split]:
            raise ValueError(f'Explicit nonempty {split} sources required')
        for spec in config['data'][split]:
            if not isinstance(spec, dict) or set(spec) != {
                'name', 'track', 'phase', 'protocol', 'root', 'preprocessing', 'rawboost', 'sample_ids',
            }:
                raise ValueError(f'Invalid {split} dataset specification')
            if spec['track'] not in {'LA', 'DF'}:
                raise ValueError('Other datasets require an audited original loader first')
            if spec['phase'] not in {'train', 'dev', 'eval'}:
                raise ValueError('Unknown original protocol phase')
            if spec['track'] == 'DF' and spec['phase'] != 'eval':
                raise ValueError('DF sources use the original eval protocol')
            if spec['preprocessing'] is not None and spec['preprocessing'] not in {'train_rawboost', 'eval'}:
                raise ValueError('Choose original train_rawboost or eval preprocessing')
            if spec['preprocessing'] == 'eval' and spec['rawboost'] is not None:
                raise ValueError('Eval preprocessing must have rawboost=null')
            if spec['sample_ids'] is not None and (
                    not isinstance(spec['sample_ids'], list) or not spec['sample_ids']
                    or any(not isinstance(key, str) for key in spec['sample_ids'])
                    or len(spec['sample_ids']) != len(set(spec['sample_ids']))):
                raise ValueError('sample_ids must be a nonempty unique string list, or null')
    if config['stage'] == 'joint_pruning':
        if (not isinstance(config['prior'], dict) or set(config['prior']) != {
                'path', 'sha256', 'initial_sha256', 'task_finetuned_sha256',
                'unit_manifest_sha256', 'coefficient', 'epsilon', 'gate_estimator'}):
            raise ValueError('Joint stage requires explicit prior scores/settings/provenance')
        if not config['pruning_units'] or set(config['pruning_units']) - {'conv', 'head', 'interm'}:
            raise ValueError('Joint pruning units must be conv/head/interm')
    elif config['prior'] is not None or config['pruning_units'] != []:
        raise ValueError('Further distillation uses a physical model with no prior/gates')
    if config['stage'] == 'further_distilled' and any(value is not None for value in (
            config['optimization']['reg_learning_rate'], config['optimization']['target_sparsity'],
            config['optimization']['sparsity_warmup_updates'], distill['projection_init'],
            config['parameter_scope'])):
        raise ValueError('Further stage requires null gate/regularization settings and projection_init')
    optional_nulls = {'resume_checkpoint'}
    if config['stage'] == 'further_distilled':
        optional_nulls.update({'prior', 'optimization.reg_learning_rate',
            'optimization.target_sparsity', 'optimization.sparsity_warmup_updates',
            'distillation.projection_init', 'parameter_scope'})
    pending = []

    def visit(value, prefix=''):
        if value is None:
            if prefix not in optional_nulls:
                pending.append(prefix)
        elif isinstance(value, dict):
            for key, item in value.items():
                visit(item, f'{prefix}.{key}' if prefix else key)
        elif isinstance(value, list):
            for index, item in enumerate(value):
                visit(item, f'{prefix}[{index}]')
        elif value == '' or value == 'unresolved':
            pending.append(prefix)

    for split in ('train', 'validation'):
        for index, spec in enumerate(config['data'][split]):
            prefix = f'data.{split}[{index}]'
            if spec['preprocessing'] == 'eval':
                optional_nulls.add(prefix + '.rawboost')
            if not config['data']['sample_only']:
                optional_nulls.add(prefix + '.sample_ids')
    visit(config)
    if pending:
        return sorted(pending)

    def number(value, name, *, minimum=0, strict=False, integer=False):
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or (integer and type(value) is not int)
                or (value <= minimum if strict else value < minimum)):
            raise ValueError(f'Invalid numeric setting: {name}')

    def digest(value, name):
        if (not isinstance(value, str) or len(value) != 64
                or any(char not in '0123456789abcdef' for char in value)):
            raise ValueError(f'Expected SHA256: {name}')

    number(config['seed'], 'seed', integer=True)
    if config['seed'] >= 2**32:
        raise ValueError('Seed must fit the NumPy/Lightning uint32 range')
    for key in ('l2', 'l1', 'cos'):
        number(distill['loss_weights'][key], 'loss_weights.' + key)
    if not any(distill['loss_weights'][key] > 0 for key in ('l2', 'l1', 'cos')):
        raise ValueError('At least one KD loss weight must be positive')
    if distill['loss_weights']['cos_type'] not in {'raw', 'log_sig'}:
        raise ValueError('Unknown original cosine convention')
    opt = config['optimization']
    number(opt['learning_rate'], 'learning_rate', strict=True)
    number(opt['weight_decay'], 'weight_decay')
    number(opt['max_updates'], 'max_updates', integer=True, strict=True)
    number(opt['warmup_updates'], 'warmup_updates', integer=True)
    if opt['warmup_updates'] >= opt['max_updates']:
        raise ValueError('LR warmup must be shorter than max_updates')
    number(loader['batch_size'], 'batch_size', integer=True, strict=True)
    number(loader['num_workers'], 'num_workers', integer=True)
    if any(type(loader[key]) is not bool for key in ('shuffle', 'drop_last', 'pin_memory')):
        raise ValueError('DataLoader shuffle/drop_last/pin_memory must be booleans')
    if config['data']['mixture'] != 'concat_proportional':
        raise ValueError('Only explicit concat_proportional mixture is implemented')
    for source in (config['teacher'], config['student']):
        digest(source['sha256'], 'checkpoint.sha256')
    if config['stage'] == 'joint_pruning':
        if config['parameter_scope'] != 'upstream_ssl_get_num_params':
            raise ValueError('This implementation uses original SSL get_num_params / teacher parameter count; declare that scope explicitly')
        prior = config['prior']
        for key in ('sha256', 'initial_sha256', 'task_finetuned_sha256', 'unit_manifest_sha256'):
            digest(prior[key], 'prior.' + key)
        number(prior['coefficient'], 'prior.coefficient')
        number(prior['epsilon'], 'prior.epsilon', strict=True)
        if prior['gate_estimator'] not in {'retention_probability', 'forward_mask'}:
            raise ValueError('Explicit supported gate estimator required')
        number(opt['reg_learning_rate'], 'reg_learning_rate', strict=True)
        number(opt['target_sparsity'], 'target_sparsity', strict=True)
        number(opt['sparsity_warmup_updates'], 'sparsity_warmup_updates', integer=True)
        if opt['target_sparsity'] >= 1 or opt['sparsity_warmup_updates'] > opt['max_updates']:
            raise ValueError('Invalid target sparsity or warmup duration')
        if distill['projection_init'] not in {'identity', 'random'}:
            raise ValueError('Explicit identity/random projection initialization required')
    if config['teacher']['role'] != 'task_finetuned_teacher':
        raise ValueError('Teacher must explicitly have task_finetuned_teacher role')
    allowed_student_roles = ({'initial_pretrained', 'task_finetuned_teacher'}
                             if config['stage'] == 'joint_pruning' else {'physically_pruned'})
    if config['student']['role'] not in allowed_student_roles:
        raise ValueError('Student checkpoint role does not match stage')
    for source in (config['teacher'], config['student']):
        if source['purpose'] not in {'diagnostic', 'scientific'}:
            raise ValueError('Checkpoint purpose must be diagnostic/scientific')
        if config['purpose'] == 'scientific' and source['purpose'] != 'scientific':
            raise ValueError('Diagnostic checkpoints cannot become a scientific run')
    if type(config['trainer']['devices']) is not int or config['trainer']['devices'] != 1:
        raise ValueError('This entrypoint currently supports a single device; distributed cursor integration is pending')
    if config['trainer']['precision'] not in {'32-true', '16-mixed', 'bf16-mixed'}:
        raise ValueError('Choose explicit supported Trainer precision')
    if config['trainer']['accelerator'] not in {'cpu', 'gpu'}:
        raise ValueError('Explicit cpu/gpu accelerator required')
    if config['trainer']['accelerator'] == 'cpu' and config['trainer']['precision'] == '16-mixed':
        raise ValueError('CPU does not support this float16-mixed recipe; choose explicit 32-true/bf16-mixed')
    number(config['trainer']['accumulate_grad_batches'], 'accumulate_grad_batches', integer=True, strict=True)
    number(config['trainer']['gradient_clip_val'], 'gradient_clip_val')
    number(config['trainer']['log_every_n_steps'], 'log_every_n_steps', integer=True, strict=True)
    if type(config['trainer']['deterministic']) is not bool:
        raise ValueError('Explicit deterministic boolean required')
    groups = distill['projection_groups']
    if not isinstance(groups, list) or not groups or any(not isinstance(g, list) or not g for g in groups):
        raise ValueError('Explicit nonempty projection groups required')
    if [layer for group in groups for layer in group] != distill['layers']:
        raise ValueError('Projection groups must flatten in layer order 5/14/24')
    return []


def load_upstreams(root, lock_path):
    """Verify immutable sources and check all imported modules resolve there."""
    from task_aware.sources import lock_sources, verify_lock
    root = Path(root)
    lock = json.loads(Path(lock_path).read_text())
    verify_lock(lock, lock_sources(root, Path(__file__).resolve().parents[2], False))
    dp, ssl = root / 'DPHuBERT', root / 'SSL_Anti-spoofing'
    for checkout in (ssl, dp):
        sys.path.insert(0, str(checkout))
    loaded = []
    for name, checkout in [('lightning', dp), ('wav2vec2.model', dp), ('data_utils_SSL', ssl)]:
        module = importlib.import_module(name)
        if not Path(module.__file__).resolve().is_relative_to(checkout.resolve()):
            raise ValueError(f'Imported {name} from outside the verified upstream checkout')
        loaded.append(module)
    return tuple(loaded)


def _load_checkpoint(specification, base):
    import torch
    path = _path(base, specification['path'])
    if _hash(path) != specification['sha256']:
        raise ValueError(f'Checkpoint hash mismatch: {path}')
    artifact = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(artifact, dict) or not {'config', 'state_dict'} <= artifact.keys():
        raise ValueError('Expected converted DPHuBERT config/state_dict artifact')
    for key in ('role', 'purpose'):
        if key in artifact and artifact[key] != specification[key]:
            raise ValueError(f'Checkpoint artifact contradicts declared {key}')
    from task_aware.lifecycle import _finite
    _finite(artifact)
    return artifact


def _save_artifact(output, artifact):
    import torch
    from task_aware.lifecycle import _finite, _equal
    _finite(artifact)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as stream:
            temporary = Path(stream.name)
            torch.save(artifact, stream)
            stream.flush()
            os.fsync(stream.fileno())
        reloaded = torch.load(temporary, map_location='cpu', weights_only=True)
        if not _equal(artifact, reloaded):
            raise ValueError('Serialized stage artifact differs from supplied state')
        os.replace(temporary, output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def build_distillation(config, *, base, original, models):
    """Assemble the same upstream teacher/student/loss for training and probes.

    Caller validates configuration and pinned imports first. No optimizer,
    Trainer loop, audio read or model update is performed here.
    """
    import torch
    from task_aware.distillation import LayerwiseDistillLoss, with_movement_prior
    from task_aware.lifecycle import prepare_distillation
    teacher_artifact = _load_checkpoint(config['teacher'], base)
    student_artifact = _load_checkpoint(config['student'], base)
    teacher = models.wav2vec2_model(**teacher_artifact['config'])
    teacher.load_state_dict(teacher_artifact['state_dict'], strict=True)
    if any(hasattr(child, 'log_alpha') for child in teacher.modules()):
        raise ValueError('Task-finetuned teacher must be dense, with no enabled pruning gates')
    teacher.requires_grad_(False)
    teacher.eval()
    student_config = deepcopy(student_artifact['config'])
    joint = config['stage'] == 'joint_pruning'
    units = config['pruning_units']
    student_config.update(extractor_prune_conv_channels='conv' in units,
        encoder_prune_attention_heads='head' in units,
        encoder_prune_feed_forward_intermediate='interm' in units,
        encoder_prune_attention_layer=False, encoder_prune_feed_forward_layer=False)
    if not joint and any(value for key, value in student_artifact['config'].items()
                         if key.startswith(('encoder_prune_', 'extractor_prune_'))):
        raise ValueError('Further stage requires an already physically pruned student')
    student = models.wav2vec2_model(**student_config)
    result = student.load_state_dict(student_artifact['state_dict'], strict=not joint)
    if joint and (result.unexpected_keys or any(not key.endswith('.log_alpha') for key in result.missing_keys)):
        raise ValueError('Only newly initialized gate log_alpha keys may be missing in the joint student')
    teacher_dim = teacher.encoder.feature_projection.projection.out_features
    student_dim = student.encoder.feature_projection.projection.out_features
    distill = config['distillation']
    projections = torch.nn.ModuleList()
    for group in distill['projection_groups']:
        projection = torch.nn.Linear(student_dim, teacher_dim)
        if joint and distill['projection_init'] == 'identity':
            if teacher_dim != student_dim:
                raise ValueError('Identity projection requires matching dimensions')
            with torch.no_grad():
                projection.weight.copy_(torch.eye(student_dim))
                projection.bias.zero_()
        elif joint and distill['projection_init'] != 'random':
            raise ValueError('Choose explicit identity or random projection initialization')
        projections.extend([projection] * len(group))
    if not joint:
        if student_artifact.get('distillation', {}).get('projection_groups') != distill['projection_groups']:
            raise ValueError('Physical artifact must record matching projection groups; use this entrypoint export command')
        projections.load_state_dict(student_artifact['distill_linear_projs'], strict=True)
        for key, value in projections.state_dict().items():
            if not torch.equal(value, student_artifact['distill_linear_projs'][key]):
                raise ValueError('Projection sharing aliases conflict with physical artifact values')
    weights = distill['loss_weights']
    criterion = original.DistillLoss(l2_weight=weights['l2'], l1_weight=weights['l1'],
                                    cos_weight=weights['cos'], cos_type=weights['cos_type'])
    opt = config['optimization']
    kwargs = dict(teacher_model=teacher, student_model=student,
        distill_mode=distill['mode'], distill_layers=distill['layers'], distill_linear_projs=projections,
        distill_loss=criterion, learning_rate=opt['learning_rate'], weight_decay=opt['weight_decay'],
        warmup_updates=opt['warmup_updates'], max_updates=opt['max_updates'], use_reg=joint,
        reg_learning_rate=opt['reg_learning_rate'], target_sparsity=opt['target_sparsity'],
        sparsity_warmup_updates=opt['sparsity_warmup_updates'], tsv_dir=base,
        train_subset='external_antispoof_loader', seconds_per_batch=0., num_workers=config['data']['loader']['num_workers'])
    if joint:
        prior = config['prior']
        score_path = _path(base, prior['path'])
        if _hash(score_path) != prior['sha256']:
            raise ValueError('Movement score artifact hash mismatch')
        score_artifact = torch.load(score_path, map_location='cpu', weights_only=True)
        if score_artifact.get('format') != 'task-aware-movement-v1':
            raise ValueError('Movement artifact requires explicit format and provenance')
        for key in ('initial_sha256', 'task_finetuned_sha256', 'unit_manifest_sha256'):
            if score_artifact.get(key) != prior[key]:
                raise ValueError(f'Movement provenance mismatch: {key}')
        if prior['task_finetuned_sha256'] != config['teacher']['sha256']:
            raise ValueError('Movement pair must use this task-finetuned teacher')
        expected_student_sha = (prior['initial_sha256'] if config['student']['role'] == 'initial_pretrained'
                                else prior['task_finetuned_sha256'])
        if config['student']['sha256'] != expected_student_sha:
            raise ValueError('Joint student must be one of the declared movement checkpoint pair')
        if config['purpose'] == 'scientific' and score_artifact.get('purpose') != 'scientific':
            raise ValueError('Diagnostic movement artifact cannot become a scientific prior')
        module = with_movement_prior(original.DistillModule)(**kwargs,
            movement_scores=score_artifact['scores'], prior_coefficient=prior['coefficient'],
            prior_epsilon=prior['epsilon'], gate_estimator=prior['gate_estimator'],
            distill_layer_reduction=distill['layer_reduction'])
    else:
        kwargs['distill_loss'] = LayerwiseDistillLoss(criterion, reduction=distill['layer_reduction'])
        module = original.DistillModule(**kwargs)
    prepare_distillation(module)
    return module, student_config


def build_stage_loader(config, *, base, data_utils, split):
    """Build one original-data loader without constructing the other split."""
    from task_aware.data import build_dataloader
    specifications = deepcopy(config['data'][split])
    for spec in specifications:
        spec['protocol'] = str(_path(base, spec['protocol']))
        spec['root'] = str(_path(base, spec['root']))
        if config['data']['sample_only'] and not spec['sample_ids']:
            raise ValueError('Sample-only execution requires explicit sample_ids')
    settings = dict(config['data']['loader'])
    if split == 'validation':
        settings.update(shuffle=False, drop_last=False)
    parser_source = _path(base, config['upstream_root']) / 'SSL_Anti-spoofing/main_SSL_LA.py'
    return build_dataloader(data_utils, specifications, parser_source=parser_source,
                            mixture=config['data']['mixture'], **settings)


def train(config, *, base, export=None):
    """Explicit execution only; caller must resolve every required field first."""
    pending = validate_config(config)
    if pending:
        raise ValueError('Unresolved settings: ' + ', '.join(pending))
    project = Path(__file__).resolve().parents[2]
    output = _path(base, config['output_dir'])
    if output.is_relative_to(project):
        raise ValueError('Training outputs/checkpoint bytes must remain outside the code repository')
    import torch
    import pytorch_lightning as pl
    from pytorch_lightning.callbacks import Callback, ModelCheckpoint
    from task_aware.lifecycle import _rng_state, _restore_rng, _topology, _finite

    upstream_root = _path(base, config['upstream_root'])
    source_lock = _path(base, config['source_lock'])
    original, models, data_utils = load_upstreams(upstream_root, source_lock)
    pl.seed_everything(config['seed'], workers=True)
    module, student_config = build_distillation(config, base=base, original=original, models=models)
    student = module.student_model
    projections = module.distill_linear_projs
    joint = config['stage'] == 'joint_pruning'
    distill = config['distillation']
    opt = config['optimization']
    loaders = {split: build_stage_loader(config, base=base, data_utils=data_utils, split=split)
               for split in ('train', 'validation')}
    metadata_config = deepcopy(config)
    for key in ('output_dir', 'resume_checkpoint'):
        del metadata_config[key]
    metadata = dict(config=metadata_config, source_lock_sha256=_hash(source_lock),
                    module_topology=_topology(module, {}, {}),
                    integration_sources={name: _hash(Path(__file__).with_name(name))
                        for name in ('training.py', 'data.py', 'distillation.py', 'lifecycle.py', 'export.py')},
                    data_roots={f'{split}:{index}': str(_path(base, spec['root']))
                                for split in ('train', 'validation')
                                for index, spec in enumerate(config['data'][split])},
                    protocols={f'{split}:{index}': _hash(_path(base, spec['protocol']))
                               for split in ('train', 'validation')
                               for index, spec in enumerate(config['data'][split])})

    class StageCheckpoint(Callback):
        def __init__(self):
            self.pending_rng = None

        def on_save_checkpoint(self, trainer, pl_module, checkpoint):
            checkpoint['task_aware_training'] = deepcopy(metadata)
            checkpoint['task_aware_rng'] = _rng_state()
            # The original DataLoader has no serializable mid-epoch cursor.
            # Keep such checkpoints usable for export, but never silently
            # restart their data stream as if continuation were exact.
            checkpoint['task_aware_epoch_complete'] = bool(trainer.is_last_batch)

        def on_load_checkpoint(self, trainer, pl_module, checkpoint):
            if checkpoint.get('task_aware_training') != metadata:
                raise ValueError('Native resume stage/config/data/source topology mismatch')
            _finite(checkpoint['state_dict'])
            self.pending_rng = checkpoint['task_aware_rng']

        def on_train_start(self, trainer, pl_module):
            if self.pending_rng is not None:
                _restore_rng(self.pending_rng)
                self.pending_rng = None
            pl_module.teacher_model.eval()

    resume = config['resume_checkpoint']
    if resume is not None:
        resume = str(_path(base, resume))
        checkpoint = torch.load(resume, map_location='cpu', weights_only=True)
        if checkpoint.get('task_aware_training') != metadata:
            raise ValueError('Resume requires a matching native Trainer checkpoint, not a lifecycle step artifact')
        _finite(checkpoint['state_dict'])
        if export is None:
            if checkpoint.get('task_aware_epoch_complete') is not True:
                raise ValueError('Native training resume requires an end-of-epoch checkpoint; mid-epoch data cursor is not supported')
            loader = config['data']['loader']
            if loader['num_workers'] != 0 or loader['shuffle']:
                raise ValueError('Verified native training resume requires num_workers=0 and shuffle=false')
    if export is not None:
        if not joint or resume is None:
            raise ValueError('Physical export requires joint config and its native resume_checkpoint')
        from itertools import islice
        from task_aware.export import export_checked
        target, batches, rtol, atol = export
        target = Path(target).resolve()
        if target.is_relative_to(project):
            raise ValueError('Physical checkpoint bytes must remain outside the code repository')
        target.parent.mkdir(parents=True, exist_ok=True)
        module.load_state_dict(checkpoint['state_dict'], strict=True)
        module.eval()
        with tempfile.TemporaryDirectory(dir=target.parent) as temporary:
            verified_path = Path(temporary) / 'verified.pt'
            examples = (batch[0] for batch in islice(loaders['validation'], batches))
            export_checked(student, student_config, models.wav2vec2_model, examples,
                           verified_path, rtol=rtol, atol=atol, distill_linear_projs=projections)
            physical = torch.load(verified_path, map_location='cpu', weights_only=True)
            physical.update(role='physically_pruned', purpose=config['purpose'],
                            distillation=deepcopy(distill), training_metadata=metadata)
            _save_artifact(target, physical)
        return
    callbacks = [StageCheckpoint(), ModelCheckpoint(dirpath=output / 'checkpoints', save_last=True)]
    trainer = pl.Trainer(default_root_dir=output, max_steps=opt['max_updates'], max_epochs=-1,
        callbacks=callbacks, strategy='auto', **config['trainer'])
    trainer.fit(module, train_dataloaders=loaders['train'],
                val_dataloaders=loaders['validation'], ckpt_path=resume)
    trainer.save_checkpoint(output / 'last.ckpt')
    artifact = dict(config=student_config,
        state_dict={key: value.detach().cpu() for key, value in student.state_dict().items()},
        distill_linear_projs=deepcopy(projections.cpu().state_dict()),
        role=config['stage'], purpose=config['purpose'],
        distillation=deepcopy(distill), training_metadata=metadata)
    _save_artifact(output / 'student.pt', artifact)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['check', 'train', 'export'])
    parser.add_argument('config', type=Path)
    parser.add_argument('--output', type=Path, help='Physical export destination (export only)')
    parser.add_argument('--verification-batches', type=int, help='Explicit batch limit (export only)')
    parser.add_argument('--rtol', type=float, help='Export verification tolerance (export only)')
    parser.add_argument('--atol', type=float, help='Export verification tolerance (export only)')
    args = parser.parse_args()
    try:
        config = json.loads(args.config.read_text())
        unresolved = validate_config(config)
        if args.command == 'check':
            print(json.dumps(dict(configuration_ready=not unresolved, unresolved=unresolved,
                stages_implemented=['joint_pruning', 'further_distilled'],
                scope='Configuration only; no models/audio/training/eval executed'), indent=2))
        elif args.command == 'export':
            if (args.output is None or args.verification_batches is None
                    or args.verification_batches < 1 or args.rtol is None or args.atol is None):
                raise ValueError('Export requires output, verification-batches, rtol and atol')
            train(config, base=args.config.resolve().parent,
                  export=(args.output, args.verification_batches, args.rtol, args.atol))
        else:
            train(config, base=args.config.resolve().parent)
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.exit(1, f'Training configuration failed: {error}\n')


if __name__ == '__main__':
    main()
