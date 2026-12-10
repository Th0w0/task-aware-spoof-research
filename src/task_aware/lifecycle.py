"""Explicit stage contracts and step-boundary checkpoints for upstream modules.

This is an opt-in state boundary, not a replacement Lightning checkpoint or
Trainer. The caller constructs the original module/optimizers/schedulers and
restores the returned loop/data cursor before fetching the next batch. Exact
resume requires the same runtime and a restorable data stream; worker prefetch
and distributed sampler state are outside this module's scope.
"""
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import random
import tempfile


ROLES = (
    'initial_pretrained', 'initial_detector', 'task_finetuned_teacher',
    'joint_pruning', 'physically_pruned', 'further_distilled', 'recovered_detector',
)
_PREVIOUS = dict(zip(ROLES[1:], ROLES[:-1]))
_REQUIRED = {
    'initial_pretrained': {'model_config'},
    'initial_detector': {'model_config', 'backend_config'},
    'task_finetuned_teacher': {'loss', 'optimizer', 'schedule', 'selection_policy', 'seed'},
    'joint_pruning': {'loss', 'loss_weights', 'distill_mode', 'distill_layers',
                      'projection_policy', 'prior_coefficient', 'prior_epsilon',
                      'gate_estimator', 'distill_layer_reduction', 'parameter_scope',
                      'target_sparsity', 'optimizer', 'schedule', 'seed'},
    'physically_pruned': {'export_config', 'verification'},
    'further_distilled': {'loss', 'loss_weights', 'distill_mode', 'distill_layers',
                         'projection_policy', 'distill_layer_reduction', 'optimizer', 'schedule', 'seed'},
    'recovered_detector': {'loss', 'optimizer', 'schedule', 'recovery_epochs',
                           'selection_policy', 'seed'},
}


def validate_contract(contract):
    """Validate explicit metadata without inventing scientific training settings.

    Manifests are JSON records supplied by the caller (including hashes/source
    revisions and data provenance). This validates their presence, not scientific
    truth or a completed reproduction. Diagnostic artifacts remain diagnostic.
    """
    if not isinstance(contract, dict) or set(contract) != {
        'role', 'purpose', 'parent', 'settings', 'manifests',
    }:
        raise ValueError('Contract requires role, purpose, parent, settings, manifests')
    # Reject tensors, nonfinite scalars, and non-JSON values before publication.
    json.dumps(contract, allow_nan=False)
    role = contract['role']
    if role not in ROLES or contract['purpose'] not in {'diagnostic', 'scientific'}:
        raise ValueError('Unknown stage role or purpose')
    settings = contract['settings']
    if not isinstance(settings, dict) or _REQUIRED[role] - settings.keys():
        raise ValueError(f'Missing explicit settings for {role}')

    def resolved(value):
        if value is None or value == '' or value == 'unresolved':
            return False
        if isinstance(value, dict):
            return bool(value) and all(resolved(v) for v in value.values())
        if isinstance(value, list):
            return bool(value) and all(resolved(v) for v in value)
        return True

    if not all(resolved(settings[key]) for key in _REQUIRED[role]):
        raise ValueError('Required settings must be explicit and resolved')
    if role in {'joint_pruning', 'further_distilled'}:
        if settings['distill_layers'] != [5, 14, 24]:
            raise ValueError('Task-Aware requires explicit layers 5/14/24')
        if settings['distill_mode'] not in {'layer2layer', 'predlayer'}:
            raise ValueError('Invalid distillation mode')
        if settings['distill_layer_reduction'] not in {'sum', 'mean'}:
            raise ValueError('Explicit distillation layer reduction required')
    if role == 'joint_pruning':
        for key in ('prior_coefficient', 'prior_epsilon', 'target_sparsity'):
            value = settings[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f'Invalid {key}')
        if settings['prior_coefficient'] < 0 or settings['prior_epsilon'] <= 0:
            raise ValueError('Prior coefficient must be nonnegative and epsilon positive')
        if not 0 < settings['target_sparsity'] < 1:
            raise ValueError('Target sparsity must lie between zero and one')
        if settings['gate_estimator'] not in {'retention_probability', 'forward_mask', 'disabled'}:
            raise ValueError('Explicit movement gate estimator required')
        if settings['gate_estimator'] == 'disabled' and (
                contract['purpose'] != 'diagnostic' or settings['prior_coefficient'] != 0):
            raise ValueError('Disabled movement prior is only valid for zero-coefficient diagnostics')
    manifests = contract['manifests']
    if not isinstance(manifests, dict) or set(manifests) != {'sources', 'checkpoints', 'data'}:
        raise ValueError('Source, checkpoint and data manifests are required')
    if not all(isinstance(v, dict) and v and resolved(v) for v in manifests.values()):
        raise ValueError('Manifests must be nonempty resolved records')
    parent = contract['parent']
    if role == 'initial_pretrained':
        if parent is not None:
            raise ValueError('Initial pretrained checkpoint cannot have a parent')
    elif (not isinstance(parent, dict) or set(parent) != {'role', 'sha256', 'purpose'}
          or parent['role'] != _PREVIOUS[role]
          or not isinstance(parent['sha256'], str) or len(parent['sha256']) != 64
          or any(c not in '0123456789abcdef' for c in parent['sha256'])
          or parent['purpose'] not in {'diagnostic', 'scientific'}):
        raise ValueError('Stage requires the preceding role and parent SHA256')
    elif contract['purpose'] == 'scientific' and parent['purpose'] != 'scientific':
        raise ValueError('Diagnostic parent cannot become a scientific artifact')
    return deepcopy(contract)


def _rng_state():
    import numpy as np
    import torch
    numpy_state = np.random.get_state()
    return dict(python=random.getstate(),
                numpy=(numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]),
                torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [])


def _restore_rng(state):
    import numpy as np
    import torch
    random.setstate(state['python'])
    np.random.set_state((state['numpy'][0], np.asarray(state['numpy'][1], dtype=np.uint32),
                         *state['numpy'][2:]))
    torch.set_rng_state(state['torch'])
    if state['cuda']:
        if not torch.cuda.is_available() or len(state['cuda']) != torch.cuda.device_count():
            raise ValueError('CUDA RNG device topology differs')
        torch.cuda.set_rng_state_all(state['cuda'])
    elif torch.cuda.is_initialized():
        raise ValueError('Cannot resume a CPU RNG snapshot into an initialized CUDA runtime')


def _topology(module, optimizers, schedulers):
    import torch

    def primitive(value):
        if value is None or isinstance(value, (str, bool, int, float)):
            return True
        return isinstance(value, (list, tuple)) and all(primitive(item) for item in value)

    parameters = dict(module.named_parameters())
    names = {id(value): name for name, value in parameters.items()}
    groups = {}
    for name, optimizer in optimizers.items():
        try:
            groups[name] = [[names[id(p)] for p in group['params']]
                            for group in optimizer.param_groups]
        except KeyError as error:
            raise ValueError('Optimizer references a parameter outside the module') from error
    if any(scheduler.optimizer is not optimizers.get(name) for name, scheduler in schedulers.items()):
        raise ValueError('Each scheduler must use the optimizer with the same name')
    return dict(
        groups=groups,
        optimizers={k: f'{type(v).__module__}.{type(v).__qualname__}' for k, v in optimizers.items()},
        schedulers={k: f'{type(v).__module__}.{type(v).__qualname__}' for k, v in schedulers.items()},
        # Alias groups preserve caller-defined projection sharing as well as names.
        aliases=[[name, names[id(p)]] for name, p in module.named_parameters(remove_duplicate=False)],
        modules={name: f'{type(child).__module__}.{type(child).__qualname__}'
                 for name, child in module.named_modules()},
        tensors={name: (list(value.shape), str(value.dtype))
                 for name, value in module.state_dict().items()},
        # Constructor behavior such as dropout p, HardConcrete beta, layer norm
        # eps, loss weights and sparsity warmup is absent from state_dict.
        behavior={name: {key: value for key, value in vars(child).items()
                         if not key.startswith('_') and key != 'training'
                         and primitive(value)}
                  for name, child in module.named_modules()},
        runtime=dict(torch=str(torch.__version__), cuda=torch.version.cuda,
                     devices=[str(p.device) for p in parameters.values()]),
    )


def _assert_distillation(module, contract):
    if contract['role'] not in {'joint_pruning', 'further_distilled'}:
        return
    for name in ('teacher_model', 'student_model', 'distill_linear_projs'):
        if not hasattr(module, name):
            raise ValueError(f'Distillation module lacks {name}')
    if any(p.requires_grad for p in module.teacher_model.parameters()):
        raise ValueError('Teacher must be frozen explicitly')
    if any(child.training for child in module.teacher_model.modules()):
        raise ValueError('Teacher must be in eval mode')
    for component in (module.student_model, module.distill_linear_projs):
        if not any(p.requires_grad for p in component.parameters()):
            raise ValueError('Student and projections must have trainable parameters')
    settings = contract['settings']
    if module.distill_mode != settings['distill_mode'] or module.distill_layers != settings['distill_layers']:
        raise ValueError('Module distillation settings differ from contract')
    if bool(module.use_reg) != (contract['role'] == 'joint_pruning'):
        raise ValueError('Regularization must match the training stage')
    actual_weights = dict(l2=module.distill_loss.l2_weight, l1=module.distill_loss.l1_weight,
                          cos=module.distill_loss.cos_weight, cos_type=module.distill_loss.cos_type)
    if settings['loss_weights'] != actual_weights:
        raise ValueError('Loss weights differ from contract')
    if module.use_reg and module.target_sparsity != settings['target_sparsity']:
        raise ValueError('Target sparsity differs from contract')
    if getattr(module.distill_loss, 'reduction', 'mean') != settings['distill_layer_reduction']:
        raise ValueError('Distillation layer reduction differs from contract')
    if module.use_reg:
        prior = getattr(module, 'movement_prior', None)
        if prior is None:
            if settings['gate_estimator'] != 'disabled':
                raise ValueError('Joint module has no movement prior implementation')
        elif (prior.coefficient != settings['prior_coefficient']
              or prior.epsilon != settings['prior_epsilon']
              or prior.gate_estimator != settings['gate_estimator']):
            raise ValueError('Movement prior settings differ from contract')


def prepare_distillation(module):
    """Set training boundary modes explicitly after constructing the original module.

    Call again after any recursive ``module.train()``; original DistillModule's
    step also puts the teacher in eval. No student freeze policy is inferred.
    """
    module.train()
    module.teacher_model.requires_grad_(False)
    module.teacher_model.eval()
    for parameter in module.teacher_model.parameters():
        parameter.grad = None


def _snapshot(module, optimizers, schedulers):
    return dict(
        state_dict=deepcopy(module.state_dict()),
        optimizers={k: deepcopy(v.state_dict()) for k, v in optimizers.items()},
        schedulers={k: deepcopy(v.state_dict()) for k, v in schedulers.items()},
        modes={name: child.training for name, child in module.named_modules()},
        requires_grad={name: p.requires_grad for name, p in module.named_parameters()},
        # HardConcrete's compiled masks are plain attributes, outside state_dict.
        masks={name: (child.compiled_mask.detach().clone()
                      if child.compiled_mask is not None else None)
               for name, child in module.named_modules()
               if hasattr(child, 'compiled_mask')},
        rng=_rng_state(),
    )


def _apply(module, optimizers, schedulers, state):
    module.load_state_dict(state['state_dict'], strict=True)
    for name, parameter in module.named_parameters():
        parameter.requires_grad_(state['requires_grad'][name])
        parameter.grad = None
    for name, child in module.named_modules():
        child.training = state['modes'][name]
        if hasattr(child, 'compiled_mask'):
            mask = state['masks'][name]
            device = next(child.parameters()).device
            child.compiled_mask = mask.to(device) if mask is not None else None
    for name, optimizer in optimizers.items():
        optimizer.load_state_dict(state['optimizers'][name])
    for name, scheduler in schedulers.items():
        scheduler.load_state_dict(state['schedulers'][name])
    _restore_rng(state['rng'])


def _equal(left, right):
    import torch
    if isinstance(left, torch.Tensor):
        return (isinstance(right, torch.Tensor) and left.dtype == right.dtype
                and left.shape == right.shape and torch.equal(left.cpu(), right.cpu()))
    if isinstance(left, dict):
        return isinstance(right, dict) and left.keys() == right.keys() and all(
            _equal(value, right[key]) for key, value in left.items())
    if isinstance(left, (tuple, list)):
        return type(left) is type(right) and len(left) == len(right) and all(
            _equal(a, b) for a, b in zip(left, right))
    return left == right


def _finite(value):
    import torch
    if isinstance(value, torch.Tensor):
        if not torch.isfinite(value).all():
            raise ValueError('Nonfinite checkpoint tensor')
    elif isinstance(value, dict):
        for item in value.values():
            _finite(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            _finite(item)
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError('Nonfinite checkpoint scalar')


def _validate_progress(progress):
    if not isinstance(progress, dict) or set(progress) != {'loop', 'data'}:
        raise ValueError('Explicit loop and data progress required')
    if not all(isinstance(v, dict) and v for v in progress.values()):
        raise ValueError('Loop and data progress must be nonempty records')
    for key in ('global_step', 'epoch', 'batch'):
        value = progress['loop'].get(key)
        if type(value) is not int or value < 0:
            raise ValueError(f'Loop progress requires nonnegative integer {key}')
    json.dumps(progress, allow_nan=False)


def save_checkpoint(output, module, *, contract, optimizers, schedulers, progress):
    """Atomically save a completed optimizer step (after zero_grad).

    ``progress`` requires explicit loop and data cursor records. It is returned
    on resume, not applied to Lightning internals. Never use this file as the
    ``ckpt_path`` argument of Trainer.fit. Physical stage handoff instead uses
    export_checked followed by fresh caller-constructed training state.
    """
    import torch
    contract = validate_contract(contract)
    _assert_distillation(module, contract)
    _validate_progress(progress)
    if any(p.grad is not None for p in module.parameters()):
        raise ValueError('Save only after optimizer step and zero_grad(set_to_none=True)')
    if contract['role'] in {'joint_pruning', 'further_distilled', 'task_finetuned_teacher', 'recovered_detector'}:
        if not optimizers or set(schedulers) != set(optimizers):
            raise ValueError('Training resume requires explicit optimizer and scheduler mappings')
    artifact = dict(format='task-aware-step-boundary-v1', contract=contract,
                    topology=_topology(module, optimizers, schedulers),
                    progress=deepcopy(progress), state=_snapshot(module, optimizers, schedulers))
    _finite(artifact)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=output.parent, prefix=f'.{output.name}.', delete=False) as stream:
            temporary = Path(stream.name)
            torch.save(artifact, stream)
            stream.flush()
            os.fsync(stream.fileno())
        loaded = torch.load(temporary, map_location='cpu', weights_only=True)
        if not _equal(artifact, loaded):
            raise ValueError('Serialized checkpoint differs from captured state')
        os.replace(temporary, output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def restore_checkpoint(path, module, *, contract, optimizers, schedulers):
    """Strict same-stage resume into explicitly constructed upstream components.

    Contract, ordered optimizer groups, parameter aliases and module types must
    match. A new stage requires an explicit weight handoff and fresh optimizer;
    it cannot resume a previous stage's training state.
    """
    import torch
    expected = validate_contract(contract)
    if any(p.grad is not None for p in module.parameters()):
        raise ValueError('Restore requires cleared gradients at an optimizer-step boundary')
    artifact = torch.load(path, map_location='cpu', weights_only=True)
    if artifact.get('format') != 'task-aware-step-boundary-v1':
        raise ValueError('Not a step-boundary lifecycle checkpoint')
    if artifact['contract'] != expected:
        raise ValueError('Stage/settings/provenance mismatch; use explicit handoff for a new stage')
    if artifact['topology'] != _topology(module, optimizers, schedulers):
        raise ValueError('Module/optimizer/scheduler topology differs')
    _validate_progress(artifact['progress'])
    _finite(artifact)
    snapshot = _snapshot(module, optimizers, schedulers)
    try:
        _apply(module, optimizers, schedulers, artifact['state'])
        _assert_distillation(module, expected)
        if not _equal(artifact['state'], _snapshot(module, optimizers, schedulers)):
            raise ValueError('Applied resume state differs from checkpoint')
        progress = deepcopy(artifact['progress'])
    except Exception:
        _apply(module, optimizers, schedulers, snapshot)
        raise
    return progress
