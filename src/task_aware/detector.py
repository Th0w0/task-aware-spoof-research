"""Compose a pruned DPHuBERT frontend with unchanged original AASIST code.

Only explicit run commands allocate models/read audio. Config checks stay in the
standard library. Original weighted CE/Adam/trainer/scoring bodies are reused;
this entrypoint does not claim paper hyperparameters or numerical validation.
"""
import argparse
from copy import deepcopy
import importlib
import json
import math
import os
import re
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
from unittest.mock import patch

from task_aware.training import _hash, _path, _save_artifact, load_upstreams

_CONSTRUCTION_LOCK = threading.RLock()


def compose_detector(original_model, frontend, *, device):
    """Inject only SSLModel construction; preserve original backend/forward.

    This deliberately uses the frontend's FINAL forward output, including final
    transformer normalization. extract_features()[-1] is an intermediate output
    and is not the Fairseq ['x'] boundary used by AASIST. Auxiliary heads and
    remaining pruning gates are rejected, not silently removed.
    """
    import torch
    if frontend.aux is not None or any(hasattr(child, 'log_alpha') for child in frontend.modules()):
        raise ValueError('Detector requires a physically pruned, headless SSL frontend')

    class SSLFrontend(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = frontend
            self.out_dim = frontend.encoder.feature_projection.projection.out_features

        def extract_feat(self, waveforms):
            if waveforms.ndim != 2:
                raise ValueError('Expected original-loader (batch, samples) input')
            features, lengths = self.model(waveforms, lengths=None)
            if features.ndim != 3 or features.shape[-1] != self.out_dim:
                raise ValueError('SSL final feature dimensions do not match AASIST input')
            return features

    # Original Model exposes SSLModel only as a module-global constructor. Scope
    # replacement to this construction and restore even on error; serialize
    # constructions through this helper. Do not construct original models from
    # other threads while this integration seam is active.
    with _CONSTRUCTION_LOCK, patch.object(original_model, 'SSLModel', lambda unused_device: SSLFrontend()):
        detector = original_model.Model(SimpleNamespace(), device)
    return detector.to(device)


def load_backend_weights(detector, original_state):
    """Ignore ONLY original SSL keys; require every AASIST parameter/buffer."""
    import torch
    state = original_state.get('state_dict', original_state)
    backend = {key: value for key, value in state.items() if not key.startswith('ssl_model.')}
    expected = {key: value for key, value in detector.state_dict().items() if not key.startswith('ssl_model.')}
    if backend.keys() != expected.keys():
        raise ValueError('Backend checkpoint keys differ from original AASIST/LL structure')
    for key, value in expected.items():
        actual = backend[key]
        if not isinstance(actual, torch.Tensor) or actual.shape != value.shape or actual.dtype != value.dtype:
            raise ValueError(f'Backend shape/dtype mismatch: {key}')
    result = detector.load_state_dict(backend, strict=False)
    if result.unexpected_keys or any(not key.startswith('ssl_model.') for key in result.missing_keys):
        raise ValueError('Incomplete original backend reload')
    for key, value in detector.state_dict().items():
        if key in backend and not torch.equal(value.cpu(), backend[key].cpu()):
            raise ValueError(f'Backend weights not preserved: {key}')


def _load_detector_state(detector, state):
    import torch
    from task_aware.lifecycle import _finite
    expected=detector.state_dict()
    if not isinstance(state,dict) or state.keys()!=expected.keys():
        raise ValueError('Composed detector state keys mismatch')
    _finite(state)
    for key,value in expected.items():
        actual=state[key]
        if not isinstance(actual,torch.Tensor) or actual.shape!=value.shape or actual.dtype!=value.dtype:
            raise ValueError(f'Composed detector state shape/dtype mismatch: {key}')
    detector.load_state_dict(state,strict=True)
    for key,value in detector.state_dict().items():
        if not torch.equal(value.cpu(),state[key].cpu()):
            raise ValueError(f'Composed detector state alias mismatch: {key}')


def validate_config(config):
    expected = {'schema_version', 'operation', 'purpose', 'upstream_root', 'source_lock',
                'output', 'device', 'seed', 'sample_only', 'frontend', 'backend', 'model',
                'optimization', 'data', 'resume_checkpoint'}
    if not isinstance(config, dict) or set(config) != expected or config['schema_version'] != 1:
        raise ValueError('Invalid detector configuration schema')
    if config['operation'] not in {'recover', 'score'} or config['purpose'] not in {'diagnostic', 'scientific'}:
        raise ValueError('Explicit recover/score operation and purpose required')
    if type(config['sample_only']) is not bool or config['sample_only'] and config['purpose'] != 'diagnostic':
        raise ValueError('Sample-only operation must remain diagnostic')
    if not isinstance(config['data'], dict) or set(config['data']) != {'train', 'validation', 'score', 'loader'}:
        raise ValueError('Invalid detector dataset settings')
    optional = {'resume_checkpoint'}
    if config['operation'] == 'recover':
        optional.update({'model', 'data.score'})
        if config['model'] is not None or config['data']['score'] is not None:
            raise ValueError('Fresh recovery uses explicit frontend/backend, not a scoring model/dataset')
    else:
        optional.update({'frontend', 'backend', 'optimization', 'data.train', 'data.validation', 'data.loader'})
        if any(config[key] is not None for key in ('frontend', 'backend', 'optimization', 'resume_checkpoint')):
            raise ValueError('Scoring uses a recovered model without recovery settings')
        if any(config['data'][key] is not None for key in ('train', 'validation', 'loader')):
            raise ValueError('Scoring does not accept training loaders')
    pending = []

    def visit(value, prefix=''):
        if value is None:
            if prefix not in optional:
                pending.append(prefix)
        elif isinstance(value, dict):
            for key, item in value.items():
                visit(item, f'{prefix}.{key}' if prefix else key)
        elif isinstance(value, list):
            for index, item in enumerate(value):
                visit(item, f'{prefix}[{index}]')
        elif value == '' or value == 'unresolved':
            pending.append(prefix)

    splits = ('train', 'validation') if config['operation'] == 'recover' else ('score',)
    fields = {'name','track','phase','protocol','root','preprocessing','rawboost','sample_ids'}
    for split in splits:
        spec = config['data'][split]
        if not isinstance(spec, dict) or set(spec) != fields:
            raise ValueError('Explicit original dataset specification required')
        if spec['track'] not in {'LA','DF'} or spec['phase'] not in {'train','dev','eval'}:
            raise ValueError('Explicit original LA/DF track and phase required')
        if spec['track']=='DF' and spec['phase']!='eval':
            raise ValueError('DF only supports the original eval path')
        if spec['preprocessing'] is not None and spec['preprocessing'] not in {'eval','train_rawboost'}:
            raise ValueError('Unknown original preprocessing policy')
        if spec['preprocessing']=='eval' and spec['rawboost'] is not None:
            raise ValueError('Eval preprocessing requires rawboost=null')
        if spec['sample_ids'] is not None and (not isinstance(spec['sample_ids'],list)
                or not spec['sample_ids'] or any(not isinstance(key,str) for key in spec['sample_ids'])
                or len(set(spec['sample_ids']))!=len(spec['sample_ids'])):
            raise ValueError('sample_ids must be a nonempty unique string list or null')
        if spec['preprocessing'] == 'eval':
            optional.add('data.' + split + '.rawboost')
        if not config['sample_only']:
            optional.add('data.' + split + '.sample_ids')
    visit(config)
    if pending:
        return sorted(pending)
    for key in ('model',) if config['operation'] == 'score' else ('frontend', 'backend'):
        spec = config[key]
        if not isinstance(spec, dict) or set(spec) != {'path','sha256','role','purpose'}:
            raise ValueError(f'Invalid {key} checkpoint specification')
        if spec['purpose'] not in {'scientific','diagnostic'}:
            raise ValueError('Explicit checkpoint purpose required')
        if config['purpose'] == 'scientific' and spec['purpose'] != 'scientific':
            raise ValueError('Diagnostic checkpoint cannot become scientific')
        if not isinstance(spec['sha256'],str) or len(spec['sha256']) != 64 or any(c not in '0123456789abcdef' for c in spec['sha256']):
            raise ValueError('Expected checkpoint SHA256')
    if type(config['seed']) is not int or not 0<=config['seed']<2**32:
        raise ValueError('Explicit seed in NumPy/Lightning uint32 range required')
    if not isinstance(config['device'],str) or not re.fullmatch(r'cpu|cuda(?::[0-9]+)?',config['device']):
        raise ValueError('Device must be cpu, cuda or cuda:N')
    if config['operation'] == 'recover':
        opt = config['optimization']
        if not isinstance(opt, dict) or set(opt) != {'learning_rate','weight_decay','epochs','loss','selection_policy'}:
            raise ValueError('Invalid recovery optimization settings')
        if opt['loss'] != 'upstream_weighted_CCE_0.1_0.9' or opt['selection_policy'] not in {'last','best_dev_loss'}:
            raise ValueError('Choose explicit original weighted CE and last/best_dev_loss selection')
        if type(opt['epochs']) is not int or opt['epochs'] < 1:
            raise ValueError('Explicit positive recovery epochs required')
        for key in ('learning_rate','weight_decay'):
            value = opt[key]
            if (isinstance(value, bool) or not isinstance(value,(int,float)) or not math.isfinite(value)
                    or value < 0 or key == 'learning_rate' and value == 0):
                raise ValueError('Invalid recovery optimizer value')
        for split in splits:
            spec = config['data'][split]
            if spec['track'] != 'LA' or spec['preprocessing'] != 'train_rawboost' or spec['phase'] != ('train' if split=='train' else 'dev'):
                raise ValueError('Original recovery trainer requires labeled LA train/dev datasets')
        if config['frontend']['role'] != 'further_distilled' or config['backend']['role'] != 'task_finetuned_teacher':
            raise ValueError('Recovery requires further-distilled frontend and task-finetuned detector backend')
        loader = config['data']['loader']
        if not isinstance(loader,dict) or set(loader) != {'batch_size','num_workers','shuffle','drop_last','pin_memory'}:
            raise ValueError('Invalid recovery DataLoader fields')
        if type(loader['batch_size']) is not int or loader['batch_size'] < 1 or type(loader['num_workers']) is not int or loader['num_workers'] < 0:
            raise ValueError('Invalid recovery batch_size/num_workers')
        if any(type(loader[key]) is not bool for key in ('shuffle','drop_last','pin_memory')):
            raise ValueError('Explicit recovery DataLoader booleans required')
    elif config['model']['role'] != 'recovered_detector' or config['data']['score']['preprocessing'] != 'eval':
        raise ValueError('Scoring requires recovered_detector and original eval preprocessing')
    return []


def _load(spec, base):
    import torch
    from task_aware.lifecycle import _finite
    path = _path(base, spec['path'])
    if _hash(path) != spec['sha256']:
        raise ValueError('Detector checkpoint hash mismatch')
    artifact = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(artifact,dict):
        raise ValueError('Expected tensor-state checkpoint mapping')
    for key in ('role','purpose'):
        if key in artifact and artifact[key] != spec[key]:
            raise ValueError('Checkpoint contradicts declared role/purpose')
    _finite(artifact)
    return artifact


def execute(config, *, base):
    pending = validate_config(config)
    if pending:
        raise ValueError('Unresolved settings: '+', '.join(pending))
    import random
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from task_aware.data import build_dataset, seed_worker
    from task_aware.lifecycle import _rng_state, _restore_rng, _finite
    output = _path(base, config['output'])
    if output.is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError('Detector outputs must remain outside the code repository')
    root = _path(base, config['upstream_root'])
    _, models, original_data = load_upstreams(root, _path(base, config['source_lock']))
    ssl = root / 'SSL_Anti-spoofing'
    sys.path.insert(0, str(ssl / 'fairseq-a54021305d6b3c4c5959ac9395135f63202db8f1'))
    original_model = importlib.import_module('model')
    original_trainer = importlib.import_module('main_SSL_LA')
    for module in (original_model, original_trainer):
        if not Path(module.__file__).resolve().is_relative_to(ssl.resolve()):
            raise ValueError('Imported detector source outside verified upstream')
    random.seed(config['seed']); np.random.seed(config['seed']); torch.manual_seed(config['seed'])
    device = torch.device(config['device'])
    if device.type not in {'cpu','cuda'}:
        raise ValueError('Explicit CPU or CUDA detector device required')
    recovering = config['operation'] == 'recover'
    artifact = _load(config['frontend'] if recovering else config['model'], base)
    frontend = models.wav2vec2_model(**artifact['config'])
    if recovering:
        frontend.load_state_dict(artifact['state_dict'], strict=True)
    detector = compose_detector(original_model, frontend, device=device)
    if recovering:
        load_backend_weights(detector, _load(config['backend'], base))
    else:
        if artifact.get('format') != 'task-aware-detector-v1':
            raise ValueError('Expected composed recovered detector artifact')
        _load_detector_state(detector,artifact['state_dict'])
    datasets = {}
    for split in ('train','validation') if recovering else ('score',):
        spec = deepcopy(config['data'][split])
        spec['root'] = str(_path(base,spec['root']))
        spec['protocol'] = str(_path(base,spec['protocol']))
        if config['sample_only'] and not spec['sample_ids']:
            raise ValueError('Sample-only execution requires explicit IDs')
        datasets[split] = build_dataset(original_data,spec,parser_source=ssl/'main_SSL_LA.py')
    output.parent.mkdir(parents=True, exist_ok=True)
    if not recovering:
        with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
            scores = Path(temporary)/'scores.txt'
            with torch.inference_mode():
                original_trainer.produce_evaluation_file(datasets['score'],detector,device,str(scores))
            rows = [line.split() for line in scores.read_text().splitlines()]
            if (any(len(row)!=2 or not math.isfinite(float(row[1])) for row in rows)
                    or [row[0] for row in rows] != datasets['score'].list_IDs):
                raise ValueError('Scoring output IDs/order/count/finiteness differ from requested samples')
            score_metadata = dict(format='task-aware-scores-v1',purpose=config['purpose'],
                sample_only=config['sample_only'],model_sha256=config['model']['sha256'],
                scores_sha256=_hash(scores),dataset=deepcopy(config['data']['score']),
                protocol_sha256=_hash(_path(base,config['data']['score']['protocol'])),
                polarity='higher_is_bonafide',score_column='original_raw_logit_1',rows=len(rows))
            sidecar = Path(temporary)/'scores.json'
            sidecar.write_text(json.dumps(score_metadata,indent=2)+'\n')
            os.replace(scores,output)
            os.replace(sidecar,output.with_name(output.name+'.json'))
        return
    loader_settings = dict(config['data']['loader'])
    train_loader = DataLoader(datasets['train'],worker_init_fn=seed_worker,**loader_settings)
    loader_settings.update(shuffle=False,drop_last=False)
    dev_loader = DataLoader(datasets['validation'],worker_init_fn=seed_worker,**loader_settings)
    if len(train_loader)==0 or len(dev_loader)==0:
        raise ValueError('Recovery would have an empty train/dev loader')
    opt = config['optimization']
    optimizer = torch.optim.Adam(detector.parameters(),lr=opt['learning_rate'],weight_decay=opt['weight_decay'])
    metadata_config = deepcopy(config)
    for key in ('output','resume_checkpoint'):
        del metadata_config[key]
    metadata = dict(config=metadata_config,source_lock_sha256=_hash(_path(base,config['source_lock'])),
        integration_sources={name:_hash(Path(__file__).with_name(name))
                             for name in ('detector.py','data.py','training.py','lifecycle.py')},
        protocols={split:_hash(_path(base,config['data'][split]['protocol'])) for split in ('train','validation')},
        data_roots={split:str(_path(base,config['data'][split]['root'])) for split in ('train','validation')})
    start, best_loss, best_state = 0, None, None
    if config['resume_checkpoint'] is not None:
        saved = torch.load(_path(base,config['resume_checkpoint']),map_location='cpu',weights_only=True)
        if not isinstance(saved,dict) or set(saved)!={
                'format','metadata','state_dict','optimizer','rng','completed_epochs','best_loss','best_state'}:
            raise ValueError('Invalid recovery checkpoint schema')
        _finite(saved)
        if saved.get('format')!='task-aware-recovery-v1' or saved.get('metadata')!=metadata:
            raise ValueError('Recovery resume provenance/stage/config mismatch')
        if type(saved['completed_epochs']) is not int or not 0 <= saved['completed_epochs'] <= opt['epochs']:
            raise ValueError('Invalid completed recovery epoch count')
        if saved['completed_epochs']>0 and (
                not isinstance(saved['best_loss'],(int,float)) or isinstance(saved['best_loss'],bool)
                or not math.isfinite(saved['best_loss']) or not isinstance(saved['best_state'],dict)):
            raise ValueError('Completed recovery requires finite best-dev loss and model state')
        if saved['completed_epochs']==0 and (saved['best_loss'] is not None or saved['best_state'] is not None):
            raise ValueError('Zero-epoch resume cannot already contain best-dev state')
        if saved['best_state'] is not None:
            _load_detector_state(detector,saved['best_state'])
        _load_detector_state(detector,saved['state_dict'])
        optimizer.load_state_dict(saved['optimizer'])
        start,best_loss,best_state = saved['completed_epochs'],saved['best_loss'],saved['best_state']
        _restore_rng(saved['rng'])
    for epoch in range(start,opt['epochs']):
        # Pinned train_epoch ignores its optim argument and references this
        # module global. Bind the same original optimizer only for that call.
        with _CONSTRUCTION_LOCK, patch.object(original_trainer,'optimizer',optimizer,create=True):
            train_loss = original_trainer.train_epoch(train_loader,detector,opt['learning_rate'],optimizer,device)
        with torch.no_grad():
            dev_loss = original_trainer.evaluate_accuracy(dev_loader,detector,device)
        if not math.isfinite(train_loss) or not math.isfinite(dev_loss):
            raise ValueError('Nonfinite original recovery train/dev loss')
        state = {key:value.detach().cpu().clone() for key,value in detector.state_dict().items()}
        if best_loss is None or dev_loss < best_loss:
            best_loss,best_state = dev_loss,deepcopy(state)
        _save_artifact(output.with_name(output.stem+'.resume.pt'),dict(format='task-aware-recovery-v1',
            metadata=metadata,state_dict=state,optimizer=optimizer.state_dict(),rng=_rng_state(),
            completed_epochs=epoch+1,best_loss=best_loss,best_state=best_state))
    selected = best_state if opt['selection_policy']=='best_dev_loss' else {
        key:value.detach().cpu() for key,value in detector.state_dict().items()}
    if selected is None:
        raise ValueError('No recovered detector state available')
    _load_detector_state(detector,selected)
    _save_artifact(output,dict(format='task-aware-detector-v1',config=artifact['config'],state_dict=selected,
        role='recovered_detector',purpose=config['purpose'],recovery_metadata=metadata))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['check','run'])
    parser.add_argument('config',type=Path)
    args = parser.parse_args()
    try:
        config = json.loads(args.config.read_text())
        pending = validate_config(config)
        if args.command=='check':
            print(json.dumps(dict(configuration_ready=not pending,unresolved=pending,
                scope='Configuration only; no model/audio/train/eval execution'),indent=2))
        else:
            execute(config,base=args.config.resolve().parent)
    except (ValueError,OSError,KeyError,TypeError) as error:
        parser.exit(1,f'Detector configuration failed: {error}\n')


if __name__=='__main__':
    main()
