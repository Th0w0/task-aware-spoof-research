"""Calibrate one FIXED movement coefficient from shared gate gradients.

No optimizer steps, hyperparameter search, or adaptive loss weighting. The
explicit ratio rho defines the desired initial prior/KD gradient scale. This
is a scale calibration heuristic, not an estimate of the best detection EER.
"""
import argparse
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import tempfile

from task_aware.training import (validate_config, load_upstreams, build_distillation,
                                 build_stage_loader, _hash, _path)


def probe_config(config):
    """Validate calibration inputs without requiring unused training settings.

    The original constructor still takes optimizer/constraint arguments. Bind
    inert placeholders for the probe only: no optimizer is ever constructed,
    no Lagrangian gradient is measured, and no training config is modified.
    Epsilon, score provenance, KD/projections, seed and train data stay required.
    """
    validate_config(config)  # Preserve the strict original schema check.
    if config['stage'] != 'joint_pruning' or config['resume_checkpoint'] is not None:
        raise ValueError('Calibration supports fresh joint initialization, not further/native resume')
    prepared = deepcopy(config)
    prepared['prior']['coefficient'] = 0.0
    prepared['output_dir'] = '/unused-calibration-training-output'
    prepared['parameter_scope'] = 'upstream_ssl_get_num_params'
    prepared['optimization'] = dict(learning_rate=1., weight_decay=0., warmup_updates=0,
        max_updates=1, reg_learning_rate=1., target_sparsity=.5, sparsity_warmup_updates=1)
    prepared['trainer'] = dict(accelerator='cpu', devices=1, precision='32-true',
        accumulate_grad_batches=1, gradient_clip_val=0., log_every_n_steps=1, deterministic=True)
    prepared['data']['validation'] = deepcopy(prepared['data']['train'])
    pending = [path for path in validate_config(prepared)
               if not path.startswith('data.validation[')]
    return prepared, pending


def _arguments(*, batches, ratio):
    if type(batches) is not int or batches < 1:
        raise ValueError('Calibration batches must be a positive integer')
    if (isinstance(ratio, bool) or not isinstance(ratio, (float, int))
            or not math.isfinite(ratio) or ratio <= 0):
        raise ValueError('Explicit finite positive gradient ratio rho required')


def calibrate(module, batches, *, num_batches, ratio):
    """Measure median(||grad_alpha KD|| / ||grad_alpha raw prior||) * rho.

    Both gradients use the SAME student forward and the SAME gate elements.
    autograd.grad never populates parameter .grad. Preserve module modes,
    HardConcrete caches and Python/NumPy/Torch RNG, including on failure.
    Caller owns this iterator; its cursor is consumed, not restored.
    """
    _arguments(batches=num_batches, ratio=ratio)
    import torch
    from task_aware.lifecycle import _rng_state, _restore_rng
    if torch.is_inference_mode_enabled():
        raise ValueError('Gradient calibration cannot run under inference_mode')
    if torch.is_autocast_enabled() or torch.is_autocast_cpu_enabled():
        raise ValueError('Calibration requires FP32 without autocast')
    if not hasattr(module, 'calibration_terms') or not hasattr(module, 'movement_prior'):
        raise ValueError('Calibration requires the joint Task-Aware module')
    if any(p.grad is not None for p in module.parameters()):
        raise ValueError('Calibration requires cleared gradients')
    if any(p.requires_grad for p in module.teacher_model.parameters()):
        raise ValueError('Calibration teacher must be frozen')
    gates = module.movement_prior.gates(module.student_model)
    paths = sorted(gates)
    parameters = tuple(gates[path].log_alpha for path in paths)
    if not parameters or any(not p.requires_grad or p.dtype != torch.float32 for p in parameters):
        raise ValueError('Calibration requires trainable FP32 pruning gates')
    device = parameters[0].device
    if any(p.device != device for p in parameters):
        raise ValueError('Calibration gates must share one device')
    modes = {name: child.training for name, child in module.named_modules()}
    masks = {name: None if gate.compiled_mask is None else gate.compiled_mask.detach().clone()
             for name, gate in gates.items()}
    rng = _rng_state()
    rows = []
    try:
        module.train()
        module.teacher_model.eval()
        iterator = iter(batches)
        with torch.enable_grad():
            for index in range(num_batches):
                try:
                    waveform, lengths = next(iterator)
                except StopIteration as error:
                    raise ValueError('Fewer calibration batches than requested; no repetition or partial estimate') from error
                waveform = waveform.to(device=device, dtype=torch.float32)
                if lengths is not None:
                    lengths = lengths.to(device)
                kd, penalty = module.calibration_terms((waveform, lengths), index)
                if any(term.ndim != 0 or not torch.isfinite(term) for term in (kd, penalty)):
                    raise ValueError('Nonfinite/nonscalar calibration loss')
                kd_grads = torch.autograd.grad(kd, parameters, retain_graph=True, allow_unused=True)
                prior_grads = torch.autograd.grad(penalty, parameters, allow_unused=True)
                kd_sq = prior_sq = dot = 0.0
                unused_kd = 0
                for path, parameter, left, right in zip(paths, parameters, kd_grads, prior_grads):
                    if right is None:
                        raise ValueError(f'Prior does not reach gate: {path}')
                    if left is None:
                        unused_kd += 1
                        left = torch.zeros_like(parameter)
                    if not torch.isfinite(left).all() or not torch.isfinite(right).all():
                        raise ValueError(f'Nonfinite calibration gradient: {path}')
                    left, right = left.detach().double(), right.detach().double()
                    kd_sq += left.square().sum().item()
                    prior_sq += right.square().sum().item()
                    dot += (left * right).sum().item()
                kd_norm, prior_norm = math.sqrt(kd_sq), math.sqrt(prior_sq)
                if kd_norm == 0 or prior_norm == 0:
                    raise ValueError('Zero gate-gradient norm; cannot infer coefficient from this batch')
                gradient_ratio = kd_norm / prior_norm
                if not math.isfinite(gradient_ratio) or gradient_ratio <= 0:
                    raise ValueError('Invalid gate-gradient ratio')
                rows.append(dict(batch=index, batch_size=int(waveform.shape[0]),
                    kd_loss=kd.detach().item(), raw_movement_penalty=penalty.detach().item(),
                    kd_gate_grad_norm=kd_norm, prior_gate_grad_norm=prior_norm,
                    kd_to_prior_grad_ratio=gradient_ratio, unused_kd_gate_groups=unused_kd,
                    gradient_cosine=max(-1., min(1., dot / kd_norm / prior_norm))))
                del kd, penalty, kd_grads, prior_grads, waveform, lengths
        median_ratio = statistics.median(row['kd_to_prior_grad_ratio'] for row in rows)
        coefficient = float(ratio) * median_ratio
        if not math.isfinite(coefficient) or coefficient <= 0:
            raise ValueError('Proposed coefficient overflowed/underflowed')
        return dict(format='task-aware-gradient-calibration-v1',
            method='rho_times_median_batch_gate_gradient_norm_ratio',
            coefficient=coefficient, gradient_ratio_target=float(ratio),
            median_kd_to_prior_grad_ratio=median_ratio, batches=len(rows),
            gate_paths=paths, gate_elements=sum(p.numel() for p in parameters),
            gate_estimator=module.movement_prior.gate_estimator,
            epsilon=module.movement_prior.epsilon, precision='32-true',
            optimizer_steps=0, lagrangian_included=False, rows=rows,
            interpretation='Initial scale calibration; fixed coefficient proposal, not dev-EER optimization')
    finally:
        for name, child in module.named_modules():
            child.training = modes[name]
        for name, gate in gates.items():
            gate.compiled_mask = masks[name]
        _restore_rng(rng)


def _publish(output, report):
    """Publish JSON only after finite serialization and disk reload."""
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', dir=output.parent, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        if json.loads(temporary.read_text()) != report:
            raise ValueError('Calibration report changed during serialization')
        os.replace(temporary, output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def execute(config, *, base, num_batches, ratio, device, output):
    """Load fixed source/score/checkpoint inputs; emit a proposal, never edit config."""
    _arguments(batches=num_batches, ratio=ratio)
    if not isinstance(device, str) or not re.fullmatch(r'cpu|cuda(?::[0-9]+)?', device):
        raise ValueError('Explicit cpu, cuda or cuda:N calibration device required')
    prepared, pending = probe_config(config)
    if pending:
        raise ValueError('Unresolved calibration inputs: ' + ', '.join(pending))
    output = Path(output).resolve()
    project = Path(__file__).resolve().parents[2]
    if output.suffix.lower() != '.json':
        raise ValueError('Calibration output must be a JSON report')
    if output.is_relative_to(project):
        raise ValueError('Calibration reports must remain outside the code repository')
    inputs = [config['teacher']['path'], config['student']['path'], config['prior']['path'],
              config['source_lock']]
    inputs.extend(spec['protocol'] for spec in config['data']['train'])
    if output in {_path(base, path) for path in inputs}:
        raise ValueError('Calibration output would overwrite an input')
    import torch
    import pytorch_lightning as pl
    from task_aware.lifecycle import _rng_state, _restore_rng
    # Initialize the explicitly selected CUDA device before the RNG snapshot.
    selected = torch.device(device)
    if selected.type == 'cuda':
        torch.empty(0, device=selected)
    rng = _rng_state()
    try:
        original, models, data_utils = load_upstreams(_path(base, config['upstream_root']),
                                                     _path(base, config['source_lock']))
        pl.seed_everything(config['seed'], workers=True)
        module, _ = build_distillation(prepared, base=base, original=original, models=models)
        module.to(selected)
        loader = build_stage_loader(prepared, base=base, data_utils=data_utils, split='train')
        if num_batches > len(loader):
            raise ValueError('Requested calibration exceeds the available training batches')
        report = calibrate(module, loader, num_batches=num_batches, ratio=ratio)
        report.update(purpose=config['purpose'], sample_only=config['data']['sample_only'],
            seed=config['seed'], device=str(selected), torch_version=str(torch.__version__),
            config_base=str(base.resolve()), source_lock_sha256=_hash(_path(base, config['source_lock'])),
            input_config=deepcopy(config),
            input_config_sha256=hashlib.sha256(json.dumps(config, sort_keys=True, allow_nan=False).encode()).hexdigest(),
            integration_sources={name: _hash(Path(__file__).with_name(name))
                for name in ('calibration.py', 'training.py', 'distillation.py', 'data.py')},
            protocols={str(index): _hash(_path(base, spec['protocol']))
                       for index, spec in enumerate(config['data']['train'])},
            data_roots={str(index): str(_path(base, spec['root']))
                        for index, spec in enumerate(config['data']['train'])},
            source_sampling='Configured train loader; bounded single pass, no repeat; ensure selected batches represent the intended sources',
            ignored_training_fields=['prior.coefficient', 'optimization', 'trainer', 'output_dir',
                                     'parameter_scope', 'data.validation'],
            next_action='Set prior.coefficient to this proposal in a separate training config; hold epsilon/scores/KD/initialization fixed')
        _publish(output, report)
        return report
    finally:
        _restore_rng(rng)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['check', 'run'])
    parser.add_argument('config', type=Path, help='Joint config; prior.coefficient may be null')
    parser.add_argument('--batches', type=int)
    parser.add_argument('--ratio', type=float, help='Explicit desired initial prior/KD gate-gradient ratio rho')
    parser.add_argument('--device')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    try:
        config = json.loads(args.config.read_text())
        if args.command == 'check':
            _, pending = probe_config(config)
            print(json.dumps(dict(calibration_ready=not pending, unresolved=pending,
                scope='Configuration only; epsilon remains required, coefficient may be null'), indent=2))
        else:
            if any(value is None for value in (args.batches, args.ratio, args.device, args.output)):
                raise ValueError('Run requires batches, ratio, device and output')
            if args.output.resolve() == args.config.resolve():
                raise ValueError('Calibration report cannot overwrite the joint config')
            report = execute(config, base=args.config.resolve().parent, num_batches=args.batches,
                             ratio=args.ratio, device=args.device, output=args.output)
            print(json.dumps(dict(coefficient=report['coefficient'], batches=report['batches'],
                                 output=str(args.output.resolve()), optimizer_steps=0), indent=2))
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.exit(1, f'Calibration failed: {error}\n')


if __name__ == '__main__':
    main()
