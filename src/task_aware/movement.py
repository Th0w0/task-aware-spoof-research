"""Compute paper sum-L1 movement from an EXPLICIT structural-unit manifest.

Parameter membership is intentionally not guessed: an externally reviewed
manifest must list the tensor regions belonging to each gate element. This is
checkpoint arithmetic, not a data pass or a training run. No scientific scores
have been computed by adding this code.
"""
import argparse
import json
from pathlib import Path

from task_aware.training import _hash, _path, _load_checkpoint, _save_artifact


def validate_config(config):
    if not isinstance(config,dict) or set(config)!={
        'schema_version','purpose','initial','task_finetuned','manifest','manifest_sha256','output',
    } or config['schema_version']!=1:
        raise ValueError('Invalid movement configuration schema')
    if config['purpose'] not in {'diagnostic','scientific'}:
        raise ValueError('Explicit movement purpose required')
    for name,role in [('initial','initial_pretrained'),('task_finetuned','task_finetuned_teacher')]:
        source=config[name]
        if not isinstance(source,dict) or set(source)!={'path','sha256','role','purpose'} or source['role']!=role:
            raise ValueError('Movement requires initial pretrained and task-finetuned SSL checkpoints')
    pending=[]
    for key,value in config.items():
        if isinstance(value,dict):
            pending.extend(f'{key}.{name}' for name,item in value.items() if item is None or item=='')
        elif value is None or value=='':
            pending.append(key)
    if not pending:
        for source in (config['initial'],config['task_finetuned']):
            if source['purpose'] not in {'diagnostic','scientific'}:
                raise ValueError('Explicit checkpoint purpose required')
            if config['purpose']=='scientific' and source['purpose']!='scientific':
                raise ValueError('Diagnostic checkpoint pair cannot become a scientific movement prior')
    return sorted(pending)


def _region(region, initial, tuned):
    import torch
    if not isinstance(region,dict) or set(region)!={'parameter','slices'}:
        raise ValueError('Each unit region requires a parameter path and axis slices')
    name=region['parameter']
    if name not in initial or name not in tuned:
        raise ValueError(f'Unaligned checkpoint parameter: {name}')
    left,right=initial[name],tuned[name]
    if (not isinstance(left,torch.Tensor) or not isinstance(right,torch.Tensor)
            or left.shape!=right.shape or left.dtype!=right.dtype or not left.is_floating_point()
            or len(region['slices'])!=left.ndim):
        raise ValueError(f'Checkpoint region shape/dtype mismatch: {name}')
    bounds=[]
    for limit,pair in zip(left.shape,region['slices']):
        if (not isinstance(pair,list) or len(pair)!=2 or any(type(v) is not int for v in pair)
                or not 0<=pair[0]<pair[1]<=limit):
            raise ValueError(f'Invalid half-open axis slice: {name}')
        bounds.append(tuple(pair))
    index=tuple(slice(start,stop) for start,stop in bounds)
    left=left[index].to(device='cpu',dtype=torch.float64)
    right=right[index].to(device='cpu',dtype=torch.float64)
    if not torch.isfinite(left).all() or not torch.isfinite(right).all():
        raise ValueError(f'Nonfinite movement weights: {name}')
    return (left-right).abs().sum(),left.numel(),(name,bounds)


def compute_scores(initial, task_finetuned, manifest):
    """Return sum-L1 scores in explicit gate-element order plus region counts.

    Regions within one unit must be disjoint. Cross-unit overlap is not removed;
    its scientific justification belongs in the required membership policy.
    Counts here are region
    membership counts, NOT unique whole-model parameter accounting/pruning cost.
    Accumulation is float64 on checkpoint tensors to limit summation error.
    """
    import torch
    if (not isinstance(manifest,dict) or set(manifest)!={'schema_version','membership_policy','groups'}
            or manifest['schema_version']!=1 or not isinstance(manifest['membership_policy'],str)
            or not manifest['membership_policy'].strip() or not isinstance(manifest['groups'],list)
            or not manifest['groups']):
        raise ValueError('Explicit reviewed unit manifest schema/policy/groups required')
    if initial.keys()!=task_finetuned.keys():
        raise ValueError('Initial/task-finetuned SSL state names must align exactly')
    for name,left in initial.items():
        right=task_finetuned[name]
        if (not isinstance(left,torch.Tensor) or not isinstance(right,torch.Tensor)
                or left.shape!=right.shape or left.dtype!=right.dtype):
            raise ValueError(f'Unaligned whole-SSL checkpoint shape/dtype: {name}')
    scores,counts={},{}
    for group in manifest['groups']:
        if not isinstance(group,dict) or set(group)!={'gate','units'} or not isinstance(group['gate'],str):
            raise ValueError('Each manifest group requires gate path and ordered units')
        gate=group['gate']
        if gate in scores or not isinstance(group['units'],list) or not group['units']:
            raise ValueError('Duplicate gate or missing ordered unit memberships')
        values,numbers=[],[]
        for regions in group['units']:
            if not isinstance(regions,list) or not regions:
                raise ValueError('Each gate element requires explicit nonempty tensor regions')
            total,count,seen=torch.zeros((),dtype=torch.float64),0,[]
            for region in regions:
                value,n,identity=_region(region,initial,task_finetuned)
                name,bounds=identity
                for previous_name,previous_bounds in seen:
                    if name==previous_name and all(max(a,c)<min(b,d) for (a,b),(c,d) in zip(bounds,previous_bounds)):
                        raise ValueError('Overlapping regions within one unit would double-count movement')
                seen.append(identity)
                total+=value
                count+=n
            if not torch.isfinite(total):
                raise ValueError('Movement score overflow')
            values.append(total)
            numbers.append(count)
        scores[gate]=torch.stack(values)
        counts[gate]=torch.tensor(numbers,dtype=torch.int64)
    return scores,counts


def execute(config, *, base):
    pending=validate_config(config)
    if pending:
        raise ValueError('Unresolved settings: '+', '.join(pending))
    output=_path(base,config['output'])
    if output.is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError('Movement artifact bytes must remain outside code repository')
    manifest_path=_path(base,config['manifest'])
    if _hash(manifest_path)!=config['manifest_sha256']:
        raise ValueError('Unit manifest hash mismatch')
    initial=_load_checkpoint(config['initial'],base)
    tuned=_load_checkpoint(config['task_finetuned'],base)
    if any(name.endswith('log_alpha') for name in initial['state_dict']) or any(
            name.endswith('log_alpha') for name in tuned['state_dict']):
        raise ValueError('Movement pair must precede pruning gate optimization')
    manifest=json.loads(manifest_path.read_text())
    scores,counts=compute_scores(initial['state_dict'],tuned['state_dict'],manifest)
    _save_artifact(output,dict(format='task-aware-movement-v1',purpose=config['purpose'],scores=scores,
        unit_parameter_counts=counts,initial_sha256=config['initial']['sha256'],
        task_finetuned_sha256=config['task_finetuned']['sha256'],unit_manifest_sha256=config['manifest_sha256'],
        membership_policy=manifest['membership_policy'],accumulation_dtype='float64'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['check','run'])
    parser.add_argument('config',type=Path)
    args=parser.parse_args()
    try:
        config=json.loads(args.config.read_text())
        pending=validate_config(config)
        if args.command=='check':
            print(json.dumps(dict(configuration_ready=not pending,unresolved=pending,
                scope='Config only; checkpoint arithmetic/ML/audio/model execution not performed'),indent=2))
        else:
            execute(config,base=args.config.resolve().parent)
    except (ValueError,OSError,KeyError,TypeError) as error:
        parser.exit(1,f'Movement configuration failed: {error}\n')


if __name__=='__main__':
    main()
