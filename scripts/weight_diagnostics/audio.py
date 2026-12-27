"""Preregistered exploratory last-block interventions on a fixed real checkpoint.

No finetuning or optimizer updates. CPU prefix/calibration; bounded GPU suffix.
No model/artifact in training is changed.
"""
import csv
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
import torch
from torch import nn
from torch.nn.utils import parametrize

from settings import settings, verified_state, audio_provenance
CFG = settings()
PARENT = Path(CFG['output'])
ROOT = PARENT/'audio'
TRAINER = Path(CFG['trainer_root'])
sys.path.insert(0, str(TRAINER))
from model import Model
from data_utils_SSL import Dataset_ASVspoof2021_eval
from eval_metrics_DF import compute_eer

torch.set_num_threads(2)
torch.manual_seed(20261228)
torch.use_deterministic_algorithms(True)
START = time.monotonic()


def log(message):
    print(f'[{time.monotonic()-START:.1f}s] {message}', flush=True)


def save_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def select_samples():
    manifest=json.loads(Path(CFG['samples']).read_text())
    return manifest['samples']


class HeadGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Parameter(torch.ones(16))
    def forward(self, weight):
        return weight * self.gate.repeat_interleave(64)[None,:]


def main():
    splits = select_samples()
    config = dict(checkpoint=CFG['label'],
                  layer_index=23, layer_number=24, seed=20261228,
                  audio_samples=64600, sample_rate=16000, augmentation=False,
                  split_policy='10 calibration speakers, 10 disjoint evaluation speakers; class/attack balanced',
                  primary_metric='balanced mean cross entropy, no class weight',
                  secondary_metrics=['original logit-bonafide EER','mean absolute per-example loss change','logit drift'],
                  scores=['raw movement','relative movement','mean absolute per-example gate gradient',
                          'half mean squared per-example gate gradient (empirical Fisher proxy)',
                          'FFN contribution energy','random seeds 11,22,33'],
                  ffn_budgets=[.05,.10,.25,.50], head_counts=[1,2,4,8],
                  individual_ablation='all 16 heads, 24 uniformly sampled FFN neurons; selected before evaluation',
                  rollback='12 of the same predetermined FFN neurons reverted to pretrained incoming row+bias+outgoing column',
                  warning='One-shot last-block pilot, not Task-Aware joint KD/prior or 75%-sparsity reproduction',
                  execution='CPU prefix/calibration; bounded CUDA allocator for last-block and backend interventions only',
                  samples=splits)
    save_json(ROOT/'protocol.json',config)
    log('Protocol saved before measurement; constructing CPU model')
    os.chdir(PARENT/'work')
    model = Model(None,'cpu').eval()
    cp = Path(CFG['finetuned'])
    state,checkpoint_provenance=verified_state('finetuned')
    checkpoint_sha=checkpoint_provenance['sha256']
    model.load_state_dict(state,strict=True)
    del state
    for parameter in model.parameters(): parameter.requires_grad_(False)
    encoder = model.ssl_model.model.encoder
    layer = encoder.layers[23]
    assert layer.layer_norm_first
    cache = {}
    input_provenance=audio_provenance(splits)
    cache_path=ROOT/'prefix_cache.pt'
    if cache_path.exists():
        saved_cache=torch.load(cache_path,map_location='cpu')
        if saved_cache['checkpoint_sha256']==checkpoint_sha and saved_cache['samples']==splits and saved_cache.get('input_provenance')==input_provenance:
            cache=saved_cache['cache']
            log('Reusing exact checkpoint/ID-matched CPU prefix cache')
        del saved_cache
    captured = {}
    def capture(module,args,kwargs):
        captured['x'] = args[0].detach().clone()
        mask = kwargs.get('self_attn_padding_mask')
        captured['mask'] = mask.detach().clone() if mask is not None else None
    def capture_features(module,args):
        captured['valid_frames'] = args[0].shape[1]
    h1 = layer.register_forward_pre_hook(capture,with_kwargs=True)
    h2 = model.LL.register_forward_pre_hook(capture_features)
    for split,records in ([] if cache else splits.items()):
        dataset = Dataset_ASVspoof2021_eval([r['id'] for r in records],
                       str(Path(CFG['audio_root']).resolve())+'/')
        entries = []
        with torch.no_grad():
            for index,record in enumerate(records):
                wave,key = dataset[index]
                logits = model(wave[None,:])
                entries.append(dict(**captured,logits=logits.detach().clone(),
                                    y=int(record['label']=='bonafide'),id=key))
                if (index+1)%12==0:
                    log(f'Cached {split} {index+1}/{len(records)}')
        cache[split] = entries
    h1.remove(); h2.remove()
    torch.save(dict(cache=cache,checkpoint_sha256=checkpoint_sha,samples=splits,input_provenance=input_provenance),ROOT/'prefix_cache.pt')
    log('All native full-model baseline logits and final-block inputs cached')

    original_extract = model.ssl_model.extract_feat
    features = [None]
    model.ssl_model.extract_feat = lambda unused: features[0]
    head_param = HeadGate()
    parametrize.register_parametrization(layer.self_attn.out_proj,'weight',head_param)
    ffn_gate = nn.Parameter(torch.ones(4096))
    energy = [None]
    collect_energy = [False]
    def gate_ffn(module,args):
        x = args[0]
        if collect_energy[0]:
            energy[0] = x.detach().square().mean(dim=(0,1))
        return (x*ffn_gate,)
    hook = layer.fc2.register_forward_pre_hook(gate_ffn)
    gates = dict(head=head_param.gate,ffn=ffn_gate)
    eval_device = ['cpu']

    def suffix(entries):
        x = torch.cat([r['x'] for r in entries],dim=1).to(eval_device[0])
        masks = [r['mask'] for r in entries]
        mask = torch.cat(masks,dim=0).to(eval_device[0]) if masks[0] is not None else None
        x,_ = layer(x,self_attn_padding_mask=mask,need_weights=False)
        x = x.transpose(0,1)[:,:entries[0]['valid_frames']]
        features[0] = encoder.layer_norm(x) if encoder.layer_norm_first else x
        return model(torch.zeros(len(entries),1,device=eval_device[0]))

    with torch.no_grad():
        for split in cache:
            for index in range(0,len(cache[split]),4):
                entries = cache[split][index:index+4]
                actual = suffix(entries)
                expected_logits = torch.cat([r['logits'] for r in entries])
                torch.testing.assert_close(actual,expected_logits,rtol=2e-4,atol=2e-4)
    log('Cached suffix vs native full forward parity PASSED on every audio')

    scores = {family:{} for family in gates}
    movement = list(csv.DictReader((PARENT/'units.csv').open()))
    for family,n in [('head',16),('ffn',4096)]:
        rr = sorted([r for r in movement if r['family']==family and int(r['layer'])==23],key=lambda r:int(r['unit']))
        assert len(rr)==n
        for metric in ('raw','mean','relative'):
            scores[family][metric] = np.array([float(r[metric]) for r in rr])
        assert np.array_equal(np.argsort(scores[family]['raw']),np.argsort(scores[family]['mean']))
    totals = {f:dict(taylor=np.zeros(g.numel()),fisher=np.zeros(g.numel())) for f,g in gates.items()}
    energies = np.zeros(4096)
    collect_energy[0] = True
    for index,entry in enumerate(cache['calibration']):
        for g in gates.values(): g.grad=None
        logits = suffix([entry])
        loss = nn.functional.cross_entropy(logits,torch.tensor([entry['y']]))
        loss.backward()
        for family,g in gates.items():
            grad = g.grad.detach().double().numpy()
            assert np.isfinite(grad).all()
            totals[family]['taylor'] += np.abs(grad)
            totals[family]['fisher'] += .5*grad**2
        energies += energy[0].double().numpy()
        if (index+1)%12==0: log(f'Calibration gate gradients {index+1}/48')
    collect_energy[0] = False
    for family in gates:
        for metric,value in totals[family].items(): scores[family][metric]=value/len(cache['calibration'])
    scores['ffn']['energy'] = energies/len(cache['calibration'])*layer.fc2.weight.detach().double().square().sum(0).numpy()
    for g in gates.values(): g.requires_grad_(False); g.grad=None
    score_rows = []
    for family,metrics in scores.items():
        for unit in range(gates[family].numel()):
            score_rows.append(dict(family=family,unit=unit,**{k:float(v[unit]) for k,v in metrics.items()}))
    with (ROOT/'scores.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for r in score_rows for k in r)))
        writer.writeheader();writer.writerows(score_rows)

    if CFG['device']=='cuda':
        if not torch.cuda.is_available(): raise RuntimeError('CUDA requested but unavailable; use --device cpu')
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        torch.cuda.set_per_process_memory_fraction(CFG['cuda_memory_fraction'])
        layer.to('cuda');encoder.layer_norm.to('cuda')
        for name,child in model.named_children():
            if name!='ssl_model': child.to('cuda')
        for parameter in model.parameters(recurse=False): parameter.data=parameter.data.to('cuda')
        ffn_gate.data=ffn_gate.data.to('cuda')
        gates=dict(head=layer.self_attn.out_proj.parametrizations.weight[0].gate,ffn=ffn_gate)
        eval_device[0]='cuda'
        log(f"Moved final block + backend to CUDA; allocator fraction={CFG['cuda_memory_fraction']}")

    predictions = {}
    def evaluate(name):
        values = []
        with torch.no_grad():
            for index in range(0,len(cache['evaluation']),4):
                values.append(suffix(cache['evaluation'][index:index+4]).cpu().numpy())
        logits = np.concatenate(values)
        if not np.isfinite(logits).all(): raise ValueError('Nonfinite ablation logits')
        predictions[name] = logits
        # Incremental artifacts make the measured results inspectable while running.
        np.savez_compressed(ROOT/'predictions.npz',**predictions)
        return logits

    base = evaluate('baseline')
    native=np.concatenate([r['logits'].numpy() for r in cache['evaluation']])
    np.testing.assert_allclose(base,native,rtol=2e-4,atol=2e-4)
    log(f'Evaluation device baseline/native CPU parity PASSED; max abs error={np.max(np.abs(base-native)):.8g}')
    y = np.array([r['y'] for r in cache['evaluation']])
    np.save(ROOT/'labels.npy',y)
    baseline_loss = nn.functional.cross_entropy(torch.from_numpy(base),torch.from_numpy(y),reduction='none').numpy()
    baseline_eer = float(compute_eer(base[y==1,1],base[y==0,1])[0]*100)
    log(f'Held-out baseline CE={baseline_loss.mean():.8f}, EER={baseline_eer:.3f}%')
    configurations = []
    manifest=json.loads(Path(CFG['samples']).read_text())
    selected_ffn=manifest['single_ffn_units']
    for family in ('head','ffn'):
        n=gates[family].numel()
        counts=[1,2,4,8] if family=='head' else [204,409,1024,2048]
        methods=['raw','relative','taylor','fisher']+(['energy'] if family=='ffn' else [])
        for k in counts:
            for method in methods:
                chosen=np.argsort(scores[family][method],kind='stable')[:k].tolist()
                configurations.append(dict(name=f'{family}_{method}_{k}',family=family,method=method,k=k,units=chosen,kind='budget'))
            for seed in (11,22,33):
                chosen=np.random.default_rng(seed).permutation(n)[:k].tolist()
                configurations.append(dict(name=f'{family}_random{seed}_{k}',family=family,method=f'random{seed}',k=k,units=chosen,kind='budget'))
        # Fixed high-score negative controls, evaluated without any result-based selection.
        k=2 if family=='head' else 409
        configurations.append(dict(name=f'{family}_raw_high_{k}',family=family,method='raw_high',k=k,
                                   units=np.argsort(scores[family]['raw'])[-k:].tolist(),kind='negative_control'))
        for unit in (list(range(16)) if family=='head' else selected_ffn):
            configurations.append(dict(name=f'{family}_unit_{unit}',family=family,method='single',k=1,units=[unit],kind='single'))
    for unit in manifest['rollback_ffn_units']:
        configurations.append(dict(name=f'ffn_rollback_{unit}',family='ffn',method='rollback',k=1,units=[unit],kind='rollback'))
    save_json(ROOT/'interventions.json',configurations)
    log(f'Fixed {len(configurations)} interventions; all choices use calibration or predefined RNG only')
    initial,_ = verified_state('initial',nested='model')
    results=[]
    for i,conf in enumerate(configurations):
        family=conf['family'];g=gates[family];units=conf['units']
        saved=None
        with torch.no_grad():
            if conf['kind']=='rollback':
                unit=units[0]; prefix='encoder.layers.23.'
                saved=(layer.fc1.weight[unit].clone(),layer.fc1.bias[unit].clone(),layer.fc2.weight[:,unit].clone())
                layer.fc1.weight[unit].copy_(initial[prefix+'fc1.weight'][unit])
                layer.fc1.bias[unit].copy_(initial[prefix+'fc1.bias'][unit])
                layer.fc2.weight[:,unit].copy_(initial[prefix+'fc2.weight'][:,unit])
            else: g[units]=0
        logits=evaluate(conf['name'])
        with torch.no_grad():
            g.fill_(1)
            if saved is not None:
                unit=units[0]
                layer.fc1.weight[unit].copy_(saved[0]);layer.fc1.bias[unit].copy_(saved[1]);layer.fc2.weight[:,unit].copy_(saved[2])
        losses=nn.functional.cross_entropy(torch.from_numpy(logits),torch.from_numpy(y),reduction='none').numpy()
        eer=float(compute_eer(logits[y==1,1],logits[y==0,1])[0]*100)
        results.append(dict(name=conf['name'],family=family,method=conf['method'],kind=conf['kind'],
                            k=conf['k'],ce=float(losses.mean()),delta_ce=float((losses-baseline_loss).mean()),
                            mean_abs_delta_loss=float(np.abs(losses-baseline_loss).mean()),
                            eer_percent=eer,logit_rmse=float(np.sqrt(np.mean((logits-base)**2)))))
        save_json(ROOT/'measured_results.json',dict(baseline_ce=float(baseline_loss.mean()),baseline_eer_percent=baseline_eer,
                                                  checkpoint_sha256=checkpoint_sha,results=results))
        log(f'{i+1}/{len(configurations)} {conf["name"]}: CE={losses.mean():.7f}, delta={losses.mean()-baseline_loss.mean():+.7f}, EER={eer:.3f}%')
    # Verify all temporary interventions restored the original checkpoint function.
    restored=evaluate('restored_baseline')
    np.testing.assert_allclose(restored,base,rtol=1e-5,atol=1e-5)
    hook.remove();model.ssl_model.extract_feat=original_extract
    save_json(ROOT/'verification.json',dict(
        checkpoint_sha256=checkpoint_sha, device=eval_device[0],
        native_suffix_parity_passed=True,
        native_device_max_abs_error=float(np.max(np.abs(base-native))),
        restored_baseline_bitwise_equal=bool(np.array_equal(restored,base)),
        restored_baseline_max_abs_error=float(np.max(np.abs(restored-base))),
        completed_interventions=len(configurations),input_provenance=input_provenance))
    log('All interventions finished; restored-baseline parity PASSED')


if __name__=='__main__': main()
