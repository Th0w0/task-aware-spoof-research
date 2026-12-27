"""Test whether endpoint movement is dominated by net norm shrinkage, last block."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch
from scipy.stats import spearmanr

from settings import settings, verified_state
from metrics import distribution
CFG=settings()
ROOT=Path(CFG['output'])/'audio'
torch.set_num_threads(1)
initial,_=verified_state('initial',nested='model')
tuned_full,_=verified_state('finetuned')
tuned={k[len('ssl_model.model.'):]:v for k,v in tuned_full.items() if k.startswith('ssl_model.model.')}
scores=list(csv.DictReader((ROOT/'scores.csv').open()))
unit_stats=list(csv.DictReader((ROOT.parent/'units.csv').open()))
report={}
out=[]
for family,n in [('ffn',4096),('head',16)]:
    if family=='ffn':
        specs=[('fc1.weight',0),('fc1.bias',0),('fc2.weight',1)]
    else:
        specs=[(f'self_attn.{p}.{s}',0) for p in ('q_proj','k_proj','v_proj') for s in ('weight','bias')]
        specs += [('self_attn.out_proj.weight',1)]
    current=np.zeros(n)
    delta_dot_initial=np.zeros(n)
    initial_sq=np.zeros(n)
    delta_sq=np.zeros(n)
    for key,axis in specs:
        name='encoder.layers.23.'+key
        a=initial[name].movedim(axis,0).reshape(n,-1).double()
        b=tuned[name].movedim(axis,0).reshape(n,-1).double()
        current += b.abs().sum(1).numpy()
        d=b-a
        delta_dot_initial += (d*a).sum(1).numpy()
        initial_sq += a.square().sum(1).numpy()
        delta_sq += d.square().sum(1).numpy()
    rr=sorted([r for r in unit_stats if r['family']==family and int(r['layer'])==23],key=lambda r:int(r['unit']))
    ss=sorted([r for r in scores if r['family']==family],key=lambda r:int(r['unit']))
    raw=np.array([float(r['raw']) for r in rr])
    old=np.array([float(r['initial_l1']) for r in rr])
    ratio=current/old
    net_shrink=np.maximum(0,old-current)/raw
    cosine=delta_dot_initial/np.sqrt(initial_sq*delta_sq)
    top=np.argsort(raw)[-max(1,int(np.ceil(n*.1))):]
    bottom=np.argsort(raw)[:max(1,int(np.ceil(n*.1)))]
    report[family]=dict(n=n,current_to_initial_norm_ratio=distribution(ratio),
                        net_shrink_fraction_of_movement=distribution(net_shrink),
                        cosine_delta_initial=distribution(cosine),
                        top10_raw_median_norm_ratio=float(np.median(ratio[top])),
                        bottom10_raw_median_norm_ratio=float(np.median(ratio[bottom])),
                        rho_raw_current_norm=float(spearmanr(raw,current).statistic),
                        rho_raw_norm_ratio=float(spearmanr(raw,ratio).statistic),
                        fraction_net_shrink_over_80_percent=float(np.mean(net_shrink>.8)))
    for metric in ('taylor','fisher')+ (('energy',) if family=='ffn' else ()):
        value=np.array([float(r[metric]) for r in ss])
        report[family]['rho_raw_'+metric]=float(spearmanr(raw,value).statistic)
        report[family]['top10_raw_median_'+metric]=float(np.median(value[top]))
        report[family]['bottom10_raw_median_'+metric]=float(np.median(value[bottom]))
    out.extend(dict(family=family,unit=j,current_l1=float(current[j]),initial_l1=float(old[j]),
                    raw=float(raw[j]),norm_ratio=float(ratio[j]),net_shrink_fraction=float(net_shrink[j]),
                    cosine_delta_initial=float(cosine[j])) for j in range(n))
(ROOT/'direction.json').write_text(json.dumps(report,indent=2))
with (ROOT/'direction_units.csv').open('w',newline='') as stream:
    writer=csv.DictWriter(stream,fieldnames=list(out[0]));writer.writeheader();writer.writerows(out)
print(json.dumps(report,indent=2))
