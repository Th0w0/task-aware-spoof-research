"""Checkpoint-only measurements, including the function-preserving gauge experiment."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from metrics import POLICY, PREFIX, load, rows_for, summarize, gauge_check, write_csv, distribution, rho, overlap
from settings import settings, sha256


def main():
    cfg=settings();root=Path(cfg['output']);torch.set_num_threads(1)
    initial,init_provenance=load(Path(cfg['initial']),'model')
    full,tuned_provenance=load(Path(cfg['finetuned']))
    tuned={k[len(PREFIX):]:v for k,v in full.items() if k.startswith(PREFIX)}
    if initial.keys()!=tuned.keys(): raise ValueError('Initial and tuned SSL key sets differ')
    for name in initial:
        if initial[name].shape!=tuned[name].shape or initial[name].dtype!=tuned[name].dtype:
            raise ValueError(f'Shape/dtype mismatch: {name}')
    rows,gauges=rows_for(initial,tuned,scale=cfg['gauge_scale'])
    numeric=gauge_check(initial,tuned,scale=cfg['gauge_scale'])
    if any(r['relative_max_error']>1e-12 for r in numeric): raise ValueError('Gauge numeric parity failed')
    write_csv(root/'units.csv',rows);write_csv(root/'head_gauge.csv',gauges)
    layers=[]
    for family in ('conv','head','ffn'):
        for layer in sorted({r['layer'] for r in rows if r['family']==family}):
            rr=[r for r in rows if r['family']==family and r['layer']==layer]
            scale=[r['initial_mean_abs'] for r in rr]
            d=distribution(scale)
            layers.append(dict(family=family,layer=layer,scale_median=d['median'],scale_p95_p05=d['p95_over_p05'],
                               raw_scale_rho=rho([r['raw'] for r in rr],scale)))
    write_csv(root/'layers.csv',layers)
    flips=[]
    for layer in range(24):
        rr=[r for r in gauges if r['layer']==layer]
        raw=np.array([r['raw'] for r in rr]);after=np.array([r['rescaled_raw'] for r in rr])
        selected=int(np.argmin(raw))
        flips.append(dict(layer=layer,selected_head=selected,
                          rank_before=int(np.argsort(np.argsort(raw,kind='stable'),kind='stable')[selected]+1),
                          rank_after=int(np.argsort(np.argsort(after,kind='stable'),kind='stable')[selected]+1),
                          score_before=float(raw[selected]),score_after=float(after[selected]),
                          factor=float(after[selected]/raw[selected]) if raw[selected]>0 else None))
    comparison={}
    if cfg['reference_units']:
        previous=list(csv.DictReader(Path(cfg['reference_units']).open()))
        by_id={(r['family'],int(r['layer']),int(r['unit'])):r for r in previous}
        if len(by_id)!=len(rows) or set(by_id)!={(r['family'],r['layer'],r['unit']) for r in rows}:
            raise ValueError('Reference CSV unit membership differs')
        for family in ('conv','head','ffn'):
            rr=[r for r in rows if r['family']==family]
            old=[float(by_id[(r['family'],r['layer'],r['unit'])]['raw']) for r in rr]
            new=[r['raw'] for r in rr]
            comparison[family]=dict(rho_raw=rho(old,new),top10_overlap=overlap(old,new),bottom10_overlap=overlap(old,new,bottom=True))
    source_hashes={p.name:sha256(p) for p in Path(__file__).parent.glob('*.py')}
    report=dict(label=cfg['label'],initial=init_provenance,finetuned=tuned_provenance,policy=POLICY,
                gauge_scale=cfg['gauge_scale'],gauge_numeric=numeric,gauge_ranks=flips,
                groups=summarize(rows),layers=layers,reference_comparison=comparison,
                source_sha256=source_hashes,torch_version=torch.__version__,python=sys.version)
    (root/'checkpoint.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('Saved checkpoint diagnostics; numeric gauge parity passed')


if __name__=='__main__':main()
