"""Summarize all interventions with paired, speaker-cluster bootstrap intervals."""
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import logsumexp
from scipy.stats import spearmanr

from settings import settings
CFG=settings()
ROOT=Path(CFG['output'])/'audio'


def losses(logits,labels):
    return logsumexp(logits.astype(np.float64),axis=1)-logits[np.arange(len(labels)),labels]


def main():
    protocol=json.loads((ROOT/'protocol.json').read_text())
    data=json.loads((ROOT/'measured_results.json').read_text())
    interventions={r['name']:r for r in json.loads((ROOT/'interventions.json').read_text())}
    predictions=np.load(ROOT/'predictions.npz')
    labels=np.load(ROOT/'labels.npy')
    baseline=losses(predictions['baseline'],labels)
    entries=protocol['samples']['evaluation']
    speakers=sorted({r['speaker'] for r in entries})
    speaker_ix=[np.array([i for i,r in enumerate(entries) if r['speaker']==speaker]) for speaker in speakers]
    cluster_counts=np.random.default_rng(728).multinomial(len(speakers),np.ones(len(speakers))/len(speakers),size=5000)
    denominators=cluster_counts @ np.array([len(ix) for ix in speaker_ix])
    def ci(delta):
        boot=(cluster_counts @ np.array([delta[ix].sum() for ix in speaker_ix]))/denominators
        return list(map(float,np.quantile(boot,[.025,.975])))
    rows=[]
    per_example={name:losses(predictions[name],labels) for name in predictions.files}
    for record in data['results']:
        row=dict(record)
        delta=per_example[row['name']]-baseline
        row['ce']=float(per_example[row['name']].mean())
        row['delta_ce']=float(delta.mean())
        row['mean_abs_delta_loss']=float(np.abs(delta).mean())
        row['delta_ce_ci95']=ci(delta)
        row['ce_float64']=float(per_example[row['name']].mean())
        if row['kind']=='budget':
            raw=f'{row["family"]}_raw_{row["k"]}'
            delta_vs_raw=per_example[row['name']]-per_example[raw]
            row['ce_minus_raw']=float(delta_vs_raw.mean())
            row['ce_minus_raw_ci95']=ci(delta_vs_raw)
        rows.append(row)
    results={r['name']:r for r in rows}
    score_rows=list(csv.DictReader((ROOT/'scores.csv').open()))
    correlations={}
    for family in ('head','ffn'):
        single=[r for r in rows if r['kind']=='single' and r['family']==family]
        unit_scores={int(r['unit']):r for r in score_rows if r['family']==family}
        family_result={}
        for metric in ('raw','relative','taylor','fisher')+ (('energy',) if family=='ffn' else ()):
            values=[float(unit_scores[interventions[r['name']]['units'][0]][metric]) for r in single]
            family_result[metric]=dict(n=len(single),
                    rho_abs_loss=float(spearmanr(values,[r['mean_abs_delta_loss'] for r in single]).statistic),
                    rho_signed_loss=float(spearmanr(values,[r['delta_ce'] for r in single]).statistic),
                    rho_logit_drift=float(spearmanr(values,[r['logit_rmse'] for r in single]).statistic))
        correlations[family]=family_result
    rollback=[]
    for r in rows:
        if r['kind']!='rollback': continue
        unit=interventions[r['name']]['units'][0]
        zero=results[f'ffn_unit_{unit}']
        rollback.append(dict(unit=unit,rollback_abs_delta_loss=r['mean_abs_delta_loss'],
                             zero_abs_delta_loss=zero['mean_abs_delta_loss'],
                             rollback_signed_delta_loss=r['delta_ce'],zero_signed_delta_loss=zero['delta_ce'],
                             ratio_zero_over_rollback=zero['mean_abs_delta_loss']/max(r['mean_abs_delta_loss'],1e-30)))
    report=dict(protocol=protocol,baseline_ce_float64=float(baseline.mean()),
                baseline_eer_percent=data['baseline_eer_percent'],
                checkpoint_sha256=data['checkpoint_sha256'],
                ci_policy='Paired speaker-cluster percentile bootstrap, 5000 draws over 10 evaluation speakers; exploratory, no multiple-comparison correction.',
                rows=rows,single_unit_correlations=correlations,rollback_comparison=rollback,
                restored_parity=bool('restored_baseline' in predictions.files and
                                    np.allclose(predictions['restored_baseline'],predictions['baseline'],rtol=1e-5,atol=1e-5)))
    (ROOT/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (ROOT/'summary.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)

    colors=dict(raw='#c04b46',relative='#e5a333',taylor='#286fbc',fisher='#7b55a7',energy='#33966c')
    fig,axes=plt.subplots(2,2,figsize=(13,9))
    for ax,family,n in [(axes[0,0],'head',16),(axes[0,1],'ffn',4096)]:
        for method,color in colors.items():
            rr=sorted([r for r in rows if r['family']==family and r['method']==method and r['kind']=='budget'],key=lambda r:r['k'])
            if rr: ax.plot([r['k']/n*100 for r in rr],[r['ce_float64'] for r in rr],'.-',label=method,color=color)
        randoms=[r for r in rows if r['family']==family and r['method'].startswith('random')]
        ks=sorted({r['k'] for r in randoms})
        vals=[[r['ce_float64'] for r in randoms if r['k']==k] for k in ks]
        ax.plot(np.array(ks)/n*100,np.mean(vals,axis=1),'k--',label='random mean (3 seeds)')
        ax.fill_between(np.array(ks)/n*100,np.min(vals,axis=1),np.max(vals,axis=1),alpha=.12,color='black')
        ax.axhline(baseline.mean(),linestyle=':',color='gray',label='unpruned')
        ax.set(xlabel=f'% {family} units removed (last block only)',ylabel='Held-out balanced CE (lower better)',yscale='log',title=f'{family}: same removal budget')
        ax.legend(fontsize=8)
    ax=axes[1,0]
    xx=np.arange(2)
    for i,(metric,color) in enumerate(colors.items()):
        values=[correlations[f].get(metric,{}).get('rho_abs_loss',np.nan) for f in ('head','ffn')]
        ax.bar(xx+(i-2)*.14,values,width=.14,label=metric,color=color)
    ax.set(xticks=xx,xticklabels=['16 heads','24 sampled FFN neurons'],ylim=(-1,1),
           ylabel='Spearman rho vs E|per-example loss change|',title='Single-unit intervention ranking')
    ax.axhline(0,color='gray',linewidth=.7);ax.legend(fontsize=8)
    ax=axes[1,1]
    family='ffn';k=409
    rr=[r for r in rows if r['family']==family and r['k']==k and r['kind']=='budget' and not r['method'].startswith('random')]
    for i,r in enumerate(rr):
        low,high=r['ce_minus_raw_ci95']
        ax.plot([low,high],[i,i],color=colors[r['method']],linewidth=2)
        ax.scatter([r['ce_minus_raw']],[i],color=colors[r['method']])
    ax.axvline(0,color='gray',linestyle='--')
    ax.set(yticks=np.arange(len(rr)),yticklabels=[r['method'] for r in rr],
           xlabel='CE(method) - CE(raw), paired cluster 95% interval',
           title='10% last-block FFN: negative favors alternative')
    fig.suptitle(f"{CFG['label']} | 48 calibration / 96 evaluation | disjoint speakers")
    fig.tight_layout();fig.savefig(ROOT/'experiments.png',dpi=160);fig.savefig(ROOT/'experiments.svg')
    print('Baseline CE',report['baseline_ce_float64'],'EER',report['baseline_eer_percent'])
    print('Single-unit correlations:',json.dumps(correlations,indent=2))
    print('Selected budgets:')
    for r in rows:
        if r['kind']=='budget' and ((r['family']=='head' and r['k']==2) or (r['family']=='ffn' and r['k']==409)):
            print(r)
    print('Rollback:',json.dumps(rollback,indent=2))


if __name__=='__main__': main()
