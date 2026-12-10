"""Strict score/key alignment around the ORIGINAL ASVspoof EER metric.

Supported keys are original 2019 LA five-column protocols, or pinned 2021
CM/trial_metadata.txt (ID column1, label5, phase7; zero-based). No new metric,
score inversion, protocol conversion, tDCF policy or other-dataset adapter.
"""
import argparse
import importlib
import json
import math
import os
from pathlib import Path
import tempfile

from task_aware.training import _hash, _path, load_upstreams


def validate_config(config):
    expected = {'schema_version','purpose','upstream_root','source_lock','scores','keys',
                'key_format','track','phase','output'}
    if not isinstance(config,dict) or set(config)!=expected or config['schema_version']!=1:
        raise ValueError('Invalid EER configuration schema')
    if config['purpose'] not in {'diagnostic','scientific'} or config['track'] not in {'LA','DF'}:
        raise ValueError('Explicit purpose and LA/DF track required')
    if config['key_format'] not in {'19LA_5col','21_CM_metadata'}:
        raise ValueError('Only audited original ASVspoof key formats supported')
    if config['key_format']=='19LA_5col':
        if config['track']!='LA' or config['phase'] is not None:
            raise ValueError('19LA uses its full five-column split without a phase filter')
    elif config['phase'] is not None and config['phase'] not in {'progress','eval','hidden_track'}:
        raise ValueError('Phase must match the pinned 2021 evaluator; no silent hidden/hidden_track alias')
    return [key for key,value in config.items() if (value is None or value=='')
            and not (key=='phase' and config['key_format']=='19LA_5col')]


def evaluate(config, *, base):
    pending=validate_config(config)
    if pending:
        raise ValueError('Unresolved settings: '+', '.join(pending))
    import numpy as np
    root=_path(base,config['upstream_root'])
    _,_,original=load_upstreams(root,_path(base,config['source_lock']))
    name='eval_metric_LA' if config['track']=='LA' else 'eval_metrics_DF'
    metric=importlib.import_module(name)
    if not Path(metric.__file__).resolve().is_relative_to((root/'SSL_Anti-spoofing').resolve()):
        raise ValueError('Metric import is outside verified original source')
    score_path=_path(base,config['scores'])
    metadata=json.loads(score_path.with_name(score_path.name+'.json').read_text())
    if (metadata.get('format')!='task-aware-scores-v1' or metadata.get('scores_sha256')!=_hash(score_path)
            or metadata.get('polarity')!='higher_is_bonafide'
            or metadata.get('dataset',{}).get('track')!=config['track']):
        raise ValueError('Score provenance/hash/track/polarity mismatch')
    if config['purpose']=='scientific' and (metadata.get('purpose')!='scientific' or metadata.get('sample_only') is not False):
        raise ValueError('Diagnostic/sample scores cannot become scientific EER')
    rows=[line.split() for line in score_path.read_text().splitlines()]
    if (not rows or any(len(row)!=2 for row in rows)
            or len({row[0] for row in rows})!=len(rows)):
        raise ValueError('Scores require unique ID/value rows')
    scores={key:float(value) for key,value in rows}
    if not all(math.isfinite(value) for value in scores.values()):
        raise ValueError('Nonfinite scores')
    keys=_path(base,config['keys'])
    key_rows=[line.split() for line in keys.read_text().splitlines()]
    if config['key_format']=='19LA_5col':
        if not key_rows or any(len(row)!=5 for row in key_rows):
            raise ValueError('Expected original 19LA five-column labeled protocol')
        labels,ids=original.genSpoof_list(str(keys),is_train=False,is_eval=False)
        selected=ids
        if any(row[4] not in {'bonafide','spoof'} for row in key_rows):
            raise ValueError('Unknown 19LA label')
    else:
        if not key_rows or any(len(row)<8 or row[5] not in {'bonafide','spoof'} for row in key_rows):
            raise ValueError('Expected pinned 2021 CM metadata columns ID1/label5/phase7')
        ids=[row[1] for row in key_rows]
        labels={row[1]:int(row[5]=='bonafide') for row in key_rows}
        selected=[row[1] for row in key_rows if row[7]==config['phase']]
    # Match the pinned evaluator's complete submission coverage BEFORE phase
    # selection, and reject duplicate key IDs instead of a many-to-many merge.
    if len(set(ids))!=len(ids) or set(scores)!=set(ids):
        raise ValueError('Scores must match all original key IDs exactly; no missing/extra/duplicate trials')
    bona=np.asarray([scores[key] for key in selected if labels[key]==1],dtype=np.float64)
    spoof=np.asarray([scores[key] for key in selected if labels[key]==0],dtype=np.float64)
    if not bona.size or not spoof.size:
        raise ValueError('Selected evaluation subset needs both bonafide and spoof trials')
    eer,threshold=metric.compute_eer(bona,spoof)
    report=dict(metric='original_compute_eer',eer_fraction=float(eer),eer_percent=100*float(eer),
        threshold=float(threshold),bonafide=int(bona.size),spoof=int(spoof.size),
        track=config['track'],phase=config['phase'],purpose=config['purpose'],
        scores_sha256=_hash(score_path),keys_sha256=_hash(keys),score_metadata=metadata)
    output=_path(base,config['output'])
    if output.is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError('Evaluation reports must remain outside code repository')
    output.parent.mkdir(parents=True,exist_ok=True)
    temporary=None
    try:
        with tempfile.NamedTemporaryFile(mode='w',dir=output.parent,delete=False) as stream:
            temporary=Path(stream.name)
            json.dump(report,stream,indent=2,allow_nan=False)
            stream.write('\n')
        os.replace(temporary,output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return report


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
                scope='Config only; no score/audio/model/metric execution'),indent=2))
        else:
            print(json.dumps(evaluate(config,base=args.config.resolve().parent),indent=2))
    except (ValueError,OSError,KeyError,TypeError) as error:
        parser.exit(1,f'Evaluation configuration failed: {error}\n')


if __name__=='__main__':
    main()
