#!/usr/bin/env python3
"""Repeat saved diagnostics on a selected dense checkpoint; never overwrite a run."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def validate_samples(path):
    manifest = json.loads(path.read_text())
    if manifest.get('schema_version') != 1:
        raise ValueError('Unsupported sample manifest')
    groups = manifest['samples']
    ids, speakers = {}, {}
    for split, expected in (('calibration', 48), ('evaluation', 96)):
        rows = groups[split]
        ids[split] = {r['id'] for r in rows}
        speakers[split] = {r['speaker'] for r in rows}
        if len(rows) != expected or len(ids[split]) != expected:
            raise ValueError(f'{split}: expected {expected} distinct IDs')
        if sum(r['label']=='bonafide' for r in rows) != expected//2:
            raise ValueError('Expected balanced labels')
        for attack in ('A01','A02','A03','A04','A05','A06'):
            if sum(r['attack']==attack and r['label']=='spoof' for r in rows) != expected//12:
                raise ValueError(f'Incorrect attack balance: {attack}')
    if ids['calibration'] & ids['evaluation'] or speakers['calibration'] & speakers['evaluation']:
        raise ValueError('Calibration/evaluation must have disjoint IDs and speakers')
    selected = manifest['single_ffn_units']
    rollback = manifest['rollback_ffn_units']
    if (len(selected)!=24 or len(set(selected))!=24 or any(type(v) is not int or not 0<=v<4096 for v in selected)
            or len(rollback)!=12 or len(set(rollback))!=12 or not set(rollback)<=set(selected)):
        raise ValueError('Invalid frozen FFN cohorts')
    return manifest


def completed_state(path):
    state = json.loads(path.read_text())
    target, next_epoch = state.get('num_epochs'), state.get('next_epoch')
    if type(target) is not int or type(next_epoch) is not int or target<=0 or next_epoch<target:
        raise ValueError('Finetuning is not complete according to resume_state.json')
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--initial', required=True, type=Path)
    parser.add_argument('--finetuned', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--label', required=True)
    parser.add_argument('--gauge-scale', type=float, default=100.)
    parser.add_argument('--audio', action='store_true', help='Also run the fixed last-block audio pilot')
    parser.add_argument('--trainer-root', type=Path)
    parser.add_argument('--audio-root', type=Path, help='ASVspoof2019_LA_dev directory containing flac/')
    parser.add_argument('--samples', type=Path, default=REPO/'configs/weight_diagnostics.samples.json')
    parser.add_argument('--device', choices=['cpu','cuda'], default='cpu')
    parser.add_argument('--cuda-memory-fraction', type=float, default=.035)
    parser.add_argument('--completed-training-state', type=Path, help='Refuse to run until this resume state marks training complete')
    parser.add_argument('--reference-units', type=Path, help='Optional earlier units.csv, aligned by family/layer/unit')
    args = parser.parse_args()
    try:
        initial, tuned, output = (p.expanduser().resolve() for p in (args.initial,args.finetuned,args.output))
        if not initial.is_file() or not tuned.is_file(): raise ValueError('Both checkpoint files must exist')
        if output.is_relative_to(REPO): raise ValueError('Outputs must be outside the code repository')
        if output.exists(): raise ValueError('Output already exists; choose a new directory to preserve previous results')
        if not math.isfinite(args.gauge_scale) or args.gauge_scale<=0: raise ValueError('Gauge scale must be positive and finite')
        if not 0<args.cuda_memory_fraction<=1: raise ValueError('Invalid CUDA allocator fraction')
        state=completed_state(args.completed_training_state.expanduser().resolve()) if args.completed_training_state else None
        samples=args.samples.expanduser().resolve()
        validate_samples(samples)
        if args.audio:
            if not args.trainer_root or not args.audio_root: raise ValueError('--audio requires --trainer-root and --audio-root')
            trainer=args.trainer_root.expanduser().resolve();audio=args.audio_root.expanduser().resolve()
            if not (trainer/'model.py').is_file() or not (audio/'flac').is_dir(): raise ValueError('Missing trainer model.py or audio flac directory')
        else: trainer=audio=None
        reference=args.reference_units.expanduser().resolve() if args.reference_units else None
        if reference and not reference.is_file(): raise ValueError('Reference CSV missing')
    except (ValueError,OSError,KeyError,TypeError) as error:
        parser.error(str(error))
    output.mkdir(parents=True)
    (output/'audio').mkdir();(output/'work').mkdir()
    (output/'work/xlsr2_300m.pt').symlink_to(initial)
    config=dict(initial=str(initial),finetuned=str(tuned),output=str(output),label=args.label,
                gauge_scale=args.gauge_scale,audio=args.audio,trainer_root=str(trainer) if trainer else None,
                audio_root=str(audio) if audio else None,samples=str(samples),device=args.device,
                cuda_memory_fraction=args.cuda_memory_fraction,completed_training_state=state,
                reference_units=str(reference) if reference else None)
    path=output/'run_config.json';path.write_text(json.dumps(config,indent=2)+'\n')
    env=os.environ.copy();env['WEIGHT_DIAGNOSTICS_CONFIG']=str(path)
    for key,value in [('OPENBLAS_NUM_THREADS','1'),('OMP_NUM_THREADS','2'),('MKL_NUM_THREADS','2'),('CUBLAS_WORKSPACE_CONFIG',':4096:8')]: env.setdefault(key,value)
    phases=['checkpoint']+(['audio','summarize','direction','plot_direction'] if args.audio else [])+['report']
    status={'status':'running','label':args.label,'completed_phases':[]}
    status_path=output/'status.json'
    for phase in phases:
        print(f'{args.label}: {phase}',flush=True)
        status['phase']=phase;status_path.write_text(json.dumps(status,indent=2))
        with (output/f'{phase}.log').open('w') as stream:
            process=subprocess.run([sys.executable,str(HERE/f'{phase}.py')],env=env,stdout=stream,stderr=subprocess.STDOUT)
        if process.returncode:
            status['status']='failed';status_path.write_text(json.dumps(status,indent=2))
            raise SystemExit(f'{phase} failed; inspect {output/f"{phase}.log"}')
        status['completed_phases'].append(phase)
    status['status']='complete';status_path.write_text(json.dumps(status,indent=2))
    print(f'Report: {output/"REPORT.md"}')


if __name__=='__main__': main()
