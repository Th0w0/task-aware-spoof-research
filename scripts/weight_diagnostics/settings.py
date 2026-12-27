"""Shared external-run configuration and provenance checks."""
import hashlib
import json
import os
from pathlib import Path


def settings():
    path = Path(os.environ['WEIGHT_DIAGNOSTICS_CONFIG']).resolve()
    return json.loads(path.read_text())


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def verified_state(role, nested=None):
    from metrics import load
    cfg = settings()
    expected = json.loads((Path(cfg['output'])/'checkpoint.json').read_text())[role]
    state, provenance = load(Path(cfg[role]), nested)
    if provenance['sha256'] != expected['sha256']:
        raise ValueError(f'{role} checkpoint changed after checkpoint diagnostics; use a new run')
    return state, provenance


def audio_provenance(splits):
    cfg = settings()
    records = []
    for split in ('calibration', 'evaluation'):
        for record in splits[split]:
            path = Path(cfg['audio_root'])/'flac'/f"{record['id']}.flac"
            records.append(dict(id=record['id'], sha256=sha256(path)))
    trainer = Path(cfg['trainer_root'])
    return dict(audio=records, initial_sha256=sha256(cfg['initial']),
                samples_sha256=sha256(cfg['samples']),
                trainer={name: sha256(trainer/name) for name in ('model.py', 'data_utils_SSL.py')})
