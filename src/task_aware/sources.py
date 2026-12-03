"""Acquire source code only, outside the project, and record reproducible pins."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

from .audit import git, snapshot

SOURCES = {
    'SSL_Anti-spoofing': {
        'url': 'https://github.com/TakHemlata/SSL_Anti-spoofing.git',
        'files': ['LICENSE', 'model.py', 'data_utils_SSL.py', 'main_SSL_LA.py', 'RawBoost.py',
                  'README.md', 'requirements.txt', 'core_scripts/startup_config.py',
                  'evaluate_2021_LA.py', 'evaluate_2021_DF.py',
                  'eval_metric_LA.py', 'eval_metrics_DF.py', 'main_SSL_DF.py',
                  'database/ASVspoof_LA_cm_protocols/ASVspoof2019.LA.cm.train.trn.txt',
                  'database/ASVspoof_LA_cm_protocols/ASVspoof2019.LA.cm.dev.trl.txt',
                  'database/ASVspoof_LA_cm_protocols/ASVspoof2019.LA.cm.eval.trl.txt',
                  'database/ASVspoof_LA_cm_protocols/ASVspoof2021.LA.cm.eval.trl.txt',
                  'database/ASVspoof_DF_cm_protocols/ASVspoof2021.DF.cm.eval.trl.txt',
                  'fairseq-a54021305d6b3c4c5959ac9395135f63202db8f1/LICENSE'],
    },
    'DPHuBERT': {
        'url': 'https://github.com/pyf98/DPHuBERT.git',
        'files': ['LICENSE', 'convert_wav2vec2_from_fairseq.py', 'lightning.py',
                  'prune.py', 'wav2vec2/hardconcrete.py', 'wav2vec2/model.py',
                  'wav2vec2/__init__.py', 'wav2vec2/components.py',
                  'wav2vec2/pruning_utils.py', 'dataset/audio_dataset.py', 'README.md'],
    },
}


def lock_sources(source_root, project_root, acquire=False):
    source_root = Path(source_root).resolve()
    project_root = Path(project_root).resolve()
    if source_root.is_relative_to(project_root):
        raise ValueError('Source checkouts must be outside the project repository')
    records = []
    for name, spec in SOURCES.items():
        checkout = source_root / name
        if not checkout.exists():
            if not acquire:
                raise ValueError(f'Missing checkout: {checkout}; use --acquire to clone source code')
            source_root.mkdir(parents=True, exist_ok=True)
            subprocess.run(['git', 'clone', '--', spec['url'], str(checkout)],
                           check=True, timeout=180)
        if not checkout.resolve().is_relative_to(source_root):
            raise ValueError(f'Checkout escapes source root: {checkout}')
        remote = git(checkout, 'remote', 'get-url', 'origin')
        if remote.removesuffix('.git') != spec['url'].removesuffix('.git'):
            raise ValueError(f'Unexpected upstream origin for {name}')
        record = snapshot(checkout, spec['files'])
        record.update(name=name, url=spec['url'])
        records.append(record)
    return {'schema_version': 1, 'sources': records,
            'implementation_ready': False,
            'pending': ['license review at pinned revisions', 'checkpoint provenance',
                        'official protocol/layout verification', 'XLS-R feature parity',
                        'Task-Aware unspecified configuration review']}


def write_lock(output, record):
    """Replace a lock only after the whole acquisition and audit succeeds."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', dir=output.parent,
                                         prefix='.source-lock-', delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(record, stream, indent=2)
            stream.write('\n')
        os.replace(temporary, output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def verify_lock(saved, actual):
    """Compare source identities and file contents without changing review metadata."""
    if saved.get('schema_version') != actual['schema_version']:
        raise ValueError('Unsupported source lock schema')
    entries = saved.get('sources')
    if not isinstance(entries, list) or any(not isinstance(item, dict) for item in entries):
        raise ValueError('Source lock must contain a source list')
    names = [item.get('name') for item in entries]
    expected_names = [item['name'] for item in actual['sources']]
    if len(names) != len(expected_names) or sorted(names, key=str) != sorted(expected_names):
        raise ValueError('Source lock has missing, extra or duplicate sources')
    by_name = {item['name']: item for item in entries}
    for current in actual['sources']:
        for field in ('url', 'revision', 'files_sha256', 'license_files'):
            if by_name[current['name']].get(field) != current[field]:
                raise ValueError(f"Source lock mismatch for {current['name']}: {field}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('configs/sources.lock.json'))
    parser.add_argument('--acquire', action='store_true', help='Clone missing source repositories; never downloads datasets/checkpoints')
    parser.add_argument('--verify', action='store_true', help='Verify the existing lock without writing or acquiring sources')
    args = parser.parse_args()
    if args.verify and args.acquire:
        parser.error('--verify cannot be combined with --acquire')
    try:
        project = Path(git(Path.cwd(), 'rev-parse', '--show-toplevel'))
        record = lock_sources(args.source_root, project, args.acquire)
        if args.verify:
            verify_lock(json.loads(args.output.read_text()), record)
        else:
            write_lock(args.output, record)
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        parser.exit(1, f'Source lock failed: {error}\n')
    action = 'Verified' if args.verify else 'Wrote'
    print(f'{action} {args.output}; scientific implementation gates remain pending')


if __name__ == '__main__':
    main()
