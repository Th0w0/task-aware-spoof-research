"""Connect unchanged ASVspoof datasets to waveform-only distillation batches.

The caller supplies the pinned data_utils_SSL module. No audio decoding,
resampling, RawBoost, padding, or protocol conversion is implemented here.
"""
import ast
from pathlib import Path
from types import SimpleNamespace


def original_rawboost_arguments(parser_source):
    """Read literal defaults from the original parser, without running its main."""
    defaults = {}
    for node in ast.walk(ast.parse(Path(parser_source).read_text())):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name) and node.func.value.id == 'parser'
                and node.func.attr == 'add_argument' and node.args
                and isinstance(node.args[0], ast.Constant)):
            for keyword in node.keywords:
                if keyword.arg == 'default':
                    defaults[node.args[0].value.lstrip('-').replace('-', '_')] = ast.literal_eval(keyword.value)
    if 'algo' not in defaults:
        raise ValueError('Original RawBoost parser defaults not found')
    return defaults


def build_dataset(original, specification, *, parser_source):
    """Use the upstream parser and dataset with explicit preprocessing policy.

    ``preprocessing`` is train_rawboost or eval. This choice is independent of
    whether this dataset supplies a distillation train or validation loader.
    ``sample_ids`` optionally restricts to existing samples in protocol order;
    this does not rewrite the protocol or infer new IDs/labels.
    """
    required = {'name', 'track', 'phase', 'protocol', 'root', 'preprocessing',
                'rawboost', 'sample_ids'}
    if not isinstance(specification, dict) or set(specification) != required:
        raise ValueError(f'Dataset specification requires exactly {sorted(required)}')
    if specification['track'] not in {'LA', 'DF'} or specification['phase'] not in {'train', 'dev', 'eval'}:
        raise ValueError('Only original LA train/dev/eval or DF eval sources are supported')
    if specification['track'] == 'DF' and specification['phase'] != 'eval':
        raise ValueError('DF requires the original eval protocol path')
    protocol = Path(specification['protocol'])
    root = Path(specification['root']).resolve()
    if not (root / 'flac').is_dir():
        raise ValueError(f'Expected original flac/ layout: {root}')
    rows = [line.split() for line in protocol.read_text().splitlines()]
    widths = {len(row) for row in rows}
    if widths == {5} and specification['track'] == 'LA':
        if any(row[4] not in {'bonafide', 'spoof'} for row in rows):
            raise ValueError('Unknown labels in original LA protocol')
        labels, ids = original.genSpoof_list(str(protocol),
            is_train=specification['phase'] == 'train', is_eval=False)
    elif widths == {1} and specification['phase'] == 'eval':
        labels = None
        ids = original.genSpoof_list(str(protocol), is_train=False, is_eval=True)
    else:
        raise ValueError('Expected nonempty original five-column LA or one-ID eval protocol')
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate IDs in original protocol')
    selection = specification['sample_ids']
    if selection is not None:
        if (not isinstance(selection, list) or not selection
                or any(not isinstance(key, str) for key in selection)
                or len(selection) != len(set(selection)) or set(selection) - set(ids)):
            raise ValueError('sample_ids must be unique IDs present in the supplied protocol')
        chosen = set(selection)
        ids = [key for key in ids if key in chosen]
    # Check only the selected inputs; never discover/download a corpus here.
    if any('/' in key or '\\' in key or key in {'.', '..'} for key in ids):
        raise ValueError('Protocol IDs must be plain original utterance keys')
    missing = [key for key in ids if not (root / 'flac' / f'{key}.flac').is_file()]
    if missing:
        raise ValueError(f'Missing requested audio: {missing[:5]}')
    base_dir = str(root) + '/'
    preprocessing = specification['preprocessing']
    if preprocessing == 'train_rawboost':
        if labels is None or specification['track'] != 'LA' or specification['phase'] == 'eval':
            raise ValueError('Original RawBoost train loader requires labeled LA train/dev protocol')
        settings = specification['rawboost']
        if settings == 'upstream_defaults':
            settings = original_rawboost_arguments(parser_source)
        elif isinstance(settings, dict):
            # Explicit overrides retain all other literal upstream settings.
            defaults = original_rawboost_arguments(parser_source)
            if set(settings) - set(defaults):
                raise ValueError('Unknown original RawBoost argument override')
            settings = dict(defaults, **settings)
        else:
            raise ValueError('RawBoost requires explicit upstream_defaults or argument overrides')
        dataset = original.Dataset_ASVspoof2019_train(
            SimpleNamespace(**settings), ids, labels, base_dir, settings['algo'])
    elif preprocessing == 'eval':
        if specification['rawboost'] is not None:
            raise ValueError('Eval preprocessing does not accept RawBoost settings')
        dataset = original.Dataset_ASVspoof2021_eval(ids, base_dir)
    else:
        raise ValueError('Choose explicit train_rawboost or eval preprocessing')
    return dataset


def collate_distillation(examples):
    """Discard label/ID metadata; preserve the original 64600-sample waveforms.

    Padding/repeating is already done by the original Dataset. All positions
    are part of its prescribed model input, so lengths=None matches that path;
    class labels or IDs must never be interpreted as signal lengths.
    """
    import torch
    if not examples:
        raise ValueError('Cannot collate an empty batch')
    waveforms = []
    for waveform, metadata in examples:
        if (not isinstance(waveform, torch.Tensor) or waveform.dtype != torch.float32
                or waveform.shape != (64600,) or not torch.isfinite(waveform).all()):
            raise ValueError('Expected original-loader finite float32 waveform of length 64600')
        waveforms.append(waveform)
    return torch.stack(waveforms), None


def seed_worker(worker_id):
    """Seed original NumPy/Python augmentations from PyTorch's worker seed."""
    import random
    import numpy as np
    import torch
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


def build_dataloader(original, specifications, *, parser_source, batch_size,
                     shuffle, drop_last, num_workers, pin_memory, mixture):
    """Build an external Trainer loader; mixture is an explicit dataset policy.

    concat_proportional samples each concatenated example once per epoch
    (random order only if shuffle=True). No implicit dataset balancing/weights.
    In-the-Wild and other layouts need their own audited original loader first.
    """
    from torch.utils.data import ConcatDataset, DataLoader
    if mixture != 'concat_proportional':
        raise ValueError('Only explicit concat_proportional mixture is implemented')
    if not isinstance(specifications, list) or not specifications:
        raise ValueError('At least one explicit dataset source is required')
    if type(batch_size) is not int or batch_size < 1 or type(num_workers) is not int or num_workers < 0:
        raise ValueError('Invalid batch_size or num_workers')
    if any(type(value) is not bool for value in (shuffle, drop_last, pin_memory)):
        raise ValueError('shuffle, drop_last and pin_memory must be booleans')
    datasets = [build_dataset(original, spec, parser_source=parser_source) for spec in specifications]
    combined = ConcatDataset(datasets)
    if len(combined) < 1 or drop_last and len(combined) < batch_size:
        raise ValueError('Loader would produce zero batches')
    return DataLoader(combined, batch_size=batch_size, shuffle=shuffle,
                      drop_last=drop_last, num_workers=num_workers, pin_memory=pin_memory,
                      collate_fn=collate_distillation, worker_init_fn=seed_worker)
