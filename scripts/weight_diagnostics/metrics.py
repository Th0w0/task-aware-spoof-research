"""Early checkpoint diagnostics; unit policies are exploratory, not pruning manifests."""
import csv
import gc
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

PREFIX = 'ssl_model.model.'
POLICY = {
    'scope': 'Exploratory SSL units only; no backend initial weights available.',
    'conv': 'Output channel: convolution weight row+bias only. Excludes normalization and downstream input slices.',
    'ffn': 'Neuron: fc1 weight row+bias + matching fc2 weight column; excludes shared fc2 bias.',
    'head': '16 heads/layer, dim 64: Q/K/V weight rows+bias + out_proj columns; excludes shared out_proj bias.',
    'overlap': 'Disjoint within each family. These are diagnostic groups, not an approved gate/pruning manifest.',
    'metrics': 'raw=sum(abs(delta)); mean=raw/n; relative=raw/sum(abs(initial)); RMS uses L2/sqrt(n).',
    'warning': 'No ablation, rollback, activation or EER evidence: movement is not measured causal importance.',
}


def load(path, nested=None):
    before = path.stat()
    try:
        value = torch.load(str(path), map_location='cpu', mmap=True)
    except RuntimeError:
        value = torch.load(str(path), map_location='cpu')
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    after = path.stat()
    if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
        raise RuntimeError(f'Checkpoint changed during load/hash: {path}; rerun')
    return (value[nested] if nested else value), {
        'path': str(path), 'sha256': digest.hexdigest(), 'bytes': before.st_size,
        'mtime_ns': before.st_mtime_ns,
    }


def stats(parts):
    """Each part contains all unit slices along dimension 0, vectorized in float64."""
    result = None
    for a, b in parts:
        a = a.detach().double().flatten(1)
        b = b.detach().double().flatten(1)
        if a.shape != b.shape or not torch.isfinite(a).all() or not torch.isfinite(b).all():
            raise ValueError('Mismatched or nonfinite weights')
        d = b - a
        cur = torch.stack([torch.full((a.shape[0],), a.shape[1], dtype=torch.float64),
                           a.abs().sum(1), a.square().sum(1),
                           d.abs().sum(1), d.square().sum(1)], dim=1)
        result = cur if result is None else result + cur
    return result.numpy()


def rows_for(initial, tuned, scale=100.0):
    rows, gauges = [], []
    def pair(key):
        a, b = initial[key], tuned[key]
        if a.shape != b.shape or a.dtype != b.dtype:
            raise ValueError(key)
        return a, b
    def add(family, layer, values, incoming=None):
        for unit, (n, l1, l2sq, delta, dsq) in enumerate(values):
            row = dict(family=family, layer=layer, unit=unit, n=int(n),
                       initial_mean_abs=l1/n, initial_rms=math.sqrt(l2sq/n),
                       initial_l1=l1, raw=delta, mean=delta/n,
                       relative=delta/l1 if l1 else float('nan'),
                       delta_rms=math.sqrt(dsq/n))
            if incoming is not None:
                row['incoming_raw'] = float(incoming[unit, 3])
            rows.append(row)
    for layer in range(7):
        prefix = f'feature_extractor.conv_layers.{layer}.0.'
        a, b = pair(prefix + 'weight')
        parts = [(a.flatten(1), b.flatten(1))]
        a, b = pair(prefix + 'bias')
        parts.append((a[:, None], b[:, None]))
        add('conv', layer, stats(parts))
    for layer in range(24):
        prefix = f'encoder.layers.{layer}.'
        parts = []
        for key in ('fc1.weight', 'fc1.bias'):
            a, b = pair(prefix + key)
            parts.append((a.reshape(4096, -1), b.reshape(4096, -1)))
        incoming = stats(parts)
        a, b = pair(prefix + 'fc2.weight')
        parts.append((a.T, b.T))
        add('ffn', layer, stats(parts), incoming)
        hp = prefix + 'self_attn.'
        components = {}
        for name in ('q_proj', 'k_proj', 'v_proj'):
            parts = []
            for suffix in ('weight', 'bias'):
                a, b = pair(hp + name + '.' + suffix)
                parts.append((a.reshape(16, -1), b.reshape(16, -1)))
            components[name] = stats(parts)
        a, b = pair(hp + 'out_proj.weight')
        components['out_proj'] = stats([(a.T.reshape(16, -1), b.T.reshape(16, -1))])
        values = sum(components.values())
        add('head', layer, values, components['q_proj'])
        # Applying V'=cV, bias'=c*bias, O'=O/c to BOTH endpoints
        # preserves the exact attention-head contribution but changes L1 movement.
        # Pick the smallest raw head in each layer to avoid selecting results afterward.
        selected = int(np.argmin(values[:, 3]))
        for unit in range(16):
            c = scale if unit == selected else 1.0
            new = (components['q_proj'][unit, 3] + components['k_proj'][unit, 3]
                   + c * components['v_proj'][unit, 3] + components['out_proj'][unit, 3] / c)
            gauges.append(dict(layer=layer, unit=unit, scale=c,
                               raw=float(values[unit, 3]), rescaled_raw=float(new)))
    return rows, gauges


def rho(a, b):
    a, b = np.asarray(a), np.asarray(b)
    keep = np.isfinite(a) & np.isfinite(b)
    if keep.sum() < 3 or np.ptp(a[keep]) == 0 or np.ptp(b[keep]) == 0:
        return None
    return float(spearmanr(a[keep], b[keep]).statistic)


def overlap(a, b, fraction=.1, bottom=False):
    n = max(1, math.ceil(len(a)*fraction))
    ia, ib = np.argsort(a, kind='stable'), np.argsort(b, kind='stable')
    ia, ib = (ia[:n], ib[:n]) if bottom else (ia[-n:], ib[-n:])
    return len(set(ia) & set(ib))/n


def distribution(x):
    x = np.asarray(x)
    x = x[np.isfinite(x)]
    if not len(x):
        return None
    p = np.quantile(x, [0, .05, .5, .95, 1])
    return dict(zip(('min', 'p05', 'median', 'p95', 'max'), map(float, p)),
                p95_over_p05=float(p[3]/p[1]) if p[1] > 0 else None)


def summarize(rows):
    result = {}
    for family in ('conv', 'head', 'ffn'):
        rr = [r for r in rows if r['family'] == family]
        col = lambda key: np.array([r[key] for r in rr])
        raw, mean, rel = col('raw'), col('mean'), col('relative')
        layer_rhos = [rho([r['raw'] for r in rr if r['layer'] == layer],
                          [r['initial_mean_abs'] for r in rr if r['layer'] == layer])
                      for layer in sorted(set(r['layer'] for r in rr))]
        result[family] = dict(
            units=len(rr), parameter_counts=sorted(set(int(r['n']) for r in rr)),
            initial_mean_abs=distribution(col('initial_mean_abs')),
            raw=distribution(raw), mean=distribution(mean), relative=distribution(rel),
            rho_raw_count=rho(raw, col('n')),
            rho_raw_initial_scale=rho(raw, col('initial_mean_abs')),
            within_layer_rho_raw_scale=distribution([x for x in layer_rhos if x is not None]),
            rho_raw_mean=rho(raw, mean), rho_raw_relative=rho(raw, rel),
            top10_overlap_raw_mean=overlap(raw, mean),
            top10_overlap_raw_relative=overlap(raw, rel),
            bottom10_overlap_raw_relative=overlap(raw, rel, bottom=True),
            rho_raw_incoming=rho(raw, col('incoming_raw')) if family != 'conv' else None,
            top10_overlap_raw_incoming=overlap(raw, col('incoming_raw')) if family != 'conv' else None)
    return result


def gauge_check(initial, tuned, scale=100.0, layers=(0, 12, 23), head_dim=64):
    # Numeric local functional check with synthetic fixed attention probabilities.
    # This is NOT an end-to-end audio/EER test.
    gen = torch.Generator().manual_seed(1234)
    dimension=initial[f'encoder.layers.{layers[0]}.self_attn.v_proj.weight'].shape[1]
    x = torch.randn(5, dimension, generator=gen, dtype=torch.float64)
    attention = torch.randn(5, 5, generator=gen, dtype=torch.float64).softmax(-1)
    results = []
    for label, state in [('initial', initial), ('tuned', tuned)]:
        for layer in layers:
            key = f'encoder.layers.{layer}.self_attn.'
            v = state[key+'v_proj.weight'][:head_dim].double()
            bias = state[key+'v_proj.bias'][:head_dim].double()
            out = state[key+'out_proj.weight'][:, :head_dim].double()
            baseline = attention @ (x @ v.T + bias) @ out.T
            scaled = attention @ (x @ (scale*v).T + scale*bias) @ (out/scale).T
            error = (baseline-scaled).abs().max().item()
            results.append(dict(endpoint=label, layer=layer, max_abs_error=error,
                                relative_max_error=error/max(baseline.abs().max().item(), 1e-30)))
    return results


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
