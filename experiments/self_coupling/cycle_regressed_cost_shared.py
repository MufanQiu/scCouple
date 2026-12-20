"""Definitions shared by the LARRY and CellTag-multi studies of the projection cost in cell-cycle-regressed coordinates
(cycle_regressed_cost and cycle_regressed_cost_celltag_multi).  Only definitions that are identical in both studies and
read no study-specific state live here; everything that depends on a study's workspace stays in its module."""
from __future__ import annotations

from pathlib import Path

import numpy as np

GATE_CORR, GATE_MAD = 0.98, 0.03                          # agreement gates on the class-fraction rows


def clean(v):
    """A JSON-ready copy of v (numpy scalars and arrays, paths and tuples converted)."""
    if isinstance(v, dict):
        return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, np.ndarray):
        return clean(v.tolist())
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, Path):
        return str(v)
    return v


def limit_threads(threads):
    import torch
    torch.set_num_threads(threads)


def r2(y, yhat):
    return float(1.0 - ((y - yhat) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def compare(a, b):
    """Agreement of two sets of class-fraction rows: correlation over all entries and mean absolute difference (the gated
    values), the maximum absolute difference and the correlation after removing the per-class means (described)."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise SystemExit(f'shapes differ {a.shape} {b.shape}')
    x, y = a.ravel(), b.ravel()
    xc, yc = (a - a.mean(0)).ravel(), (b - b.mean(0)).ravel()
    corr, mad = float(np.corrcoef(x, y)[0, 1]), float(np.abs(x - y).mean())
    return {'row_correlation': corr, 'mean_absolute_difference': mad, 'max_absolute_difference': float(np.abs(x - y).max()),
            'class_centred_correlation_described': float(np.corrcoef(xc, yc)[0, 1]),
            'pass': bool(corr >= GATE_CORR and mad <= GATE_MAD)}


def ig_value(t):
    lo, hi = t['ci95']
    return {'estimate': t['estimate'], 'ci95': [lo, hi], 'half_width': (hi - lo) / 2, 'se': t['se']}


def wording(c):
    """Reading of a paired difference: an interval that excludes 0 reads as better / worse; otherwise the difference and
    its one-sided p value in the observed direction are given."""
    lo, hi = c['ci95']
    if lo > 0:
        return f'better (+{c["difference"]:.3f})'
    if hi < 0:
        return f'worse ({c["difference"]:.3f})'
    return f'{"higher" if c["difference"] > 0 else "lower"} by {abs(c["difference"]):.3f}, one-sided p = {c["p_one_sided_observed"]:.2f}'
