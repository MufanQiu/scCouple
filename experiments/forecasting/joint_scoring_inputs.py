"""Helpers of the joint scoring of the forecasting table (``joint_scoring.py``) and of the paired comparisons that other
forecasting modules report: links to prediction directories, JSON files written atomically, SHA-256 of files, the
lower-is-better loss of each metric and the paired t interval over seeds.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

from experiments.common.io import read_json  # noqa: F401  (used by the callers as joint_scoring_inputs.read_json)

METRICS = ('energy', 'mmd', 'variance_ratio', 'w2')


def now():
    """UTC time to the second, as an ISO 8601 string with an explicit offset."""
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def sha(path):
    """SHA-256 of a file."""
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    """Write JSON through a temporary file and a rename (NaN and infinity are refused)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=1, allow_nan=False) + '\n')
    tmp.replace(path)


def link(dest, target):
    """A directory symlink dest -> target; an existing link to the same target is kept, anything else is an error."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_symlink() or dest.exists():
        if dest.is_symlink() and os.readlink(dest) == str(target):
            return
        raise FileExistsError(f'{dest} exists and points elsewhere')
    dest.symlink_to(target, target_is_directory=True)


# ------------------------------------------------------------------------------------------------ tables


def t_interval(d):
    """Mean and t 95% interval of paired per-seed differences (scipy's t quantile); 'established' when the interval
    excludes zero and every seed has the same sign."""
    from scipy import stats
    d = np.asarray(d, dtype=float)
    m = float(d.mean())
    if len(d) < 2:
        return {'mean': m, 'ci95': None, 'per_seed': d.tolist(), 'established': False}
    h = float(stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / math.sqrt(len(d)))
    ci = [m - h, m + h]
    same_sign = bool(np.all(d > 0) or np.all(d < 0))
    return {'mean': m, 'ci95': ci, 'per_seed': d.tolist(),
            'established': bool(same_sign and (ci[0] > 0 or ci[1] < 0))}


def loss(metric, value):
    """Lower is better: |1 - VR| for the variance ratio, the value itself otherwise."""
    return abs(1.0 - value) if metric == 'variance_ratio' else value


TITLE = {'weinreb': 'Weinreb', 'veres': 'Veres', 'zesta': 'ZESTA'}
