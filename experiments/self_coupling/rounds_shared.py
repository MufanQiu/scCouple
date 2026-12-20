"""Definitions shared by the self-coupling round drivers (rounds_larry, rounds_celltag_multi) and the ablation driver
(ablations).  Only definitions that are identical in the drivers and read no driver-specific state live here."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def clean(v):
    """A JSON-ready copy of v (numpy scalars and arrays, paths and tuples converted)."""
    if isinstance(v, dict):
        return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, np.ndarray):
        return clean(v.tolist())
    if isinstance(v, np.floating):
        return float(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, Path):
        return str(v)
    return v


def lam_tag(v):
    return f'L{float(v):g}'
