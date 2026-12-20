"""Rescaling of a cut of predicted cells about its own mean.

The variance-scaling control of population forecasting (training cells scaled by c^2) uses ``transform`` to rescale a
prediction cloud: to a variance ratio r with the target cut ('vr1.0', 'vr0.8'), dimension by dimension to the target's
per-dimension variance ('dim1.0'), or to c^2 times its own variance ('c2=<value>').  'none' returns the cloud unchanged.
"""
from __future__ import annotations

import numpy as np

MATCH = {'vr1.0': 1.0, 'vr0.8': 0.8}


# ----------------------------------------------------------------------------------------------- score


def transform(x, target, tr):
    """Rescale a cut about its own mean: variance ratio r to the target cut (VR matching), or c^2 of its own variance."""
    if tr == 'none':
        return x
    x64 = x.astype(np.float64)
    m = x64.mean(axis=0, keepdims=True)
    if tr.startswith('vr'):
        r = MATCH[tr]
        s = np.sqrt(r * target.astype(np.float64).var(axis=0).sum() / x64.var(axis=0).sum())
    elif tr == 'dim1.0':
        s = np.sqrt(target.astype(np.float64).var(axis=0, keepdims=True) / np.maximum(x64.var(axis=0, keepdims=True),
                                                                                      1e-12))
    else:
        s = np.sqrt(float(tr.split('=')[1]))
    return (m + s * (x64 - m)).astype(np.float32)


