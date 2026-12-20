"""Count recovery and a fit-cell identity used by the encoder corpus and target packing.

The LARRY (Weinreb et al. 2020) release stores total-count-normalized values (count / total x constant); every nonzero
of a row divided by the row's smallest nonzero is an integer, and that smallest nonzero is a count of one, so the UMI
counts of a row are recovered exactly.  CellTag-multi stores integer counts and is returned unchanged.  Every function
works per row and is deterministic.
"""
from __future__ import annotations

import hashlib

import numpy as np
import scipy.sparse as sp


def fit_digest(F):
    """A cheap identity of the fit-cell matrix (shape, nnz and a strided sample of its arrays)."""
    F = sp.csr_matrix(F)
    h = hashlib.sha256(str((F.shape, F.nnz)).encode())
    for a in (F.data[::997], F.indices[::997], F.indptr[::97]):
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:16]


def row_min_nonzero(X):
    X = sp.csr_matrix(X)
    nnz = np.diff(X.indptr)
    out = np.zeros(X.shape[0], dtype=np.float64)
    has = nnz > 0
    if has.any():      # starts of the nonempty rows are strictly increasing and each segment is exactly that row
        out[has] = np.minimum.reduceat(X.data.astype(np.float64), X.indptr[:-1][has])
    return out


def to_counts(X, target):
    """UMI counts of every row.  'C' (CellTag-multi): the stored integer counts.  'W' (LARRY): the release is
    count / total * const, so every nonzero divided by the row's smallest nonzero is an integer (checked on the fit
    cells: all rows); the smallest nonzero is a count of 1.  Per row, deterministic."""
    X = sp.csr_matrix(X, dtype=np.float32, copy=True)
    if target == 'C':
        return X
    m = row_min_nonzero(X)
    m[m == 0] = 1.0
    rows = np.repeat(np.arange(X.shape[0]), np.diff(X.indptr))
    X.data = np.rint(X.data / m[rows]).astype(np.float32)
    return X
