"""Count and coordinate helpers for the second lineage-traced systems (CellTag-multi, Watermelon) and LARRY.

  counts_qc       integer counts and gene names of the quality-control-passing cells of a dataset of the second
                  lineage-traced systems, in the metadata order of ``experiments.fate.second_lineage_systems.Task``
  train_only_pca  log1p(CP10k) of all genes, the 2,000 genes of largest variance on a random subset of the training
                  pool, PCA-50 fitted on it, every cell projected and z-scored with the pool statistics (``zscore_on``)
  digest          SHA-256 of an array (dtype, shape and bytes) or of a JSON-serialisable value

The module is a library; the lineage-pretraining study it came from (corpus download, inventory, training and
read-outs) is not part of this repository.  Inputs (read only): the datasets written by
``experiments.fate.second_lineage_systems`` (``SS_OUT``/data/<dataset>/{counts.npz,obs.tsv,genes.tsv}).
"""
from __future__ import annotations

import hashlib
import json

import numpy as np

from experiments.common import paths


def digest(value):
    """sha256 of an array (dtype, shape and bytes) or of a JSON-serialisable value."""
    if isinstance(value, np.ndarray):
        h = hashlib.sha256()
        h.update(str(value.dtype).encode())
        h.update(str(value.shape).encode())
        h.update(np.ascontiguousarray(value).tobytes())
        return h.hexdigest()
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


SS_OUT = paths.work('fate', 'second_lineage_systems')


def tsv_genes(ds):
    return [l.split('\t')[0] for l in (SS_OUT / 'data' / ds / 'genes.tsv').read_text().splitlines()]


PCA_DIM, PCA_FIT_CELLS, PCA_HVG, PCA_SEED = 50, 50000, 2000, 42


def zscore_on(pool_rows, X):
    mu = X[pool_rows].mean(0, keepdims=True)
    sd = np.maximum(X[pool_rows].std(0, keepdims=True), 1e-6)
    return (X - mu) / sd


def counts_qc(ds):
    """Integer counts of the QC-pass cells (Task / metadata order) and gene names of a dataset of the second
    lineage-traced systems."""
    import pandas as pd
    import scipy.sparse as sp
    d = SS_OUT / 'data' / ds
    obs = pd.read_csv(d / 'obs.tsv', sep='\t', keep_default_na=False)
    keep = obs['qc_pass'].to_numpy()
    x = sp.load_npz(d / 'counts.npz').tocsr()[keep]
    return x, tsv_genes(ds)


def train_only_pca(x, pool_rows, seed=PCA_SEED):
    """The dataset PCA of the second lineage-traced systems refitted on the given training pool only: log1p(CP10k over
    all genes), the 2,000 genes of largest variance on min(50,000, pool) random pool cells, PCA-50 on them; every cell
    projected; z-scored with the pool mean and SD (floor 1e-6)."""
    import scipy.sparse as sp
    from sklearn.decomposition import PCA
    total = np.asarray(x.sum(1)).ravel()
    scale = np.divide(1e4, total, out=np.zeros_like(total, dtype=np.float64), where=total > 0)
    xn = sp.diags(scale.astype(np.float32)) @ x
    xn.data = np.log1p(xn.data)
    rng = np.random.default_rng(seed)
    fit = np.sort(rng.choice(pool_rows, size=min(PCA_FIT_CELLS, len(pool_rows)), replace=False))
    sub = xn[fit]
    mean = np.asarray(sub.mean(0)).ravel()
    sq = np.asarray(sub.multiply(sub).mean(0)).ravel()
    var = sq - mean ** 2
    hvg = np.sort(np.argsort(-var, kind='stable')[:PCA_HVG])
    pca = PCA(n_components=PCA_DIM, random_state=seed).fit(sub[:, hvg].toarray())
    out = np.concatenate([pca.transform(xn[i:i + 8192][:, hvg].toarray()) for i in range(0, x.shape[0], 8192)])
    z = zscore_on(pool_rows, out.astype(np.float64))
    return z, {'fit_cells': int(len(fit)), 'pool_cells': int(len(pool_rows)), 'hvg': PCA_HVG, 'seed': seed,
               'explained_variance_ratio_sum': float(pca.explained_variance_ratio_.sum()),
               'fit_rows_sha256': digest(fit), 'hvg_sha256': digest(hvg)}
