"""Loaders and statistics of the read-only data checks of the LARRY in vitro lineage-tracing data.

Other modules use this file as a library: the per-cell LARRY frame in benchmark row order (``weinreb``), the
train-standardized latent (``standardized_latent``), the cell-cycle-removed coordinate sets written by the data checks
(``cycle_coordinates``), the kNN prior and soft-label logistic-regression references for exported sources
(``knn_prior_rows``, ``lr_rows``), the clone-level reversal metric (``reversal_block``) with its partial Spearman test
and clone bootstrap, and the class tables of the two lineage-traced systems (``C_FINE``, ``C_FINE_TO_COARSE``).
The stages that computed the data checks themselves are not part of this repository.
"""
from __future__ import annotations

import functools

import numpy as np

from experiments.common import paths
# the lineage-supervised reference module carries the clone-fate helpers (hashing, JSON, clone bootstrap, Holm,
# weighted Pearson, JS, the clone-fate gate and evaluation set, the soft-label LR)
from experiments.fate import lineage_supervised_reference as fe

cf = fe.cf

BASE = cf.BASE
OUT = paths.work('data_property_checks')
REP_C = BASE / 'matched_preprocessing_v1/representations/cytokine'
H5AD_W = paths.data('processed', 'larry', 'counts.h5ad')
SEED = 20260924
N_BOOT, N_PERM, ALPHA = 2000, 2000, 0.05

W_CELLTYPES = cf.CELLTYPES
W_FINE_TO_COARSE = cf.FINE_TO_COARSE
# fine cell types of the second lineage-traced system and their six classes
C_FINE = ('Undifferentiated', 'Neu', 'Mo', 'Ba', 'Ma', 'Eos', 'Mk', 'Er', 'cDC', 'pDC1', 'pDC2')
C_COLLAPSE = {'Undifferentiated': 0, 'Neu': 1, 'Mo': 2, 'Ba': 3, 'Ma': 3, 'Eos': 3, 'Mk': 4, 'Er': 4, 'cDC': 5,
              'pDC1': 5, 'pDC2': 5}
C_FINE_TO_COARSE = np.array([C_COLLAPSE[name] for name in C_FINE], dtype=np.int64)


# ----------------------------------------------------------------------------------------------- utilities


def read_json(path):
    return cf.read_json(path)


def h5_categorical(group, key):
    item = group[key]
    if hasattr(item, 'keys') and 'categories' in item:
        cats = np.array([c.decode() if isinstance(c, bytes) else str(c) for c in item['categories'][:]])
        codes = item['codes'][:]
        out = np.where(codes >= 0, cats[np.maximum(codes, 0)], '')
        return out.astype(object)
    values = item[:]
    if values.dtype.kind in 'OS':
        return np.array([v.decode() if isinstance(v, bytes) else str(v) for v in values], dtype=object)
    return values


def h5_obs(path, keys):
    import h5py
    with h5py.File(path, 'r') as f:
        return {key: h5_categorical(f['obs'], key) for key in keys}


# --------------------------------------------------------------------------------------------- data frames


@functools.lru_cache(maxsize=None)
def weinreb():
    """Per-cell Weinreb frame in benchmark row order: time, fine / coarse label (benchmark annotation), split, clone,
    library, well, starting population, experiment (library prefix: LK, LSK or d)."""
    import pandas as pd
    meta = cf.metadata()
    obs = h5_obs(H5AD_W, ['Library', 'Well', 'Starting population', 'Time point', 'Cell type annotation',
                          'Cell barcode'])
    clone = cf.clone_of_rows(cf.load_clone_matrix())
    names = meta['cell_type'].astype(str).to_numpy()
    fine = np.array([W_CELLTYPES.index(x) for x in names], dtype=np.int64)
    library = obs['Library'].astype(str)
    experiment = np.array([lib.split('_')[0] if lib.split('_')[0] in ('LK', 'LSK') else 'd' for lib in library])
    frame = pd.DataFrame({'time': meta['time'].to_numpy(dtype=float), 'fine': fine, 'coarse': W_FINE_TO_COARSE[fine],
                          'split': meta['split'].astype(str).to_numpy(), 'clone': clone, 'library': library,
                          'well': obs['Well'].astype(int), 'start': obs['Starting population'].astype(str),
                          'experiment': experiment, 'barcode': obs['Cell barcode'].astype(str)})
    checks = {'cell_id_is_row': bool(np.array_equal(meta['cell_id'].to_numpy(), np.arange(len(meta)))),
              'time_equal': bool(np.array_equal(frame['time'].to_numpy(), obs['Time point'].astype(float))),
              'cell_type_equal': bool(np.array_equal(names, obs['Cell type annotation'].astype(str)))}
    return frame, checks


# ------------------------------------------------------------------------------------------------ features


def load_features():
    record = read_json(OUT / 'features' / 'features.json')
    path = OUT / 'features' / 'features.npz'
    if cf.sha(path) != record['features_sha256']:
        raise SystemExit('features.npz changed')
    with np.load(path, allow_pickle=False) as archive:
        return {k: archive[k] for k in archive.files}, record


# ---------------------------------------------------------------------------------------------- statistics


def seed_of(tag):
    """A deterministic seed per analysis (independent of the order in which analyses run)."""
    import zlib
    return [SEED, zlib.crc32(tag.encode())]


def factorize(values):
    uniq, codes = np.unique(np.asarray(values).astype(str), return_inverse=True)
    return codes, uniq


def group_indices(groups, tag, n_boot=N_BOOT):
    """Bootstrap unit index arrays (whole groups resampled), for statistics that are not weighted sums."""
    codes, uniq = factorize(groups)
    members = [np.where(codes == g)[0] for g in range(len(uniq))]
    rng = np.random.default_rng(seed_of(tag))
    out = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), size=len(uniq))
        out.append(np.concatenate([members[g] for g in pick]))
    return out


def interval(boot):
    boot = np.asarray(boot, dtype=np.float64)
    boot = boot[np.isfinite(boot)]
    if len(boot) == 0:
        return [None, None], None
    return [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))], float(boot.std(ddof=1))


def summary(point, boot, extra=None):
    ci, se = interval(boot)
    out = {'estimate': float(point) if point is not None and np.isfinite(point) else None, 'ci95': ci, 'se': se}
    if se and out['estimate'] is not None:
        out['p_boot'] = min(1.0, 2.0 * cf.normal_sf(abs(out['estimate']) / se))
    if extra:
        out.update(extra)
    return out


def permute_within(strata, rng):
    """A permutation of range(n) that only exchanges units of the same stratum."""
    strata = np.asarray(strata)
    perm = np.arange(len(strata))
    for s in np.unique(strata):
        idx = np.where(strata == s)[0]
        perm[idx] = rng.permutation(idx)
    return perm


def rankdata(x):
    import scipy.stats
    return scipy.stats.rankdata(x, method='average')


def partial_spearman(x, y, covariates=None, dummies=None):
    """Spearman correlation of x and y after regressing their ranks on ranked continuous covariates and on dummy
    columns (both optional)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    cols = [np.ones(len(x))]
    if covariates is not None:
        cov = np.atleast_2d(np.asarray(covariates, dtype=np.float64).T).T
        cols += [rankdata(c) for c in cov.T]
    if dummies is not None:
        codes, uniq = factorize(dummies)
        cols += [(codes == g).astype(np.float64) for g in range(1, len(uniq))]
    A = np.stack(cols, 1)
    rx, ry = rankdata(x), rankdata(y)
    ex = rx - A @ np.linalg.lstsq(A, rx, rcond=None)[0]
    ey = ry - A @ np.linalg.lstsq(A, ry, rcond=None)[0]
    denom = np.sqrt((ex ** 2).sum() * (ey ** 2).sum())
    return float((ex * ey).sum() / denom) if denom > 0 else float('nan')


def spearman_test(x, y, tag, covariates=None, dummies=None, groups=None, n_perm=0, one_sided=False,
                  perm_strata=None):
    """Partial Spearman with a clone bootstrap interval and optionally a permutation p (x permuted within strata)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    cov = None if covariates is None else np.atleast_2d(np.asarray(covariates, dtype=np.float64).T).T
    dm = None if dummies is None else np.asarray(dummies)
    point = partial_spearman(x, y, cov, dm)
    groups = np.arange(len(x)) if groups is None else groups
    boot = []
    for idx in group_indices(groups, tag):
        boot.append(partial_spearman(x[idx], y[idx], None if cov is None else cov[idx], None if dm is None else dm[idx]))
    out = summary(point, boot, {'n': int(len(x)), 'n_groups': int(len(np.unique(np.asarray(groups).astype(str))))})
    if n_perm:
        rng = np.random.default_rng(seed_of(tag + '|perm'))
        strata = np.zeros(len(x), dtype=int) if perm_strata is None else perm_strata
        null = np.array([partial_spearman(x[permute_within(strata, rng)], y, cov, dm) for _ in range(n_perm)])
        if one_sided:
            out['p_perm'] = float((1 + np.sum(null >= point)) / (1 + n_perm))
        else:
            out['p_perm'] = float((1 + np.sum(np.abs(null) >= abs(point))) / (1 + n_perm))
        out['null_mean'] = float(null.mean())
        out['null_q95'] = float(np.quantile(null, 0.95))
    return out


# ------------------------------------------------------------------------------ clone-fate evaluation helpers


def clone_mean(values, data):
    """Mean over each evaluation clone's sources of per-source values (aligned with data['src_index'])."""
    return cf.per_clone(np.asarray(values, dtype=np.float64), data['clone_pos'], len(data['clones']))


# ------------------------------------------------------------------------------- cycle-removed coordinates
# Coordinates with cell-cycle variation removed: does removing it from the transport coordinates remove the
# day-6 reversal of the distance-based baselines and improve their clone-level IG, without losing the fate
# information that the lineage references read from the same coordinates?

CYCLE_DIR = OUT / 'cycle'


def standardized_latent():
    """Train-standardized latent in float64, computed exactly as Context.zs of the clone-fate diagnostics."""
    meta = cf.metadata()
    split = meta['split'].astype(str).to_numpy()
    z = cf.representations()
    mu, sd = cf.standardization(z, split)
    return ((z - mu) / sd).astype(np.float64), split, meta['time'].to_numpy(dtype=float)


def cycle_coordinates(name):
    """float64 coordinates of a named set: orig (train-standardized scVI-128), cycreg, cycproj, cycnull."""
    zs, _, _ = standardized_latent()
    if name == 'orig':
        return zs
    if name == 'cycnull':
        record = read_json(CYCLE_DIR / 'coords-null.json')
        path = CYCLE_DIR / 'coords-null.npz'
        if cf.sha(path) != record['coords_null_sha256']:
            raise SystemExit('coords-null.npz changed')
        with np.load(CYCLE_DIR / 'coords.npz') as archive:
            mu = archive['mu_train']
        with np.load(path) as archive:
            return mu + (zs - mu) @ archive['P']
    record = read_json(CYCLE_DIR / 'coords.json')
    path = CYCLE_DIR / 'coords.npz'
    if cf.sha(path) != record['coords_sha256']:
        raise SystemExit('coords.npz changed')
    with np.load(path) as archive:
        if name == 'cycreg':
            return zs - np.column_stack([archive['s'], archive['g2m']]) @ archive['B'][1:]
        if name == 'cycproj':
            Vk, mu = archive['Vk'], archive['mu_train']
            return zs - ((zs - mu) @ Vk) @ Vk.T
    raise KeyError(name)


def knn_prior_rows(space, ev):
    """The kNN prior of the clone-fate metrics (prior_distributions) for all exported sources, per endpoint."""
    from sklearn.neighbors import NearestNeighbors
    out = {}
    for tag in ('t4', 't6'):
        ref = ev[f'ref_rows_{tag}']
        desc = ev[f'desc_{tag}']
        ref_clone = ev['clone_of'][ref]
        fractions = desc[ref_clone] / desc[ref_clone].sum(1, keepdims=True)
        nn = NearestNeighbors(n_neighbors=min(cf.N_PRIOR, len(ref)), metric='euclidean').fit(space[ref])
        out[tag] = fractions[nn.kneighbors(space[ev['source_rows']], return_distance=False)].mean(1)
    return out


def lr_rows(space, ev):
    """The lineage-supervised reference's soft-label LR for all exported sources, per endpoint."""
    out, info = {}, {}
    for tag in ('t4', 't6'):
        ref = ev[f'ref_rows_{tag}']
        ref_clone = ev['clone_of'][ref]
        desc = ev[f'desc_{tag}']
        Q = desc[ref_clone] / desc[ref_clone].sum(1, keepdims=True)
        out[tag], info[tag] = fe.fit_lr(space[ref], Q, ref_clone, space[ev['source_rows']], fe.smoothed_clone_score)
    return out, info


def reversal_block(data_eval, p_rows, cycle_src, tag_prefix, paired_with=None):
    """Clone-level reversal metric (definition of the potency and cycle check) for the rows in p_rows (per-source
    P(undifferentiated))."""
    f_obs = data_eval['q'][:, 0]
    src = data_eval['src_index']
    x = clone_mean(cycle_src[src], data_eval)
    out = {}
    for name, p in p_rows.items():
        pc = clone_mean(p[src], data_eval)
        out[name] = {'p_mean': float(pc.mean()), 'rho_resid': spearman_test(x, pc - f_obs, f'{tag_prefix}|{name}|cycle'),
                     'rho_p': spearman_test(x, pc, f'{tag_prefix}|{name}|cycle|p'), 'rho_obs': partial_spearman(x, f_obs)}
    if paired_with:
        idx_sets = group_indices(np.arange(len(f_obs)), f'{tag_prefix}|paired')
        for new, old in paired_with:
            pn, po = clone_mean(p_rows[new][src], data_eval), clone_mean(p_rows[old][src], data_eval)
            point = partial_spearman(x, pn - f_obs) - partial_spearman(x, po - f_obs)
            boot = [partial_spearman(x[i], pn[i] - f_obs[i]) - partial_spearman(x[i], po[i] - f_obs[i]) for i in idx_sets]
            out[new]['rho_resid_minus_original'] = summary(point, boot)
    return out


