"""Population scoring helpers and input locations shared by the forecasting, fate and baseline steps.

``table1_context`` builds the coordinates, test sources and fixed target pools of one representation file with the
unified population evaluator's rules; ``pop_metrics`` scores an already-cut prediction cloud against a target cut
(unbiased energy distance, biased multi-bandwidth MMD^2 and the variance ratio); ``load_cloud`` reads one predicted time
point; ``tint`` and ``seed_rule`` summarize three per-seed values (t interval with two degrees of freedom; a difference is
established only when the interval and every seed share its sign).  The module-level tables name the prediction files of
the joint population scoring (``T1_REPRO``, ``T1_NEW``) and their display labels.

The figure steps also read: ``A`` (the per-cell scoring module as a library), ``OUT`` (the tables of this step, t1.json,
t6.json, t7.json, with which the fate figure computations compare their own), ``rank_cols`` and ``spearman_genes``
(Spearman correlations of many genes with one score) with the gene lists ``L5`` and ``LTEXT``.
"""
from __future__ import annotations

import importlib
import os
from pathlib import Path

import numpy as np

from experiments.common import paths
from experiments.common.io import ci   # noqa: F401  (other modules use figure_numbers.ci)

ROOT = Path(os.environ.get('FIGPREP_ROOT', str(paths.work('figure_numbers'))))
OUT = ROOT / 'out'
SEEDS = (0, 1, 2)
ENDS = (6.0, 4.0)
T975_DF2 = 4.302652729911275                       # scipy.stats.t.ppf(0.975, 2)

WOTFREE = paths.work('self_coupling_core')
EVALV3 = paths.work('sde_baselines')
ADAPT = paths.work('pretrained_adaptation')
PTV1 = paths.work('earlier_runs', 'perf1002_pretrain-v1')
ADAPT_P2 = ADAPT / 'p1' / 'encv2' / 'p2'
T1_REP = ADAPT_P2 / 'tier1' / 'reps' / 's2xa128' / 'weinreb'
EV3_BASE = EVALV3 / 's2xa' / 'encv2' / 'p2' / 'baselines' / 's2xa'
WF_EXPORTS = WOTFREE / 's2xa' / 'exports'
S2X_REPS = paths.work('encoder/expanded_corpus') / 'tier1ws' / 'reps' / 'n2nx128'
T4_BENCH = {'weinreb': 'weinreb', 'veres': 'veres', 'zesta': 'zestaspatial'}

T1_REPRO = {   # arms of the joint population scoring (labels kept: they enter the cut tags)
    'L-e': lambda s: ADAPT_P2 / 'exports' / 's2xa' / 'L-e' / 'weinreb' / 'L-e' / f'seed{s}' / 'predictions.npz',
    'D1-r2': lambda s: ADAPT_P2 / 'exports' / 's2xa' / 'D1-r2' / 'weinreb' / 'D1-r2' / f'seed{s}' / 'predictions.npz',
    'pisde': lambda s: ADAPT_P2 / 'baselines' / 's2xa' / 'pisde' / 'weinreb' / f'seed{s}' / 'evaluation' / 'predictions.npz',
    'prescient': lambda s: ADAPT_P2 / 'baselines' / 's2xa' / 'prescient' / 'weinreb' / f'seed{s}' / 'evaluation' / 'predictions.npz',
    'real_cells': lambda s: ADAPT / 'p1' / 'reference' / 'weinreb' / 'predictions.npz',
}
T1_NEW = {
    'otcfm': lambda s: EV3_BASE / 'otcfm-adj' / 'weinreb' / f'seed{s}' / 'predictions.npz',
    'prescient-ev3': lambda s: EV3_BASE / 'prescient' / 'weinreb' / f'seed{s}' / 'evaluation' / 'predictions.npz',
    'D1-r1': lambda s: WF_EXPORTS / f'D1-r1-s{s}' / 'pop8.npz',
}
T1_LABEL = {'otcfm': 'OT-CFM', 'prescient-ev3': 'PRESCIENT (eval-v3 R1, the fate row)', 'pisde': 'PI-SDE',
            'L-e': 'Round 0 (L-e)', 'D1-r1': 'Self-coupling round 1', 'D1-r2': 'Self-coupling round 2',
            'prescient': 'PRESCIENT (adapt-v1 retraining)', 'real_cells': 'Real cells'}
L5 = ('Gata2', 'Mef2c', 'Pou2f2')
LTEXT = ('Elane', 'Mpo', 'Gfi1', 'Flt3', 'Bcl11a', 'Cd74')


def tint(values):
    v = np.asarray(values, dtype=np.float64)
    m, s = float(v.mean()), float(v.std(ddof=1))
    h = T975_DF2 * s / np.sqrt(len(v))
    return {'mean': m, 'ci95': [m - h, m + h], 'per_seed': v.tolist()}


def seed_rule(t):
    lo, hi = t['ci95']
    ps = t['per_seed']
    if lo > 0 and all(p > 0 for p in ps):
        return 'above (established)'
    if hi < 0 and all(p < 0 for p in ps):
        return 'below (established)'
    return 'not established'


def A():
    """The per-cell scoring module as a library (read only: its row readers, the self-coupling scorer in the main LARRY
    space and its collected arrays)."""
    return importlib.import_module('experiments.fate.per_cell_scoring')


# ------------------------------------------------------------------------------------------------ population scorer


def table1_context(rep_npz, meta_tsv, max_target=20000):
    """The unified evaluator's coordinates, sources and fixed target pools for one representation file."""
    import pandas as pd
    from experiments.forecasting import unified_evaluator as ET
    z = np.load(rep_npz)['scvi128'].astype(np.float32)
    meta = pd.read_csv(meta_tsv, sep='\t')
    if len(z) != len(meta):
        raise SystemExit('representation / metadata length mismatch')
    tvec = meta['time'].astype(float).to_numpy()
    split = meta['split'].astype(str).to_numpy()
    times = sorted(float(t) for t in np.unique(tvec))
    source_t, target_times = times[0], times[1:]
    train_ids = np.where(split == 'train')[0]
    mu = z[train_ids].mean(axis=0, keepdims=True).astype(np.float32)
    sd = np.maximum(z[train_ids].std(axis=0, keepdims=True), 1e-6).astype(np.float32)
    source_ids = np.where(np.isclose(tvec, source_t) & (split == 'test'))[0]
    pools = {t: ET.target_pool(meta, t, max_target) for t in target_times}
    ctx = {'ET': ET, 'z': z, 'meta': meta, 't': tvec, 'split': split, 'mu': mu, 'sd': sd, 'times': times,
           'source_t': source_t, 'target_times': target_times, 'source_ids': source_ids, 'pools': pools}
    ctx['std'] = lambda a: ((a - mu) / sd).astype(np.float32)          # noqa: E731
    ctx['targets'] = {t: ctx['std'](z[p]) for t, p in pools.items()}
    return ctx


def pop_metrics(cut, target_cut, seed, mmd=True):
    """The unified evaluator's row metrics on already-cut clouds: unbiased energy distance, the biased multi-bandwidth
    MMD^2 of the BranchSBM-style metrics (its 5 trials and torch randperm draws; its W2 solves draw no random numbers
    and are skipped) and the variance ratio."""
    from cellworldmodel.benchmark.common_metrics import branchsbm_mmd2_biased_fixed_sigma, energy_distance_unbiased
    out = {'energy': energy_distance_unbiased(cut, target_cut),
           'variance_ratio': float(cut.var(axis=0).sum() / float(target_cut.var(axis=0).sum())),
           'n_pred': int(cut.shape[0]), 'n_target': int(target_cut.shape[0])}
    if mmd:
        import torch
        X, Y = torch.from_numpy(np.ascontiguousarray(cut)), torch.from_numpy(np.ascontiguousarray(target_cut))
        rng = torch.Generator(device='cpu').manual_seed(seed)
        m, n = X.shape[0], Y.shape[0]
        n_min = min(m, n)
        vals = []
        with torch.no_grad():
            for _ in range(5):
                pp = torch.randperm(m, generator=rng)[:n_min]
                pt = torch.randperm(n, generator=rng)[:n_min]
                vals.append(float(branchsbm_mmd2_biased_fixed_sigma(X[pp], Y[pt]).item()))
        out['mmd'] = float(np.asarray(vals, dtype=np.float64).mean())
    return out


def load_cloud(path, t):
    with np.load(path) as z:
        key = str(float(t))
        if key not in z.files:
            raise SystemExit(f'{path}: no prediction for {key}')
        return z[key].astype(np.float32)


# ------------------------------------------------------------------------------------------------ gene correlations


def rank_cols(X):
    from scipy.stats import rankdata
    R = rankdata(X, axis=0).astype(np.float64)
    R -= R.mean(0, keepdims=True)
    nrm = np.sqrt((R * R).sum(0, keepdims=True))
    return np.divide(R, nrm, out=np.zeros_like(R), where=nrm > 0)


def spearman_genes(Rx, y):
    from scipy.stats import rankdata
    ry = rankdata(y).astype(np.float64)
    ry -= ry.mean()
    ry /= np.sqrt((ry * ry).sum())
    return Rx.T @ ry
