"""Calibration sets of the clone-level fate task on the further lineage-traced system CellTag-multi.

  calibration_sets   the evaluable clones at the primary endpoint (last time point, early relatives and >= 2 annotated
                     cells there): the validation clones (V), every non-test clone (X) with its fold of a 5-fold
                     cross-fit, and the primary set (V when at least 100 validation clones exist, otherwise X)
  source_rows        the early cells of given clones
  permutation_value  the information gain as scored against its distribution under permutations of the
                     source-to-prediction assignment
  wot_regression     WOT on the test OT sources alone against the saved test predictions of
                     ``experiments.fate.second_lineage_systems`` (a check that this code path reproduces them)

The module is a library; the stages that exported, calibrated and scored the rows are not part of this repository.
"""
from __future__ import annotations

import numpy as np

from experiments.common import paths

SS_OUT = paths.work('fate', 'second_lineage_systems')
M_CELL = 2                       # primary cell: last time point, >= 2 annotated descendants
N_MIN_VALIDATION = 100           # validation clones needed at the primary cell; else the cross-fit fallback is primary
N_FOLDS, FOLD_SEED = 5, 20260926
REGRESSION_TOL, WOT_REGRESSION_TOL, LR_REGRESSION_TOL = 1e-9, 1e-8, 1e-6


def calibration_sets(task):
    """Evaluable clones at the primary cell (early relatives and >= M_CELL annotated cells at the primary target):
    validation clones (V), every non-test clone (X) with its fold, and the rule's primary set."""
    if 'primary' not in task.spec:
        raise SystemExit(f'{task.ds}: no clone-fate task in this release (no primary endpoint)')
    T = task.spec['primary']
    n_desc = task.comp[T].sum(1)
    ok = (task.early_n > 0) & (n_desc >= M_CELL)
    val = np.where(ok & (task.split_of_clone == 'val'))[0]
    nontest = np.where(ok & (task.split_of_clone != 'test'))[0]
    order = np.random.default_rng(FOLD_SEED).permutation(len(nontest))
    fold = np.empty(len(nontest), dtype=np.int64)
    fold[order] = np.arange(len(nontest)) % N_FOLDS
    sets = ['V'] + (['X'] if len(val) < N_MIN_VALIDATION else [])
    return {'T': T, 'val': val, 'nontest': nontest, 'fold': fold, 'sets': sets,
            'primary': 'X' if len(val) < N_MIN_VALIDATION else 'V'}


def source_rows(task, clones):
    """Early cells of the given clones (metadata order)."""
    return np.where(task.early & np.isin(task.clone_pos, clones))[0]


def wot_regression(ss, task, workers):
    """WOT (scVI coordinates) on the test OT sources alone against the saved test predictions of the second
    lineage-traced systems."""
    from threadpoolctl import threadpool_limits
    if 'primary' not in task.spec:
        raise SystemExit(f'{task.ds}: no clone-fate task in this release (no primary endpoint)')
    fe, cf, diag = ss.reused()
    T = task.spec['primary']
    base = np.load(SS_OUT / 'baselines' / task.ds / 'baselines.npz')
    clf, atlas_rows = task.atlas(workers)
    if not np.array_equal(atlas_rows, base['atlas_rows']):
        raise SystemExit('atlas rows differ from the saved baselines')
    src = task.ot_sources()
    targets = list(task.spec.get('chain', task.spec['targets']))
    pools = [task.pool(t) for t in targets]
    pool_all = np.unique(np.concatenate(pools))
    labels_of = np.full(len(task.meta), -1, dtype=np.int64)
    labels_of[pool_all] = clf.predict(task.zs[pool_all].astype(np.float32))
    with threadpool_limits(workers):
        fates, _ = ss.wot(task.zs, src, pools, targets, labels_of, task.C, diag.sinkhorn)
    got = fates[targets.index(T)][np.searchsorted(src, task.eval_rows)]
    diff = float(np.abs(got - base[f'dist__WOT__t{int(T)}']).max())
    return {'max_abs_diff': diff, 'pass': diff <= WOT_REGRESSION_TOL, 'n_sources': int(len(src))}


def permutation_value(q, phats, g, per, perms):
    M = np.mean([-(q @ np.log(ph).T) for ph in phats], 0)
    idx = np.arange(len(q))
    obs = float(g.mean() - per(M[idx, idx]).mean())
    vals = np.array([g.mean() - per(M[idx, s]).mean() for s in perms])
    return {'ig_observed_as_scored': obs, 'ig_permuted_mean': float(vals.mean()),
            'ig_permuted_q025_q975': [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))],
            'assignment_value': float(obs - vals.mean()),
            'p_informative': float((1 + np.sum(vals >= obs)) / (1 + len(vals))),
            'p_anti_informative': float((1 + np.sum(vals <= obs)) / (1 + len(vals)))}
