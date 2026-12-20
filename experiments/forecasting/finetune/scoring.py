"""CPU scoring of the fine-tuning exports: the LARRY per-source fate read-out of the K = 64 fate samples.

The fate samples of a run are classified into cell types with a KNN(20) classifier on the atlas cells of the evaluation
set (train-split z-scored coordinates of the space), turned into per-source fate fractions, and scored with the
per-clone calibrated read-out of the OT fate baseline module (experiments.fate.ot_fate_baseline): seed-averaged
per-clone scores, the assignment value from 1,000 source permutations and paired clone tests.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from experiments.forecasting.finetune.recipes import FATE, SCVI_REPS, now, sha, write_json


def space_root(plan, space):
    """Representation root of a space: the scVI-128 representations, or the plan's encoder space."""
    return SCVI_REPS if space == 'scvi128' else Path(plan['codec']['rep_root'])


# ------------------------------------------------------------------------------------------------ fate


_D = {}


def diag():
    """The OT fate baseline module (per-clone contexts, calibration and the shared fate modules), loaded once."""
    if 'm' not in _D:
        from experiments.fate import ot_fate_baseline
        _D['m'] = ot_fate_baseline
    return _D['m']


def mods():
    """The fate modules the OT fate baseline module loads (clone-fate metrics, calibration, ...)."""
    return diag().mods()


class Classifier:
    """The clone-fate cell-type classifier (atlas 'main') in a space: KNeighborsClassifier(20) on the atlas_main
    cells' fine annotations in train-split z-scored coordinates of the space's representation."""

    def __init__(self, z, meta, threads):
        from sklearn.neighbors import KNeighborsClassifier
        cf = mods()['cf']
        split = meta['split'].astype(str).to_numpy()
        names = meta['cell_type'].astype(str).to_numpy()
        train = np.where(split == 'train')[0]
        self.mu = z[train].mean(axis=0, keepdims=True).astype(np.float32)
        self.sd = np.maximum(z[train].std(axis=0, keepdims=True), 1e-6).astype(np.float32)
        with np.load(FATE['evalset']) as ev:
            rows = ev['atlas_main']
        zs = ((z - self.mu) / self.sd).astype(np.float32)
        self.model = KNeighborsClassifier(n_neighbors=cf.N_CLASSIFIER, n_jobs=threads).fit(zs[rows], names[rows])
        self.index = {name: i for i, name in enumerate(cf.CELLTYPES)}

    def labels(self, raw):
        standardized = ((raw - self.mu) / self.sd).astype(np.float32)
        out = np.empty(len(standardized), dtype=np.int8)
        for i in range(0, len(standardized), 200_000):
            predicted = self.model.predict(standardized[i:i + 200_000])
            out[i:i + 200_000] = [self.index[name] for name in predicted]
        return out


def within_share(raw, k, mu, sd):
    """Total variance of a standardized cloud of K samples per source and the share within sources."""
    cloud = ((raw - mu) / sd).astype(np.float64)
    total = float(cloud.var(axis=0).sum())
    within = float(cloud.reshape(-1, k, cloud.shape[1]).var(axis=1).mean(axis=0).sum())
    return {'total_variance': total, 'within_source_variance': within, 'within_fraction': within / total if total else 0.0}


def fate_labels(plan, seed, space, threads=None):
    """Classified labels (n_sources x 64, day 4 / 6, test / val) of one seed's fate export in a space."""
    import pandas as pd
    entry = next((e for e in plan['jobs'].values() if e['kind'] == 'table1' and e['seed'] == seed and e.get('fate_dir')),
                 None)
    if entry is None:
        return None
    d = Path(entry['fate_dir'] + ('-scvi' if space == 'scvi128' and plan['codec']['name'] != 'scvi128' else ''))
    target = Path(plan['out']) / 'scores' / 'fate' / f'labels-{space}-s{seed}.npz'
    if target.exists():
        with np.load(target) as z:
            return {k: z[k] for k in z.files}
    if not (d / 'fate64.npz').exists():
        return None
    threads = int(threads or os.environ.get('TIER1_THREADS', os.environ.get('OMP_NUM_THREADS', 4)))
    rep = space_root(plan, space) / 'weinreb'
    with np.load(rep / 'representations.npz') as archive:
        z = archive['scvi128'].astype(np.float32)
    meta = pd.read_csv(rep / 'metadata.tsv', sep='\t')
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=threads):
        clf = Classifier(z, meta, threads)
        K = FATE['k']
        arrays, within = {}, {}
        with np.load(d / 'fate64.npz') as archive:
            for key in ('test_t4', 'test_t6', 'val_t4', 'val_t6'):
                n = len(archive['test_rows'] if key.startswith('test') else archive['val_rows'])
                arrays[key] = clf.labels(archive[key]).reshape(n, K)
                within[key] = within_share(archive[key], K, clf.mu, clf.sd)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, **arrays)
    write_json(target.with_suffix('.json'), {'utc': now(), 'seed': seed, 'space': space, 'within_source': within,
                                             'export': str(d / 'fate64.npz'), 'export_sha256': sha(d / 'fate64.npz'),
                                             'classifier': 'KNN(20) on atlas_main, train-split z-score of the space'})
    return arrays


def counts6(labels, k):
    """Per-source counts of the fate classes among K labels."""
    return mods()['ef'].counts_of(labels, k)


def fractions(labels):
    """Per-source fate fractions of the four label arrays (test and validation sources, days 4 and 6)."""
    K = FATE['k']
    return {key: counts6(labels[key], K) / K for key in ('test_t4', 'test_t6', 'val_t4', 'val_t6')}


def summarize(per, c):
    """Seed-averaged per-clone scores (uncalibrated and calibrated), paired clone tests, and the assignment value
    (1,000 permutations of the sources, seed 20260927)."""
    cf, calib = mods()['cf'], mods()['calib']
    s_raw = np.mean([r['s_raw'] for _, r in per], 0)
    s_cal = np.mean([r['s_cal'] for _, r in per], 0)
    phats = [r['phat'] for _, r in per]
    rng = np.random.default_rng(20260927)
    perms = [rng.permutation(len(c['q'])) for _ in range(1000)]
    perm = calib.permutation_value(c['q'], phats, c['g'], c['per'], perms)
    return {'seeds': [s for s, _ in per], 'uncal': cf.paired_clone_test(c['g'] - s_raw, c['weights']),
            'cal': cf.paired_clone_test(c['g'] - s_cal, c['weights']),
            'per_seed': [{'seed': s, 'uncal': r['uncal'], 'cal': r['cal'], 'tb': r['tb']} for s, r in per],
            'assignment_value': perm['assignment_value'], 'p_informative': perm['p_informative'],
            'p_anti_informative': perm['p_anti_informative'],
            'ig_permuted_mean': perm['ig_permuted_mean']}, {'uncal': s_raw, 'cal': s_cal}
