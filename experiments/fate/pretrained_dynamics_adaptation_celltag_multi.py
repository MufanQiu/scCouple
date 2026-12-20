"""CellTag-multi helpers of the pretrained-dynamics adaptation study, reused by the self-coupling core's CellTag-multi
variant, the fate pipeline, the CellTempo baseline and the WOT asymmetry check.

  Atlas       KNeighborsClassifier(20) on the annotated target-time cells of the training clones (the second lineage
              systems' task atlas) in any representation, z-scored with the train-split statistics
  ot_arrays   label-free WOT transport plans of CellTag-multi in a codec space (from the codec's workspace, read only)
  summarize   seed-mean summary of per-seed calibrated scores: paired clone tests of the uncalibrated and calibrated
              information gain, per-seed rows, the permutation assignment value and the pooled clone means
  C_SRC       the CellTag-multi scVI representation directory written by the second lineage systems module
  POP_MAX, POP_SEED   size and seed of the population subsample

The LARRY module of the study (``pretrained_dynamics_adaptation``) provides the workspace, the I/O helpers and the
scorer modules.
"""
from __future__ import annotations

import numpy as np

from experiments.common import paths
from experiments.fate import pretrained_dynamics_adaptation as PA

ROOT = PA.ROOT
OUT = PA.OUT
C_SRC = paths.work('fate', 'second_lineage_systems') / 'representations' / 'celltagiep'
C_REP = ROOT / 'reps' / 'celltags2a'
C_DATASET = 'paper_native_celltags2a'
T_EARLY, T_PRIMARY = 3.0, 21.0
K, K_POP, SOURCE_CHUNK, POP_MAX, POP_SEED = 64, 8, 8, 5000, 20261002
now, sha, digest, read_json, write_json, env, clean = PA.now, PA.sha, PA.digest, PA.read_json, PA.write_json, PA.env, PA.clean


def D():
    return PA.D()


def ss():
    return PA.M()['ss']


_TASK = {}


def task():
    if 'c' not in _TASK:
        _TASK['c'] = D().cm_context('C')['task']
    return _TASK['c']


class Atlas:
    """The second lineage systems' task atlas in any representation: KNeighborsClassifier(20) on the annotated
    target-time cells of train clones, z-scored with the train-split statistics."""

    def __init__(self, zs, threads):
        from sklearn.neighbors import KNeighborsClassifier
        t = task()
        rows = t.atlas_rows()
        self.model = KNeighborsClassifier(n_neighbors=ss().KNN_ATLAS, n_jobs=threads).fit(zs[rows].astype(np.float32),
                                                                                         t.fate[rows])
        self.rows = rows

    def labels(self, zs):
        out = np.empty(len(zs), dtype=np.int8)
        for i in range(0, len(zs), 200_000):
            out[i:i + 200_000] = self.model.predict(zs[i:i + 200_000].astype(np.float32))
        return out


def ot_arrays(space):
    path = PA.CODEC_OUT / 'ot' / 'C' / f'{space}__wot.npz'
    rec = read_json(path.with_suffix('.json'))
    if sha(path) != rec['npz_sha256']:
        raise SystemExit(f'{path} changed')
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def summarize(per, c):
    """Seed-mean summary for the CellTag-multi context (class names of the task): paired clone tests of the
    uncalibrated and calibrated information gain, per-seed rows, the permutation assignment value and the pooled
    predicted clone means."""
    cf, calib = PA.M()['cf'], PA.M()['calib']
    s_raw = np.mean([r['s_raw'] for _, r in per], 0)
    s_cal = np.mean([r['s_cal'] for _, r in per], 0)
    phats = [r['phat'] for _, r in per]
    rng = np.random.default_rng(D().PERM_SEED)
    perms = [rng.permutation(len(c['q'])) for _ in range(D().N_PERM)]
    perm = calib.permutation_value(c['q'], phats, c['g'], c['per'], perms)
    mean_phat = np.mean(phats, 0)
    return {'seeds': [s for s, _ in per],
            'uncal': cf.paired_clone_test(c['g'] - s_raw, c['weights']),
            'cal': cf.paired_clone_test(c['g'] - s_cal, c['weights']),
            'per_seed': [{'seed': s, 'uncal': r['uncal'], 'cal': r['cal'], 'tb': r['tb'],
                          'val_log_score': r['val_log_score']} for s, r in per],
            'assignment_value': perm['assignment_value'], 'p_informative': perm['p_informative'],
            'pooled_pred_clone_mean': D().clone_mean(mean_phat, c['pos'], c['n'])}, {'uncal': s_raw, 'cal': s_cal}
