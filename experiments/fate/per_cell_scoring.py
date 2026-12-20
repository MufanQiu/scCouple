"""Per-cell scoring helpers shared by the fate scorer, the baseline scorers (CoSpar, scDiffEq) and the analyses.

Nothing is trained here.  The module reads the class fractions of the sources of the compared rows and provides the
statistics the scorers apply to them:

  row_arrays            class fractions (keys test_t4, test_t6, val_t4, val_t6) of a row of the fate comparison, per
                        seed: the snapshot baselines (OT-CFM, PRESCIENT, PI-SDE) and the reference fitted on lineage
                        labels from the SDE baselines' fate exports; WOT and the generator's rows from the self-coupling
                        core
  perm_detail           the assignment test: calibrated predictions permuted among the test sources (the pooled
                        prediction is unchanged); assignment value = information gain - mean permuted information gain,
                        with one-sided permutation p-values and the per-clone mean permuted score
  neumo_scores          the neutrophil-versus-monocyte score of a predicted class distribution
  decomposition_paired  reliability / resolution decomposition of the log and Brier scores with clone bootstrap
                        resamples kept, for paired differences between rows
  reading, pair_seeds, seeds_of   the paired three-seed reading of a difference and the pairing of seeds

The self-coupling core is loaded lazily, in its main LARRY space, read only (``WF``); ``cf`` and ``ef`` are the clone
fate metrics and the clone fate calibration modules it uses.
"""
from __future__ import annotations

import importlib
import os

import numpy as np

from experiments.common import paths
from experiments.common.io import ci, npz

SEEDS = (0, 1, 2)
EVALV3 = paths.work('sde_baselines')
EV3_FATE = EVALV3 / 's2xa' / 'fate'
# rows (short names; labels for the tables)
R1_FILES = {'OT-CFM': 'otcfm', 'PRESCIENT': 'prescient', 'PI-SDE': 'pisde'}
WF_LABEL_ROWS = ('L-e', 'D1-r1', 'D1-r2', 'D1-r2-perm')
_M = {}


def WF():
    """The self-coupling core in its main LARRY space (read only: only its readers and its scorer are called)."""
    if 'wf' not in _M:
        space = os.environ.setdefault('CWM_WOTFREE_SPACE', 's2xa')
        if space != 's2xa' or 'CWM_WOTFREE_ROOT' in os.environ:
            raise SystemExit('the self-coupling core must read its own workspace of the main space')
        _M['wf'] = importlib.import_module('experiments.self_coupling.core')
    return _M['wf']


def cf():
    return WF().M()['cf']


def ef():
    return WF().M()['ef']


def fate_keys(a):
    return {k: a[k] for k in ('test_t4', 'test_t6', 'val_t4', 'val_t6')}


def row_arrays(name):
    """[(seed, arrays)] with arrays = the class fractions test_t4, test_t6, val_t4, val_t6 of every exported source."""
    W = WF()
    if name in R1_FILES:
        return [(s, fate_keys(npz(EV3_FATE / f'{R1_FILES[name]}-s{s}-fate.npz'))) for s in SEEDS]
    if name == 'R11':
        return [(None, fate_keys(npz(EV3_FATE / 'r11-fate.npz')))]
    if name == 'WOT':
        return [(None, W.fixed_arrays('WOT'))]
    if name in WF_LABEL_ROWS:
        return [(s, W.row_arrays(name, s)) for s in SEEDS]
    raise SystemExit(f'unknown row {name}')


def reading(lo, hi, per_seed=None):
    """The paired three-seed rule: the 95% interval excludes 0 and every seed's difference has its sign (rows without
    seeds: the interval alone)."""
    ps = list(per_seed or [])
    if lo > 0 and all(p > 0 for p in ps):
        return 'above (established)'
    if hi < 0 and all(p < 0 for p in ps):
        return 'below (established)'
    return 'not established'


def pair_seeds(sx, sy):
    """Seed pairs of two rows: seed s with seed s; a row without seeds pairs with every seed of the other."""
    if sx == [None] and sy == [None]:
        return [(None, None)]
    if sx == [None]:
        return [(None, s) for s in sy]
    if sy == [None]:
        return [(s, None) for s in sx]
    return [(s, s) for s in sx if s in sy]


def seeds_of(P, name, tag, kind='pcal'):
    keys = sorted(k for k in P if k.startswith(f'{name}|{tag}|s') and k.endswith(f'|{kind}'))
    out = []
    for k in keys:
        s = k.split('|')[2][1:]
        out.append((None if s == '-' else int(s), P[k]))
    return out


def perm_detail(q, plist, g, per, perms):
    """The permutation assignment value plus the per-clone mean permuted score (d_c = permuted - actual) and the exact
    expectation."""
    M = np.mean([-(q @ np.log(p).T) for p in plist], 0)
    idx = np.arange(len(q))
    s_obs = per(M[idx, idx])
    S = np.stack([per(M[idx, s]) for s in perms])
    vals = g.mean() - S.mean(1)
    obs = float(g.mean() - s_obs.mean())
    d = S.mean(0) - s_obs
    exact = per(M.mean(1)) - s_obs
    return {'ig': obs, 'ig_permuted_mean': float(vals.mean()), 'ig_permuted_q025_q975': ci(vals),
            'assignment_value': float(obs - vals.mean()), 'assignment_value_exact': float(exact.mean()),
            'p_informative': float((1 + np.sum(vals >= obs)) / (1 + len(vals))),
            'p_anti_informative': float((1 + np.sum(vals <= obs)) / (1 + len(vals)))}, d


def neumo_scores(p, k=None):
    """Neutrophil-versus-monocyte score, as in the self-coupling diagnostics: (K p_Neu + 1) / (K (p_Neu + p_Mo) + 2)."""
    c_f = cf()
    k = k or c_f.K
    neu, mono = p[:, c_f.CLASSES.index('Neutrophil')], p[:, c_f.CLASSES.index('Monocyte')]
    return (k * neu + 1.0) / (k * (neu + mono) + 2.0)


def decomposition_paired(items, sel, prior_p, n_boot):
    """The clone fate calibration module's decomposition with the per-resample seed means kept (for paired
    differences)."""
    E = ef()
    c_f = cf()
    pos, n_clones = sel['clone_pos'], len(sel['clones'])
    q_src = sel['q'][pos]
    w0 = E.clone_weights(pos, n_clones)
    prior_phat = E.smooth(prior_p)
    point = [E.decompose_seed(it, q_src, w0, prior_phat) for it in items]
    boot_w = c_f.bootstrap_weights(n_clones, n_boot=n_boot, seed=E.SEED)
    boots = []
    for b in range(n_boot):
        mult = boot_w[b][pos]
        wb = w0 * mult
        wb = wb / wb.sum()
        keep = wb > 0
        sub = [{'phat': it['phat'][keep], 'p': it['p'][keep]} for it in items]
        boots.append([E.decompose_seed(s, q_src[keep], wb[keep], prior_phat[keep]) for s in sub])
    out = {}
    for part in ('log', 'brier'):
        keys = ('score', 'unc', 'dsc', 'mcb') + (('irreducible',) if part == 'brier' else ())
        for key in keys:
            est = float(np.mean([x[part][key] for x in point]))
            values = np.array([np.mean([x[part][key] for x in bs]) for bs in boots])
            out[f'{part}|{key}'] = (est, values)
    return out
