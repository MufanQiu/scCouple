"""Calibration, clone weights and score decompositions of the clone-level fate scoring on LARRY (Weinreb et al. 2020).

Library functions that the fate scorers share:

  clone_weights   per-source weights so that a weighted sum is the mean over clones of the mean over a clone's sources
  selection       the evaluation sources, clones and observed compositions of an endpoint (``clone_fate_metrics``'
                  variant selection) with an optional set of excluded units
  smooth          the pseudocount smoothing (K p + 0.5) / (K + 3) with K = 64
  tb_fit/tb_apply temperature + class-bias recalibration of predicted class distributions (the calibrated rows fit
                  it on validation clones and apply it unchanged to the test clones); mix_fit: prior mixing
  decompose_seed  miscalibration / discrimination / uncertainty decomposition of the log score (recalibration by
                  temperature + class bias) and of the Brier score (CORP: isotonic PAV recalibration per class);
                  decomposition: its seed mean with clone-bootstrap intervals (recalibration refitted per resample)
  load_evalsets   the test and validation evaluation sets written under ``OUT`` and the first evaluation set of the
                  clone-level metrics (``CF_ROOT``)
  val_context     the coupling context of ``experiments.fate.clone_fate_diagnostics`` re-targeted to the validation
                  sources

The stages that built the evaluation sets and wrote the result tables are not part of this repository.  The module
imports ``experiments.analyses.data_property_checks`` (``pc``) and uses the lineage-supervised reference (``fe``), the
coupling module (``diag``) and the fate metrics instance (``cf``) loaded there.
"""
from __future__ import annotations

import os
from pathlib import Path
import sys

import numpy as np

from experiments.common import paths
from experiments.analyses import data_property_checks as pc

fe = pc.fe
cf = pc.cf
diag = fe.diag
sys.modules['clone_0924_fate_diag'] = diag   # multiprocessing pickles diag._exact_repeat by module name
CF_ROOT = paths.work('fate', 'clone_fate_metrics')
if cf.OUT != CF_ROOT:
    raise SystemExit('CWM_CLONE_FATE_OUT must be unset: the calibration reads the evaluation set of the clone-level '
                     'fate metrics')
OUT = Path(os.environ.get('CWM_EVAL_FOUNDATION_OUT', paths.work('fate', 'clone_fate_calibration')))
SEED = 20260925                      # random draws of the calibration; the clone bootstrap keeps cf.BOOT_SEED
N_PERM, N_NULL, N_PLUGIN, N_BOOT_DECOMP = 1000, 200, 400, 200
K = cf.K
TB_RIDGE = 1e-3


def sha(path):
    return cf.sha(path)


def read_json(path):
    return cf.read_json(path)


def npz_dict(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def smooth(p, k=K):
    return cf.smooth_probs(np.asarray(p, dtype=np.float64), k)


def counts_of(labels, k):
    coarse = cf.FINE_TO_COARSE[np.asarray(labels[:, :k], dtype=np.int64)]
    return np.stack([(coarse == c).sum(1) for c in range(len(cf.CLASSES))], 1).astype(np.float64)


def clone_weights(pos, n_clones):
    """Weight of each source so that sum_i w_i x_i = mean over clones of the mean over the clone's sources."""
    counts = np.bincount(pos, minlength=n_clones).astype(np.float64)
    return 1.0 / (n_clones * counts[pos])


def selection(ev, T, m, drop_units=None):
    """The variant selection of the fate metrics (clone_fate_metrics.variant_selection) on an evaluation set, with an
    optional set of excluded units."""
    tag = f't{int(T)}'
    desc = ev[f'desc_{tag}']
    size = desc.sum(1)
    eligible = ev['exclusion_clones']
    if drop_units is not None:
        eligible = np.setdiff1d(eligible, drop_units)
    clones = eligible[size[eligible] >= m]
    src_index = np.where(np.isin(ev['source_clone'], clones))[0]
    position = {c: i for i, c in enumerate(clones)}
    clone_pos = np.array([position[c] for c in ev['source_clone'][src_index]], dtype=np.int64)
    return {'clones': clones, 'src_index': src_index, 'clone_pos': clone_pos, 'q': desc[clones] / size[clones, None],
            'size': size[clones], 'tag': tag}


def load_evalsets():
    record = read_json(OUT / 'evalset.json')
    out = {}
    for name, path in record['files'].items():
        if sha(path) != record['digests'][name]:
            raise SystemExit(f'evalset {name} changed')
        out[name] = npz_dict(path)
    out['old'] = npz_dict(CF_ROOT / 'evalset.npz')
    if sha(CF_ROOT / 'evalset.npz') != record['first_round_evalset_sha256']:
        raise SystemExit('first-round evalset changed')
    return out, record


def val_context(ctx, evs):
    """diag.Context re-targeted to the validation coupling: sources = every validation-split day-2 cell, target pools
    without the test and validation clone indices."""
    import copy
    vctx = copy.copy(ctx)
    val = evs['val']
    vctx.test_rows = val['val_all_rows']
    position = {r: i for i, r in enumerate(vctx.test_rows)}
    vctx.source_pos = np.array([position[r] for r in val['source_rows']])
    vctx.pool4, vctx.pool6 = val['pool4'], val['pool6']
    return vctx


def tb_fit(logp, Q, w, prior_hat, ridge=TB_RIDGE):
    """Temperature + class bias: argmin sum_i w_i CE(q_i, softmax(a log p_i + b)) + ridge |b|^2, a in [0, 10], b_0 = 0."""
    from scipy.optimize import minimize

    def f(theta):
        a = theta[0]
        b = np.concatenate([[0.0], theta[1:]])
        s = a * logp + b
        s = s - s.max(1, keepdims=True)
        logz = np.log(np.exp(s).sum(1, keepdims=True))
        logq = s - logz
        loss = float((w * -(Q * logq).sum(1)).sum() + ridge * (b ** 2).sum())
        G = (np.exp(logq) - Q) * w[:, None]
        grad = np.concatenate([[float((G * logp).sum())], G.sum(0)[1:] + 2 * ridge * b[1:]])
        return loss, grad
    starts = [np.concatenate([[1.0], np.zeros(Q.shape[1] - 1)]),
              np.concatenate([[0.0], np.log(prior_hat[1:]) - np.log(prior_hat[0])])]
    best = None
    for x0 in starts:
        res = minimize(f, x0, jac=True, method='L-BFGS-B', bounds=[(0.0, 10.0)] + [(None, None)] * (Q.shape[1] - 1))
        if best is None or res.fun < best.fun:
            best = res
    a, b = float(best.x[0]), np.concatenate([[0.0], best.x[1:]])
    return {'a': a, 'b': b.tolist(), 'loss': float(best.fun), 'converged': bool(best.success)}


def tb_apply(phat, params):
    s = params['a'] * np.log(phat) + np.asarray(params['b'])
    s = s - s.max(1, keepdims=True)
    e = np.exp(s)
    return e / e.sum(1, keepdims=True)


def mix_fit(phat, prior_hat, Q, w):
    from scipy.optimize import minimize_scalar

    def f(lam):
        return float((w * cf.cross_entropy(Q, lam * phat + (1 - lam) * prior_hat)).sum())
    res = minimize_scalar(f, bounds=(0.0, 1.0), method='bounded', options={'xatol': 1e-6})
    candidates = [(res.fun, float(res.x)), (f(0.0), 0.0), (f(1.0), 1.0)]
    loss, lam = min(candidates)
    return {'lambda': lam, 'loss': loss}


def pav_terms(f, y, w):
    """CORP (PAV) decomposition terms of the squared error of forecast f for fractional outcomes y (weights w)."""
    from sklearn.isotonic import IsotonicRegression
    r = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True, out_of_bounds='clip').fit(f, y, sample_weight=w).predict(f)
    ybar = float((w * y).sum() / w.sum())
    se_f = float((w * (f - y) ** 2).sum())
    se_r = float((w * (r - y) ** 2).sum())
    unc = float((w * (ybar - y) ** 2).sum())
    return {'mcb': se_f - se_r, 'dsc': unc - se_r, 'unc': unc}


def decompose_seed(item, q_src, w, prior_phat):
    phat, p = item['phat'], item['p']
    s_raw = float((w * cf.cross_entropy(q_src, phat)).sum())
    s_prior = float((w * cf.cross_entropy(q_src, prior_phat)).sum())
    tb = tb_fit(np.log(phat), q_src, w, prior_phat[0])
    s_tb = float((w * cf.cross_entropy(q_src, tb_apply(phat, tb))).sum())
    brier = {'mcb': 0.0, 'dsc': 0.0, 'unc': 0.0}
    for c in range(q_src.shape[1]):
        terms = pav_terms(p[:, c], q_src[:, c], w)
        for key in brier:
            brier[key] += terms[key]
    irreducible = float((w * (q_src * (1 - q_src)).sum(1)).sum())
    brier_total = float((w * ((p ** 2).sum(1) - 2 * (p * q_src).sum(1) + 1)).sum())
    return {'log': {'score': s_raw, 'unc': s_prior, 'dsc': s_prior - s_tb, 'mcb': s_raw - s_tb},
            'brier': {'score': brier_total, 'unc': brier['unc'], 'dsc': brier['dsc'], 'mcb': brier['mcb'],
                      'irreducible': irreducible}}


def decomposition(items, sel, prior_p, n_boot=N_BOOT_DECOMP):
    """In-sample decomposition (seed mean) with clone-bootstrap intervals (recalibration refitted per resample)."""
    pos, n_clones = sel['clone_pos'], len(sel['clones'])
    q_src = sel['q'][pos]
    w0 = clone_weights(pos, n_clones)
    prior_phat = smooth(prior_p)
    point = [decompose_seed(it, q_src, w0, prior_phat) for it in items]
    boot_w = cf.bootstrap_weights(n_clones, n_boot=n_boot, seed=SEED)
    boots = []
    for b in range(n_boot):
        mult = boot_w[b][pos]
        wb = w0 * mult
        wb = wb / wb.sum()
        keep = wb > 0
        sub = [{'phat': it['phat'][keep], 'p': it['p'][keep]} for it in items]
        boots.append([decompose_seed(s, q_src[keep], wb[keep], prior_phat[keep]) for s in sub])

    def summarize(getter):
        est = float(np.mean([getter(x) for x in point]))
        values = np.array([np.mean([getter(x) for x in bs]) for bs in boots])
        return {'estimate': est, 'ci95': [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))]}
    out = {}
    for part in ('log', 'brier'):
        keys = ('score', 'unc', 'dsc', 'mcb') + (('irreducible',) if part == 'brier' else ())
        out[part] = {key: summarize(lambda x, p=part, k=key: x[p][k]) for key in keys}
    return out
