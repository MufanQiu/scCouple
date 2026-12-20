#!/usr/bin/env python3
"""Diagnostics of the self-coupling runs: projection statistics, robustness readings and the projection sensitivity grid.

What self-coupling is, for the readers of these numbers: round r's table is the WOT solver applied to the D1 kernel of
the round-(r-1) model's K = 64 samples (fixed bandwidth: eps 0.05 times the median squared distance), and the round-r
student is a new model trained from scratch to its early stop on that table (lambda 1).

The functions read the core module (core.py) through the global WF, which the caller sets to a core instance whose
workspace holds the finished runs (``dg.WF = m``); every function reads finished outputs and writes OUT/<name>.json;
only teacher_grid samples from trained models, and nothing here trains.
  r61           projection statistics of the WOT and D1 tables (row entropy, sources per target, column marginals)
  r47           information gain by fate class; classifier accuracy on held-out annotated cells; learned uncertainty
                log-variances; seed disagreement against per-clone log loss; variance ratios; implementation facts
  r40           Neu / Mo fate-bias AUROC and correlation of every row (paired bootstrap); expected calibration error;
                WOT with the growth rates halved and doubled
  r24           (a) WOT with the models' target pool; (c) five random calibration / test re-splits; (d) joint bootstrap
                with refitted calibration; (e) information gain on differentiated descendants; (f) dominant-fate accuracy;
                (h) WOT with the round-0 mean prediction as cost; WOT coupling every day-2 cell; prior log loss
  r54           label-free calibration (temperature only)
  r44           day-4 energy distance of the variants trained without day-4 cells
  maturity      readings by maturity tercile
  r50           self-coupling with an exact learner (the projection iterated without a model)
  teacher_grid  teacher rows of the projection under 17 settings (bandwidth, marginal penalties, K, growth scale,
                halving); the projection sensitivity grid
"""
from __future__ import annotations

import argparse
import json
import importlib
from pathlib import Path
import time

import numpy as np

from experiments.common.io import ci

HERE = Path(__file__).resolve().parent
WF = None

ROWS = ('L-e', 'D1-r1', 'D1-r1-perm', 'D1-r2', 'D1-r2-perm', 'D2-r1', 'D2-r1-perm', 'D1-r1-det', 'D1-r1-sink',
        'D1-r1-nocurl', 'FT-D1-r1')
TEACHERS = ('T-D1-r1', 'T-D1-r2', 'T-D2-r1')
FIXED = ('WOT', 'WOT-tr')
ENDS = (6.0, 4.0)


def log(msg):
    print(f'[self-coupling diagnostics {time.strftime("%H:%M:%S")}] {msg}', flush=True)


def cfm():
    return WF.M()['cf']


def efm():
    return WF.M()['ef']


def per_seed_arrays(name):
    """[(seed, arrays)] of a row: sampled rows from their labels, teacher rows from the teacher files, WOT rows fixed."""
    if name in ROWS:
        return [(s, WF.row_arrays(name, s)) for s in WF.SEEDS if WF.row_keys(name)[s].exists()]
    if name in TEACHERS:
        design, round_ = name[2:].split('-r')
        return [(s, WF.teacher_arrays(name, s)) for s in WF.SEEDS if (WF.TEACHERS / f'{design}-r{round_}-s{s}.npz').exists()]
    if name in FIXED:
        return [(None, WF.fixed_arrays(name))]
    raise SystemExit(f'unknown row {name}')


def available_rows():
    out = [r for r in ROWS + TEACHERS if per_seed_arrays(r)]
    out += list(FIXED)
    return out


# ------------------------------------------------------------------------------------------------ r61: table statistics


def r61():
    """Row entropy (effective targets exp(H)), max weight, sources per target (effective number exp(H_j) of the column
    distribution a_i c_ij / sum_i a_i c_ij with the growth masses a, and the count with weight >= 1 %), column
    marginal error |m sum_i a_i c_ij - 1| of the stored conditionals; the WOT table (identity reference) and the D1
    tables of rounds 1 and 2, every seed."""
    Dm = WF.D()
    ctx = Dm_context()
    g = ctx.growth()
    out = {'utc': WF.now(), 'note': ('tables store row-normalized conditionals c_ij; the joint plan is approximated by '
                                     'a_i c_ij with a = exp(2 g) normalized (the unbalanced solver keeps the row masses close to a)'),
           'tables': {}}
    names = ['WOT.npz'] + [f'D1-r{r}-s{s}.npz' for r in (1, 2) for s in WF.SEEDS]
    for name in names:
        path = WF.TABLES / name
        if not path.exists():
            continue
        rec = {}
        with np.load(path) as z:
            for key in [str(k) for k in z['transitions'].tolist()]:
                src, tgt = z[f'{key}__source_rows'], z[f'{key}__target_rows']
                cond = z[f'{key}__conditional']
                a = np.exp(2.0 * g[src])
                a = a / a.sum()
                n, m = cond.shape
                ent = np.empty(n)
                mx = np.empty(n)
                colsum = np.zeros(m)
                for s0 in range(0, n, 2048):
                    c = cond[s0:s0 + 2048].astype(np.float64)
                    ent[s0:s0 + 2048] = -(c * np.log(np.where(c > 0, c, 1.0))).sum(1)
                    mx[s0:s0 + 2048] = c.max(1)
                    colsum += (a[s0:s0 + 2048, None] * c).sum(0)
                wlogw = np.zeros(m)
                n_big = np.zeros(m)
                for s0 in range(0, n, 2048):
                    w = a[s0:s0 + 2048, None] * cond[s0:s0 + 2048].astype(np.float64)
                    wlogw += (w * np.log(np.where(w > 0, w, 1.0))).sum(0)
                    n_big += ((w / colsum[None, :]) >= 0.01).sum(0)
                hcol = np.log(colsum) - wlogw / colsum
                q = lambda v: [float(np.quantile(v, x)) for x in (0.05, 0.5, 0.95)]      # noqa: E731
                rec[key] = {'n_sources': int(n), 'n_targets': int(m), 'effective_targets_p5_p50_p95': q(np.exp(ent)),
                            'max_weight_p5_p50_p95': q(mx), 'effective_sources_per_target_p5_p50_p95': q(np.exp(hcol)),
                            'sources_with_weight_ge_1pct_per_target_p5_p50_p95': q(n_big),
                            'column_marginal_rel_error_mean_max': [float(np.abs(colsum * m - 1).mean()),
                                                                   float(np.abs(colsum * m - 1).max())]}
        meta = WF.read_json(path.with_suffix('.json'))
        steps = (meta.get('build') or {}).get('steps') or {}
        rec['solver_steps'] = {k: {kk: v.get(kk) for kk in ('iterations_logged', 'final_err', 'col_mass_rel_dev_max', 'row_mass_min_max')}
                               for k, v in steps.items()}
        out['tables'][name[:-4]] = rec
        log(f'r61 {name}: 2_6 {json.dumps(WF.clean(rec.get("2_6", {})))[:300]}')
    WF.write_json(WF.OUT / 'r61.json', out)


def Dm_context():
    return WF.M()['diag'].Context()


# ------------------------------------------------------------------------------------------------ r47: readings by class


def r47(threads):
    """Information gain by fate class, seed disagreement against per-clone log loss, held-out classifier accuracy,
    learned uncertainty log-variances, variance ratios and implementation facts -> OUT/r47.json."""
    Dm = WF.D()
    cf = cfm()
    out = {'utc': WF.now(), 'ig_by_class': {}, 'seed_disagreement': {}}
    for T in ENDS:
        c = Dm.weinreb_context('first', T)
        cell = {}
        for name in available_rows():
            comps = []
            for s, arrays in per_seed_arrays(name):
                r = Dm.weinreb_calibrated(arrays, name, T, 'first')
                lg = c['q'] * (np.log(r['pcal']) - np.log(c['prior_hat']))
                comps.append([float(c['per'](lg[:, k]).mean()) for k in range(lg.shape[1])])
            cell[name] = dict(zip(cf.CLASSES, np.mean(comps, 0).tolist()))
            cell[name]['sum'] = float(np.sum(np.mean(comps, 0)))
        out['ig_by_class'][f'day{int(T)}'] = cell
        dis = {}
        for name in [r for r in ROWS if len(per_seed_arrays(r)) == len(WF.SEEDS)]:
            per = [Dm.weinreb_calibrated(a, name, T, 'first') for _, a in per_seed_arrays(name)]
            P = np.stack([r['pcal'] for r in per])
            pbar = P.mean(0)
            kl = (P * (np.log(P) - np.log(pbar)[None])).sum(2).mean(0)          # mean KL(p_s || pbar) per source
            clone_dis = c['per'](kl)
            clone_loss = c['per'](cf.cross_entropy(c['q'], pbar))
            from scipy.stats import spearmanr
            rho = float(spearmanr(clone_dis, clone_loss)[0])
            boot = []
            for b in range(c['weights'].shape[0]):
                idx = np.repeat(np.arange(c['n']), c['weights'][b].astype(np.int64))
                boot.append(spearmanr(clone_dis[idx], clone_loss[idx])[0])
            dis[name] = {'spearman_disagreement_vs_clone_log_loss': rho, 'ci95': ci(np.array(boot)),
                         'disagreement_mean': float(clone_dis.mean())}
        out['seed_disagreement'][f'day{int(T)}'] = dis
    out['classifier_heldout'] = classifier_heldout(threads)
    out['uncertainty_log_variance'] = uncertainty_terms()
    pop = WF.read_json(WF.OUT / 'population.json')['rows'] if (WF.OUT / 'population.json').exists() else {}
    out['variance_ratio_own_space'] = {}
    for name in ROWS:
        vals = [pop.get(f'{name}-s{s}') for s in WF.SEEDS]
        vals = [v for v in vals if v]
        if vals:
            out['variance_ratio_own_space'][name] = {f'day{int(T)}': {'mean': float(np.mean([v[f'own|{T}']['variance_ratio'] for v in vals])),
                                                                     'sd': float(np.std([v[f'own|{T}']['variance_ratio'] for v in vals], ddof=1)) if len(vals) > 1 else None}
                                                     for T in ENDS}
    out['implementation'] = IMPLEMENTATION
    WF.write_json(WF.OUT / 'r47.json', out)
    log('r47 written')


IMPLEMENTATION = {
    'pi0_cell_set': ('the D1 / D2 tables target 12,000 random draws of every training-split day-4 '
                     'and day-6 cell (core.tables_stage: pool4 / pool6 = time & split == train), so they include the '
                     'unbarcoded descendants of test clones; the WOT reference row of the diagnostics targets pool4 without the '
                     'exclusion clones and atlas_d6 (the fate diagnostics\' Context)'),
    'models_training_cells': ('every model of this study trains on all training-split cells (LARRY splits cells per time '
                              'point at random, so test clones have training-split descendants at days 4 and 6); no barcode enters'),
    'teacher_rows': ('a teacher row couples the test (or validation) day-2 sources in their own solver call to the same targets '
                     '(growth masses of those sources, uniform targets) and chains them through the round\'s day-4 -> day-6 plan of '
                     'the training table; the test sources are not part of the training projection'),
    'lambda_check': 'not implemented in this study (lambda = 1 was fixed in the plan; no held-out intermediate model was run)',
    'round_structure': ('two rounds; each round trains a new student from scratch to its early stop (patience 2,000 updates), '
                        'not 2,000 updates per round with a kept optimizer state'),
    'ig_reference_composition': ('IG = cross entropy of the global prior minus that of the prediction against each test clone\'s '
                                 'observed composition over the 6 coarse classes of its annotated day-6 (day-4) descendants '
                                 '(the clone fate metrics\' variant_selection, evalset desc_t6 / desc_t4), per-clone means, clones weighted '
                                 'equally; the smoothing (K p + 0.5) / (K + 3) with K = 64 applies to every row'),
}


def classifier_heldout(threads):
    """KNN(20) on the atlas_main cells (train-split z-scores of the space, fine annotations) scored on the annotated
    day-4 / day-6 cells outside atlas_main of the validation and test splits."""
    cf = cfm()
    meta = WF.metadata()
    t = meta['time'].astype(float).to_numpy()
    split = meta['split'].astype(str).to_numpy()
    names = meta['cell_type'].astype(str).to_numpy()
    with WF.limit_threads(threads):
        clf = WF.Classifier(threads)
        z = WF.rep_array()
        with np.load(WF.P2.CF_EVALSET) as ev:
            atlas = set(ev['atlas_main'].tolist())
        rows = np.array([i for i in np.where((np.isclose(t, 4.0) | np.isclose(t, 6.0)) & np.isin(split, ['val', 'test']))[0]
                         if i not in atlas and names[i] in clf.index])
        zs = ((z[rows] - clf.mu) / clf.sd).astype(np.float32)
        pred = clf.model.predict(zs)
    coarse_of = {n: cf.CLASSES[cf.FINE_TO_COARSE[cf.CELLTYPES.index(n)]] for n in cf.CELLTYPES}
    fine_acc = float((pred == names[rows]).mean())
    coarse_acc = float(np.mean([coarse_of[a] == coarse_of[b] for a, b in zip(pred, names[rows])]))
    per_day = {f'day{int(T)}': float((pred[np.isclose(t[rows], T)] == names[rows][np.isclose(t[rows], T)]).mean()) for T in (4.0, 6.0)}
    return {'n_cells': int(len(rows)), 'fine_accuracy': fine_acc, 'coarse_accuracy': coarse_acc, 'fine_accuracy_by_day': per_day,
            'note': 'held-out = annotated validation / test-split cells at days 4 and 6 not in atlas_main'}


def uncertainty_terms():
    """Final learned log-variances of the uncertainty balancer of every run in the space (core clamp in
    log_var_clamp)."""
    out = {}
    for path in sorted(WF.RUNS.glob('*/seed*/results.json')):
        r = WF.read_json(path)
        hist = [h for h in (r.get('train_history') or []) if isinstance(h, dict) and 'event' not in h]
        if not hist:
            continue
        last = hist[-1]
        keys = sorted(k for k in last if k.startswith('loss_log_var/'))
        vals = {k.split('/')[1]: float(last[k]) for k in keys}
        ext = {k.split('/')[1]: [float(min(h.get(k, 0.0) for h in hist)), float(max(h.get(k, 0.0) for h in hist))] for k in keys}
        out[f'{path.parent.parent.name}-{path.parent.name}'] = {'final': vals, 'min_max_over_logged_updates': ext,
                                                               'last_logged_update': int(last.get('epoch', -1))}
    return out


# ------------------------------------------------------------------------------------------------ r40: Neu / Mo fate bias


def neumo_scores(arrays, T=6.0, k=None):
    """Neu score of each scored source: (K p_Neu + 1) / (K (p_Neu + p_Mo) + 2) on the day-T class fractions."""
    cf = cfm()
    k = k or cf.K
    p = arrays[f'test_t{int(T)}']
    neu, mono = p[:, cf.CLASSES.index('Neutrophil')], p[:, cf.CLASSES.index('Monocyte')]
    return (k * neu + 1.0) / (k * (neu + mono) + 2.0)


def neumo_all(rows):
    """cf.neumo_block's r_all and AUROC_all on the day-6 selection for every row (seed mean), with clone bootstrap
    intervals and paired differences."""
    Dm = WF.D()
    cf = cfm()
    c = Dm.weinreb_context('first', 6.0)
    with np.load(cf.OUT / 'evalset.npz') as ev:
        truth_all = ev['clone_neu_fraction'][ev['source_clone'][c['sel']['src_index']]]
    finite = np.isfinite(truth_all)
    truth = truth_all[finite]
    label = (truth > 0.5).astype(int)
    boot_w = c['weights'][:, c['pos'][finite]]
    res, boots = {}, {}
    for name in rows:
        per = per_seed_arrays(name)
        S = [neumo_scores(a)[c['sel']['src_index']][finite] for _, a in per]
        r_seed = [float(cf.weighted_pearson(s, truth, np.ones(len(s)))[0]) for s in S]
        a_seed = [cf.auroc(label, s) for s in S]
        rb = np.mean([cf.weighted_pearson(s, truth, boot_w) for s in S], 0)
        ab = np.array([np.mean([cf.auroc(label, s, boot_w[b]) for s in S]) for b in range(boot_w.shape[0])])
        boots[name] = (rb, ab)
        res[name] = {'r': float(np.mean(r_seed)), 'r_ci95': ci(rb), 'r_per_seed': r_seed, 'auroc': float(np.mean(a_seed)),
                     'auroc_ci95': ci(ab), 'auroc_per_seed': a_seed, 'n_sources': int(finite.sum())}
    diffs = {}
    for x in rows:
        for y in ('WOT', 'L-e'):
            if x != y and x in boots and y in boots:
                diffs[f'{x} - {y}'] = {'r': float(res[x]['r'] - res[y]['r']), 'r_ci95': ci(boots[x][0] - boots[y][0]),
                                       'auroc': float(res[x]['auroc'] - res[y]['auroc']), 'auroc_ci95': ci(boots[x][1] - boots[y][1])}
    return {'truth': 'clone Neu / (Neu + Mo) over day-4 and day-6 descendants (evalset clone_neu_fraction)', 'rows': res,
            'paired_differences': diffs}


def ece(pcal, q, w, bins=10):
    """Expected calibration error: sources binned by the calibrated probability of the predicted class; per bin |mean
    confidence - mean observed share of that class in the clone|, weighted by the clone weights."""
    pred = pcal.argmax(1)
    conf = pcal[np.arange(len(pcal)), pred]
    obs = q[np.arange(len(q)), pred]
    edges = np.linspace(0, 1, bins + 1)
    tot = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            wm = w[m] / w.sum()
            tot += wm.sum() * abs(np.average(conf[m], weights=w[m]) - np.average(obs[m], weights=w[m]))
    return float(tot)


def r40(threads):
    """Neu / Mo fate bias of every row, expected calibration error, and WOT with the growth rates halved and doubled
    -> OUT/r40.json."""
    Dm = WF.D()
    out = {'utc': WF.now()}
    rows = available_rows()
    out['neu_mo'] = neumo_all(rows)
    out['ece_10_bins'] = {}
    for T in ENDS:
        c = Dm.weinreb_context('first', T)
        w = efm().clone_weights(c['pos'], c['n'])
        out['ece_10_bins'][f'day{int(T)}'] = {name: float(np.mean([ece(Dm.weinreb_calibrated(a, name, T, 'first')['pcal'], c['q'], w)
                                                                  for _, a in per_seed_arrays(name)])) for name in rows}
    with WF.limit_threads(threads):
        out['wot_growth_sensitivity'] = wot_variant_rows({'growth x 0.5': {'growth_scale': 0.5}, 'growth x 2': {'growth_scale': 2.0}})
    WF.write_json(WF.OUT / 'r40.json', out)
    log('r40 written')


# ------------------------------------------------------------------------------------------------ WOT variants (CPU)


def wot_variant(growth_scale=1.0, pools='diag', source_coords=None, sources='test', coords=None):
    """The WOT row of the core (the per-source study's wot_chain on the fate diagnostics' contexts: raw coordinates,
    growth masses exp(2 g), the 12,000-cell draws of the context's day-4 / day-6 pools, chained through day 4) for
    the test and validation contexts, with one change: growth_scale multiplies g; pools='models' draws from every
    training-split day-4 / day-6 cell (the D1 tables' pools, which hold the test clones' unbarcoded descendants);
    source_coords (rows, coordinates) replaces the coordinates of those test sources in the first step's cost
    (validation arrays then stay those of the WOT row); sources='all' couples every day-2 cell and reads the
    context's rows; coords replaces every coordinate."""
    mods = WF.M()
    diag, ef = mods['diag'], mods['ef']
    params = diag.PARAMETERS['wot']
    ctx = diag.Context()
    g = ctx.growth() * growth_scale
    vctx = ef.val_context(ctx, ef.load_evalsets()[0])
    X = WF.rep_array().astype(np.float64) if coords is None else np.asarray(coords, dtype=np.float64)
    meta = WF.metadata()
    t = meta['time'].astype(float).to_numpy()
    split = meta['split'].astype(str).to_numpy()
    out = {}
    for kind, c in (('test', ctx), ('val', vctx)):
        if source_coords is not None and kind == 'val':
            base = WF.fixed_arrays('WOT')
            out['val_t4'], out['val_t6'] = base['val_t4'], base['val_t6']
            continue
        if pools == 'models':
            p4 = np.where(np.isclose(t, 4.0) & (split == 'train'))[0]
            p6 = np.where(np.isclose(t, 6.0) & (split == 'train'))[0]
        else:
            p4, p6 = c.pool4, c.pool6
        d4 = np.sort(np.random.default_rng(WF.WOT_DRAW_SEEDS[0]).choice(p4, WF.WOT_DRAWS, replace=False))
        d6 = np.sort(np.random.default_rng(WF.WOT_DRAW_SEEDS[1]).choice(p6, WF.WOT_DRAWS, replace=False))
        src = c.test_rows if sources == 'test' else np.where(np.isclose(t, 2.0))[0]
        Xk = X
        if source_coords is not None:
            rows, mu = source_coords
            Xk = X.copy()
            Xk[rows] = mu
        f4, f6 = WF.P2.fates(WF.P2.wot_chain(Xk, src, d4, d6, g, params), ctx.coarse, d4, d6)
        if sources == 'all':
            pos = np.searchsorted(src, c.test_rows)
            f4, f6 = f4[pos], f6[pos]
        out[f'{kind}_t4'], out[f'{kind}_t6'] = f4[c.source_pos], f6[c.source_pos]
    return out


def wot_variant_rows(variants):
    """Score WOT variants (test and validation arrays of the variant; calibration refitted on the variant's validation
    arrays) next to the WOT row, with paired differences."""
    Dm = WF.D()
    cf = cfm()
    base = WF.fixed_arrays('WOT')
    out = {}
    for name, kw in variants.items():
        arrays = wot_variant(**kw)
        cell = {}
        for T in ENDS:
            c = Dm.weinreb_context('first', T)
            r = Dm.weinreb_calibrated(arrays, name, T, 'first')
            rb = Dm.weinreb_calibrated(base, 'WOT', T, 'first')
            cell[f'day{int(T)}'] = {'cal': r['cal'], 'uncal': r['uncal'],
                                    'minus_WOT': cf.paired_clone_test(rb['s_cal'] - r['s_cal'], c['weights'])}
        out[name] = cell
        log(f'WOT variant {name}: day 6 cal {cell["day6"]["cal"]["estimate"]:+.4f}')
    return out


def wot_variant_gate():
    """The variant code with no change reproduces the WOT row (max abs difference of the four arrays)."""
    mine, base = wot_variant(), WF.fixed_arrays('WOT')
    diff = max(float(np.abs(mine[k] - base[k]).max()) for k in base)
    return {'max_abs_diff': diff, 'pass': diff <= 1e-12}


# ------------------------------------------------------------------------------------------------ r24: robustness


def resplit_scores(rows, n_splits=5, seed=20261006):
    """(c) the 110 validation units and the 230 test clones pooled and re-split at random into 110 calibration and 230
    test units (five times); calibration refitted on the calibration units, IG of every row on the test units, paired
    differences against WOT and L-e."""
    Dm = WF.D()
    cf, ef = cfm(), efm()
    c = Dm.weinreb_context('first', 6.0)
    v = Dm.weinreb_val(6.0)
    units = []                                                 # (kind, unit index) with source index lists
    t_src, t_pos = c['sel']['src_index'], c['pos']
    v_src, v_pos = v['vsel']['src_index'], v['vsel']['clone_pos']
    for u in range(c['n']):
        units.append(('t', np.where(t_pos == u)[0]))
    for u in range(v['n']):
        units.append(('v', np.where(v_pos == u)[0]))
    qt, qv = c['q'], v['vq']
    prior = c['prior_hat'][0]
    rng = np.random.default_rng(seed)
    res = {name: [] for name in rows}
    for split in range(n_splits):
        perm = rng.permutation(len(units))
        cal_u, test_u = perm[:v['n']], perm[v['n']:]

        def gather(us, arrays):
            P, Q, pos = [], [], []
            for k, u in enumerate(us):
                kind, idx = units[u]
                if kind == 't':
                    P.append(arrays['test_t6'][t_src[idx]])
                    Q.append(qt[idx])
                else:
                    P.append(arrays['val_t6'][v_src[idx]])
                    Q.append(qv[idx])
                pos.append(np.full(len(idx), k))
            return cf.smooth_probs(np.concatenate(P), cf.K), np.concatenate(Q), np.concatenate(pos)
        for name in rows:
            per = []
            for _, arrays in per_seed_arrays(name):
                pc_, qc_, posc = gather(cal_u, arrays)
                tb = ef.tb_fit(np.log(pc_), qc_, ef.clone_weights(posc, len(cal_u)), prior)
                pt_, qt_, post = gather(test_u, arrays)
                g = cf.per_clone(cf.cross_entropy(qt_, np.repeat(prior[None], len(qt_), 0)), post, len(test_u))
                s = cf.per_clone(cf.cross_entropy(qt_, ef.tb_apply(pt_, tb)), post, len(test_u))
                per.append((g, s))
            g = per[0][0]
            s = np.mean([p[1] for p in per], 0)
            res[name].append({'g': g, 's': s, 'n_test': len(test_u)})
    out = {}
    for name in rows:
        out[name] = {'ig_per_split': [float((r['g'] - r['s']).mean()) for r in res[name]]}
    for x in rows:
        for y in ('WOT', 'L-e'):
            if x != y and y in res:
                out.setdefault('differences', {})[f'{x} - {y}'] = [float((res[y][k]['s'] - res[x][k]['s']).mean()) for k in range(n_splits)]
    return out


def joint_bootstrap(rows, n_boot=1000, seed=20261007):
    """(d) calibration units and test clones resampled together (with replacement) and the calibration refitted in every
    draw: percentile intervals of each row's calibrated IG and of the paired differences."""
    Dm = WF.D()
    cf, ef = cfm(), efm()
    c = Dm.weinreb_context('first', 6.0)
    v = Dm.weinreb_val(6.0)
    rng = np.random.default_rng(seed)
    prior = c['prior_hat'][0]
    t_src, t_pos = c['sel']['src_index'], c['pos']
    v_src, v_pos = v['vsel']['src_index'], v['vsel']['clone_pos']
    t_members = [np.where(t_pos == u)[0] for u in range(c['n'])]
    v_members = [np.where(v_pos == u)[0] for u in range(v['n'])]
    preps = {}
    for name in rows:
        preps[name] = [(cf.smooth_probs(a['val_t6'][v_src], cf.K), cf.smooth_probs(a['test_t6'][t_src], cf.K))
                       for _, a in per_seed_arrays(name)]
    draws = [(rng.integers(0, v['n'], v['n']), rng.integers(0, c['n'], c['n'])) for _ in range(n_boot)]
    stats = {name: np.empty(n_boot) for name in rows}
    s_store = {name: [] for name in rows}
    for b, (vu, tu) in enumerate(draws):
        vidx = np.concatenate([v_members[u] for u in vu])
        vpos = np.concatenate([np.full(len(v_members[u]), k) for k, u in enumerate(vu)])
        tidx = np.concatenate([t_members[u] for u in tu])
        tpos = np.concatenate([np.full(len(t_members[u]), k) for k, u in enumerate(tu)])
        g = cf.per_clone(cf.cross_entropy(c['q'][tidx], np.repeat(prior[None], len(tidx), 0)), tpos, len(tu))
        for name in rows:
            ss = []
            for vp, tp in preps[name]:
                tb = ef.tb_fit(np.log(vp[vidx]), v['vq'][vidx], ef.clone_weights(vpos, len(vu)), prior)
                ss.append(cf.per_clone(cf.cross_entropy(c['q'][tidx], ef.tb_apply(tp[tidx], tb)), tpos, len(tu)))
            s = np.mean(ss, 0)
            stats[name][b] = float((g - s).mean())
            s_store[name].append(float(s.mean()))
    out = {name: {'ig_ci95': ci(stats[name])} for name in rows}
    for x in rows:
        for y in ('WOT', 'L-e'):
            if x != y and y in stats:
                d = np.array(s_store[y]) - np.array(s_store[x])
                out.setdefault('differences', {})[f'{x} - {y}'] = {'ci95': ci(d), 'share_above_0': float((d > 0).mean())}
    return out


def differentiated_only(rows):
    """(e) IG over the 5 differentiated classes: truth and calibrated predictions renormalized without Undifferentiated;
    clones without differentiated descendants dropped."""
    Dm = WF.D()
    cf = cfm()
    out = {}
    for T in ENDS:
        c = Dm.weinreb_context('first', T)
        keep_src = c['q'][:, 1:].sum(1) > 0
        units = np.unique(c['pos'][keep_src])
        remap = {u: i for i, u in enumerate(units)}
        pos = np.array([remap[u] for u in c['pos'][keep_src]])
        q = c['q'][keep_src, 1:]
        q = q / q.sum(1, keepdims=True)
        prior = c['prior_hat'][keep_src, 1:]
        prior = prior / prior.sum(1, keepdims=True)
        g = cf.per_clone(cf.cross_entropy(q, prior), pos, len(units))
        w = cf.bootstrap_weights(len(units))
        cell, scores = {}, {}
        for name in rows:
            ss = []
            for _, a in per_seed_arrays(name):
                p = Dm.weinreb_calibrated(a, name, T, 'first')['pcal'][keep_src, 1:]
                p = p / p.sum(1, keepdims=True)
                ss.append(cf.per_clone(cf.cross_entropy(q, p), pos, len(units)))
            scores[name] = np.mean(ss, 0)
            cell[name] = cf.paired_clone_test(g - scores[name], w)
        for x in rows:
            for y in ('WOT', 'L-e'):
                if x != y and y in scores:
                    cell[f'{x} - {y}'] = cf.paired_clone_test(scores[y] - scores[x], w)
        out[f'day{int(T)}'] = {'n_clones': int(len(units)), 'rows': cell}
    return out


def dominant_accuracy(rows):
    """(f) share of test clones whose observed majority coarse class equals the argmax of the clone mean calibrated
    prediction (ties in the observation count fractionally); prior = always the training majority class."""
    Dm = WF.D()
    out = {}
    for T in ENDS:
        c = Dm.weinreb_context('first', T)
        n = c['n']
        Q = np.stack([np.bincount(c['pos'], weights=c['q'][:, j], minlength=n) / np.bincount(c['pos'], minlength=n)
                      for j in range(c['q'].shape[1])], 1)
        top = Q.max(1, keepdims=True)
        hit = np.where(np.isclose(Q, top), 1.0, 0.0)
        hit = hit / hit.sum(1, keepdims=True)
        cell = {'prior (always the prior argmax)': float(hit[:, int(c['prior_hat'][0].argmax())].mean())}
        accs = {}
        for name in rows:
            vals = []
            for _, a in per_seed_arrays(name):
                pc = Dm.weinreb_calibrated(a, name, T, 'first')['pcal']
                mp = np.stack([np.bincount(c['pos'], weights=pc[:, j], minlength=n) / np.bincount(c['pos'], minlength=n)
                               for j in range(pc.shape[1])], 1)
                vals.append(hit[np.arange(n), mp.argmax(1)])
            accs[name] = np.mean(vals, 0)
            boot = c['weights'] @ accs[name] / n
            cell[name] = {'accuracy': float(accs[name].mean()), 'ci95': ci(boot)}
        for x in rows:
            for y in ('WOT', 'L-e'):
                if x != y and y in accs:
                    d = c['weights'] @ (accs[x] - accs[y]) / n
                    cell[f'{x} - {y}'] = {'difference': float((accs[x] - accs[y]).mean()), 'ci95': ci(d)}
        out[f'day{int(T)}'] = cell
    return out


def r24(threads):
    """Robustness readings (a)-(h) of the main rows and WOT variants -> OUT/r24.json."""
    Dm = WF.D()
    cf = cfm()
    out = {'utc': WF.now()}
    rows = available_rows()
    main_rows = [r for r in ('L-e', 'D1-r1', 'D1-r2', 'D2-r1', 'WOT', 'T-D1-r1', 'T-D1-r2') if r in rows]
    with WF.limit_threads(threads):
        out['gate_variant_code_reproduces_WOT'] = wot_variant_gate()
        if not out['gate_variant_code_reproduces_WOT']['pass']:
            raise SystemExit(f'WOT variant gate failed: {out["gate_variant_code_reproduces_WOT"]}')
        out['a_wot_with_models_pool'] = wot_variant_rows({'WOT, models pool (test-clone descendants in the targets)': {'pools': 'models'}})
        out['b_uncalibrated'] = {}
        for T in ENDS:
            c = Dm.weinreb_context('first', T)
            out['b_uncalibrated'][f'day{int(T)}'] = {}
            for name in rows:
                per = [Dm.weinreb_calibrated(a, name, T, 'first') for _, a in per_seed_arrays(name)]
                s = np.mean([r['s_raw'] for r in per], 0)
                out['b_uncalibrated'][f'day{int(T)}'][name] = cf.paired_clone_test(c['g'] - s, c['weights'])
        out['c_resplits'] = resplit_scores(main_rows)
        out['d_joint_bootstrap'] = joint_bootstrap(main_rows)
        out['e_differentiated_only'] = differentiated_only(main_rows)
        out['f_dominant_accuracy'] = dominant_accuracy(main_rows)
        out['g_neu_mo'] = neumo_all(main_rows)
        mu = mean_prediction_coords()
        variants = {'WOT, every day-2 cell coupled': {'sources': 'all'}}
        if mu is not None:
            variants['WOT, round-0 mean prediction (L-e, day 4) as the source position (validation arrays of the WOT row)'] = {'source_coords': mu}
        out['h_and_supplements_wot_variants'] = wot_variant_rows(variants)
    out['prior_log_loss'] = {f'day{int(T)}': float(Dm.weinreb_context('first', T)['g'].mean()) for T in ENDS}
    out['holm'] = 'the Q1-Q4 family is Holm-corrected in results.json (readings.holm_p)'
    WF.write_json(WF.OUT / 'r24.json', out)
    log('r24 written')


def mean_prediction_coords():
    """(rows, mu): the round-0 model's zero-noise day-4 prediction of every exported test day-2 source, averaged over
    seeds, in raw coordinates (mu.npz test_t4 of the round-0 exports); None if an export is missing."""
    test_rows, _ = WF.fate_sources()
    mus = []
    for s in WF.SEEDS:
        d = WF.EXPORTS / f'L-e-s{s}'
        if not (d / 'mu.npz').exists():
            return None
        with np.load(d / 'mu.npz') as z:
            if not np.array_equal(z['test_rows'], test_rows):
                raise SystemExit('mu.npz test rows differ')
            mus.append(z['test_t4'])
    return test_rows, np.mean(mus, 0).astype(np.float64)


# ------------------------------------------------------------------------------------------------ r54: label-free calibration


def r54():
    """Label-free calibration: one temperature a per row (b = 0) fitted so that the mean calibrated prediction over the
    validation day-2 sources (no clone information) matches the composition of the annotated training-split cells at the
    endpoint (minimizing the KL divergence of the composition from the mean prediction); applied to the test sources."""
    from scipy.optimize import minimize_scalar
    Dm = WF.D()
    cf = cfm()
    meta = WF.metadata()
    t = meta['time'].astype(float).to_numpy()
    split = meta['split'].astype(str).to_numpy()
    names = meta['cell_type'].astype(str).to_numpy()
    out = {'utc': WF.now(), 'rule': r54.__doc__}
    rows = available_rows()
    for T in ENDS:
        c = Dm.weinreb_context('first', T)
        v = Dm.weinreb_val(T)
        m = np.isclose(t, T) & (split == 'train') & np.isin(names, cf.CELLTYPES)
        coarse = cf.FINE_TO_COARSE[np.array([cf.CELLTYPES.index(n) for n in names[m]])]
        comp = np.bincount(coarse, minlength=len(cf.CLASSES)) / m.sum()
        cell, scores = {}, {}
        for name in rows:
            ss, temps = [], []
            for _, a in per_seed_arrays(name):
                vp = cf.smooth_probs(a[f'val_t{int(T)}'], cf.K)
                tp = cf.smooth_probs(a[f'test_t{int(T)}'][c['sel']['src_index']], cf.K)

                def kl(temp, vp=vp):
                    s = temp * np.log(vp)
                    s -= s.max(1, keepdims=True)
                    p = np.exp(s)
                    p /= p.sum(1, keepdims=True)
                    mean = p.mean(0)
                    return float((comp * (np.log(comp) - np.log(mean))).sum())
                temp = minimize_scalar(kl, bounds=(0.01, 10.0), method='bounded').x
                s_ = temp * np.log(tp)
                s_ -= s_.max(1, keepdims=True)
                pt = np.exp(s_)
                pt /= pt.sum(1, keepdims=True)
                ss.append(c['per'](cf.cross_entropy(c['q'], pt)))
                temps.append(float(temp))
            scores[name] = np.mean(ss, 0)
            cell[name] = {**cf.paired_clone_test(c['g'] - scores[name], c['weights']), 'temperatures': temps}
        for x in rows:
            for y in ('WOT', 'L-e'):
                if x != y and y in scores:
                    cell[f'{x} - {y}'] = cf.paired_clone_test(scores[y] - scores[x], c['weights'])
        out[f'day{int(T)}'] = {'training_composition': comp.tolist(), 'rows': cell}
    WF.write_json(WF.OUT / 'r54.json', out)
    log('r54 written')


# ------------------------------------------------------------------------------------------------ r44: no day-4 cells


def r44():
    """Day-4 energy distance (own space, K = 8 population samples of the test day-2 cells against the 5,650-cell day-4
    cut) of the variants trained without day-4 cells next to the same arms trained with them."""
    out = {'utc': WF.now(), 'rows': {}}
    for space, arm, label in (('s2xa26', 'L-e', 'L-e-26 (no day 4)'), ('s2xa26', 'D1-26', 'D1-26 (no day 4)'),
                              ('s2xa', 'L-e', 'L-e (with day 4)'), ('s2xa', 'D1-r1', 'D1-r1 (with day 4)'),
                              ('s2xa', 'D1-r1-det', 'R2b (with day 4)'), ('s2xa', 'D1-r1-sink', 'R2c (with day 4)'),
                              ('s2xa', 'D1-r1-nocurl', 'R26 (with day 4)')):
        pj = WF.ROOT / space / 'out' / 'population.json'
        if not pj.exists():
            continue
        pop = WF.read_json(pj)['rows']
        vals = [pop.get(f'{arm}-s{s}') for s in WF.SEEDS]
        vals = [v for v in vals if v]
        if vals:
            e = np.array([v['own|4.0']['energy'] for v in vals])
            out['rows'][label] = {'space': space, 'energy_day4_mean': float(e.mean()),
                                  'energy_day4_sd': float(e.std(ddof=1)) if len(e) > 1 else None, 'n_seeds': int(len(e))}
    WF.write_json(WF.OUT / 'r44.json', out)
    log(f'r44: {json.dumps(WF.clean(out["rows"]))[:400]}')


# ------------------------------------------------------------------------------------------------ maturity


def maturity(threads):
    """Information gain and Neu / Mo correlation by maturity tercile.  Maturity = scanpy diffusion pseudotime over every
    day-2 cell (train-split z-scores, 15 neighbours, 15 diffusion components) from the root cell = the cell farthest
    from the day-6 training centroid inside the Leiden cluster (resolution 1) with the largest mean distance to that
    centroid (lineage free); test clones are split into terciles of their sources' mean pseudotime; bootstrap within
    each tercile."""
    import anndata as ad
    import scanpy as sc
    Dm = WF.D()
    cf = cfm()
    meta = WF.metadata()
    t = meta['time'].astype(float).to_numpy()
    split = meta['split'].astype(str).to_numpy()
    z = WF.rep_array()
    mu, sd = WF.standardization(z, split)
    zs = ((z - mu) / sd).astype(np.float32)
    day2 = np.where(np.isclose(t, 2.0))[0]
    with WF.limit_threads(threads):
        A = ad.AnnData(X=zs[day2])
        sc.pp.neighbors(A, n_neighbors=15, use_rep='X', random_state=0)
        sc.tl.leiden(A, resolution=1.0, random_state=0)
        sc.tl.diffmap(A, n_comps=15)
        c6 = zs[np.isclose(t, 6.0) & (split == 'train')].mean(0)
        dist = np.linalg.norm(zs[day2] - c6, axis=1)
        cl = A.obs['leiden'].astype(int).to_numpy()
        means = {k: float(dist[cl == k].mean()) for k in np.unique(cl)}
        root_cluster = max(means, key=means.get)
        members = np.where(cl == root_cluster)[0]
        A.uns['iroot'] = int(members[np.argmax(dist[members])])
        sc.tl.dpt(A)
    dpt = np.full(len(t), np.nan)
    dpt[day2] = A.obs['dpt_pseudotime'].to_numpy()
    out = {'utc': WF.now(), 'root_cluster': int(root_cluster), 'n_clusters': int(len(means)),
           'root_cluster_mean_distance': means[root_cluster], 'cells': int(len(day2)), 'terciles': {}}
    rows = [r for r in ('L-e', 'D1-r1', 'D1-r2', 'D2-r1', 'WOT', 'T-D1-r1', 'T-D1-r2') if r in available_rows()]
    with np.load(cf.OUT / 'evalset.npz') as ev:
        src_rows_all = ev['source_rows']
        neu_all = ev['clone_neu_fraction'][ev['source_clone']]
    for T in ENDS:
        c = Dm.weinreb_context('first', T)
        idx, pos, n = c['sel']['src_index'], c['pos'], c['n']
        d = dpt[src_rows_all[idx]]
        clone_d = np.bincount(pos, weights=d, minlength=n) / np.bincount(pos, minlength=n)
        order = np.argsort(clone_d, kind='stable')
        thirds = np.array_split(order, 3)
        scores = {}
        for name in rows:
            ss = [Dm.weinreb_calibrated(a, name, T, 'first')['s_cal'] for _, a in per_seed_arrays(name)]
            scores[name] = np.mean(ss, 0)
        cell = {}
        for k, members_ in zip(('early (low pseudotime)', 'middle', 'late (high pseudotime)'), thirds):
            members_ = np.sort(members_)
            w = cf.bootstrap_weights(len(members_))
            rec = {'n_clones': int(len(members_)), 'mean_pseudotime': float(clone_d[members_].mean())}
            for name in rows:
                rec[name] = cf.paired_clone_test(c['g'][members_] - scores[name][members_], w)
            for x, y in (('D1-r2', 'WOT'), ('D1-r1', 'WOT')):
                if x in scores and y in scores:
                    rec[f'{x} - {y}'] = cf.paired_clone_test(scores[y][members_] - scores[x][members_], w)
            if T == 6.0:
                srcm = np.isin(pos, members_)
                truth = neu_all[idx][srcm]
                fin = np.isfinite(truth)
                rr = {}
                for name in rows:
                    S = [neumo_scores(a)[idx][srcm][fin] for _, a in per_seed_arrays(name)]
                    rr[name] = float(np.mean([cf.weighted_pearson(s_, truth[fin], np.ones(fin.sum()))[0] for s_ in S]))
                rec['neu_mo_r'] = rr
            cell[k] = rec
        out['terciles'][f'day{int(T)}'] = cell
    WF.write_json(WF.OUT / 'r47-maturity.json', out)
    log('r47 maturity: ' + json.dumps(WF.clean({k: {n_: v[n_]['estimate'] for n_ in ('D1-r2 - WOT',) if n_ in v}
                                                 for k, v in out['terciles']['day6'].items()})))


# ------------------------------------------------------------------------------------------------ r50: exact learner (CPU)


def r50(seed, rounds, threads, halving=False):
    """Self-coupling with an exact learner: round 1 = the stored round-1 D1 table of the seed (Q from the round-0 model);
    at every later round the learner returns Q_i exactly for each training source, so the next kernel density is
    K_ij = sum_j' Q_i(j') exp(-|y_j' - y_j|^2 / (eps m0)) (m0 = median squared distance between target draws;
    halving: eps_r = eps / 2^(r-1)), followed by the same unbalanced Sinkhorn (growth masses, uniform targets) for
    2 -> 4 and for the day-4 draws' 4 -> 6 chain.  Test and validation sources are predicted by the mean of the Q
    rows of their 20 nearest training day-2 sources (train-split z-scores, uniform-kernel regression); calibrated
    information gain at days 6 and 4 per round."""
    import torch
    from sklearn.neighbors import NearestNeighbors
    torch.set_num_threads(threads)
    Dm = WF.D()
    mods = WF.M()
    diag, ef = mods['diag'], mods['ef']
    params = diag.PARAMETERS['wot']
    eps0 = float(params['epsilon'])
    ctx = diag.Context()
    g = ctx.growth()
    vctx = ef.val_context(ctx, ef.load_evalsets()[0])
    Xr = WF.rep_array().astype(np.float64)
    path = WF.TABLES / f'D1-r1-s{seed}.npz'
    with np.load(path) as z:
        src2, d4 = z['2_4__source_rows'], z['2_4__target_rows']
        d6 = z['2_6__target_rows']
        Q24 = torch.from_numpy(z['2_4__conditional'].astype(np.float64))
        pool4 = z['4_6__source_rows']
        pos = np.searchsorted(pool4, d4)
        Q46 = torch.from_numpy(z['4_6__conditional'][pos].astype(np.float64))     # the day-4 draws' rows of 4 -> 6
    if 'kept_rows' in WF.SPACE_CFG[WF.SPACE]:    # a training view's tables store view rows
        kept = np.load(WF.SPACE_CFG[WF.SPACE]['kept_rows'])
        src2, d4, d6, pool4 = kept[src2], kept[d4], kept[d6], kept[pool4]
    mu, sd = WF.standardization(WF.rep_array(), WF.metadata()['split'].astype(str).to_numpy())
    zs = ((WF.rep_array() - mu) / sd).astype(np.float32)
    nn = NearestNeighbors(n_neighbors=20).fit(zs[src2])
    nbr = {kind: nn.kneighbors(zs[c.test_rows], return_distance=False) for kind, c in (('test', ctx), ('val', vctx))}

    def gram(Y):
        d = torch.cdist(Y, Y) ** 2
        flat = d.flatten()
        idx = torch.randperm(flat.numel(), generator=torch.Generator().manual_seed(0))[:2_000_000]
        return d, float(flat[idx].median())
    D4, m4 = gram(torch.from_numpy(Xr[d4]))
    D6, m6 = gram(torch.from_numpy(Xr[d6]))
    a2 = torch.from_numpy(np.exp(2.0 * g[src2]) / np.exp(2.0 * g[src2]).sum())
    a4 = torch.from_numpy(np.exp(2.0 * g[d4]) / np.exp(2.0 * g[d4]).sum())
    b = torch.full((len(d4),), 1.0 / len(d4), dtype=torch.float64)
    onehot4 = torch.from_numpy(WF.P2.onehot6(ctx.coarse[d4]))
    onehot6 = torch.from_numpy(WF.P2.onehot6(ctx.coarse[d6]))
    out = {'utc': WF.now(), 'seed': seed, 'halving': halving, 'rounds': {}, 'm0': {'day4': m4, 'day6': m6}}
    chain = None
    for r in range(1, rounds + 1):
        started = time.time()
        if r > 1:
            eps = eps0 / (2 ** (r - 1)) if halving else eps0
            K24 = Q24 @ torch.exp(-D4 / (eps * m4))
            pi, _ = WF.sinkhorn_kernel(a2, b, torch.log(K24), {**params, 'epsilon': eps})
            Q24 = pi / pi.sum(1, keepdim=True)
            K46 = Q46 @ torch.exp(-D6 / (eps * m6))
            pi46, _ = WF.sinkhorn_kernel(a4, b, torch.log(K46), {**params, 'epsilon': eps})
            Q46 = pi46 / pi46.sum(1, keepdim=True)
            chain = pi46
            del K24, K46, pi
        # the chain's row masses carry the day-4 growth (as the WOT chain); round 1 uses the table's row-normalized rows
        P46 = chain if chain is not None else (a4[:, None] * Q46)
        arrays = {}
        for kind, c in (('test', ctx), ('val', vctx)):
            q24 = torch.stack([Q24[torch.from_numpy(nb)].mean(0) for nb in nbr[kind]])
            f4 = (q24 @ onehot4).numpy()
            f6 = (q24 @ P46 @ onehot6).numpy()
            f6 = f6 / f6.sum(1, keepdims=True)
            arrays[f'{kind}_t4'], arrays[f'{kind}_t6'] = f4[c.source_pos], f6[c.source_pos]
        ent = -(Q24 * torch.log(torch.where(Q24 > 0, Q24, torch.ones_like(Q24)))).sum(1)
        rec = {'eps': eps0 / (2 ** (r - 1)) if (halving and r > 1) else eps0,
               'effective_targets_median': float(torch.median(ent.exp())), 'seconds': round(time.time() - started, 1)}
        for T in ENDS:
            rr = Dm.weinreb_calibrated(arrays, f'r50-{r}', T, 'first')
            rec[f'day{int(T)}'] = {'cal': rr['cal']['estimate'], 'cal_ci95': rr['cal']['ci95'], 'uncal': rr['uncal']['estimate']}
        out['rounds'][str(r)] = rec
        log(f'r50 seed {seed} round {r}: day 6 {rec["day6"]["cal"]:+.4f}, effective targets {rec["effective_targets_median"]:.0f}')
        WF.write_json(WF.OUT / f'r50-s{seed}{"-halving" if halving else ""}.json', out)


# ------------------------------------------------------------------------------------------------ teacher grid (GPU)

GRID = {   # name: (source model, eps factor, (lambda1, lambda2), K, growth scale); eps factor = (h factor)^2
    'base (= T-D1-r1)': ('L-e', 1.0, (1.0, 50.0), 64, 1.0),
    'h x 0.5': ('L-e', 0.25, (1.0, 50.0), 64, 1.0),
    'h x 2': ('L-e', 4.0, (1.0, 50.0), 64, 1.0),
    'h / 8 (R61)': ('L-e', 1.0 / 64, (1.0, 50.0), 64, 1.0),
    'lambda1 5': ('L-e', 1.0, (5.0, 50.0), 64, 1.0),
    'lambda1 20': ('L-e', 1.0, (20.0, 50.0), 64, 1.0),
    'lambda1 80': ('L-e', 1.0, (80.0, 50.0), 64, 1.0),
    'lambda2 100': ('L-e', 1.0, (1.0, 100.0), 64, 1.0),
    'lambda2 1000': ('L-e', 1.0, (1.0, 1000.0), 64, 1.0),
    'lambda2 10000': ('L-e', 1.0, (1.0, 10000.0), 64, 1.0),
    'K 16': ('L-e', 1.0, (1.0, 50.0), 16, 1.0),
    'K 256 (R61)': ('L-e', 1.0, (1.0, 50.0), 256, 1.0),
    'growth x 0.5 (R40)': ('L-e', 1.0, (1.0, 50.0), 64, 0.5),
    'growth x 2 (R40)': ('L-e', 1.0, (1.0, 50.0), 64, 2.0),
    'halving round 1: h^2 / 2 (R36)': ('L-e', 0.5, (1.0, 50.0), 64, 1.0),
    'round 2 base (= T-D1-r2)': ('D1-r1', 1.0, (1.0, 50.0), 64, 1.0),
    'halving round 2: h^2 / 4 (R36)': ('D1-r1', 0.25, (1.0, 50.0), 64, 1.0),
}


def teacher_grid(seed, smoke=False, run_dirs=None, ref_teachers=None, out_dir=None, skip_lost_mass=False):
    """GPU: the teacher rows (projection only, no student) of every GRID setting from the existing round-0 model or
    round-1 model of the seed: test and validation day-2 sources over the 12,000 day-4 draws, chained through the
    day-4 draws' day-6 plan of the same setting; scored at days 6 and 4 (calibration on the setting's validation
    rows).  Predictions reuse the tables' seeds (PRED_SEED + 1000 round + 10 seed + step; K = 16 = the first 16 of
    the 64 samples; K = 256 drawn with step 100), so the base rows must equal the stored teacher rows.  Optional:
    run_dirs = {model name: run dir} replaces a source model, ref_teachers = {teacher row: reader(name, seed)} the
    stored rows its base row is checked against, out_dir the output directory, and skip_lost_mass records a setting
    whose coupling loses a row's mass even with the stabilized solver as not computable and goes on; unset, nothing
    changes."""
    import torch
    from cellworldmodel.evaluation.prediction import ScaledNoiseGenerator
    device = WF.cuda_device() if smoke else WF.gpu_checks()
    WF.addendum_bound()
    C = importlib.import_module('experiments.self_coupling.celltag_multi')
    C.WF = WF
    Dm = WF.D()
    mods = WF.M()
    diag, ef = mods['diag'], mods['ef']
    params0 = diag.PARAMETERS['wot']
    ctx = diag.Context()
    g = ctx.growth()
    vctx = ef.val_context(ctx, ef.load_evalsets()[0])
    coarse = ctx.coarse
    Xr = WF.rep_array()
    meta = WF.metadata()
    t = meta['time'].astype(float).to_numpy()
    split = meta['split'].astype(str).to_numpy()
    keep = WF.pool_keep(len(t))      # every row, or a view's kept rows
    pool4 = np.where(np.isclose(t, 4.0) & (split == 'train') & keep)[0]
    pool6 = np.where(np.isclose(t, 6.0) & (split == 'train') & keep)[0]
    d4 = np.sort(np.random.default_rng(WF.WOT_DRAW_SEEDS[0]).choice(pool4, WF.WOT_DRAWS, replace=False))
    d6 = np.sort(np.random.default_rng(WF.WOT_DRAW_SEEDS[1]).choice(pool6, WF.WOT_DRAWS, replace=False))
    test_rows_, val_rows_ = ctx.test_rows, vctx.test_rows
    if smoke:                                                 # CPU plumbing check: few sources and targets, no gates
        d4, d6 = d4[:200], d6[:200]
        pool4 = np.unique(np.concatenate([d4, pool4[:100]]))
        ctx.test_rows, vctx.test_rows = ctx.test_rows[:40], vctx.test_rows[:40]
        ctx.source_pos = np.arange(len(ctx.test_rows))
        vctx.source_pos = np.arange(len(vctx.test_rows))
    pos_d4 = np.searchsorted(pool4, d4)
    ET = WF.evaluator()
    T_ = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float64)).to(device)      # noqa: E731
    Y4, Y6 = T_(Xr[d4]), T_(Xr[d6])
    preds = {}
    for model_name, round_ in (('L-e', 1), ('D1-r1', 2)):
        run_dir = (run_dirs or {}).get(model_name) or WF.RUNS / model_name / f'seed{seed}'
        ckpt = ET.selected_checkpoint(run_dir)
        model, _ = ET.load_our_model(run_dir, Xr.shape[1], device, checkpoint_path=ckpt)
        wrapped = ScaledNoiseGenerator(model, 1.0, source_chunk=WF.SOURCE_CHUNK).eval()
        base = WF.PRED_SEED + 1000 * round_ + 10 * seed
        p = {'val24': ET.predict(wrapped, Xr[vctx.test_rows], 2.0, 64, device, base + 3),
             'test24': ET.predict(wrapped, Xr[ctx.test_rows], 2.0, 64, device, base + 4)}
        p46 = ET.predict(wrapped, Xr[pool4], 2.0, 64, device, base + 2)
        p['chain46'] = p46.reshape(len(pool4), 64, -1)[pos_d4].reshape(-1, Xr.shape[1])
        del p46
        if model_name == 'L-e':
            p['val24_256'] = ET.predict(wrapped, Xr[vctx.test_rows], 2.0, 256, device, base + 103)
            # (smoke: the same calls on the reduced sets)
            p['test24_256'] = ET.predict(wrapped, Xr[ctx.test_rows], 2.0, 256, device, base + 104)
            p['chain46_256'] = ET.predict(wrapped, Xr[d4], 2.0, 256, device, base + 102)
        preds[model_name] = p
        del model, wrapped
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    def samples(model_name, key, k):
        p = preds[model_name]
        if k == 256:
            return p[f'{key}_256'], 256
        arr = p[key].reshape(-1, 64, Xr.shape[1])[:, :k].reshape(-1, Xr.shape[1])
        return arr, k
    onehot4, onehot6 = T_(WF.P2.onehot6(coarse[d4])), T_(WF.P2.onehot6(coarse[d6]))
    out = {'utc': WF.now(), 'seed': seed, 'settings': {}, 'environment': WF.env()}
    arrays_all = {}
    grid = {k_: v for k_, v in GRID.items() if not smoke or k_ in ('base (= T-D1-r1)', 'h / 8 (R61)', 'K 256 (R61)',
                                                                   'round 2 base (= T-D1-r2)')}
    for name, (model_name, ef_, lam, k, gs) in grid.items():
        try:
            started = time.time()
            params = {**params0, 'lambda1': lam[0], 'lambda2': lam[1]}
            eps = float(params0['epsilon']) * ef_
            gg = g * gs

            def masses(rows):
                a = np.exp(2.0 * gg[rows])
                return torch.from_numpy(a / a.sum()).to(device)
            bunif = torch.full((len(d4),), 1.0 / len(d4), dtype=torch.float64, device=device)
            s46, kk = samples(model_name, 'chain46', k)
            K46, _ = C.kernel_d1(T_(s46), kk, Y6, eps)
            chain, inf46 = C.sinkhorn_c(masses(d4), bunif, K46, params)
            del K46
            arrays, steps = {}, {'chain': {kk_: inf46.get(kk_) for kk_ in ('method', 'iterations_logged', 'mass')}}
            for kind, c_, key in (('val', vctx, 'val24'), ('test', ctx, 'test24')):
                s24, kk = samples(model_name, key, k)
                K24, _ = C.kernel_d1(T_(s24), kk, Y4, eps)
                pi, inf = C.sinkhorn_c(masses(c_.test_rows), bunif, K24, params)
                del K24
                c24 = WF.rownorm(pi)
                del pi
                f4 = (c24 @ onehot4).cpu().numpy()
                f6 = (c24 @ chain @ onehot6).cpu().numpy()
                f6 = f6 / f6.sum(1, keepdims=True)
                arrays[f'{kind}_t4'], arrays[f'{kind}_t6'] = f4[c_.source_pos], f6[c_.source_pos]
                steps[kind] = {kk_: inf.get(kk_) for kk_ in ('method', 'iterations_logged', 'mass')}
                del c24
            del chain
            if device.type == 'cuda':
                torch.cuda.empty_cache()
            rec = {'model': model_name, 'eps': eps, 'lambda': list(lam), 'K': k, 'growth_scale': gs, 'steps': steps,
                   'seconds': round(time.time() - started, 1)}
            if not smoke:
                for T in ENDS:
                    r = Dm.weinreb_calibrated(arrays, name, T, 'first')
                    rec[f'day{int(T)}'] = {'cal': r['cal']['estimate'], 'uncal': r['uncal']['estimate']}
            else:
                rec['day6'] = {'cal': float('nan')}
            out['settings'][name] = rec
            arrays_all[name] = arrays
            log(f'teacher grid seed {seed} {name}: day 6 {rec["day6"]["cal"]:+.4f} ({rec["seconds"]}s)')
        except SystemExit as e:                       # skip_lost_mass: a setting the solver cannot couple is recorded
            if not skip_lost_mass or 'lost all mass' not in str(e):
                raise
            out['settings'][name] = {'model': model_name, 'eps': float(params0['epsilon']) * ef_, 'lambda': list(lam), 'K': k,
                                     'growth_scale': gs, 'failed': str(e)}
            log(f'teacher grid seed {seed} {name}: not computable ({e})')
    if smoke:
        log(f'teacher grid smoke done: {sorted(out["settings"])}')
        return
    for name, stored in (('base (= T-D1-r1)', 'T-D1-r1'), ('round 2 base (= T-D1-r2)', 'T-D1-r2')):
        ref = (ref_teachers or {}).get(stored, WF.teacher_arrays)(stored, seed)
        out.setdefault('gates', {})[name] = max(float(np.abs(arrays_all[name][k] - ref[k]).max()) for k in ref
                                                if not np.isnan(ref[k]).any())
    target = Path(out_dir or WF.OUT / 'teacher-grid') / f'grid-s{seed}.npz'
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez(target, **{f'{i}|{k}': v for i, (name, arrays) in enumerate(arrays_all.items()) for k, v in arrays.items()})
    out['arrays'] = {'file': str(target), 'sha256': WF.sha(target), 'order': list(arrays_all)}
    WF.write_json(target.with_suffix('.json'), out)
    log(f'teacher grid seed {seed} done; gates {out["gates"]}')


def main(wf, argv):
    """Command line of the diagnostics, called as main(core_instance, argv) with the core instance whose workspace
    holds the runs."""
    global WF
    WF = wf
    ap = argparse.ArgumentParser(prog='diagnostics')
    sub = ap.add_subparsers(dest='stage', required=True)
    for name in ('r61', 'r54', 'r44'):
        sub.add_parser(name)
    for name in ('r47', 'r40', 'r24'):
        p = sub.add_parser(name)
        p.add_argument('--threads', type=int, default=4)
    p = sub.add_parser('teacher-grid')
    p.add_argument('--seed', type=int, choices=WF.SEEDS, required=True)
    p.add_argument('--smoke', action='store_true')
    p = sub.add_parser('r47-maturity')
    p.add_argument('--threads', type=int, default=4)
    p = sub.add_parser('r50')
    p.add_argument('--seed', type=int, choices=WF.SEEDS, required=True)
    p.add_argument('--rounds', type=int, default=10)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--halving', action='store_true')
    args = ap.parse_args(argv)
    {'r61': r61, 'r54': r54, 'r44': r44, 'r47': lambda: r47(args.threads), 'r40': lambda: r40(args.threads),
     'r24': lambda: r24(args.threads),
     'teacher-grid': lambda: teacher_grid(args.seed, args.smoke),
     'r50': lambda: r50(args.seed, args.rounds, args.threads, args.halving),
     'r47-maturity': lambda: maturity(args.threads)}[args.stage]()
