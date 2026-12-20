#!/usr/bin/env python3
"""Scorers of the per-cell fate pipeline (experiments.fate.pipeline sets D to itself and calls these from its stages
score, population, c-score, enc-score, grid-score and the figure computations).  Nothing here re-implements a metric:
the per-row scores are the per-cell scoring's permutation, Neu vs Mo and decomposition code
(experiments.fate.per_cell_scoring) on the self-coupling core's calibrated rows, generalised to every row of the
pipeline, and the population column is the population scorer of experiments.analyses.figure_numbers on the full
shared-space directory.

Rows (LARRY, day 6 primary, day 4 secondary): the self-coupled chain under the core's arm names (rounds 0, 1 and 2,
the permuted-table controls, nearest-cell attachment and the other ablations; LABEL below gives
the display name of each), the pretrained-start chains, the teacher rows, the snapshot baselines and scDiffEq, WOT
(default), CoSpar (default) and the lineage-supervised reference, each with the arrays test_t4,
test_t6, val_t4, val_t6 (class fractions of the 939 test and 342 validation sources).  A row is scored only when all
its seeds exist.  A three-seed comparison is called established when its 95% paired clone-bootstrap interval excludes 0
and all three per-seed differences have one sign; per-seed values are stored next to every interval.

Calibration (CalEval): the calibration units are recounted without the technical-duplicate partners of the test and
excluded-clone cells (experiments.states.technical_duplicates Eval on the calibration side only); the test side, i.e.
the test clones and their relatives, is the diagnostics' weinreb_context unchanged.
"""
from __future__ import annotations

import importlib
import json
import os
from pathlib import Path

import numpy as np

from experiments.common import paths
from experiments.common.io import ci

WF_S2XA = paths.work('self_coupling_core', 's2xa')
ASSIGN = paths.work('per_cell_scoring')
SEEDS = (0, 1, 2)
ENDS = (6.0, 4.0)
N_PERM = 1000
PERM_SEED = 20261009                               # the per-cell scoring's permutations (default_rng([PERM_SEED, T]))
_M = {}
D = None                                           # the driver module, set by the driver


def ro():
    """The self-coupling core in its own workspace and main LARRY space, read only (the scorer helpers; the per-cell
    scoring module imports the same module object)."""
    if 'wf' not in _M:
        saved = {k: os.environ.pop(k, None) for k in ('CWM_WOTFREE_ROOT',)}
        os.environ['CWM_WOTFREE_SPACE'] = 's2xa'
        try:
            _M['wf'] = importlib.import_module('experiments.self_coupling.core')
        finally:
            for k, v in saved.items():
                if v is not None:
                    os.environ[k] = v
        if Path(_M['wf'].ROOT) != paths.work('self_coupling_core') or _M['wf'].SPACE != 's2xa':
            raise SystemExit('the read-only self-coupling core must be its own workspace in its main space')
    return _M['wf']


def AV1():
    if 'av' not in _M:
        if 'ASSIGN_ROOT' in os.environ:
            raise SystemExit('ASSIGN_ROOT must be unset')
        ro()
        _M['av'] = importlib.import_module('experiments.fate.per_cell_scoring')
    return _M['av']


def FP1():
    if 'fp' not in _M:
        if 'FIGPREP_ROOT' in os.environ:
            raise SystemExit('FIGPREP_ROOT must be unset')
        ro()
        _M['fp'] = importlib.import_module('experiments.analyses.figure_numbers')
    return _M['fp']


def cf():
    return ro().M()['cf']


def DB():
    """The technical-duplicate module (its Eval: the fate protocol recounted after dropping cells); imported after the
    per-cell scoring module."""
    if 'db' not in _M:
        AV1()
        _M['db'] = importlib.import_module('experiments.states.technical_duplicates')
    return _M['db']


class CalEval:
    """Calibration units without the partner cells (the technical-duplicate module's Eval(drop) on the calibration side
    only: relatives recounted, partner calibration sources removed, units below m = 2 or without a source removed, the
    calibration-side reference rows without partners); the test side is the diagnostics' weinreb_context unchanged.
    drop=None reproduces the diagnostics' weinreb_calibrated / weinreb_constant."""

    def __init__(self, drop):
        db = DB()
        self.E = db.Eval(drop if drop is not None else np.zeros(len(db.bench_metadata()), dtype=bool))
        self.n_dropped = int(0 if drop is None else drop.sum())
        self.Dm = ro().D()
        self._c = {}

    def ctx(self, T):
        if T not in self._c:
            self._c[T] = (self.Dm.weinreb_context('first', T), self.E.context(T))
        return self._c[T]

    def calibrated(self, arrays, name, T):
        c_f, E = cf(), ro().M()['ef']
        c, cv = self.ctx(T)
        tag = f't{int(T)}'
        vphat = E.smooth(arrays[f'val_{tag}'][cv['vsrc_index']])
        tb = E.tb_fit(np.log(vphat), cv['vq'], cv['vw'], cv['vprior_hat'][0])
        tphat = c_f.smooth_probs(arrays[f'test_{tag}'][c['sel']['src_index']], c_f.K)
        pc = E.tb_apply(tphat, tb)
        return {'tb': tb, 'phat': tphat, 'pcal': pc, 's_cal': c['per'](c_f.cross_entropy(c['q'], pc)),
                's_raw': c['per'](c_f.cross_entropy(c['q'], tphat))}

    def constant(self, T):
        c_f, E = cf(), ro().M()['ef']
        c, cv = self.ctx(T)
        ctb = E.tb_fit(np.log(cv['vprior_hat']), cv['vq'], cv['vw'], cv['vprior_hat'][0])
        s = c['per'](c_f.cross_entropy(c['q'], E.tb_apply(c['prior_hat'], ctb)))
        return {'tb': ctb, 's': s, 'ig': c_f.paired_clone_test(c['g'] - s, c['weights']),
                'calibration_units': int(cv['vn']), 'calibration_sources': int(cv['n_val_sources'])}


def ci_nan(boot):
    b = np.asarray(boot, dtype=float)
    ok = np.isfinite(b)
    return (ci(b[ok]) if ok.any() else [float('nan'), float('nan')]), int((~ok).sum())


# ------------------------------------------------------------------------------------------------ rows

CHAIN = ('L-e', 'D1-r1', 'D1-r2', 'D1-r2-perm', 'D1-r1-perm', 'D2-r1', 'D2-r1-perm', 'D1-r1-det', 'D1-r1-sink',
         'D1-r1-nocurl', 'L-e-det')
TEACHERS = ('T-D1-r1', 'T-D1-r2')
BASELINES = ('OT-CFM', 'PRESCIENT', 'PI-SDE', 'scDiffEq')
FIXED = ('WOT', 'CoSpar-SPD', 'R11')
LABEL = {'L-e': 'round 0', 'D1-r1': 'round 1', 'D1-r2': 'round 2', 'D1-r2-perm': 'permuted table (round-2 tables)',
         'D1-r1-perm': 'permuted table (round-1 tables)', 'D2-r1': 'nearest-cell attachment',
         'D2-r1-perm': 'nearest-cell attachment, permuted', 'D1-r1-det': 'deterministic landscape',
         'D1-r1-sink': 'Sinkhorn divergence', 'D1-r1-nocurl': 'potential only',
         'L-e-det': 'deterministic landscape, population objective', 'L-e-26': 'round 0 without day 4',
         'D1-26': 'round 1 without day 4 (direct 2 -> 6 tables)', 'L-e-s1': 'round 0, reconstruction encoder (s1xe)',
         'D1-r1-s1': 'round 1, reconstruction encoder (s1xe)', 'WOT (s1xe)': 'WOT (default) in the s1xe coordinates',
         'T-D1-r1': 'teacher of round 1',
         'T-D1-r2': 'teacher of round 2', 'OT-CFM': 'OT-CFM', 'PRESCIENT': 'PRESCIENT', 'PI-SDE': 'PI-SDE',
         'scDiffEq': 'scDiffEq', 'WOT': 'WOT (default)', 'CoSpar-SPD': 'CoSpar (default)',
         'R11': 'lineage-supervised',
         'D1-r2 (old scorer)': 'round 2, old scorer (reference set and calibration units with duplicates)',
         'WOT (old scorer)': 'WOT (default), old scorer (calibration units with duplicates)',
         'PT-r0': 'round 0 from the pretrained weights', 'PT-r1': 'round 1 from the pretrained weights',
         'PT-r2': 'round 2 from the pretrained weights'}
BL_FILE = {'OT-CFM': 'otcfm', 'PRESCIENT': 'prescient', 'PI-SDE': 'pisde'}
LAM_BASE = ('D1-r1', 'D1-r2', 'D1-r2-perm', 'D1-r1-perm', 'D1-r1-det', 'D2-r1', 'D2-r1-perm', 'D1-r1-sink', 'D1-r1-nocurl')


def lam_of(name):
    """(base row, lambda) of a row at another lambda (the row name with the suffix -L<lambda>, e.g. lambda 3 -> 3.0);
    None for every other row."""
    for tag in D.LAM_TAGS:
        if name.endswith(f'-{tag}') and (name in D.LAM_ARMS or name == f'T-D1-r2-{tag}'):
            return name[:-len(tag) - 1], float(tag[1:])
    return None


def star():
    """row -> the same row at the selected lambda, which the main table, the figures and the readings use (the
    self-coupling arms and the round-2 teacher follow lam-choice.json); a
    row whose lambda* is 1 is not in the map."""
    out = {}
    v = D.lam_star()
    if v != 1.0:
        tag = D.lam_tag(v)
        out.update({a: f'{a}-{tag}' for a in LAM_BASE})
        out['T-D1-r2'] = f'T-D1-r2-{tag}'
    return out


def row_label(name, st=None):
    """LABEL with the lambda written out where it matters: a row at another lambda gets 'lambda = v' (and '*' when v is
    the selected one); a lambda-1 row whose selected lambda is not 1 gets 'lambda = 1'."""
    st = star() if st is None else st
    lo = lam_of(name)
    if lo:
        base, v = lo
        return f'{LABEL.get(base, base)}, lambda = {v:g}{" (selected)" if st.get(base) == name else ""}'
    return f'{LABEL.get(name, name)}, lambda = 1' if name in st else LABEL.get(name, name)


def keys4(z):
    return {k: np.asarray(z[k]) for k in ('test_t4', 'test_t6', 'val_t4', 'val_t6')}


def available_rows(prefixes=()):
    """name -> [(seed, arrays)] of every row of the pipeline whose seeds all exist (a fixed row: [(None, arrays)])."""
    m = D.CH('s2xeX')
    out = {}
    for name in CHAIN:
        if all((m.LABELS / f'{name}-s{s}.npz').exists() for s in SEEDS):
            for s in SEEDS:
                p = m.LABELS / f'{name}-s{s}.npz'
                if D.sha(p) != D.read_json(p.with_suffix('.json'))['labels_sha256']:
                    raise SystemExit(f'{p} changed')
            out[name] = [(s, m.row_arrays(name, s)) for s in SEEDS]
    for tag, (_, d, _) in D.SIDE.items():                   # ablation chains: no day 4, the reconstruction encoder
        if not (D.FATE / d / 'labels').exists():
            continue
        ms = D.SIDE_CH(tag)
        for name, (t, real) in D.SIDE_ARMS.items():
            if t == tag and all((ms.LABELS / f'{real}-s{s}.npz').exists() for s in SEEDS):
                out[name] = [(s, ms.row_arrays(real, s)) for s in SEEDS]
    if (D.FATE / 'W1' / 'out' / 'wot.json').exists():        # the reconstruction encoder's WOT reference (view pools)
        out['WOT (s1xe)'] = [(None, D.SIDE_CH('s1').fixed_arrays('WOT'))]
    for tag in D.LAM_TAGS:                                   # the chains at the other lambdas
        if not (D.FATE / 'W' / 'lam' / tag / 'labels').exists():
            continue
        ml = D.LAM(tag)
        for name, (t, real) in D.LAM_ARMS.items():
            if t == tag and all((ml.LABELS / f'{real}-s{s}.npz').exists() for s in SEEDS):
                for s in SEEDS:
                    p = ml.LABELS / f'{real}-s{s}.npz'
                    if D.sha(p) != D.read_json(p.with_suffix('.json'))['labels_sha256']:
                        raise SystemExit(f'{p} changed')
                out[name] = [(s, ml.row_arrays(real, s)) for s in SEEDS]
        if all((ml.TEACHERS / f'D1-r2-s{s}.npz').exists() for s in SEEDS):
            out[f'T-D1-r2-{tag}'] = [(s, ml.teacher_arrays('T-D1-r2', s)) for s in SEEDS]
    for prefix in prefixes:
        pm = D.PT(prefix)
        for k in ('r0', 'r1', 'r2'):
            name = f'{prefix}-{k}'
            if all((pm.LABELS / f'{name}-s{s}.npz').exists() for s in SEEDS):
                out[name] = [(s, pm.row_arrays(name, s)) for s in SEEDS]
    for name in TEACHERS:
        design, round_ = name[2:].split('-r')
        if all((m.TEACHERS / f'{design}-r{round_}-s{s}.npz').exists() for s in SEEDS):
            out[name] = [(s, m.teacher_arrays(name, s)) for s in SEEDS]
    for name, f in BL_FILE.items():
        paths = [D.BL / 'fate' / f'{f}-s{s}-fate.npz' for s in SEEDS]
        if all(p.exists() for p in paths):
            rows = []
            for s, p in zip(SEEDS, paths):
                if D.sha(p) != D.read_json(p.with_suffix('.json'))['fate_npz_sha256']:
                    raise SystemExit(f'{p} changed')
                with np.load(p) as z:
                    rows.append((s, keys4(z)))
            out[name] = rows
    sd = D.BL / 'scdiffeq' / 'fate'
    if all((sd / f'best-s{s}-fate.npz').exists() for s in SEEDS):
        out['scDiffEq'] = [(s, keys4(np.load(sd / f'best-s{s}-fate.npz'))) for s in SEEDS]
    if (m.OUT / 'wot.json').exists():
        out['WOT'] = [(None, m.fixed_arrays('WOT'))]
        out['WOT (old scorer)'] = out['WOT']
    old = D.FATE / 'W' / 'labels-oldscorer'
    if all((old / f'D1-r2-s{s}.npz').exists() for s in SEEDS):
        out['D1-r2 (old scorer)'] = [(s, {k: m.P2.counts6(m.labels_npz(old / f'D1-r2-s{s}.npz')[k], m.K) / m.K
                                          for k in ('test_t4', 'test_t6', 'val_t4', 'val_t6')}) for s in SEEDS]
    for name in ('CoSpar-SPD',):
        p = D.FATE / 'cospar' / 'out' / f'{name}.npz'
        if p.exists():
            out[name] = [(None, keys4(np.load(p)))]
    p = D.BL / 'fate' / 'r11-fate.npz'
    if p.exists():
        out['R11'] = [(None, keys4(np.load(p)))]
    return out


# ------------------------------------------------------------------------------------------------ the scorer


def score_rows(rows, pairs, n_boot_dsc=None, other_pairs=None, cal=None, old_rows=()):
    """The per-row scorer: per row calibrated / uncalibrated IG (pooled and per seed), assignment value (pooled and per
    seed), resolution, day-6 Neu vs Mo AUROC and r; paired differences X - Y with per-seed values and the three-seed rule
    (calibrated IG; assignment value, resolution, AUROC and r for other_pairs, default every pair)."""
    A = AV1()
    c_f = cf()
    E = ro().M()['ef']
    Dm = ro().D()
    n_boot_dsc = n_boot_dsc or E.N_BOOT_DECOMP
    other_pairs = pairs if other_pairs is None else other_pairs
    st = star()
    out = {'rows_scored': list(rows), 'n_permutations': N_PERM, 'endpoints': {}}
    for T in ENDS:
        tag, day = f't{int(T)}', f'day{int(T)}'
        c = Dm.weinreb_context('first', T)
        q, g, per, n, W, sel = c['q'], c['g'], c['per'], c['n'], c['weights'], c['sel']
        def calib(name, a):
            if cal is None or name in old_rows:                      # the old protocol: the diagnostics' weinreb_calibrated
                return Dm.weinreb_calibrated(a, name.split(' (')[0], T, 'first')
            return cal.calibrated(a, name, T)
        scd = {name: [(s, calib(name, a), a) for s, a in r] for name, r in rows.items()}
        res = {name: {'label': row_label(name, st), 'seeds': [s for s, _, _ in scd[name]]} for name in scd}
        scal = {name: {s: rr['s_cal'] for s, rr, _ in r} for name, r in scd.items()}
        sraw = {name: {s: rr['s_raw'] for s, rr, _ in r} for name, r in scd.items()}
        smean = {name: np.mean(list(v.values()), 0) for name, v in scal.items()}
        rmean = {name: np.mean(list(v.values()), 0) for name, v in sraw.items()}
        for name in scd:
            res[name]['calibrated_ig'] = c_f.paired_clone_test(g - smean[name], W)
            res[name]['uncalibrated_ig'] = c_f.paired_clone_test(g - rmean[name], W)
            res[name]['per_seed_ig'] = {str(s): float((g - v).mean()) for s, v in scal[name].items()}
            res[name]['tb'] = [rr['tb'] for _, rr, _ in scd[name]]
        const = Dm.weinreb_constant(T, 'first') if cal is None else cal.constant(T)
        res['prior'] = {'label': 'population prior, calibrated', 'calibrated_ig': const['ig'],
                        **({k: const[k] for k in ('calibration_units', 'calibration_sources')} if cal is not None else {})}
        if cal is not None and old_rows:
            res['prior (old scorer)'] = {'label': 'population prior, calibrated on the units with duplicates',
                                         'calibrated_ig': Dm.weinreb_constant(T, 'first')['ig']}
        rng = np.random.default_rng([PERM_SEED, int(T)])
        perms = [rng.permutation(len(q)) for _ in range(N_PERM)]
        dmean, dseed = {}, {}
        for name in scd:
            av, d = A.perm_detail(q, [rr['pcal'] for _, rr, _ in scd[name]], g, per, perms)
            av['interval'] = c_f.paired_clone_test(d, W)
            dmean[name], dseed[name] = d, {}
            for s, rr, _ in scd[name]:
                avs, ds = A.perm_detail(q, [rr['pcal']], g, per, perms)
                dseed[name][s] = ds
                av.setdefault('per_seed', {})[str(s)] = avs['assignment_value']
            res[name]['assignment'] = av
        K_ = c_f.K
        prior_p = (c['prior_hat'] * (K_ + c_f.PSEUDO * c['prior_hat'].shape[1]) - c_f.PSEUDO) / K_
        dec = {}
        for name in scd:
            items = [{'phat': rr['phat'], 'p': a[f'test_{tag}'][sel['src_index']]} for _, rr, a in scd[name]]
            dec[name] = A.decomposition_paired(items, sel, prior_p, n_boot_dsc)
            res[name]['dsc'] = {'estimate': dec[name]['log|dsc'][0], 'ci95': ci(dec[name]['log|dsc'][1]),
                                'mcb': dec[name]['log|mcb'][0], 'score': dec[name]['log|score'][0]}
        auc_boot = {}
        if T == 6.0:
            with np.load(c_f.OUT / 'evalset.npz') as ev:
                truth_all = ev['clone_neu_fraction'][ev['source_clone'][sel['src_index']]]
            fin = np.isfinite(truth_all)
            truth = truth_all[fin]
            label = (truth > 0.5).astype(int)
            bw = W[:, c['pos'][fin]]
            for name in scd:
                S = [A.neumo_scores(a['test_t6'])[sel['src_index']][fin] for _, _, a in scd[name]]
                r_seed = [float(c_f.weighted_pearson(x, truth, np.ones(len(x)))[0]) for x in S]
                a_seed = [c_f.auroc(label, x) for x in S]
                rb = np.mean([c_f.weighted_pearson(x, truth, bw) for x in S], 0)
                ab = np.mean([[c_f.auroc(label, x, bw[b]) for b in range(bw.shape[0])] for x in S], 0)
                auc_boot[name] = (rb, ab)
                r_ci, r_nan = ci_nan(rb)
                res[name]['neu_mo'] = {'auroc': float(np.mean(a_seed)), 'auroc_ci95': ci(ab), 'r': float(np.mean(r_seed)),
                                       'r_ci95': r_ci, 'r_undefined_resamples': r_nan, 'n_sources': int(fin.sum()),
                                       'per_seed_auroc': {str(s): v for (s, _, _), v in zip(scd[name], a_seed)},
                                       'per_seed_r': {str(s): v for (s, _, _), v in zip(scd[name], r_seed)}}
        comps = {}
        for X, Y in pairs:
            if X not in scd or Y not in scd:
                continue
            ps_pairs = A.pair_seeds(res[X]['seeds'], res[Y]['seeds'])
            multi = ps_pairs != [(None, None)]
            t = c_f.paired_clone_test(smean[Y] - smean[X], W)
            ps = [float((scal[Y][b] - scal[X][a]).mean()) for a, b in ps_pairs]
            tu = c_f.paired_clone_test(rmean[Y] - rmean[X], W)
            cell = {'calibrated_ig': {'difference': t['estimate'], 'ci95': t['ci95'], 'p': t['p'],
                                      'p_one_sided_greater': one_sided(t), 'per_seed': ps,
                                      'reading': A.reading(*t['ci95'], ps if multi else None)},
                    'uncalibrated_ig': {'difference': tu['estimate'], 'ci95': tu['ci95']}}
            if (X, Y) in other_pairs:
                ta = c_f.paired_clone_test(dmean[X] - dmean[Y], W)
                psa = [float((dseed[X][a] - dseed[Y][b]).mean()) for a, b in ps_pairs]
                cell['assignment_value'] = {'difference': ta['estimate'], 'ci95': ta['ci95'],
                                            'p_one_sided_greater': one_sided(ta), 'per_seed': psa,
                                            'reading': A.reading(*ta['ci95'], psa if multi else None)}
                dd = dec[X]['log|dsc'][1] - dec[Y]['log|dsc'][1]
                lo, hi = ci(dd)
                cell['dsc'] = {'difference': dec[X]['log|dsc'][0] - dec[Y]['log|dsc'][0], 'ci95': [lo, hi],
                               'reading': A.reading(lo, hi, None)}
                if T == 6.0:
                    for key, k in (('auroc', 1), ('r', 0)):
                        db = auc_boot[X][k] - auc_boot[Y][k]
                        (lo, hi), n_undef = ci_nan(db)
                        px, py = res[X]['neu_mo'][f'per_seed_{key}'], res[Y]['neu_mo'][f'per_seed_{key}']
                        psk = [float(px[str(a)] - py[str(b)]) for a, b in ps_pairs]
                        cell[key] = {'difference': res[X]['neu_mo'][key] - res[Y]['neu_mo'][key], 'ci95': [lo, hi],
                                     'undefined_resamples': n_undef, 'per_seed': psk,
                                     'reading': A.reading(lo, hi, psk if multi else None)}
            comps[f'{X} - {Y}'] = cell
        out['endpoints'][day] = {'n_clones': int(n), 'n_sources': int(len(q)), 'rows': res, 'comparisons': comps}
    return out


def one_sided(t):
    """One-sided p of 'difference > 0' from the bootstrap standard error (normal approximation, as the two-sided p of
    clone_fate_metrics.paired_clone_test); reported with the point estimate and the 95% interval."""
    c_f = cf()
    if t['se'] > 0:
        return float(c_f.normal_sf(t['estimate'] / t['se']))
    return 0.0 if t['estimate'] > 0 else 1.0


def holm(ps):
    """Holm-adjusted p values (a missing member counts as p = 1, the conservative choice)."""
    names = list(ps)
    order = sorted(names, key=lambda k: ps[k])
    m_, out, run = len(names), {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m_ - i) * ps[k]))
        out[k] = run
    return out


# the four pre-specified questions: round 2 against round 0 and against its permuted table; nearest-cell attachment
# against round 0 and against its permuted table
Q = {'Q1': ('D1-r2', 'L-e'), 'Q2': ('D1-r2', 'D1-r2-perm'), 'Q3': ('D2-r1', 'L-e'), 'Q4': ('D2-r1', 'D2-r1-perm')}


def weinreb_pairs(prefixes=()):
    p = list(Q.values())
    p += [('D1-r1', 'L-e'), ('D1-r2', 'D1-r1'), ('D1-r2', 'WOT'), ('D1-r1', 'WOT'),
          ('L-e', 'WOT'),
          ('D1-r1', 'T-D1-r1'), ('D1-r2', 'T-D1-r2'), ('PI-SDE', 'PRESCIENT')]
    for b in BASELINES + ('CoSpar-SPD', 'R11'):
        p += [('D1-r2', b), (b, 'WOT')]
    for a in ('D1-r1-perm', 'D2-r1', 'D1-r1-det', 'D1-r1-sink', 'D1-r1-nocurl', 'L-e'):
        p.append((a, 'D1-r1'))
    p += [('D1-r1-det', 'L-e'), ('D1-r1-perm', 'L-e'), ('D1-r2-perm', 'L-e')]
    p += [('L-e-det', 'L-e'), ('D1-r1-det', 'L-e-det')]                 # 2 x 2: landscape x objective
    p += [('D1-26', 'L-e-26'), ('L-e-26', 'L-e'), ('D1-26', 'D1-r1')]  # ablation: no day-4 population
    p += [('D1-r1-s1', 'L-e-s1'), ('D1-r1-s1', 'WOT (s1xe)'), ('L-e-s1', 'WOT (s1xe)'), ('D1-r1-s1', 'D1-r1'),
          ('WOT (s1xe)', 'WOT')]                                            # ablation: reconstruction encoder
    p += [('D1-r2 (old scorer)', 'WOT (old scorer)'), ('D1-r2', 'D1-r2 (old scorer)'), ('WOT', 'WOT (old scorer)')]
    for prefix in prefixes:
        for k, base in (('r0', 'L-e'), ('r1', 'D1-r1'), ('r2', 'D1-r2')):
            p += [(f'{prefix}-{k}', base), (f'{prefix}-{k}', 'WOT')]
        p += [(f'{prefix}-r1', f'{prefix}-r0'), (f'{prefix}-r2', f'{prefix}-r0')]
    st = star()
    if st:                         # every contrast again with the rows at lambda*, and lambda* - lambda 1
        p += [(st.get(x, x), st.get(y, y)) for x, y in p]
        p += [(v, k) for k, v in st.items()]
    return list(dict.fromkeys(p))


def readings(res):
    """The pre-specified readings that the scored rows allow (the four questions with Holm, round 2 against WOT and each
    published baseline), with the rows at lambda* (the primary readings); while a lambda* is not 1 the same readings with
    the lambda-1 rows are kept under '<day>, lambda 1' (reported as such, secondary)."""
    st = star()
    out = {}
    for day in ('day6', 'day4'):
        comps = res['endpoints'][day]['comparisons']
        for suffix, mp in [('', st)] + ([(', lambda 1', {})] if st else []):
            qs = {q: (mp.get(x, x), mp.get(y, y)) for q, (x, y) in Q.items()}
            ps = {q: comps[f'{x} - {y}']['calibrated_ig']['p'] if f'{x} - {y}' in comps else 1.0 for q, (x, y) in qs.items()}
            adj = holm(ps)
            for q, (x, y) in qs.items():
                c = comps.get(f'{x} - {y}')
                out[f'{q} ({day}{suffix})'] = ({'contrast': f'{x} - {y}', 'not_run': True, 'holm_p_member': 1.0} if c is None
                                               else {'contrast': f'{x} - {y}', **c['calibrated_ig'], 'holm_p': adj[q],
                                                     'verdict': ('established above' if c['calibrated_ig']['reading'] ==
                                                                 'above (established)' and adj[q] < 0.05 else
                                                                 c['calibrated_ig']['reading'])})
            r2 = mp.get('D1-r2', 'D1-r2')
            for y in ('WOT',) + BASELINES + ('CoSpar-SPD',):
                c = comps.get(f'{r2} - {y}')
                if c is not None:
                    out[f'round 2 - {y} ({day}{suffix})'] = {'contrast': f'{r2} - {y}', **c['calibrated_ig'],
                                                             'note': 'no equivalence claim' if y.startswith('WOT') else ''}
    return out


# ------------------------------------------------------------------------------------------------ population column


def population_clouds(prefixes=()):
    """(arm, seed) -> {target time: raw shared-space cloud} of every available row: the model's K = 8 population samples
    of the 5,650 test day-2 cells (pop8.npz; the main chain, the chains at the other lambdas, the pretrained-start chains
    of prefixes, the ablation chain in the view without day 4; the reconstruction encoder's rows live in its own
    coordinates and are left out), the snapshot baselines' one prediction per test day-2 cell (predictions.npz of the
    baseline module's code path), scDiffEq's population samples, and the finite-sample floor (the training view's
    training cells of the target time, one cloud cut three times)."""
    m = D.CH('s2xeX')
    ev = D.EV()
    ev.use('e')
    out = {}
    chains = [(m, {name: name for name in CHAIN})]
    chains += [(D.LAM(tag), {name: real for name, (t, real) in D.LAM_ARMS.items() if t == tag}) for tag in D.LAM_TAGS
               if (D.FATE / 'W' / 'lam' / tag / 'exports').exists()]
    chains += [(D.PT(prefix), {f'{prefix}-r{k}': f'{prefix}-r{k}' for k in (0, 1, 2)}) for prefix in prefixes]
    if (D.FATE / 'W26' / 'exports').exists():               # the view without day 4, same shared-space coordinates
        chains.append((D.SIDE_CH('26'), {name: real for name, (t, real) in D.SIDE_ARMS.items() if t == '26'}))
    for mc, names in chains:
        for name, real in names.items():
            paths = [mc.EXPORTS / f'{real}-s{s}' / 'pop8.npz' for s in SEEDS]
            if all(p.exists() for p in paths):
                for s, p in zip(SEEDS, paths):
                    rec = D.read_json(p.parent / 'summary.json')
                    if D.sha(p) != rec['sha256']['pop8']:
                        raise SystemExit(f'{p} changed after export')
                    with np.load(p) as z:
                        out[(name, s)] = {'source_rows': z['source_rows'], 4.0: z['4.0'].astype(np.float32),
                                          6.0: z['6.0'].astype(np.float32)}
    kinds = {'OT-CFM': ('otcfm-adj', 'predictions.npz'), 'PRESCIENT': ('prescient', 'evaluation/predictions.npz'),
             'PI-SDE': ('pisde', 'evaluation/predictions.npz')}
    for name, (kind, rel) in kinds.items():
        paths = [ev.P2.baseline_out('s2xe', kind, 'weinreb', s) / rel for s in SEEDS]
        if all(p.exists() for p in paths):
            for s, p in zip(SEEDS, paths):
                with np.load(p) as z:
                    out[(name, s)] = {4.0: z['4.0'].astype(np.float32), 6.0: z['6.0'].astype(np.float32)}
    sd = D.SD / 'runs'
    if all((sd / f'seed{s}' / 'samples-best.npz').exists() for s in SEEDS):
        for s in SEEDS:
            with np.load(sd / f'seed{s}' / 'samples-best.npz') as z:
                out[('scDiffEq', s)] = {'source_rows': z['pop_rows'], 4.0: z['pop_t4'].astype(np.float32),
                                        6.0: z['pop_t6'].astype(np.float32)}
    meta = m.metadata()
    t = meta['time'].astype(float).to_numpy()
    split = meta['split'].astype(str).to_numpy()
    keep = m.pool_keep(len(t))
    X = m.rep_array()
    floor = {T: X[np.where(np.isclose(t, T) & (split == 'train') & keep)[0]].astype(np.float32) for T in (4.0, 6.0)}
    for s in SEEDS:
        out[('finite-sample floor', s)] = floor
    return out


def population(prefixes=()):
    """The figure-numbers module's population scorer (the unified evaluator's rules) on the full shared-space directory:
    fixed test target pools (at most 20,000 cells per time, CRC32 rule), every cloud cut to the smallest size by its tag
    '<arm>|<seed>|<t>', train-split z-scores; energy distance, MMD^2, variance ratio per seed; mean +- s.d. over seeds;
    paired t intervals over seeds against round 0, round 1 (lambda 1 and lambda*) and PRESCIENT with that module's seed
    rule."""
    fp = FP1()
    full = D.VIEWS / 'W' / 'reps' / 'weinrebs2xe'
    ctx = fp.table1_context(full / 'representations.npz', full / 'metadata.tsv')
    ET = ctx['ET']
    clouds = population_clouds(prefixes)
    for (arm, s), c in clouds.items():
        if 'source_rows' in c and not np.array_equal(c['source_rows'], ctx['source_ids']):
            raise SystemExit(f'{arm} seed {s}: population sources differ from the scorer\'s')
    rows, n_cut = {}, {}
    for T in ctx['target_times']:
        target = ctx['targets'][T]
        n_cut[str(T)] = int(min([c[T].shape[0] for c in clouds.values()] + [target.shape[0]]))
        target_cut = ET.subsample(target, n_cut[str(T)], f'target|{T}')
        for (arm, s), c in clouds.items():
            cloud = ctx['std'](c[T])
            cut = ET.subsample(cloud, n_cut[str(T)], f'{arm}|{s}|{T}')
            mm = fp.pop_metrics(cut, target_cut, s)
            mm['n_pred_available'] = int(cloud.shape[0])
            rows[f'{arm}|{s}|{T}'] = mm
    arms = sorted({a for a, _ in clouds})
    summary = {}
    for a in arms:
        for T in ctx['target_times']:
            vals = {k: [rows[f'{a}|{s}|{T}'][k] for s in SEEDS] for k in ('energy', 'mmd', 'variance_ratio')}
            summary[f'{a}|{T}'] = {k: {'mean': float(np.mean(v)), 'sd': float(np.std(v, ddof=1)), 'per_seed': v}
                                   for k, v in vals.items()}
    pairs = {}
    st = star()
    for a in arms:
        for b in dict.fromkeys(('L-e', 'D1-r1', st.get('D1-r1', 'D1-r1'), 'PRESCIENT')):
            if a == b or f'{b}|6.0' not in summary:
                continue
            for T in ctx['target_times']:
                for k in ('energy', 'mmd'):
                    d = np.array(summary[f'{a}|{T}'][k]['per_seed']) - np.array(summary[f'{b}|{T}'][k]['per_seed'])
                    tt = fp.tint(d)
                    tt['reading'] = fp.seed_rule(tt)
                    pairs[f'{a} - {b}|{T}|{k}'] = tt
    return {'n_cut': n_cut, 'rows': rows, 'summary': summary, 'pairs': pairs,
            'scorer': 'the figure-numbers population scorer (unified evaluator rules) on ' + str(full)}


def population_gate():
    """Reproduction check of the population scorer: the same code on the figure-numbers module's earlier-space inputs
    (its T1_REP and arms) reproduces its stored t1 rows for three arms (round 0, OT-CFM, real cells) within that
    module's tolerances."""
    fp = FP1()
    ctx = fp.table1_context(fp.T1_REP / 'representations.npz', fp.T1_REP / 'metadata.tsv')
    ET = ctx['ET']
    ref = json.loads(paths.work('figure_numbers', 'out', 't1.json').read_text())
    arms = {**fp.T1_REPRO, **fp.T1_NEW}
    gate = {}
    for T in ctx['target_times']:
        n = ref['n_cut'][str(T)]
        target_cut = ET.subsample(ctx['targets'][T], n, f'target|{T}')
        for arm in ('L-e', 'otcfm', 'real_cells'):
            for s in SEEDS:
                cut = ET.subsample(ctx['std'](fp.load_cloud(arms[arm](s), T)), n, f'{arm}|{s}|{T}')
                mm = fp.pop_metrics(cut, target_cut, s)
                r0 = ref['rows'][f'{arm}|{s}|{T}']
                gate[f'{arm}|{s}|{T}'] = {k: abs(mm[k] - r0[k]) for k in ('energy', 'mmd', 'variance_ratio')}
    ok = all(v['energy'] <= 1e-9 and v['mmd'] <= 1e-6 and v['variance_ratio'] <= 1e-9 for v in gate.values())
    return {'max_abs_diff': {k: max(v[k] for v in gate.values()) for k in ('energy', 'mmd', 'variance_ratio')},
            'rows_compared': len(gate), 'pass': bool(ok)}
