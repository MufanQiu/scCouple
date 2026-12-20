#!/usr/bin/env python3
"""Test-clone readings of the LARRY self-coupling rounds whose projection cost is computed in cell-cycle-regressed
coordinates (lambda = 1), against every other row of the per-cell fate comparison.

Descriptive: nothing is trained and no selection changes.  CPU only (at most 8 threads).  The fate pipeline and its
scorers are used as they are; the stored rows are read as stored.  Every piece of scoring code copied here (the AUROC p
values of the reference checks, the LARRY-protocol correlation of the figure computations, the CoSpar protocol of the
fate splits, the per-row population energy distance) is checked against the stored numbers it reproduces, and a stage
fails when a check does not hold.  Every write lies under ROOT.

Stages (python -m experiments.self_coupling.test_read <stage>):
  ig      calibrated information gain (days 6 and 4), assignment value, neutrophil-versus-monocyte AUROC and r of every
          row; the paired contrasts of the new rounds against every other row -> ig.json
  pop     day-6 population energy distance of the rows that need it -> pop.json
  proto   Pearson r on the LARRY Cd34+ (204 cells), LARRY all (331 cells) and CoSpar (252 cells) protocols -> proto.json
  report  results.md (six tables) from the three JSON files
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

from experiments.common import paths
from experiments.common.io import git_head, now, read_json

C = paths.work('self_coupling_rounds')                    # the self-coupling rounds (read only)
ROOT = Path(os.environ.get('CYCLEFIT_READ_ROOT', str(C / 'read')))
FATE = paths.work('fate')                                 # the fate pipeline's workspace (read only)
EXPORTS = paths.work('fate', 'record-exports')                                  # truth tables and distribution exports
RB_VALUES = paths.work('reference_checks', 'e3', 'values-fate-splits-cospar.json')   # stored CoSpar-protocol values
SEEDS = (0, 1, 2)
COSPAR_THRESH = 0.1
BASELINES = ('OT-CFM', 'PRESCIENT', 'PI-SDE', 'scDiffEq', 'CoSpar-SPD', 'R11')
LABEL = {'CF-r1': 'new round 1', 'CF-r2': 'new round 2', 'T-CF-r1': 'table of new round 1', 'T-CF-r2': 'table of new round 2',
         'L-e': 'round 0', 'D1-r1-L3': 'existing round 1 (lambda 3)', 'D1-r2-L3': 'existing round 2 (lambda 3)',
         'D1-r1': 'existing round 1 (lambda 1)', 'D1-r2': 'existing round 2 (lambda 1)', 'T-D1-r1': 'table of existing round 1',
         'T-D1-r2-L3': 'table of existing round 2 (lambda 3)', 'WOT': 'WOT (default)', 'OT-CFM': 'OT-CFM', 'PRESCIENT': 'PRESCIENT',
         'PI-SDE': 'PI-SDE', 'scDiffEq': 'scDiffEq', 'CoSpar-SPD': 'CoSpar (default)',
         'R11': 'lineage-supervised'}
STORED = ('L-e', 'D1-r1-L3', 'D1-r2-L3', 'D1-r1', 'D1-r2', 'T-D1-r1', 'T-D1-r2-L3', 'WOT') + BASELINES
IG_PAIRS = ([('CF-r2', b) for b in BASELINES + ('WOT',)]
            + [('CF-r1', 'T-CF-r1'), ('CF-r2', 'T-CF-r2'), ('D1-r1-L3', 'T-D1-r1'), ('D1-r2-L3', 'T-D1-r2-L3')]
            + [('CF-r2', 'D1-r2'), ('CF-r1', 'D1-r1'), ('CF-r2', 'L-e'), ('CF-r1', 'L-e'), ('CF-r2', 'D1-r2-L3')])
AUC_PAIRS = [('CF-r2', 'PRESCIENT'), ('CF-r2', 'PI-SDE')]
_M = {}


def log(msg):
    print(f'[test-read {time.strftime("%H:%M:%S")}] {msg}', flush=True)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 24), b''):
            h.update(chunk)
    return h.hexdigest()


def clean(v):
    if isinstance(v, dict):
        return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, np.ndarray):
        return clean(v.tolist())
    if isinstance(v, np.floating):
        return float(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, Path):
        return str(v)
    return v


def write_json(path, value):
    path = Path(path)
    if ROOT.resolve() not in path.resolve().parents:
        raise SystemExit(f'{path} lies outside {ROOT}')
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.tmp{os.getpid()}')
    tmp.write_text(json.dumps(clean(value), indent=1, ensure_ascii=False) + '\n')
    tmp.replace(path)


def FD():
    """The fate pipeline module; its workspace must be the one this module reads."""
    from experiments.fate import pipeline as d
    if Path(d.FATE) != FATE:
        raise SystemExit('the fate pipeline reads another workspace')
    return d


def runtime():
    return {'utc': now(), 'host': os.uname().nodename, 'script_sha256': sha(Path(__file__).resolve()),
            'modules_head': git_head(paths.repo()), 'threads': os.environ.get('OMP_NUM_THREADS')}


# ------------------------------------------------------------------------------------------------ rows


def new_rows():
    """The rounds trained on targets projected in cell-cycle-regressed coordinates (lambda = 1): their sample labels,
    and the teacher rows of their target tables (the targets read on the test and calibration sources)."""
    d = FD()
    if float(read_json(C / 'select' / 'lam-choice.json')['chosen_lambda']) != 1.0:
        raise SystemExit('the chosen lambda of these rounds is not 1')
    m = d.CH('s2xeX', sroot=C / 'W' / 'L1')
    out = {}
    for name, arm in (('CF-r1', 'D1-r1'), ('CF-r2', 'D1-r2')):
        per = []
        for s_ in SEEDS:
            p_ = m.LABELS / f'{arm}-s{s_}.npz'
            if sha(p_) != read_json(p_.with_suffix('.json'))['labels_sha256']:
                raise SystemExit(f'{p_} changed')
            per.append((s_, m.row_arrays(arm, s_)))
        out[name] = per
    for name, tdir, stem in (('T-CF-r1', C / 'W' / 'r1t' / 'out' / 'teachers', 'D1-r1'),
                             ('T-CF-r2', C / 'W' / 'L1' / 'out' / 'teachers', 'D1-r2')):
        per = []
        for s_ in SEEDS:
            p_ = tdir / f'{stem}-s{s_}.npz'
            if sha(p_) != read_json(p_.with_suffix('.json'))['teacher_sha256']:
                raise SystemExit(f'{p_} changed')
            with np.load(p_) as z:
                per.append((s_, {k: z[k] for k in ('test_t4', 'test_t6', 'val_t4', 'val_t6')}))
        out[name] = per
    return out


def all_rows():
    """Every stored row of the per-cell fate comparison plus the new rounds and their tables."""
    d = FD()
    sc = d.SC()
    avail = sc.available_rows()
    missing = [n for n in STORED if n not in avail]
    if missing:
        raise SystemExit(f'stored rows missing: {missing}')
    rows = {n: avail[n] for n in STORED}
    rows.update(new_rows())
    return rows


# ------------------------------------------------------------------------------------------------ ig (tables 1, 2, 3, 6)


def auc_p(sc, rows, pairs, res):
    """Neutrophil-versus-monocyte AUROC and r contrasts at day 6 (a copy of the reference checks' code): the clone
    bootstrap of score_rows for each pair, and the one-sided p of 'difference > 0' from the bootstrap standard error.  The
    interval recomputed here is compared with score_rows' interval (check_ci_max_abs_diff)."""
    A, c_f, Dm = sc.AV1(), sc.cf(), sc.ro().D()
    c = Dm.weinreb_context('first', 6.0)
    sel, W = c['sel'], c['weights']
    with np.load(c_f.OUT / 'evalset.npz') as ev:
        truth_all = ev['clone_neu_fraction'][ev['source_clone'][sel['src_index']]]
    fin = np.isfinite(truth_all)
    truth = truth_all[fin]
    label = (truth > 0.5).astype(int)
    bw = W[:, c['pos'][fin]]
    boot = {}
    for name in {x for p_ in pairs for x in p_}:
        S = [A.neumo_scores(a['test_t6'])[sel['src_index']][fin] for _, a in rows[name]]
        boot[name] = (np.mean([c_f.weighted_pearson(x, truth, bw) for x in S], 0),
                      np.mean([[c_f.auroc(label, x, bw[b]) for b in range(bw.shape[0])] for x in S], 0))
    out = {}
    for X, Y in pairs:
        cell = res['endpoints']['day6']['comparisons'][f'{X} - {Y}']
        for key, k in (('auroc', 1), ('r', 0)):
            db = boot[X][k] - boot[Y][k]
            fin_ = np.isfinite(db)
            lo, hi = np.quantile(db[fin_], 0.025), np.quantile(db[fin_], 0.975)
            se = float(np.std(db[fin_], ddof=1))
            est = cell[key]['difference']
            pg = float(c_f.normal_sf(est / se)) if se > 0 else None
            out[f'{X} - {Y}|{key}'] = {'difference': est, 'ci95': cell[key]['ci95'], 'se_bootstrap': se, 'p_one_sided_greater': pg,
                                       'p_one_sided_observed': (pg if est > 0 else 1 - pg) if pg is not None else None,
                                       'per_seed': cell[key].get('per_seed'),
                                       'check_ci_max_abs_diff': max(abs(lo - cell[key]['ci95'][0]), abs(hi - cell[key]['ci95'][1]))}
    return out


def stage_ig(threads):
    """Scores every row on the test clones with the fate pipeline's scorer; the stored rows must reproduce the stored
    scores to 1e-12 (gate_score_off_max_abs_diff), otherwise the stage fails after writing ig.json."""
    d = FD()
    sc = d.SC()
    with sc.ro().limit_threads(threads):
        rows = all_rows()
        cal = sc.CalEval(d.pool_masks()['partner'])
        res = sc.score_rows(rows, IG_PAIRS + [p_ for p_ in AUC_PAIRS if p_ not in IG_PAIRS], other_pairs=AUC_PAIRS, cal=cal)
        aucp = auc_p(sc, rows, AUC_PAIRS, res)
    ref = read_json(FATE / 'score' / 'score.json')
    gate = {}
    for day in ('day6', 'day4'):
        for n in STORED:
            a, b = res['endpoints'][day]['rows'][n], ref['endpoints'][day]['rows'][n]
            vals = [abs(a['calibrated_ig']['estimate'] - b['calibrated_ig']['estimate']),
                    *[abs(x - y) for x, y in zip(a['calibrated_ig']['ci95'], b['calibrated_ig']['ci95'])],
                    abs(a['assignment']['assignment_value'] - b['assignment']['assignment_value'])]
            if day == 'day6':
                vals += [abs(a['neu_mo']['auroc'] - b['neu_mo']['auroc']), abs(a['neu_mo']['r'] - b['neu_mo']['r']),
                         *[abs(x - y) for x, y in zip(a['neu_mo']['auroc_ci95'], b['neu_mo']['auroc_ci95'])]]
            gate[f'{n}|{day}'] = max(vals)
    out = {'utc': now(), 'binding': None, 'gate_score_off_max_abs_diff': gate, 'gate_pass': bool(max(gate.values()) <= 1e-12),
           'auc_p': aucp, 'result': res, 'runtime': runtime()}
    write_json(ROOT / 'ig.json', out)
    log(f'ig written; largest difference of the stored rows from their stored scores {max(gate.values()):.2e}')
    if not out['gate_pass']:
        raise SystemExit('the stored rows do not reproduce their stored scores')


# ------------------------------------------------------------------------------------------------ population energy distance


POP_ARMS = ('L-e', 'D1-r2-L3', 'D1-r2', 'PRESCIENT', 'PI-SDE', 'finite-sample floor')


def stage_pop(threads):
    """The fate pipeline's day-6 population energy distance for the rows that need it (the same sample clouds, targets,
    cut length and subsample tags), with the population samples of the new rounds added as CF-r1 and CF-r2.  The stored
    rows must reproduce the stored energy distance bit for bit."""
    d = FD()
    sc = d.SC()
    fp = sc.FP1()
    with sc.ro().limit_threads(threads):
        full = d.VIEWS / 'W' / 'reps' / 'weinrebs2xe'
        ctx = fp.table1_context(full / 'representations.npz', full / 'metadata.tsv')
        ET = ctx['ET']
        clouds = sc.population_clouds()
        for name, arm in (('CF-r1', 'D1-r1'), ('CF-r2', 'D1-r2')):
            for s_ in SEEDS:
                p_ = C / 'W' / 'L1' / 'exports' / f'{arm}-s{s_}' / 'pop8.npz'
                if sha(p_) != read_json(p_.parent / 'summary.json')['sha256']['pop8']:
                    raise SystemExit(f'{p_} changed')
                with np.load(p_) as z:
                    clouds[(name, s_)] = {'source_rows': z['source_rows'], 4.0: z['4.0'].astype(np.float32), 6.0: z['6.0'].astype(np.float32)}
        for (arm, s_), c in clouds.items():
            if 'source_rows' in c and not np.array_equal(c['source_rows'], ctx['source_ids']):
                raise SystemExit(f'{arm} seed {s_}: population sources differ')
        T = 6.0
        stored = read_json(FATE / 'score' / 'population.json')
        n_cut = int(min([c[T].shape[0] for c in clouds.values()] + [ctx['targets'][T].shape[0]]))
        if n_cut != stored['n_cut']['6.0']:
            raise SystemExit(f'cut length {n_cut} differs from the stored {stored["n_cut"]["6.0"]}')
        target_cut = ET.subsample(ctx['targets'][T], n_cut, f'target|{T}')
        rows = {}
        for arm in POP_ARMS + ('CF-r1', 'CF-r2'):
            for s_ in SEEDS:
                cut = ET.subsample(ctx['std'](clouds[(arm, s_)][T]), n_cut, f'{arm}|{s_}|{T}')
                rows[f'{arm}|{s_}|{T}'] = fp.pop_metrics(cut, target_cut, s_)
    # check: the energy distance of the recomputed stored rows equals the stored value bit for bit; MMD^2 and the
    # variance ratio are only recorded (MMD^2 sums in float32 and moves with the thread count, about 1e-6)
    gate = {k: abs(v['energy'] - stored['rows'][k]['energy']) for k, v in rows.items() if not k.startswith('CF-')}
    described = {k: {x: abs(v[x] - stored['rows'][k][x]) for x in ('mmd', 'variance_ratio')} for k, v in rows.items()
                 if not k.startswith('CF-')}
    summary = {}
    for arm in POP_ARMS + ('CF-r1', 'CF-r2'):
        v = [rows[f'{arm}|{s_}|6.0']['energy'] for s_ in SEEDS]
        summary[arm] = {'mean': float(np.mean(v)), 'sd': float(np.std(v, ddof=1)), 'per_seed': v}
    pairs = {}
    for a, b in (('CF-r2', 'L-e'), ('CF-r2', 'D1-r2-L3'), ('CF-r2', 'D1-r2'), ('CF-r2', 'PRESCIENT'), ('CF-r2', 'PI-SDE'),
                 ('CF-r1', 'L-e'), ('CF-r2', 'CF-r1')):
        dd = np.array(summary[a]['per_seed']) - np.array(summary[b]['per_seed'])
        tt = fp.tint(dd)
        tt['reading'] = fp.seed_rule(tt)
        pairs[f'{a} - {b}'] = tt
    out = {'utc': now(), 'binding': None, 'n_cut': n_cut, 'rows': rows, 'summary': summary, 'pairs': pairs,
           'gate_pop_max_abs_diff': gate, 'gate_pass': bool(max(gate.values()) == 0.0), 'described_max_abs_diff': described,
           'threads': threads, 'runtime': runtime()}
    write_json(ROOT / 'pop.json', out)
    log(f'pop written; largest difference from the stored energy {max(gate.values()):.2e}; '
        + '; '.join(f'{a} {v["mean"]:.4f}' for a, v in summary.items()))
    if not out['gate_pass']:
        raise SystemExit('the stored rows do not reproduce their stored population energy distance')


# ------------------------------------------------------------------------------------------------ fate-bias correlations


PROTO_ROWS = ('CF-r2', 'CF-r1', 'D1-r2-L3', 'L-e', 'WOT', 'OT-CFM', 'PRESCIENT', 'PI-SDE', 'scDiffEq', 'CoSpar-SPD', 'R11')
T1_NAME = {'D1-r2-L3': 'D1-r2', 'WOT': 'WOT', 'L-e': 'L-e', 'OT-CFM': 'OT-CFM', 'PRESCIENT': 'PRESCIENT', 'PI-SDE': 'PI-SDE',
           'scDiffEq': 'scDiffEq', 'CoSpar-SPD': 'CoSpar-SPD'}


def larry(d, rows):
    """The LARRY-protocol half of the figure computations' fate-bias table: Pearson r of the predicted neutrophil share
    with the clones' neutrophil share on the Cd34-detected (204) and all (331) day-2 test sources, 2,000 clone
    resamples.  The stored rows must reproduce the stored table (gate_t1_max_abs_diff)."""
    from experiments.fate import figure_computations as fg
    fg.D = d
    fc = fg.FC('s2xe')
    c_f, A = fc.cf(), fc.AV1()
    ev = fc.evalset()
    src, sclone = ev['source_rows'], ev['source_clone']
    truth = ev['clone_neu_fraction'][sclone]
    fin = np.isfinite(truth)
    cd = fc.cd34_arrays()
    subsets = {'cd34': np.where(fin & cd['detected'][src])[0], 'all': np.where(fin)[0]}
    scores = {n: {s_: A.neumo_scores(a['test_t6']) for s_, a in rows[n]} for n in PROTO_ROWS}
    t1 = read_json(FATE / 'score' / 'fig' / 't1.json')['larry']
    out = {}
    for key, idx in subsets.items():
        y = truth[idx]
        Wb, n_cl = fc.clone_weights(sclone[idx])
        block = fc.r_block(scores, idx, y, Wb)
        rr = {n: {'r': float(np.mean(list(per.values()))), 'r_ci95': fc.ci(boot), 'per_seed': {str(s_): v for s_, v in per.items()}}
              for n, (per, boot) in block.items()}
        gate = {n: max(abs(rr[n]['r'] - t1[key]['rows'][t]['r']), *[abs(a - b) for a, b in zip(rr[n]['r_ci95'], t1[key]['rows'][t]['r_ci95'])])
                for n, t in T1_NAME.items()}
        con = {}
        for Y in PROTO_ROWS:
            if Y == 'CF-r2':
                continue
            (px, bx), (py, by) = block['CF-r2'], block[Y]
            db = bx - by
            est = float(np.mean(list(px.values())) - np.mean(list(py.values())))
            se = float(np.std(db, ddof=1))
            pg = float(c_f.normal_sf(est / se)) if se > 0 else None
            ps = [float(px[s_] - (py[None] if None in py else py[s_])) for s_ in px]
            con[f'CF-r2 - {Y}'] = {'difference': est, 'ci95': fc.ci(db), 'se_bootstrap': se, 'p_one_sided_greater': pg,
                                   'p_one_sided_observed': pg if est > 0 else 1 - pg, 'per_seed': ps}
        out[key] = {'n_cells': int(len(idx)), 'n_clones': n_cl, 'rows': rr, 'contrasts': con, 'gate_t1_max_abs_diff': gate}
        log(f'LARRY {key}: ' + '; '.join(f'{n} {v["r"]:+.3f}' for n, v in rr.items()))
    return out


def cospar(d, rows):
    """The CoSpar protocol of the fate splits: Pearson R of CoSpar's fate bias (threshold 0.1) of the day-6 class
    fractions against the protocol truth of the 252 cells; seed mean; 2,000 cell and 2,000 clone resamples
    (default_rng(20261010)).  Stored rows come from the fate pipeline's distribution export (float32 round trip, as the
    fate splits read them); the new rows from their 64-sample labels (counts / 64, what the round trip gives back).
    Checks: round 2 (lambda 3), WOT (default) and their difference equal the stored values within 1e-12; the export order
    equals the label order (the lambda-3 round 2's labels against its exported rows)."""
    sc = d.SC()
    c_f = sc.cf()
    from experiments.baselines import cospar_runner as CS
    classes = list(c_f.CLASSES)
    NEU, MO = classes.index('Neutrophil'), classes.index('Monocyte')

    def read_csv(path):
        with open(path, newline='') as h:
            return list(csv.DictReader(h))
    truth_rows = read_csv(EXPORTS / 'truth-weinreb.csv')
    clone = np.array([int(r['clone']) for r in truth_rows])
    tc = read_csv(EXPORTS / 'truth-cospar252.csv')
    cidx = np.array([int(r['index']) for r in tc])
    truth = np.array([float(r['protocol_truth']) for r in tc])
    groups = clone[cidx]
    rng = np.random.default_rng(20261010)
    cell_draws = [rng.integers(0, len(cidx), len(cidx)) for _ in range(2000)]
    u, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == k) for k in range(len(u))]
    rng = np.random.default_rng(20261010)
    clone_draws = [np.concatenate([members[k] for k in rng.integers(0, len(u), len(u))]) for _ in range(2000)]
    Z = np.load(EXPORTS / 'weinreb-dist-day6.npz')
    if [str(c) for c in Z['classes']] != classes:
        raise SystemExit('class order of the distribution export differs')

    def raw(s):
        s = np.asarray(s, dtype=np.float64)
        p = np.clip((67.0 * s - 0.5) / 64.0, 0.0, None)
        counts = 64 * p
        if np.abs(counts - np.round(counts)).max() < 1e-4:
            p = np.round(counts) / 64
        return p
    ps_rows = {}
    for name in PROTO_ROWS:
        if name.startswith('CF-'):
            ps_rows[name] = [np.asarray(a['test_t6'], dtype=np.float64) for _, a in rows[name]]
        else:
            seeds = sorted({k.split('|')[1] for k in Z.files if k.startswith(name + '|') and k.endswith('|smoothed')})
            ps_rows[name] = [raw(Z[f'{name}|{s_}|smoothed']) for s_ in seeds]
    order_check = max(float(np.abs(ps_rows['D1-r2-L3'][i] - np.asarray(a['test_t6'], dtype=np.float64)).max())
                      for i, (_, a) in enumerate(rows['D1-r2-L3']))
    est, bc, bk, per = {}, {}, {}, {}
    for name, ps in ps_rows.items():
        biases = [CS.cospar_bias(p[:, NEU], p[:, MO], COSPAR_THRESH)[cidx] for p in ps]
        per[name] = [CS.pearson(b, truth) for b in biases]
        est[name] = float(np.mean(per[name]))
        bc[name] = np.array([np.mean([CS.pearson(b[i], truth[i]) for b in biases]) for i in cell_draws])
        bk[name] = np.array([np.mean([CS.pearson(b[i], truth[i]) for b in biases]) for i in clone_draws])

    def q(b):
        b = b[np.isfinite(b)]
        return [float(x) for x in np.quantile(b, [0.025, 0.975])], float(b.std(ddof=1))
    rows_out = {}
    for name in ps_rows:
        (lo, hi), se = q(bc[name])
        (klo, khi), kse = q(bk[name])
        rows_out[name] = {'R': est[name], 'ci95_cells': [lo, hi], 'ci95_clones': [klo, khi], 'per_seed': per[name]}
    con = {}
    for Y in ps_rows:
        if Y == 'CF-r2':
            continue
        dd = est['CF-r2'] - est[Y]
        (lo, hi), se = q(bc['CF-r2'] - bc[Y])
        (klo, khi), kse = q(bk['CF-r2'] - bk[Y])
        pc, pk = float(c_f.normal_sf(dd / se)), float(c_f.normal_sf(dd / kse))
        con[f'CF-r2 - {Y}'] = {'difference': dd, 'ci95_cells': [lo, hi], 'ci95_clones': [klo, khi],
                               'p_one_sided_observed_cells': pc if dd > 0 else 1 - pc,
                               'p_one_sided_observed_clones': pk if dd > 0 else 1 - pk,
                               'per_seed': [a - per[Y][0] for a in per['CF-r2']] if len(per[Y]) == 1 else
                               [a - b for a, b in zip(per['CF-r2'], per[Y])]}
    vj = read_json(RB_VALUES)
    ref = {'D1-r2-L3': vj['rows']['round 2'], 'WOT': vj['rows']['WOT (default)']}
    gate = {n: max(abs(rows_out[n]['R'] - ref[n]['value']), *[abs(a - b) for a, b in zip(rows_out[n]['ci95_cells'], ref[n]['ci95'])],
                   *[abs(a - b) for a, b in zip(rows_out[n]['ci95_clones'], ref[n]['ci95_clone'])]) for n in ref}
    dref = vj['diff']['round 2 - WOT (default)']
    dd = est['D1-r2-L3'] - est['WOT']
    (lo, hi), _ = q(bc['D1-r2-L3'] - bc['WOT'])
    (klo, khi), _ = q(bk['D1-r2-L3'] - bk['WOT'])
    gate['round 2 - WOT'] = max(abs(dd - dref['value']), abs(lo - dref['ci95'][0]), abs(hi - dref['ci95'][1]),
                                abs(klo - dref['ci95_clone'][0]), abs(khi - dref['ci95_clone'][1]))
    return {'n_cells': int(len(cidx)), 'n_clones': int(len(u)), 'threshold': COSPAR_THRESH, 'rows': rows_out, 'contrasts': con,
            'gate_values_max_abs_diff': gate, 'export_vs_labels_max_abs_diff': order_check,
            'export_files_sha256': {f: sha(EXPORTS / f) for f in ('truth-weinreb.csv', 'truth-cospar252.csv', 'weinreb-dist-day6.npz')}}


def stage_proto(threads):
    """Fate-bias correlations on the LARRY and CoSpar protocols; fails when a check against the stored numbers fails."""
    d = FD()
    sc = d.SC()
    with sc.ro().limit_threads(threads):
        rows = all_rows()
        lp = larry(d, rows)
        cp = cospar(d, rows)
    gates = {**{f'larry {k}|{n}': v for k, b in lp.items() for n, v in b['gate_t1_max_abs_diff'].items()},
             **{f'cospar|{n}': v for n, v in cp['gate_values_max_abs_diff'].items()}, 'cospar export order': cp['export_vs_labels_max_abs_diff']}
    out = {'utc': now(), 'binding': None, 'larry': lp, 'cospar': cp, 'gates': gates, 'gate_pass': bool(max(gates.values()) <= 1e-12),
           'runtime': runtime()}
    write_json(ROOT / 'proto.json', out)
    log(f'proto written; largest check difference {max(gates.values()):.2e}')
    if not out['gate_pass']:
        raise SystemExit(f'protocol gates failed: {gates}')


# ------------------------------------------------------------------------------------------------ report


def word(diff, lo, hi, p_obs):
    """Reading of a contrast: better or worse when the interval excludes 0, otherwise the difference and its p."""
    if lo > 0:
        return 'better'
    if hi < 0:
        return 'worse'
    return f'{"higher" if diff > 0 else "lower"} by {abs(diff):.3f}, one-sided p = {p_obs:.2g}'


def pobs(c):
    pg = c['p_one_sided_greater']
    return pg if c['difference'] > 0 else 1 - pg


def stage_report():
    """results.md: six markdown tables from ig.json, pop.json and proto.json."""
    ig = read_json(ROOT / 'ig.json')
    pop = read_json(ROOT / 'pop.json')
    pr = read_json(ROOT / 'proto.json')
    E = ig['result']['endpoints']
    L = ['# LARRY rounds with the projection cost in cell-cycle-regressed coordinates against the other rows '
         '(written by experiments.self_coupling.test_read report)', '',
         f'Checks: stored scores, largest difference {max(ig["gate_score_off_max_abs_diff"].values()):.1e}; population energy '
         f'distance, largest difference {max(pop["gate_pop_max_abs_diff"].values()):.1e}'
         f' (cut length {pop["n_cut"]}); protocols, largest difference {max(pr["gates"].values()):.1e}.', '']

    def ig_row(day, n):
        r = E[day]['rows'][n]['calibrated_ig']
        return f'{r["estimate"]:+.3f} (±{(r["ci95"][1] - r["ci95"][0]) / 2:.3f})'

    def ig_con(day, x, y):
        c = E[day]['comparisons'][f'{x} - {y}']['calibrated_ig']
        p = pobs(c)
        return (f'{c["difference"]:+.3f} [{c["ci95"][0]:+.3f}, {c["ci95"][1]:+.3f}] | {p:.2g} | '
                + ' / '.join(f'{v:+.3f}' for v in c['per_seed']) + f' | {word(c["difference"], *c["ci95"], p)}')
    L += ['## 1. Calibrated information gain, new round 2 minus each row', '', '| row | day 6 | day 4 |', '|---|---|---|']
    for n in ('CF-r2',) + BASELINES + ('WOT',):
        L.append(f'| {LABEL[n]} | {ig_row("day6", n)} | {ig_row("day4", n)} |')
    for day in ('day6', 'day4'):
        L += ['', f'**{day}**', '', '| new round 2 − | difference [95% interval] | one-sided p | per seed | reading |', '|---|---|---|---|---|']
        for n in BASELINES + ('WOT',):
            L.append(f'| {LABEL[n]} | {ig_con(day, "CF-r2", n)} |')
    L += ['', '## 2. Day-6 neutrophil-versus-monocyte AUROC and assignment value', '',
          '| row | AUROC [95% interval] | r (168 source cells) [95% interval] | assignment value day 6 [95% interval] | day 4 |', '|---|---|---|---|---|']
    for n in ('L-e', 'CF-r1', 'CF-r2', 'D1-r1-L3', 'D1-r2-L3', 'WOT') + BASELINES:
        nm = E['day6']['rows'][n]['neu_mo']
        av6, av4 = E['day6']['rows'][n]['assignment'], E['day4']['rows'][n]['assignment']
        L.append(f'| {LABEL[n]} | {nm["auroc"]:.3f} [{nm["auroc_ci95"][0]:.3f}, {nm["auroc_ci95"][1]:.3f}] | {nm["r"]:.3f} [{nm["r_ci95"][0]:.3f}, {nm["r_ci95"][1]:.3f}] | '
                 f'{av6["assignment_value"]:.3f} [{av6["interval"]["ci95"][0]:.3f}, {av6["interval"]["ci95"][1]:.3f}] | '
                 f'{av4["assignment_value"]:.3f} [{av4["interval"]["ci95"][0]:.3f}, {av4["interval"]["ci95"][1]:.3f}] |')
    L += ['', '| contrast (AUROC) | difference [95% interval] | one-sided p | reading |', '|---|---|---|---|']
    for x, y in AUC_PAIRS:
        c = ig['auc_p'][f'{x} - {y}|auroc']
        L.append(f'| {LABEL[x]} − {LABEL[y]} | {c["difference"]:+.3f} [{c["ci95"][0]:+.3f}, {c["ci95"][1]:+.3f}] | {c["p_one_sided_observed"]:.2g} | '
                 f'{word(c["difference"], *c["ci95"], c["p_one_sided_observed"])} |')
    L += ['', '## 3. Does each round learn its own target table (test sources, calibrated information gain)', '', '| row | day 6 | day 4 |', '|---|---|---|']
    for n in ('T-CF-r1', 'T-CF-r2', 'CF-r1', 'CF-r2', 'T-D1-r1', 'T-D1-r2-L3', 'D1-r1-L3', 'D1-r2-L3'):
        L.append(f'| {LABEL[n]} | {ig_row("day6", n)} | {ig_row("day4", n)} |')
    for day in ('day6', 'day4'):
        L += ['', f'**{day}**', '', '| contrast | difference [95% interval] | one-sided p | per seed | reading |', '|---|---|---|---|---|']
        for x, y in (('CF-r1', 'T-CF-r1'), ('CF-r2', 'T-CF-r2'), ('D1-r1-L3', 'T-D1-r1'), ('D1-r2-L3', 'T-D1-r2-L3')):
            L.append(f'| {LABEL[x]} − its table | {ig_con(day, x, y)} |')
    L += ['', '## 4. Day-6 population energy distance (lower is better; mean ± s.d. over three seeds)', '', '| row | energy distance | seeds 0 / 1 / 2 |', '|---|---|---|']
    for n in ('CF-r1', 'CF-r2', 'L-e', 'D1-r2-L3', 'D1-r2', 'PRESCIENT', 'PI-SDE', 'finite-sample floor'):
        s = pop['summary'][n]
        L.append(f'| {LABEL.get(n, n)} | {s["mean"]:.4f} ± {s["sd"]:.4f} | ' + ' / '.join(f'{v:.4f}' for v in s['per_seed']) + ' |')
    L += ['', '| contrast | difference [paired-seed t 95% interval] |', '|---|---|']
    for k, t in pop['pairs'].items():
        a, b = k.split(' - ')
        L.append(f'| {LABEL.get(a, a)} − {LABEL.get(b, b)} | {t["mean"]:+.4f} [{t["ci95"][0]:+.4f}, {t["ci95"][1]:+.4f}] |')
    L += ['', '## 5. Fate-bias correlations (Pearson r)', '', '| row | LARRY Cd34⁺ (204) | LARRY all (331) | CoSpar (252, cell interval) | 168 source cells |', '|---|---|---|---|---|']
    for n in PROTO_ROWS:
        a, b = pr['larry']['cd34']['rows'][n], pr['larry']['all']['rows'][n]
        c = pr['cospar']['rows'][n]
        nm = E['day6']['rows'][n]['neu_mo']
        L.append(f'| {LABEL[n]} | {a["r"]:.3f} [{a["r_ci95"][0]:.3f}, {a["r_ci95"][1]:.3f}] | {b["r"]:.3f} [{b["r_ci95"][0]:.3f}, {b["r_ci95"][1]:.3f}] | '
                 f'{c["R"]:.3f} [{c["ci95_cells"][0]:.3f}, {c["ci95_cells"][1]:.3f}] | {nm["r"]:.3f} [{nm["r_ci95"][0]:.3f}, {nm["r_ci95"][1]:.3f}] |')
    L += ['', '| new round 2 − | Cd34⁺ difference [interval], one-sided p | all 331 difference [interval], one-sided p | CoSpar difference [cell interval], one-sided p | reading (Cd34⁺ / all / CoSpar) |', '|---|---|---|---|---|']
    for n in PROTO_ROWS[1:]:
        a, b = pr['larry']['cd34']['contrasts'][f'CF-r2 - {n}'], pr['larry']['all']['contrasts'][f'CF-r2 - {n}']
        c = pr['cospar']['contrasts'][f'CF-r2 - {n}']
        L.append(f'| {LABEL[n]} | {a["difference"]:+.3f} [{a["ci95"][0]:+.3f}, {a["ci95"][1]:+.3f}], {a["p_one_sided_observed"]:.2g} | '
                 f'{b["difference"]:+.3f} [{b["ci95"][0]:+.3f}, {b["ci95"][1]:+.3f}], {b["p_one_sided_observed"]:.2g} | '
                 f'{c["difference"]:+.3f} [{c["ci95_cells"][0]:+.3f}, {c["ci95_cells"][1]:+.3f}], {c["p_one_sided_observed_cells"]:.2g} | '
                 f'{word(a["difference"], *a["ci95"], a["p_one_sided_observed"])} / {word(b["difference"], *b["ci95"], b["p_one_sided_observed"])} / '
                 f'{word(c["difference"], *c["ci95_cells"], c["p_one_sided_observed_cells"])} |')
    L += ['', '## 6. Attribution (both at λ = 1: projection cost in the original against the regressed coordinates)', '', '| row | day 6 | day 4 |', '|---|---|---|']
    for n in ('D1-r1', 'D1-r2', 'CF-r1', 'CF-r2'):
        L.append(f'| {LABEL[n]} | {ig_row("day6", n)} | {ig_row("day4", n)} |')
    for day in ('day6', 'day4'):
        L += ['', f'**{day}**', '', '| contrast | difference [95% interval] | one-sided p | per seed | reading |', '|---|---|---|---|---|']
        for x, y in (('CF-r2', 'D1-r2'), ('CF-r1', 'D1-r1')):
            L.append(f'| {LABEL[x]} − {LABEL[y]} | {ig_con(day, x, y)} |')
    path = ROOT / 'results.md'
    path.write_text('\n'.join(L) + '\n')
    log(f'report written: {path}')


def main():
    ap = argparse.ArgumentParser(description='Test-clone readings of the self-coupling rounds with the projection cost '
                                             'in cell-cycle-regressed coordinates (CPU).')
    ap.add_argument('stage', choices=['ig', 'pop', 'proto', 'report'], help='ig, pop and proto write JSON readings; '
                    'report writes results.md from them')
    ap.add_argument('--threads', type=int, default=8, help='CPU threads (at most 8)')
    args = ap.parse_args()
    if args.threads > 8:
        raise SystemExit('at most 8 threads')
    {'ig': lambda: stage_ig(args.threads), 'pop': lambda: stage_pop(args.threads), 'proto': lambda: stage_proto(args.threads),
     'report': stage_report}[args.stage]()


if __name__ == '__main__':
    main()
