#!/usr/bin/env python3
"""WOT (inductive) on LARRY and its per-cell fate scores.

WOT (inductive) keeps WOT (default)'s solver, parameters and day-4 / day-6 draws (``per_source_objective.wot_chain``
through the chain module of the fate pipeline) and restricts the day-2 -> day-4 sources to the training day-2 cells of
the training view.  Each test or validation source takes the uniform mean of the day-2 -> day-4 conditionals of its 20
nearest training sources (train z-scored coordinates, as in the exact refits of the reference rows), chained through WOT
(default)'s day-4 -> day-6 plan.

The fate pipeline (``experiments.fate.pipeline``) is used read only: its chain module, diagnosis code and scorers are
called.  Three pieces are copies, each checked against stored numbers: the AUROC / r bootstrap of ``score_rows``, the
LARRY-protocol half of ``figure_computations.stage_t1`` and the CoSpar protocol of the fate-split readings.

Stages (CPU):
  e3         the WOT (inductive) arrays (R/e3/wot-inductive.npz) and their scores against round 2 (lambda* = 3) and WOT
             (default): calibrated information gain (days 6 and 4), neutrophil vs monocyte AUROC and r, the two LARRY
             protocols -> R/e3/e3.json, R/e3/e3-readings.json
  e3-cospar  the CoSpar protocol (252 cells) on the same three rows -> R/e3/e3-cospar.json
  e3-export  the per-protocol numbers (LARRY Cd34+, LARRY all, CoSpar) and the day-6 per-cell metrics of the three rows
             -> R/e3/e3-protocols.{json,csv}
Workspace R: environment variable RBPREP_ROOT (default <work>/reference_checks, shared with
experiments.fate.reference_checks).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import os
from pathlib import Path
import time

import numpy as np

from experiments.common import paths
from experiments.common.io import git_head

R = Path(os.environ.get('RBPREP_ROOT', str(paths.work('reference_checks'))))
FATE_EXPORTS = paths.work('fate', 'record-exports')     # the fate pipeline's truth and distribution files
COSPAR_THRESH = 0.1                                  # the CoSpar protocol's fate-bias threshold
_M = {}


def log(msg):
    print(f'[wot-inductive {time.strftime("%H:%M:%S")}] {msg}', flush=True)


def FD():
    """The fate pipeline (read only: its workspace is the default one)."""
    return importlib.import_module('experiments.fate.pipeline')


def env_record():
    return {'utc': FD().now(), 'host': os.uname().nodename, 'slurm_job': os.environ.get('SLURM_JOB_ID'),
            'runtime': str(paths.repo()), 'runtime_head': git_head(paths.repo()),
            'core_head': git_head(paths.repo('src', 'cellworldmodel')),
            'script_sha256': FD().sha(Path(__file__).resolve()), 'threads': os.environ.get('OMP_NUM_THREADS')}


def arr_sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


# ------------------------------------------------------------------------------------------------ inductive WOT

def e3(threads):
    """WOT (inductive) and its per-cell fate scores (calibrated information gain, AUROC, r, LARRY protocols)."""
    from sklearn.neighbors import NearestNeighbors
    D = FD()
    sc = D.SC()
    m = D.CH('s2xeX')
    partner = D.pool_masks()['partner']
    saved = (m.M()['diag'].Context, m.M()['ef'].val_context)   # the diagnosis modules are shared with the scorer
    D.dedup_diagnosis_pools(m, partner)                 # the WOT (default) contexts (stage_wot), undone before scoring
    out = {'utc': D.now(), 'environment': env_record(), 'plan_sha256_s2xe_fate': None, 'gates': {}}
    with m.limit_threads(threads):
        mods = m.M()
        diag, ef = mods['diag'], mods['ef']
        params = diag.PARAMETERS['wot']
        ctx = diag.Context()
        g = ctx.growth()
        vctx = ef.val_context(ctx, ef.load_evalsets()[0])
        X = m.rep_array().astype(np.float64)
        meta = m.metadata()
        t = meta['time'].astype(float).to_numpy()
        split = meta['split'].astype(str).to_numpy()
        coarse = ctx.coarse
        keep = m.pool_keep(len(t))
        src2 = np.where(np.isclose(t, m.SOURCE_TIME) & (split == 'train') & keep)[0]
        if not np.isfinite(g[src2]).all():
            raise SystemExit('growth is missing for a training source')
        with np.load(m.TABLES / 'D1-r1-s0.npz') as z:                      # check: the round-1 table's training sources
            tab_src = np.load(m.SPACE_CFG[m.SPACE]['kept_rows'])[z['2_4__source_rows']]
        out['gates']['training_sources_equal_D1_r1_table'] = bool(np.array_equal(np.sort(tab_src), src2))
        out['n_training_sources'] = int(len(src2))
        mu, sd = m.standardization(m.rep_array(), split)
        zs = ((m.rep_array() - mu) / sd).astype(np.float32)
        nn = NearestNeighbors(n_neighbors=20).fit(zs[src2])
        stored = m.fixed_arrays('WOT')
        arrays, steps, cache = {}, {}, {}
        for kind, c in (('test', ctx), ('val', vctx)):
            t0 = time.time()
            d4 = np.sort(np.random.default_rng(m.WOT_DRAW_SEEDS[0]).choice(c.pool4, m.WOT_DRAWS, replace=False))
            d6 = np.sort(np.random.default_rng(m.WOT_DRAW_SEEDS[1]).choice(c.pool6, m.WOT_DRAWS, replace=False))
            key = (arr_sha(d4), arr_sha(d6))
            if key not in cache:
                pi46, info46 = m.P2.wot_step(X, d4, d6, g, params)
                pi24, info24 = m.P2.wot_step(X, src2, d4, g, params)
                cache[key] = (pi46, pi24 / pi24.sum(1, keepdims=True), {'step_46': info46, 'step_24_train': info24})
                del pi24
            pi46, t24, info = cache[key]
            # check: WOT (default) recomputed on the same draws and pi46 equals the stored row
            dchain = m.P2.wot_chain(X, c.test_rows, d4, d6, g, params, pi46=pi46)
            f4d, f6d = m.P2.fates(dchain, coarse, d4, d6)
            out['gates'][f'wot_default_{kind}_max_abs_diff'] = max(
                float(np.abs(f4d[c.source_pos] - stored[f'{kind}_t4']).max()),
                float(np.abs(f6d[c.source_pos] - stored[f'{kind}_t6']).max()))
            del dchain
            rows_ = c.test_rows[c.source_pos]
            nbr = nn.kneighbors(zs[rows_], return_distance=False)
            oh4, oh6 = m.P2.onehot6(coarse[d4]), m.P2.onehot6(coarse[d6])
            p46 = pi46 @ oh6
            q_f4, q_f6 = np.empty((len(rows_), oh4.shape[1])), np.empty((len(rows_), oh6.shape[1]))
            for i0 in range(0, len(rows_), 256):
                q = t24[nbr[i0:i0 + 256]].mean(1)
                q_f4[i0:i0 + 256] = q @ oh4
                q_f6[i0:i0 + 256] = q @ p46
            arrays[f'{kind}_t4'], arrays[f'{kind}_t6'] = q_f4, q_f6 / q_f6.sum(1, keepdims=True)
            steps[kind] = {'d4_sha256': key[0], 'd6_sha256': key[1], 'n_sources_scored': int(len(rows_)),
                           'seconds': round(time.time() - t0, 1), **{k: v for k, v in info.items()}}
            log(f'{kind}: inductive WOT done ({steps[kind]["seconds"]}s); WOT (default) check '
                f'{out["gates"][f"wot_default_{kind}_max_abs_diff"]:.2e}')
        out['steps'] = steps
        (R / 'e3').mkdir(parents=True, exist_ok=True)
        np.savez(R / 'e3' / 'wot-inductive.npz', **arrays)
        out['arrays_sha256'] = D.sha(R / 'e3' / 'wot-inductive.npz')
        m.M()['diag'].Context, m.M()['ef'].val_context = saved
        # the per-cell fate scorer: round 2 at lambda*, WOT (default), inductive WOT
        r2 = sc.star().get('D1-r2', 'D1-r2')
        avail = sc.available_rows()
        rows = {r2: avail[r2], 'WOT': avail['WOT'], 'WOT-ind': [(None, arrays)]}
        pairs = [(r2, 'WOT-ind'), ('WOT-ind', 'WOT'), (r2, 'WOT')]
        cal = sc.CalEval(partner)
        res = sc.score_rows(rows, pairs, cal=cal)
        ref = D.read_json(D.FATE / 'score' / 'score.json')['endpoints']
        gate1 = {}
        for day in ('day6', 'day4'):
            for name in (r2, 'WOT'):
                a, b = res['endpoints'][day]['rows'][name], ref[day]['rows'][name]
                d_ = [abs(a['calibrated_ig']['estimate'] - b['calibrated_ig']['estimate']),
                      *[abs(x - y) for x, y in zip(a['calibrated_ig']['ci95'], b['calibrated_ig']['ci95'])]]
                if day == 'day6':
                    d_ += [abs(a['neu_mo'][k] - b['neu_mo'][k]) for k in ('auroc', 'r')]
                    d_ += [abs(x - y) for x, y in zip(a['neu_mo']['auroc_ci95'], b['neu_mo']['auroc_ci95'])]
                gate1[f'{day}|{name}'] = max(d_)
        out['gates']['score_json_max_abs_diff'] = gate1
        out['neu_mo_p'] = neu_mo_p(sc, rows, pairs, res)
        out['larry'] = larry_protocol(D, sc, rows, r2)
        out['score'] = res
    D.write_json(R / 'e3' / 'e3.json', out)
    keep_keys = {'utc', 'environment', 'gates', 'n_training_sources', 'steps', 'arrays_sha256', 'neu_mo_p', 'larry'}
    summary = {k: v for k, v in out.items() if k in keep_keys}
    summary['readings'] = {day: {'rows': {n: {'ig': e['rows'][n]['calibrated_ig']['estimate'],
                                              'ci95': e['rows'][n]['calibrated_ig']['ci95'],
                                              **({'auroc': e['rows'][n]['neu_mo']['auroc'],
                                                  'auroc_ci95': e['rows'][n]['neu_mo']['auroc_ci95'],
                                                  'r': e['rows'][n]['neu_mo']['r'], 'r_ci95': e['rows'][n]['neu_mo']['r_ci95']}
                                                 if 'neu_mo' in e['rows'][n] else {})} for n in rows},
                                 'contrasts': {k: {kk: {x: v[x] for x in v if x in ('difference', 'ci95', 'p_one_sided_greater',
                                                                                    'per_seed', 'reading')}
                                                   for kk, v in cc.items()} for k, cc in e['comparisons'].items()}}
                           for day, e in res['endpoints'].items()}
    summary['score_file'], summary['score_sha256'] = str(R / 'e3' / 'e3.json'), D.sha(R / 'e3' / 'e3.json')
    D.write_json(R / 'e3' / 'e3-readings.json', summary)
    log(f'inductive WOT done; checks {json.dumps(out["gates"])}')


def neu_mo_p(sc, rows, pairs, res):
    """score_rows' day-6 Neu vs Mo AUROC and r bootstrap (copied lines) for the pairs, with the one-sided p of
    'difference > 0' from the bootstrap standard error; the estimates and intervals are checked against score_rows."""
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
    for name, r in rows.items():
        S = [A.neumo_scores(a['test_t6'])[sel['src_index']][fin] for _, a in r]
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
            out[f'{X} - {Y}|{key}'] = {'difference': est, 'ci95': cell[key]['ci95'], 'se_bootstrap': se,
                                       'p_one_sided_greater': float(c_f.normal_sf(est / se)) if se > 0 else None,
                                       'check_ci_max_abs_diff': max(abs(lo - cell[key]['ci95'][0]), abs(hi - cell[key]['ci95'][1]))}
    return out


def larry_protocol(D, sc, rows, r2):
    """figure_computations.stage_t1's LARRY-protocol half on the three rows: Pearson r of the predicted Neu share with
    the clones' Neu share on the Cd34-detected (204) and all (331) day-2 test sources, 2,000 clone resamples; contrasts
    with the one-sided p of 'difference > 0' from the bootstrap standard error; checked against the stored t1.json."""
    fg = importlib.import_module('experiments.fate.figure_computations')
    fg.D = D
    fc = fg.FC('s2xe')
    c_f, A = fc.cf(), fc.AV1()
    ev = fc.evalset()
    src, sclone = ev['source_rows'], ev['source_clone']
    truth = ev['clone_neu_fraction'][sclone]
    fin = np.isfinite(truth)
    cd = fc.cd34_arrays()
    subsets = {'cd34': np.where(fin & cd['detected'][src])[0], 'all': np.where(fin)[0]}
    names = {r2: 'D1-r2', 'WOT': 'WOT', 'WOT-ind': 'WOT-ind'}
    scores = {n: {s: A.neumo_scores(a['test_t6']) for s, a in rows[n]} for n in names}
    t1 = D.read_json(D.FATE / 'score' / 'fig' / 't1.json')['larry']
    out = {}
    for key, idx in subsets.items():
        y = truth[idx]
        Wb, n_cl = fc.clone_weights(sclone[idx])
        block = fc.r_block(scores, idx, y, Wb)
        rr = {n: {'r': float(np.mean(list(per.values()))), 'r_ci95': fc.ci(boot), 'per_seed': {str(s): v for s, v in per.items()}}
              for n, (per, boot) in block.items()}
        gate = {n: max(abs(rr[n]['r'] - t1[key]['rows'][names[n]]['r']),
                       *[abs(a - b) for a, b in zip(rr[n]['r_ci95'], t1[key]['rows'][names[n]]['r_ci95'])])
                for n in (r2, 'WOT')}
        con = {}
        for X, Y in ((r2, 'WOT-ind'), ('WOT-ind', 'WOT')):
            (px, bx), (py, by) = block[X], block[Y]
            db = bx - by
            est = float(np.mean(list(px.values())) - np.mean(list(py.values())))
            se = float(np.std(db, ddof=1))
            ps = [float(px[s] - py[None]) if None in py else None for s in px]
            con[f'{X} - {Y}'] = {'difference': est, 'ci95': fc.ci(db), 'se_bootstrap': se,
                                 'p_one_sided_greater': float(c_f.normal_sf(est / se)) if se > 0 else None,
                                 'per_seed': ps}
        out[key] = {'n_cells': int(len(idx)), 'n_clones': n_cl, 'rows': rr, 'contrasts': con, 'gate_t1_max_abs_diff': gate}
        log(f'LARRY {key}: ' + '; '.join(f'{n} {v["r"]:+.3f}' for n, v in rr.items()))
    return out


# ------------------------------------------------------------------------------------------------ CoSpar protocol


def e3_cospar():
    """Copy of the CoSpar protocol of the fate-split readings (experiments.analyses.fate_splits): Pearson R of CoSpar's
    fate bias (norm-sum over the 939 test sources, threshold 0.1) of the day-6 class fractions against the protocol
    truth of the 252 cells; R is the seed mean; 2,000 cell resamples and 2,000 clone resamples (default_rng(20261010)
    each), the same for every row. The rows are read from the fate pipeline's distribution export as the fate-split
    readings do (smoothed = (64 p + 0.5) / 67 in float32, inverted; 64-sample rows rounded back to counts); inductive
    WOT goes through the same float32 round trip. Intervals: the cell resamples (that protocol's convention) and the
    clone resamples (the LARRY protocols' resampling unit); the one-sided p of a difference from each resampling's
    standard error, in the direction fixed before scoring (round 2 higher; inductive WOT lower than WOT (default)).
    Check: round 2, WOT (default) and their difference equal the stored fate-split numbers (RBPREP_VALUES, default
    R/e3/values-fate-splits-cospar.json) within 1e-12."""
    D = FD()
    sc = D.SC()
    c_f = sc.cf()
    CS = importlib.import_module('experiments.baselines.cospar_runner')
    classes = list(c_f.CLASSES)
    NEU, MO = classes.index('Neutrophil'), classes.index('Monocyte')

    def read_csv(path):
        with open(path, newline='') as h:
            return list(csv.DictReader(h))
    truth_rows = read_csv(FATE_EXPORTS / 'truth-weinreb.csv')
    clone = np.array([int(r['clone']) for r in truth_rows])
    tc = read_csv(FATE_EXPORTS / 'truth-cospar252.csv')
    cidx = np.array([int(r['index']) for r in tc])
    truth = np.array([float(r['protocol_truth']) for r in tc])
    groups = clone[cidx]
    rng = np.random.default_rng(20261010)
    cell_draws = [rng.integers(0, len(cidx), len(cidx)) for _ in range(2000)]
    u, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == k) for k in range(len(u))]
    rng = np.random.default_rng(20261010)
    clone_draws = [np.concatenate([members[k] for k in rng.integers(0, len(u), len(u))]) for _ in range(2000)]
    Z = np.load(FATE_EXPORTS / 'weinreb-dist-day6.npz')
    if [str(c) for c in Z['classes']] != classes:
        raise SystemExit('class order of the distribution export differs')
    star = sc.star()
    r2 = star.get('D1-r2', 'D1-r2')

    def raw(s):                                        # as the fate-split readings' raw()
        s = np.asarray(s, dtype=np.float64)
        p = np.clip((67.0 * s - 0.5) / 64.0, 0.0, None)
        counts = 64 * p
        if np.abs(counts - np.round(counts)).max() < 1e-4:
            p = np.round(counts) / 64
        return p
    rows = {}
    for name in (r2, 'WOT'):
        seeds = sorted({k.split('|')[1] for k in Z.files if k.startswith(name + '|') and k.endswith('|smoothed')})
        rows[name] = [raw(Z[f'{name}|{s}|smoothed']) for s in seeds]
    with np.load(R / 'e3' / 'wot-inductive.npz') as w:
        ind = np.asarray(w['test_t6'], dtype=np.float64)
    rows['WOT-ind'] = [raw(np.float32((64 * ind + 0.5) / 67))]
    rows['WOT-ind (float64)'] = [ind]
    est, bc, bk, per = {}, {}, {}, {}
    for name, ps in rows.items():
        biases = [CS.cospar_bias(p[:, NEU], p[:, MO], COSPAR_THRESH)[cidx] for p in ps]
        per[name] = [CS.pearson(b, truth) for b in biases]
        est[name] = float(np.mean(per[name]))
        bc[name] = np.array([np.mean([CS.pearson(b[i], truth[i]) for b in biases]) for i in cell_draws])
        bk[name] = np.array([np.mean([CS.pearson(b[i], truth[i]) for b in biases]) for i in clone_draws])

    def q(b):
        b = b[np.isfinite(b)]
        return [float(x) for x in np.quantile(b, [0.025, 0.975])], float(b.std(ddof=1))

    def row(name):
        (lo, hi), se = q(bc[name])
        (klo, khi), kse = q(bk[name])
        return {'R': est[name], 'ci95_cells': [lo, hi], 'se_cells': se, 'ci95_clones': [klo, khi], 'se_clones': kse,
                'per_seed': per[name]}

    def diff(x, y, direction):
        d = est[x] - est[y]
        (lo, hi), se = q(bc[x] - bc[y])
        (klo, khi), kse = q(bk[x] - bk[y])
        sgn = 1.0 if direction == 'greater' else -1.0
        ps = [a - per[y][0] for a in per[x]] if len(per[y]) == 1 else [a - b for a, b in zip(per[x], per[y])]
        return {'difference': d, 'ci95_cells': [lo, hi], 'ci95_clones': [klo, khi], 'direction': direction,
                'p_one_sided_cells': float(c_f.normal_sf(sgn * d / se)), 'p_one_sided_clones': float(c_f.normal_sf(sgn * d / kse)),
                'per_seed': ps}
    out = {'utc': D.now(), 'environment': env_record(), 'n_cells': int(len(cidx)), 'n_clones': int(len(u)),
           'threshold': COSPAR_THRESH, 'rows': {n: row(n) for n in rows},
           'contrasts': {f'{r2} - WOT-ind': diff(r2, 'WOT-ind', 'greater'), 'WOT-ind - WOT': diff('WOT-ind', 'WOT', 'less'),
                         f'{r2} - WOT': diff(r2, 'WOT', 'greater')}}
    vj = json.loads((Path(os.environ.get('RBPREP_VALUES', str(R / 'e3' / 'values-fate-splits-cospar.json')))).read_text())
    ref = {r2: vj['rows']['round 2'], 'WOT': vj['rows']['WOT (default)']}
    gate = {n: max(abs(out['rows'][n]['R'] - ref[n]['value']),
                   *[abs(a - b) for a, b in zip(out['rows'][n]['ci95_cells'], ref[n]['ci95'])],
                   *[abs(a - b) for a, b in zip(out['rows'][n]['ci95_clones'], ref[n]['ci95_clone'])]) for n in ref}
    dref = vj['diff']['round 2 - WOT (default)']
    c = out['contrasts'][f'{r2} - WOT']
    gate['round 2 - WOT'] = max(abs(c['difference'] - dref['value']), *[abs(a - b) for a, b in zip(c['ci95_cells'], dref['ci95'])],
                                *[abs(a - b) for a, b in zip(c['ci95_clones'], dref['ci95_clone'])])
    out['gate_values_max_abs_diff'] = gate
    out['gate_pass'] = bool(max(gate.values()) <= 1e-12)
    D.write_json(R / 'e3' / 'e3-cospar.json', out)
    log(f'CoSpar protocol: ' + '; '.join(f'{n} {v["R"]:+.4f}' for n, v in out['rows'].items()) + f'; check {gate}')
    if not out['gate_pass']:
        raise SystemExit('CoSpar protocol check failed')


def e3_export():
    """The per-protocol numbers of the three rows (round 2 at lambda*, WOT (default), inductive WOT) and their two
    contrasts, with the day-6 per-cell metrics -> R/e3/e3-protocols.{json,csv}."""
    D = FD()
    rd = D.read_json(R / 'e3' / 'e3-readings.json')
    cs = D.read_json(R / 'e3' / 'e3-cospar.json')
    r2 = [k for k in rd['readings']['day6']['rows'] if k.startswith('D1-r2')][0]
    names = {r2: 'round 2', 'WOT': 'WOT (default)', 'WOT-ind': 'inductive WOT'}
    out = {'utc': D.now(), 'note': ('Weinreb day 6; round 2 = lambda* = 3, three seeds '
                                    '(seed mean); intervals: LARRY = 2,000 clone resamples, CoSpar = 2,000 cell and 2,000 '
                                    'clone resamples, Table 1 metrics = 2,000 clone resamples; they contain resampling '
                                    'variation only, not seed-to-seed variation; one-sided p from the resampling standard '
                                    'error (normal approximation) in the direction given per contrast'),
           'source_files': {'readings': str(R / 'e3' / 'e3-readings.json'), 'cospar': str(R / 'e3' / 'e3-cospar.json')},
           'protocols': {}, 'table1_day6': {}}
    for key, label in (('cd34', 'LARRY Cd34+'), ('all', 'LARRY all')):
        b = rd['larry'][key]
        con = {}
        for ck, lab, direction in ((f'{r2} - WOT-ind', 'round 2 - inductive WOT', 'greater'),
                                   ('WOT-ind - WOT', 'inductive WOT - WOT (default)', 'less')):
            c = b['contrasts'][ck]
            p = c['p_one_sided_greater'] if direction == 'greater' else 1.0 - c['p_one_sided_greater']
            con[lab] = {'difference': c['difference'], 'ci95_clones': c['ci95'], 'p_one_sided_clones': p,
                        'direction': direction, 'per_seed': c['per_seed']}
        out['protocols'][label] = {
            'n_cells': b['n_cells'], 'n_clones': b['n_clones'], 'resampling': 'clones (2,000, seed 20260924)',
            'rows': {names[n]: {'r': v['r'], 'ci95_clones': v['r_ci95'], 'per_seed': v['per_seed']} for n, v in b['rows'].items()},
            'contrasts': con}
    out['protocols']['CoSpar'] = {
        'n_cells': cs['n_cells'], 'n_clones': cs['n_clones'],
        'resampling': 'cells (2,000, the protocol convention) and clones (2,000), default_rng(20261010)',
        'rows': {names[n]: v for n, v in cs['rows'].items() if n in names},
        'contrasts': {'round 2 - inductive WOT': cs['contrasts'][f'{r2} - WOT-ind'],
                      'inductive WOT - WOT (default)': cs['contrasts']['WOT-ind - WOT']}}
    d6 = rd['readings']['day6']
    for n, lab in names.items():
        v = d6['rows'][n]
        out['table1_day6'][lab] = {k: v[k] for k in ('ig', 'ci95', 'auroc', 'auroc_ci95', 'r', 'r_ci95')}
    for (x, y), lab, direction in (((r2, 'WOT-ind'), 'round 2 - inductive WOT', 'greater'),
                                   (('WOT-ind', 'WOT'), 'inductive WOT - WOT (default)', 'less')):
        c = d6['contrasts'][f'{x} - {y}']['calibrated_ig']
        p = c['p_one_sided_greater'] if direction == 'greater' else 1.0 - c['p_one_sided_greater']
        out['table1_day6'][lab] = {'calibrated_ig': {'difference': c['difference'], 'ci95': c['ci95'], 'per_seed': c['per_seed'],
                                                     'direction': direction, 'p_one_sided': p}}
        for m in ('auroc', 'r'):
            t = rd['neu_mo_p'][f'{x} - {y}|{m}']
            pp = t['p_one_sided_greater'] if direction == 'greater' else 1.0 - t['p_one_sided_greater']
            out['table1_day6'][lab][m] = {'difference': t['difference'], 'ci95': t['ci95'], 'direction': direction,
                                          'p_one_sided': pp}
    D.write_json(R / 'e3' / 'e3-protocols.json', out)
    with open(R / 'e3' / 'e3-protocols.csv', 'w', newline='') as h:
        wr = csv.writer(h)
        wr.writerow(['protocol', 'item', 'value', 'ci95_cells_lo', 'ci95_cells_hi', 'ci95_clones_lo', 'ci95_clones_hi',
                     'p_one_sided_cells', 'p_one_sided_clones', 'direction', 'n_cells', 'n_clones'])
        for pname, pb in out['protocols'].items():
            for rn, v in pb['rows'].items():
                wr.writerow([pname, rn, v.get('r', v.get('R')), *v.get('ci95_cells', ['', '']), *v['ci95_clones'], '', '',
                             '', pb['n_cells'], pb['n_clones']])
            for cn, v in pb['contrasts'].items():
                wr.writerow([pname, cn, v['difference'], *v.get('ci95_cells', ['', '']), *v['ci95_clones'],
                             v.get('p_one_sided_cells', ''), v['p_one_sided_clones'], v['direction'], pb['n_cells'],
                             pb['n_clones']])
    log(f'export -> {R / "e3" / "e3-protocols.json"}')


def main():
    ap = argparse.ArgumentParser(prog='python -m experiments.fate.wot_inductive')
    sub = ap.add_subparsers(dest='stage', required=True)
    p = sub.add_parser('e3')
    p.add_argument('--threads', type=int, default=4)
    sub.add_parser('e3-cospar')
    sub.add_parser('e3-export')
    a = ap.parse_args()
    {'e3': lambda: e3(a.threads), 'e3-cospar': e3_cospar, 'e3-export': e3_export}[a.stage]()


if __name__ == '__main__':
    main()
