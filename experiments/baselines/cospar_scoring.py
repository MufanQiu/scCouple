#!/usr/bin/env python3
"""CoSpar as a barcode-free baseline of per-cell fate prediction, scored both ways: in our protocol and in CoSpar's.

CoSpar: Wang, Herriges, Hurley, Kotton and Klein, Nat. Biotechnol. 40:1066-1074 (2022).  CPU only: nothing is trained
and nothing is sampled.  The CoSpar maps come from the official package in CoSpar's own Python environment
(``experiments/baselines/cospar_runner.py``); this module runs in the project environment and only reads them.

  prep        the CoSpar cell sets: for the test and the validation context of the WOT run in the adapted space, its
              day-2 sources and its 12,000 day-4 / 12,000 day-6 draws (pools 'diag' = WOT's pools without the
              test-clone cells; pools 'models' = every training-split cell, the secondary run), the raw coordinates of
              the adapted space, coarse labels
  gate-cells  check GT-cells: the WOT chain on exactly these cell sets reproduces the WOT row (wot-diag.npz)
  collect     our protocol: CoSpar maps -> fate arrays exactly as for the transport rows (annotations of the coupled
              later cells, the scorer's smoothing); calibrated IG of every CoSpar row; check GT-rows (the reused readers
              reproduce the per-cell scoring module's numbers of the comparison rows)
  score       our protocol: the comparison-table row (calibrated IG with 95% clone bootstrap, assignment value with
              1,000 permutations, Neu-vs-Mo AUROC and Pearson r over the 168 sources, resolution DSC) and the paired
              differences
  t3          CoSpar's protocol (uni-fate clone truth, Eq. 2, Pearson R) on CoSpar's scored cells that are our day-2
              test sources, with a cell bootstrap and the split-half ceiling
  report      readings and tables (OUT/results.json, OUT/results.md)

Order: prep, then ``cospar_runner.py s2xa`` on every cell set, gate-cells, collect, score; for t3 first
``cospar_runner.py repro``, ``repro-score`` and ``truth-ours``.  Outputs under $COSPAR_ROOT (default <work>/cospar);
the inputs written by other modules are only read.  CPU only, at most 8 threads by default.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np

from experiments.common import paths
from experiments.common.io import ci, git_head, now, npz, read_json, sha

WORK = paths.repo()
ROOT = Path(os.environ.get('COSPAR_ROOT', str(paths.work('cospar'))))
OUT = ROOT / 'out'
INPUTS = ROOT / 'inputs'
RUNS = ROOT / 'runs'
SEEDS = (0, 1, 2)
ENDS = (6.0, 4.0)
N_PERM = 1000
PERM_SEED = 20261009                               # the per-cell scoring module's permutations (default_rng([PERM_SEED, T]))
POOLS = ('diag', 'models')
KINDS = ('test', 'val')

ASSIGN = paths.work('per_cell_scoring')


def log(msg):
    print(f'[cospar-scoring {time.strftime("%H:%M:%S")}] {msg}', flush=True)


def clean(v):
    if isinstance(v, dict):
        return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, np.ndarray):
        return clean(v.tolist())
    if isinstance(v, (np.floating, float)):
        return None if not np.isfinite(v) else float(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, Path):
        return str(v)
    return v


def write_json(path, value, exist_ok=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not exist_ok and path.exists():
        raise SystemExit(f'{path} exists')
    tmp = path.with_suffix(f'.tmp{os.getpid()}')
    tmp.write_text(json.dumps(clean(value), indent=1, ensure_ascii=False, allow_nan=False) + '\n')
    os.replace(tmp, path)


def env():
    out = {'python': sys.version.split()[0], 'host': platform.node(), 'numpy': np.__version__, 'utc': now(),
           'threads': os.environ.get('OMP_NUM_THREADS'), 'runtime': str(WORK), 'runtime_head': git_head(WORK),
           'core_head': git_head(WORK / 'src' / 'cellworldmodel'), 'script_sha256': sha(Path(__file__).resolve())}
    for mod in ('scipy', 'sklearn'):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:                                    # noqa: BLE001
            out[mod] = None
    return out


def limit_threads(n):
    from threadpoolctl import threadpool_limits
    return threadpool_limits(limits=n)


# ------------------------------------------------------------------------------------------------ reused modules

_M = {}


def WF():
    """The self-coupling core module in the adapted space (read only: only its readers, contexts and scorer are
    called)."""
    if 'wf' not in _M:
        space = os.environ.setdefault('CWM_WOTFREE_SPACE', 's2xa')
        if space != 's2xa' or 'CWM_WOTFREE_ROOT' in os.environ:
            raise SystemExit('the self-coupling module must read its own work directory of the adapted space')
        from experiments.self_coupling import core
        _M['wf'] = core
    return _M['wf']


def AV1():
    """The per-cell scoring module (its readers, permutation and decomposition code; its outputs are read only from its
    own work directory)."""
    if 'av' not in _M:
        if 'ASSIGN_ROOT' in os.environ:
            raise SystemExit('ASSIGN_ROOT must be unset: the per-cell scoring module is read from its own work directory')
        from experiments.fate import per_cell_scoring
        _M['av'] = per_cell_scoring
    return _M['av']


def cf():
    return WF().M()['cf']


def ef():
    return WF().M()['ef']


# ------------------------------------------------------------------------------------------------ prep (cell sets)


def contexts():
    W = WF()
    mods = W.M()
    diag, e = mods['diag'], mods['ef']
    ctx = diag.Context()
    vctx = e.val_context(ctx, e.load_evalsets()[0])
    return ctx, vctx


def draws(W, c, pools, t, split):
    """The pools and draws of the WOT variant of the self-coupling diagnostics (pools 'diag' = the context's;
    'models' = every training cell)."""
    if pools == 'models':
        p4 = np.where(np.isclose(t, 4.0) & (split == 'train'))[0]
        p6 = np.where(np.isclose(t, 6.0) & (split == 'train'))[0]
    else:
        p4, p6 = c.pool4, c.pool6
    d4 = np.sort(np.random.default_rng(W.WOT_DRAW_SEEDS[0]).choice(p4, W.WOT_DRAWS, replace=False))
    d6 = np.sort(np.random.default_rng(W.WOT_DRAW_SEEDS[1]).choice(p6, W.WOT_DRAWS, replace=False))
    return d4, d6


def cells_path(pools, kind):
    return INPUTS / f'cells-{pools}-{kind}.npz'


def stage_prep():
    W = WF()
    ctx, vctx = contexts()
    X = W.rep_array()
    meta = W.metadata()
    t = meta['time'].astype(float).to_numpy()
    split = meta['split'].astype(str).to_numpy()
    rec = {'utc': now(), 'space': 's2xa', 'representation_sha256': W.SPACE_CFG['s2xa']['sha256'], 'sets': {}}
    INPUTS.mkdir(parents=True, exist_ok=True)
    for pools in POOLS:
        for kind, c in (('test', ctx), ('val', vctx)):
            d4, d6 = draws(W, c, pools, t, split)
            src = np.asarray(c.test_rows)
            rows = np.concatenate([src, d4, d6]).astype(np.int64)
            if len(np.unique(rows)) != len(rows):
                raise SystemExit('a cell is in two time points of one set')
            tcode = np.concatenate([np.full(len(src), 2), np.full(len(d4), 4), np.full(len(d6), 6)])
            if not (np.allclose(t[src], 2.0) and np.allclose(t[d4], 4.0) and np.allclose(t[d6], 6.0)):
                raise SystemExit('time points differ from the metadata')
            path = cells_path(pools, kind)
            np.savez(path, rows=rows, time=tcode, coords=X[rows].astype(np.float32), coarse=ctx.coarse[rows],
                     n_src=np.array(len(src)), source_pos=np.asarray(c.source_pos), src=src, d4=d4, d6=d6)
            rec['sets'][f'{pools}-{kind}'] = {'path': str(path), 'sha256': sha(path), 'n_sources': int(len(src)),
                                              'n_exported_sources': int(len(c.source_pos)), 'n_d4': int(len(d4)),
                                              'n_d6': int(len(d6)),
                                              'd4_sha256': hashlib.sha256(d4.tobytes()).hexdigest(),
                                              'd6_sha256': hashlib.sha256(d6.tobytes()).hexdigest()}
            log(f'prep {pools}-{kind}: {len(src)} sources ({len(c.source_pos)} exported), {len(d4)} + {len(d6)} targets')
    rec['environment'] = env()
    write_json(INPUTS / 'cells.json', rec)


def stage_gate_cells(threads):
    """Check GT-cells: P2.wot_chain on the saved 'diag' cell sets (raw coordinates of the adapted space, KEGG growth,
    WOT parameters) gives the WOT row's arrays (wot-diag.npz) to 1e-12, so the CoSpar runs see exactly WOT's cells."""
    W = WF()
    mods = W.M()
    diag = mods['diag']
    params = diag.PARAMETERS['wot']
    ctx = diag.Context()
    g = ctx.growth()
    X = W.rep_array().astype(np.float64)
    base = W.fixed_arrays('WOT')
    out = {'utc': now(), 'rows': {}}
    with limit_threads(threads):
        for kind in KINDS:
            z = npz(cells_path('diag', kind))
            f4, f6 = W.P2.fates(W.P2.wot_chain(X, z['src'], z['d4'], z['d6'], g, params), ctx.coarse, z['d4'], z['d6'])
            sp = z['source_pos']
            d = max(float(np.abs(f4[sp] - base[f'{kind}_t4']).max()), float(np.abs(f6[sp] - base[f'{kind}_t6']).max()))
            out['rows'][kind] = {'max_abs_diff': d}
            log(f'GT-cells {kind}: max abs diff {d:.2e}')
    out['pass'] = all(v['max_abs_diff'] <= 1e-12 for v in out['rows'].values())
    out['environment'] = env()
    write_json(OUT / 'gate-cells.json', out)
    if not out['pass']:
        raise SystemExit('GT-cells failed: stop and report')


# ------------------------------------------------------------------------------------------------ our protocol: collect

COSPAR_ROWS = {                    # name -> (pools, OT cost, map, run suffix)  [map 'cospar' = CoSpar, 'ot' = its OT init]
    'CoSpar-SPD': ('diag', 'SPD', 'cospar', ''),
    'CoSpar-SPD-models': ('models', 'SPD', 'cospar', ''),
    'OT-SPD': ('diag', 'SPD', 'ot', ''),
    'OT-GED': ('diag', 'GED', 'ot', ''),
    # post hoc, descriptive, in no reading: the full-data tutorial's Part III setting in our protocol
    'CoSpar-GED-tutorial': ('diag', 'GED', 'cospar', '-tutorial'),
    'CoSpar-SPD-tutorial': ('diag', 'SPD', 'cospar', '-tutorial'),
}
PRIMARY = 'CoSpar-SPD'
DESCRIPTIVE = ('OT-SPD', 'OT-GED', 'CoSpar-GED-tutorial', 'CoSpar-SPD-tutorial')
COMPARE = ('D1-r2', 'WOT', 'L-e')
LABEL = {'CoSpar-SPD': 'CoSpar state-only, SPD (primary)',
         'CoSpar-SPD-models': 'CoSpar state-only, SPD, test-clone later cells in the targets',
         'OT-SPD': 'plain OT (CoSpar initialization), SPD', 'OT-GED': 'plain OT (CoSpar initialization), GED',
         'CoSpar-GED-tutorial': 'CoSpar, tutorial Part III setting (days 2+4 merged), GED (post hoc)',
         'CoSpar-SPD-tutorial': 'CoSpar, tutorial Part III setting (days 2+4 merged), SPD (post hoc)',
         'D1-r2': 'the model, round 2', 'WOT': 'WOT, default', 'L-e': 'the model, round 0'}


def run_dir(pools, kind, cost, later, suffix=''):
    return RUNS / f's2xa-{pools}-{kind}-{cost}-d{later}{suffix}'


def cospar_arrays(name):
    """Fate arrays of a CoSpar row: per source, the map row normalized to 1, summed over the coarse classes of the later
    cells (transport rows' rule); a source whose row is all zero gets the class composition of the run's later cells."""
    pools, cost, which, suffix = COSPAR_ROWS[name]
    arrays, info = {}, {}
    for later in (6, 4):
        runs = {k: run_dir(pools, k, cost, later, suffix) for k in KINDS}
        if not all((d / 'run.json').exists() for d in runs.values()):
            info[f'd{later}'] = 'not run'
            continue
        for kind, d in runs.items():
            rec = read_json(d / 'run.json')
            if sha(d / 'classsums.npz') != rec['classsums_sha256']:
                raise SystemExit(f'{d}: classsums changed')
            z = npz(d / 'classsums.npz')
            c = npz(cells_path(pools, kind))
            n_src = int(c['n_src'])
            tgt = c['d6'] if later == 6 else c['d4']
            if not (np.array_equal(z['src_rows'], c['src']) and np.array_equal(z['tgt_rows'], tgt)):
                raise SystemExit(f'{d}: map rows / columns differ from the cell set')
            off = n_src + (len(c['d4']) if later == 6 else 0)
            lab = c['coarse'][off:off + len(tgt)]
            pooled = np.bincount(lab, minlength=6) / len(lab)
            cs_, rs = z[which].astype(np.float64), z[f'{which}_rowsum'].astype(np.float64)
            zero = rs <= 0
            p = np.where(zero[:, None], pooled[None, :], cs_ / np.where(zero, 1.0, rs)[:, None])
            arrays[f'{kind}_t{later}'] = p[c['source_pos']]
            info[f'd{later}|{kind}'] = {'run': str(d), 'zero_rows_all_sources': int(zero.sum()),
                                        'zero_rows_exported_sources': int(zero[c['source_pos']].sum()),
                                        'classsums_sha256': rec['classsums_sha256'], 'seconds': rec['seconds']}
    return arrays, info


def row_list(name, T):
    """[(seed, weinreb_calibrated result, arrays)] of a row at endpoint T (CoSpar rows: one, no seed)."""
    Dm = WF().D()
    if name in COSPAR_ROWS:
        a, _ = cospar_arrays(name)
        if f'test_t{int(T)}' not in a:
            return None
        return [(None, Dm.weinreb_calibrated(a, name, T, 'first'), a)]
    return [(s, Dm.weinreb_calibrated(a, name, T, 'first'), a) for s, a in AV1().row_arrays(name)]


def stage_collect():
    c_f = cf()
    Dm = WF().D()
    assign_col = read_json(ASSIGN / 'out' / 'collect.json')
    out = {'utc': now(), 'rows': {}, 'runs': {}}
    gate = {}
    for name in COSPAR_ROWS:
        out['runs'][name] = cospar_arrays(name)[1]
    for T in ENDS:
        day = f'day{int(T)}'
        c = Dm.weinreb_context('first', T)
        for name in tuple(COSPAR_ROWS) + COMPARE:
            per = row_list(name, T)
            if per is None:
                out['rows'].setdefault(name, {})[day] = 'not run'
                continue
            s_cal = np.mean([r['s_cal'] for _, r, _ in per], 0)
            s_raw = np.mean([r['s_raw'] for _, r, _ in per], 0)
            out['rows'].setdefault(name, {})[day] = {
                'calibrated_ig': c_f.paired_clone_test(c['g'] - s_cal, c['weights']),
                'uncalibrated_ig': c_f.paired_clone_test(c['g'] - s_raw, c['weights']),
                'per_seed_calibrated': [float((c['g'] - r['s_cal']).mean()) for _, r, _ in per],
                'tb': [r['tb'] for _, r, _ in per]}
            if name in COMPARE:
                ref = assign_col['endpoints'][day]['rows'][name]['calibrated_ig']
                mine = out['rows'][name][day]['calibrated_ig']
                gate[f'{name}|{day}'] = max(abs(mine['estimate'] - ref['estimate']),
                                            *(abs(a - b) for a, b in zip(mine['ci95'], ref['ci95'])))
            v = out['rows'][name][day]['calibrated_ig']
            log(f'collect {day} {name}: calibrated IG {v["estimate"]:+.4f} [{v["ci95"][0]:+.4f}, {v["ci95"][1]:+.4f}]')
    out['GT_rows_ig'] = {'max_abs_diff': gate, 'pass': all(v <= 1e-12 for v in gate.values())}
    out['environment'] = env()
    write_json(OUT / 'collect.json', out)
    if not out['GT_rows_ig']['pass']:
        raise SystemExit(f'GT-rows (IG) failed: {gate}')


# ------------------------------------------------------------------------------------------------ our protocol: score


def three_seed(lo, hi, per_seed):
    return AV1().reading(lo, hi, per_seed)


def stage_score(n_boot_dsc=None):
    A = AV1()
    c_f, E = cf(), ef()
    Dm = WF().D()
    n_boot_dsc = n_boot_dsc or E.N_BOOT_DECOMP
    ref_av = read_json(ASSIGN / 'out' / 'assign.json')
    ref_au = read_json(ASSIGN / 'out' / 'auroc.json')
    ref_dsc = read_json(ASSIGN / 'out' / 'resolution.json')
    out = {'utc': now(), 'n_permutations': N_PERM, 'endpoints': {}, 'gates': {}}
    gate = {}
    for T in ENDS:
        tag, day = f't{int(T)}', f'day{int(T)}'
        c = Dm.weinreb_context('first', T)
        q, g, per, n, W, sel = c['q'], c['g'], c['per'], c['n'], c['weights'], c['sel']
        rows = {}
        for name in tuple(COSPAR_ROWS) + COMPARE:
            r = row_list(name, T)
            if r is not None:
                rows[name] = r
        res = {name: {} for name in rows}
        # calibrated IG and its contrasts
        scal = {name: {s: rr['s_cal'] for s, rr, _ in r} for name, r in rows.items()}
        smean = {name: np.mean(list(v.values()), 0) for name, v in scal.items()}
        for name in rows:
            res[name]['calibrated_ig'] = c_f.paired_clone_test(g - smean[name], W)
            res[name]['per_seed_ig'] = {str(s): float((g - v).mean()) for s, v in scal[name].items()}
        # assignment value (the per-cell scoring module's permutations)
        rng = np.random.default_rng([PERM_SEED, int(T)])
        perms = [rng.permutation(len(q)) for _ in range(N_PERM)]
        dmean, dseed = {}, {}
        for name, r in rows.items():
            plist = [rr['pcal'] for _, rr, _ in r]
            av, d = A.perm_detail(q, plist, g, per, perms)
            av['interval'] = c_f.paired_clone_test(d, W)
            dmean[name] = d
            dseed[name] = {}
            for s, rr, _ in r:
                avs, ds = A.perm_detail(q, [rr['pcal']], g, per, perms)
                dseed[name][s] = ds
                av.setdefault('per_seed', {})[str(s)] = avs['assignment_value']
            res[name]['assignment'] = av
            if name in COMPARE:
                ref = ref_av['endpoints'][day]['rows'][name]
                gate[f'AV|{name}|{day}'] = max(abs(av['assignment_value'] - ref['assignment_value']),
                                               *(abs(x - y) for x, y in zip(av['interval']['ci95'], ref['interval']['ci95'])))
        # resolution DSC (decomposition_paired of the per-cell scoring module)
        K = c_f.K
        prior_p = (c['prior_hat'] * (K + c_f.PSEUDO * c['prior_hat'].shape[1]) - c_f.PSEUDO) / K
        dec = {}
        for name, r in rows.items():
            items = [{'phat': rr['phat'], 'p': a[f'test_{tag}'][sel['src_index']]} for _, rr, a in r]
            dec[name] = A.decomposition_paired(items, sel, prior_p, n_boot_dsc)
            res[name]['dsc'] = {'estimate': dec[name]['log|dsc'][0], 'ci95': ci(dec[name]['log|dsc'][1]),
                                'mcb': dec[name]['log|mcb'][0], 'score': dec[name]['log|score'][0]}
            if name in COMPARE:
                ref = ref_dsc['endpoints'][day]['rows'][name]['log|dsc']
                gate[f'DSC|{name}|{day}'] = max(abs(res[name]['dsc']['estimate'] - ref['estimate']),
                                                *(abs(x - y) for x, y in zip(res[name]['dsc']['ci95'], ref['ci95'])))
            log(f'score {day} {name}: IG {res[name]["calibrated_ig"]["estimate"]:+.4f} AV '
                f'{res[name]["assignment"]["assignment_value"]:+.4f} DSC {res[name]["dsc"]["estimate"]:.4f}')
        # AUROC and r (day 6 only, as in the per-cell scoring module)
        auc_boot = {}
        if T == 6.0:
            with np.load(c_f.OUT / 'evalset.npz') as ev:
                truth_all = ev['clone_neu_fraction'][ev['source_clone'][sel['src_index']]]
            fin = np.isfinite(truth_all)
            truth = truth_all[fin]
            label = (truth > 0.5).astype(int)
            bw = W[:, c['pos'][fin]]
            for name, r in rows.items():
                S = [A.neumo_scores(a['test_t6'])[sel['src_index']][fin] for _, _, a in r]
                r_seed = [float(c_f.weighted_pearson(x, truth, np.ones(len(x)))[0]) for x in S]
                a_seed = [c_f.auroc(label, x) for x in S]
                rb = np.mean([c_f.weighted_pearson(x, truth, bw) for x in S], 0)
                ab = np.mean([[c_f.auroc(label, x, bw[b]) for b in range(bw.shape[0])] for x in S], 0)
                auc_boot[name] = (rb, ab)
                res[name]['neu_mo'] = {'auroc': float(np.mean(a_seed)), 'auroc_ci95': ci(ab), 'r': float(np.mean(r_seed)),
                                       'r_ci95': ci(rb), 'n_sources': int(fin.sum()), 'n_neu_biased': int(label.sum()),
                                       'per_seed_auroc': {str(s): v for (s, _, _), v in zip(r, a_seed)},
                                       'per_seed_r': {str(s): v for (s, _, _), v in zip(r, r_seed)}}
                if name in COMPARE:
                    ref = ref_au['rows'][name]
                    gate[f'AUROC|{name}'] = max(abs(res[name]['neu_mo']['auroc'] - ref['auroc']),
                                                abs(res[name]['neu_mo']['r'] - ref['r']),
                                                *(abs(x - y) for x, y in zip(res[name]['neu_mo']['auroc_ci95'], ref['auroc_ci95'])))
        # contrasts: every CoSpar row minus each comparison row (and the descriptive extras)
        comps = {}
        for X in COSPAR_ROWS:
            if X not in rows:
                continue
            for Y in COMPARE + (('CoSpar-SPD',) if X != 'CoSpar-SPD' else ()):
                if Y not in rows:
                    continue
                pairs = A.pair_seeds([s for s, _, _ in rows[X]], [s for s, _, _ in rows[Y]])
                multi = pairs != [(None, None)]
                cell = {}
                t = c_f.paired_clone_test(smean[Y] - smean[X], W)
                ps = [float((scal[Y][b] - scal[X][a]).mean()) for a, b in pairs]
                cell['calibrated_ig'] = {'difference': t['estimate'], 'ci95': t['ci95'], 'per_seed': ps,
                                         'reading': three_seed(*t['ci95'], ps if multi else None)}
                t = c_f.paired_clone_test(dmean[X] - dmean[Y], W)
                ps = [float((dseed[X][a] - dseed[Y][b]).mean()) for a, b in pairs]
                cell['assignment_value'] = {'difference': t['estimate'], 'ci95': t['ci95'], 'per_seed': ps,
                                            'reading': three_seed(*t['ci95'], ps if multi else None)}
                dd = dec[X]['log|dsc'][1] - dec[Y]['log|dsc'][1]
                lo, hi = ci(dd)
                cell['dsc'] = {'difference': dec[X]['log|dsc'][0] - dec[Y]['log|dsc'][0], 'ci95': [lo, hi],
                               'reading': three_seed(lo, hi, None)}
                if T == 6.0:
                    for key, k in (('auroc', 1), ('r', 0)):
                        db = auc_boot[X][k] - auc_boot[Y][k]
                        lo, hi = ci(db)
                        px = res[X]['neu_mo'][f'per_seed_{key}']
                        py = res[Y]['neu_mo'][f'per_seed_{key}']
                        ps = [float(px[str(a)] - py[str(b)]) for a, b in pairs]
                        cell[key] = {'difference': res[X]['neu_mo'][key] - res[Y]['neu_mo'][key], 'ci95': [lo, hi],
                                     'per_seed': ps, 'reading': three_seed(lo, hi, ps if multi else None)}
                comps[f'{X} - {Y}'] = cell
        out['endpoints'][day] = {'n_clones': int(n), 'n_sources': int(len(q)), 'rows': res, 'comparisons': comps}
    out['gates']['GT_rows'] = {'max_abs_diff': gate, 'pass': all(v <= 1e-12 for v in gate.values())}
    out['environment'] = env()
    write_json(OUT / 'score.json', out)
    log(f'score written; GT-rows pass {out["gates"]["GT_rows"]["pass"]}')
    if not out['gates']['GT_rows']['pass']:
        raise SystemExit(f'GT-rows failed: {gate}')


# ------------------------------------------------------------------------------------------------ CoSpar's protocol


def RUNMOD():
    if 'run' not in _M:
        from experiments.baselines import cospar_runner
        _M['run'] = cospar_runner
    return _M['run']


def stage_t3():
    R = RUNMOD()
    W = WF()
    t1 = read_json(OUT / 't1.json')
    tt = read_json(OUT / 't3-truth.json')
    z = npz(OUT / 't3-truth.npz')
    th = float(t1['truth_rebuild']['selected'].split('|')[2])
    if abs(th - tt['threshold']) > 0:
        raise SystemExit('threshold differs between t1 and t3-truth')
    sources, sel, sel_s = z['sources'], z['sel'], z['sel_stored']
    qt, qs, clone = z['q_truth'], z['q_stored'], z['clone']
    test_cells = npz(cells_path('diag', 'test'))
    if not np.array_equal(test_cells['src'][test_cells['source_pos']], sources):
        raise SystemExit('exported sources differ from the evalset sources')
    ci_ = R.CLASSES.index('Neutrophil'), R.CLASSES.index('Monocyte')
    preds = {}                                  # name -> {seed: Q over the 939 sources}
    native = {}
    for cost, suffix in (('SPD', ''), ('SPD', '-tutorial'), ('GED', '-tutorial')):
        d = run_dir('diag', 'test', cost, 6, suffix)
        if not (d / 'run.json').exists():
            continue
        zz = npz(d / 'classsums.npz')
        cs_, rs = zz['cospar'], zz['cospar_rowsum']
        sp = test_cells['source_pos']
        preds[f'CoSpar-{cost}{suffix}'] = {None: R.bias_from_classsums(cs_[sp, ci_[0]], cs_[sp, ci_[1]], rs[sp], th)}
        native[f'CoSpar-{cost}{suffix}'] = {None: R.bias_from_classsums(cs_[:, ci_[0]], cs_[:, ci_[1]], rs, th)[sp]}
    wot = W.fixed_arrays('WOT')['test_t6']
    preds['WOT'] = {None: R.cospar_bias(wot[:, ci_[0]], wot[:, ci_[1]], th)}
    for name in ('D1-r2', 'L-e'):
        preds[name] = {}
        for s in SEEDS:
            a = W.row_arrays(name, s)['test_t6']
            preds[name][s] = R.cospar_bias(a[:, ci_[0]], a[:, ci_[1]], th)
    out = {'utc': now(), 'threshold': th, 'construction': tt['construction'],
           'n': int(len(sel)), 'n_stored_truth_version': int(len(sel_s)), 'n_clones': tt['n_clones_intersection'],
           'small_n': bool(len(sel) < 50), 'ceiling': tt['ceiling'], 'rows': {}, 'differences': {}, 'sensitivity': {}}

    def r_of(qd, idx, truth):
        vals = {s: R.pearson(q[idx], truth[idx]) for s, q in qd.items()}
        return float(np.mean(list(vals.values()))), vals

    def boot(idx, truth, n_boot=2000, seed=20261010, groups=None):
        rng = np.random.default_rng(seed)
        draws = []
        if groups is None:
            for _ in range(n_boot):
                draws.append(idx[rng.integers(0, len(idx), len(idx))])
        else:
            u, inv = np.unique(groups[idx], return_inverse=True)
            members = [idx[inv == k] for k in range(len(u))]
            for _ in range(n_boot):
                pick = rng.integers(0, len(u), len(u))
                draws.append(np.concatenate([members[k] for k in pick]))
        return {name: np.array([np.mean([R.pearson(q[i], truth[i]) for q in qd.values()]) for i in draws])
                for name, qd in preds.items()}

    for label_, idx, truth, key in (('primary (truth rebuilt in our data)', sel, qt, 'primary'),
                                    ('CoSpar stored truth on its non-neutral cells', sel_s, qs, 'stored_truth')):
        if len(idx) < 3:
            out['sensitivity'][key] = 'too few cells'
            continue
        bc = boot(idx, truth)
        bk = boot(idx, truth, groups=clone)
        block = {}
        for name, qd in preds.items():
            est, per_seed = r_of(qd, idx, truth)
            block[name] = {'R': est, 'R_ci95_cells': ci(bc[name]), 'R_ci95_clones': ci(bk[name]),
                           'per_seed': {str(s): v for s, v in per_seed.items()},
                           'n_pred_neutral': {str(s): int((q[idx] == 0.5).sum()) for s, q in qd.items()}}
        diffs = {}
        for x, y in (('CoSpar-SPD', 'D1-r2'), ('CoSpar-SPD', 'WOT'), ('D1-r2', 'WOT'),
                     ('CoSpar-SPD', 'L-e'), ('CoSpar-GED-tutorial', 'D1-r2'),
                     ('CoSpar-GED-tutorial', 'WOT'), ('CoSpar-SPD-tutorial', 'D1-r2'), ('CoSpar-SPD-tutorial', 'WOT')):
            if x in preds and y in preds:
                diffs[f'{x} - {y}'] = {'difference': block[x]['R'] - block[y]['R'], 'ci95_cells': ci(bc[x] - bc[y]),
                                       'ci95_clones': ci(bk[x] - bk[y])}
        if key == 'primary':
            out['rows'], out['differences'] = block, diffs
        else:
            out['sensitivity'][key] = {'n': int(len(idx)), 'rows': block, 'differences': diffs}
        log(f't3 {key}: n {len(idx)}; ' + '; '.join(f'{k} R {v["R"]:+.3f}' for k, v in block.items()))
    # CoSpar normalized over its 5,650 initial cells (CoSpar-native)
    out['sensitivity']['cospar_native_normalization'] = {
        name: R.pearson(qd[None][sel], qt[sel]) for name, qd in native.items()} if len(sel) >= 3 else None
    out['environment'] = env()
    write_json(OUT / 't3.json', out)


# ------------------------------------------------------------------------------------------------ report


def f3(x, sign=True):
    return 'n/a' if x is None else (f'{x:+.3f}' if sign else f'{x:.3f}')


def fci(c, sign=True):
    return 'n/a' if c is None else (f'[{c[0]:+.3f}, {c[1]:+.3f}]' if sign else f'[{c[0]:.3f}, {c[1]:.3f}]')


def stage_report():
    t1 = read_json(OUT / 't1.json') if (OUT / 't1.json').exists() else None
    S = read_json(OUT / 'score.json') if (OUT / 'score.json').exists() else None
    T3 = read_json(OUT / 't3.json') if (OUT / 't3.json').exists() else None
    T3t = read_json(OUT / 't3-truth.json') if (OUT / 't3-truth.json').exists() else None
    post = read_json(OUT / 't1-ceiling-posthoc.json') if (OUT / 't1-ceiling-posthoc.json').exists() else None
    res = {'utc': now(), 'readings': {}, 'gates': {}}
    L = ['# CoSpar results (written by experiments/baselines/cospar_scoring.py report)\n']
    if t1:
        res['gates']['GT_repro'] = t1['GT_repro']
        res['gates']['GT_truth_impl'] = t1['GT_truth_impl']['pass']
        L.append(f'## Reproduction on CoSpar\'s LARRY data ({t1["scored_cells"]["n"]} scored cells: '
                 f'{t1["scored_cells"]["day2"]} day 2, {t1["scored_cells"]["day4"]} day 4)\n')
        L.append('| Map | metric | R (nu0 0.05) [95% cells] | clone bootstrap | day 2 / day 4 | R (thr 0) | R (thr 0.1) | paper |')
        L.append('|---|---|---:|---:|---:|---:|---:|---:|')
        paper = {'cospar-GED': '0.69', 'cospar-SPD': 'about 0.62', 'ot-GED': 'about 0.50', 'ot-SPD': 'about 0.61'}
        for key in ('cospar-GED', 'cospar-SPD', 'ot-GED', 'ot-SPD'):
            p = t1['predictions'].get(f'{key}|0.05')
            if not isinstance(p, dict):
                L.append(f'| {key} | | not finished | | | | | {paper[key]} |')
                continue
            p0, p1 = t1['predictions'][f'{key}|0.0'], t1['predictions'][f'{key}|0.1']
            L.append(f'| {key.split("-")[0]} | {key.split("-")[1]} | {p["R"]:.3f} {fci(p["R_ci95_cells"], False)} | '
                     f'{fci(p["R_ci95_clones"], False)} | {p["R_day2"]:.3f} / {p["R_day4"]:.3f} | {p0["R"]:.3f} | '
                     f'{p1["R"]:.3f} | {paper[key]} |')
        L.append('')
        c = t1['ceiling']['selected_construction']
        L.append(f'Split-half ceiling (fixed before scoring): {c["ceiling"]:.3f} (2.5-97.5% over splits {fci(c["q025_q975"], False)}); paper 0.72.')
        if post:
            L.append('Post hoc state-neighbour smoothed clonal fate: ' + '; '.join(
                f'{k} R {v["R"]:.3f} {fci(v["R_ci95_cells"], False)}' for k, v in post['rows'].items()))
        L.append(f'Truth rebuild selected {t1["truth_rebuild"]["selected"]} (agreement '
                 f'{t1["truth_rebuild"]["grid"][t1["truth_rebuild"]["selected"]]["agree_masked"]:.4f}); '
                 f'GT-truth-impl {t1["GT_truth_impl"]["pass"]}; GT-repro {t1["GT_repro"]}\n')
    if S:
        res['gates']['GT_rows'] = S['gates']['GT_rows']['pass']
        for day in ('day6', 'day4'):
            e = S['endpoints'].get(day)
            if not e:
                continue
            L.append(f'## Our protocol, {day} ({e["n_clones"]} clones, {e["n_sources"]} sources)\n')
            L.append('| Row | calibrated IG [95%] | assignment value [95%] (p) | Neu/Mo AUROC [95%] | Pearson r [95%] | DSC [95%] |')
            L.append('|---|---:|---:|---:|---:|---:|')
            for name in tuple(COSPAR_ROWS) + COMPARE:
                r = e['rows'].get(name)
                if not r:
                    continue
                ig, av, dsc = r['calibrated_ig'], r['assignment'], r['dsc']
                nm = r.get('neu_mo')
                L.append(f'| {LABEL[name]} | {ig["estimate"]:+.3f} {fci(ig["ci95"])} | {av["assignment_value"]:+.3f} '
                         f'{fci(av["interval"]["ci95"])} ({av["p_informative"]:.3f}) | '
                         + (f'{nm["auroc"]:.3f} {fci(nm["auroc_ci95"], False)} | {nm["r"]:+.3f} {fci(nm["r_ci95"])} | '
                            if nm else '— | — | ')
                         + f'{dsc["estimate"]:.3f} {fci(dsc["ci95"], False)} |')
            L.append('')
            L.append('| Contrast | IG difference [95%] (per seed) reading | AV difference | AUROC difference | r difference | DSC difference |')
            L.append('|---|---|---|---|---|---|')
            for k, v in e['comparisons'].items():
                def cell(m):
                    if m not in v:
                        return '—'
                    x = v[m]
                    ps = (' (' + ' / '.join(f'{y:+.3f}' for y in x['per_seed']) + ')') if x.get('per_seed') and len(x['per_seed']) > 1 else ''
                    return f'{x["difference"]:+.3f} {fci(x["ci95"])}{ps} {x["reading"]}'
                L.append(f'| {k} | {cell("calibrated_ig")} | {cell("assignment_value")} | {cell("auroc")} | {cell("r")} | {cell("dsc")} |')
            L.append('')
        d6 = S['endpoints']['day6']['comparisons']
        res['readings']['R2'] = {k: {m: d6[k][m]['reading'] for m in d6[k]} for k in d6}
        res['readings']['R2_primary'] = {k: d6[k]['calibrated_ig']['reading'] for k in
                                         (f'{PRIMARY} - D1-r2', f'{PRIMARY} - WOT', f'{PRIMARY} - L-e') if k in d6}
    if T3:
        L.append(f'## CoSpar\'s protocol on our cells (n = {T3["n"]} cells, {T3["n_clones"]} clones; construction '
                 f'{T3["construction"]}, threshold {T3["threshold"]})\n')
        L.append('| Method | R [95% cells] | clone bootstrap | per seed | neutral predictions |')
        L.append('|---|---:|---:|---|---|')
        for name, v in T3['rows'].items():
            L.append(f'| {LABEL.get(name, name)} | {v["R"]:+.3f} {fci(v["R_ci95_cells"])} | {fci(v["R_ci95_clones"])} | '
                     + ' / '.join(f'{x:+.3f}' for x in v['per_seed'].values()) + f' | {list(v["n_pred_neutral"].values())} |')
        L.append('')
        L.append('| Difference | estimate | 95% cells | 95% clones |')
        L.append('|---|---:|---:|---:|')
        for k, v in T3['differences'].items():
            L.append(f'| {k} | {v["difference"]:+.3f} | {fci(v["ci95_cells"])} | {fci(v["ci95_clones"])} |')
        L.append('')
        if T3.get('ceiling'):
            L.append(f'Split-half ceiling on these cells: {T3["ceiling"]["ceiling"]:.3f}.')
        L.append('Sensitivity: ' + json.dumps(T3['sensitivity'], ensure_ascii=False)[:3000])
        res['readings']['R3'] = {'n': T3['n'], 'small_n': T3['small_n'], 'rows': {k: v['R'] for k, v in T3['rows'].items()},
                                 'differences': T3['differences']}
    if T3t:
        L.append(f'\nTruth of CoSpar\'s protocol in our cells: {json.dumps({k: T3t[k] for k in ("n_sources_in_mask", "n_intersection", "n_intersection_stored_truth", "agreement_with_stored_truth_on_intersection", "truth_balance", "GT_align")})}')
    res['environment'] = env()
    write_json(OUT / 'results.json', res)
    (OUT / 'results.md').write_text('\n'.join(L) + '\n')
    log('report written')


# ------------------------------------------------------------------------------------------------ main


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=('prep', 'gate-cells', 'collect', 'score', 't3', 'report'))
    ap.add_argument('--n-boot-dsc', type=int, default=None)
    ap.add_argument('--threads', type=int, default=8)
    args = ap.parse_args()
    with limit_threads(args.threads):
        if args.stage == 'prep':
            stage_prep()
        elif args.stage == 'gate-cells':
            stage_gate_cells(args.threads)
        elif args.stage == 'collect':
            stage_collect()
        elif args.stage == 'score':
            stage_score(args.n_boot_dsc)
        elif args.stage == 't3':
            stage_t3()
        elif args.stage == 'report':
            stage_report()


if __name__ == '__main__':
    main()
