#!/usr/bin/env python3
"""Projection cost in cell-cycle-regressed coordinates, LARRY in vitro (CPU only; nothing is trained).

Question: does the self-coupling projection carry more per-cell fate information when its transport cost is computed in
cell-cycle-regressed coordinates?  Data: LARRY in vitro in the shared space (the training view of the per-cell fate
pipeline), days 4 and 6, the three round-0 seeds of the fate pipeline.  Only calibration clones are scored: the test
sources are never sampled and no test clone is read.

Arms (everything except the coordinates of the cost follows the self-coupling core's tables_stage: K = 64, the bandwidth
rule, entropic scale, marginal penalties, growth masses, chaining through the 12,000 day-4 draws, the 12,000 day-6 draws):
  A   the existing projection.
  B   the cost in the regressed coordinates T(x) = x - a - b (w.x + c), applied to samples and to real later cells; a, b
      from least squares of the coordinates on [1, cycle score] and w, c from least squares of the cycle score on the
      coordinates, both over the training cells of the view.  Samples have no expression, so their score is the linear
      estimate w.x + c.
  Bp  the check arm of the map: samples through T, real later cells through the true-score residual R(y) = y - a - b s.
A, B and Bp use the same samples.  The samples are drawn afresh on the CPU (CPU noise differs from the CUDA noise that
built the stored tables), so A is a re-drawn table, not the table round 1 trained on; the gate compares A with the stored
teacher rows approximately.

The linear map fitted here (fit_map on setup()) is the map that the self-coupling rounds (rounds_larry, ablations) use.
The fate pipeline (experiments.fate.pipeline) and its workspace are only read; every write lies under ROOT (checked at
each write).

Stages (python -m experiments.self_coupling.cycle_regressed_cost <stage>):
  probe    alignment of the cycle score and the fit of the linear map (no clone, no fate label)
  samples  --seed S: K = 64 samples of the validation-split day-2 cells at day 4 and of the 12,000 day-4 draws at day 6
           (chunk files, resumable)
  project  --seed S: arms A, B, Bp -> rows/s<S>-<arm>.npz (the 342 calibration-source rows; resumable)
  seed     --seed S: samples then project
  gates    the agreement gates on the class-fraction rows -> out/gates.json (no clone, no score)
  score    once, after the gates pass: cross-fitted calibrated information gain on the calibration clones -> score/score.json
  report   results.md from score.json and gates.json
  smoke    a tiny end-to-end run with the real model (nothing scored from real rows)
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np

from experiments.common import paths
from experiments.common.io import git_head, now, read_json
from experiments.self_coupling.cycle_regressed_cost_shared import (GATE_CORR, GATE_MAD, clean, compare, ig_value,
                                                                   limit_threads, r2, wording)
from experiments.self_coupling.helpers import FATE, sha

ROOT = Path(os.environ.get('CYCLECOST_ROOT', str(paths.work('cycle_regressed_cost'))))
MODULES = paths.repo('experiments')                      # the experiment modules (recorded in every output)
CORE = paths.repo('src', 'cellworldmodel')               # the core package (recorded in every output)
CYCLE = paths.work('self_coupling_core', 's2xa', 'out', 'cycle.npz')  # S + G2/M cycle score, one value per LARRY cell
PLAN_DIR = Path(os.environ['CW_PLAN_DIR']) / 'cycle_regressed_cost' if os.environ.get('CW_PLAN_DIR') else None
SEEDS = (0, 1, 2)
K = 64
CHUNK = 500                                               # sources per sample chunk file
ARMS = ('A', 'B', 'Bp')
DAYS = (6.0, 4.0)
FOLD_SEED, N_FOLDS = 20261109, 5
CAL_COUNTS = {6.0: (108, 108), 4.0: (118, 122)}           # calibration units / sources of the fate pipeline's scorer
_M = {}


def FD():
    """The per-cell fate pipeline module (experiments.fate.pipeline); its workspace must be FATE."""
    from experiments.fate import pipeline as d
    if Path(d.FATE) != FATE:
        raise SystemExit(f'the fate pipeline reads {d.FATE}, expected {FATE}')
    return d


def log(msg):
    print(f'[cycle-regressed cost {time.strftime("%H:%M:%S")}] {msg}', flush=True)


def guard(path):
    """Every write of this study lies under ROOT, never in another study's workspace."""
    p = Path(path).resolve()
    if ROOT.resolve() not in p.parents:
        raise SystemExit(f'{p} lies outside {ROOT}')
    return Path(path)


def write_json(path, value):
    path = guard(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.tmp{os.getpid()}')
    tmp.write_text(json.dumps(clean(value), indent=1, ensure_ascii=False) + '\n')
    tmp.replace(path)


def save_npy(path, a):
    path = guard(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.tmp{os.getpid()}.npy')
    np.save(tmp, a)
    tmp.replace(path)


def save_npz(path, **arrays):
    path = guard(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.tmp{os.getpid()}.npz')
    np.savez(tmp, **arrays)
    tmp.replace(path)
    return sha(path)


def runtime():
    return {'utc': now(), 'host': os.uname().nodename, 'slurm_job': os.environ.get('SLURM_JOB_ID'),
            'slurm_restart': os.environ.get('SLURM_RESTART_COUNT'), 'modules_from': str(MODULES),
            'modules_head': git_head(MODULES), 'core_head': git_head(CORE),
            'script_sha256': sha(Path(__file__).resolve()), 'threads': os.environ.get('OMP_NUM_THREADS')}


def bound():
    """Check of the pre-registered plan, off unless CW_PLAN_DIR is set.  On: PLAN_DIR holds the plan and its binding
    record, the plan matches the record and its gates are this module's.  Off: no check, and the returned record names no
    plan (sha256 None)."""
    if PLAN_DIR is None:
        return {'files': [{'sha256': None}], 'checked': False}
    plan, binding = PLAN_DIR / 'plan.json', PLAN_DIR / 'binding.json'
    if not plan.exists() or not binding.exists():
        raise SystemExit('the plan is not bound')
    rec = read_json(binding)
    if sha(plan) != rec['files'][0]['sha256']:
        raise SystemExit('plan.json differs from its binding')
    g = read_json(plan)['gates']
    if (g['row_correlation_min'], g['mean_absolute_difference_max']) != (GATE_CORR, GATE_MAD):
        raise SystemExit('the gates in the plan differ from this module')
    return rec


# ------------------------------------------------------------------------------------------------ setup


def setup():
    """The objects the core's tables_stage builds before its predictions (same calls, same order of the draws)."""
    if 'S' in _M:
        return _M['S']
    d = FD()
    m = d.CH('s2xeX')
    mods = m.M()
    diag, ef = mods['diag'], mods['ef']
    ctx = diag.Context()
    evs = ef.load_evalsets()[0]
    vctx = ef.val_context(ctx, evs)
    meta = m.metadata()
    t = meta['time'].astype(float).to_numpy()
    split = meta['split'].astype(str).to_numpy()
    keep = m.pool_keep(len(t))
    pool4 = np.where(np.isclose(t, 4.0) & (split == 'train') & keep)[0]
    pool6 = np.where(np.isclose(t, 6.0) & (split == 'train') & keep)[0]
    d4 = np.sort(np.random.default_rng(m.WOT_DRAW_SEEDS[0]).choice(pool4, m.WOT_DRAWS, replace=False))
    d6 = np.sort(np.random.default_rng(m.WOT_DRAW_SEEDS[1]).choice(pool6, m.WOT_DRAWS, replace=False))
    S = SimpleNamespace(d=d, m=m, diag=diag, ef=ef, params=diag.PARAMETERS['wot'], g=ctx.growth(), coarse=ctx.coarse,
                        Xr=m.rep_array(), t=t, split=split, keep=keep, d4=d4, d6=d6, val2=vctx.test_rows,
                        source_pos=vctx.source_pos)
    _M['S'] = S
    return S


def base_seed(seed):
    """The prediction seed tables_stage uses for round 1 (PRED_SEED + 1000 * round + 10 * seed); stage_samples adds its own
    chunk offsets."""
    return setup().m.PRED_SEED + 1000 + 10 * seed


def cycle_score():
    rec = read_json(CYCLE.with_suffix('.json'))
    if sha(CYCLE) != rec['sha256']:
        raise SystemExit(f'{CYCLE} changed')
    with np.load(CYCLE) as z:
        return z['cycle'].astype(np.float64)


def fit_map(S):
    """Least squares over the training cells of the view: x ~ a + b s and s ~ w.x + c."""
    s = cycle_score()
    X = np.asarray(S.Xr, dtype=np.float64)
    if len(s) != len(X):
        raise SystemExit('cycle score rows differ from the coordinates')
    tr = (S.split == 'train') & S.keep
    A = np.stack([np.ones(int(tr.sum())), s[tr]], 1)
    coef, *_ = np.linalg.lstsq(A, X[tr], rcond=None)
    a, b = coef[0], coef[1]
    B = np.concatenate([X[tr], np.ones((int(tr.sum()), 1))], 1)
    sol, *_ = np.linalg.lstsq(B, s[tr], rcond=None)
    w, c = sol[:-1], float(sol[-1])
    return SimpleNamespace(s=s, X=X, tr=tr, a=a, b=b, w=w, c=c)


# ------------------------------------------------------------------------------------------------ probe (no fate)


def stage_probe(threads):
    """Alignment of the cycle score with the coordinates and the fit of the linear map, on held-out validation-split cells;
    reads no clone and no fate label."""
    limit_threads(threads)
    S = setup()
    Mp = fit_map(S)
    hat = Mp.X @ Mp.w + Mp.c
    va = (S.split == 'val') & S.keep
    res_true = Mp.X - Mp.a - Mp.s[:, None] * Mp.b
    res_map = Mp.X - Mp.a - hat[:, None] * Mp.b
    rng = np.random.default_rng(FOLD_SEED)
    i, j = rng.integers(0, len(Mp.X), 200000), rng.integers(0, len(Mp.X), 200000)
    i, j = i[va[i] & va[j]], j[va[i] & va[j]]
    d_raw, d_true, d_map = (((Z[i] - Z[j]) ** 2).sum(1) for Z in (Mp.X, res_true, res_map))
    out = {'n_cells': len(Mp.X), 'n_train': int(Mp.tr.sum()), 'n_val': int(va.sum()),
           'metadata_sha256_equals_META_SHA': read_json(S.m.SPACE_CFG['s2xeX']['coords']['rep_dir'] / 'build.json')[
               'metadata_sha256'] == S.m.META_SHA,
           'r2_score_from_coordinates_train': r2(Mp.s[Mp.tr], hat[Mp.tr]), 'r2_score_from_coordinates_val': r2(Mp.s[va], hat[va]),
           'corr_score_vs_linear_estimate_val': float(np.corrcoef(Mp.s[va], hat[va])[0, 1]),
           'w_dot_b': float(Mp.w @ Mp.b), 'b_norm': float(np.linalg.norm(Mp.b)),
           'pairs': len(i), 'pair_sqdist_median_raw': float(np.median(d_raw)), 'pair_sqdist_median_true_residual': float(np.median(d_true)),
           'pair_sqdist_median_linear_residual': float(np.median(d_map)),
           'pair_sqdist_corr_true_vs_linear': float(np.corrcoef(d_true, d_map)[0, 1]),
           'pair_sqdist_corr_raw_vs_linear': float(np.corrcoef(d_raw, d_map)[0, 1]),
           'mean_sq_shift_linear_vs_true_over_pair_median': float(((res_true[va] - res_map[va]) ** 2).sum(1).mean() / np.median(d_true)),
           'val_cycle_score_sd': float(Mp.s[va].std()), 'runtime': runtime()}
    write_json(ROOT / 'out' / 'probe.json', out)
    log(json.dumps(clean({k: v for k, v in out.items() if k != 'runtime'})))


# ------------------------------------------------------------------------------------------------ samples


def sample_dir(seed):
    return ROOT / 'samples' / f's{seed}'


def stage_samples(seed, threads, smoke=False):
    """K = 64 samples of the round-0 model of the seed: val24 (all validation-split day-2 cells -> day 4) and chain46 (the
    12,000 day-4 draws -> day 6).  One file per chunk of CHUNK sources; a finished chunk is not redone after a requeue."""
    import torch
    from cellworldmodel.evaluation.prediction import ScaledNoiseGenerator
    from experiments.common.weights import same_weights
    limit_threads(threads)
    S = setup()
    m = S.m
    run = m.source_run(1, seed)
    rec = read_json(m.table_path('D1', 1, seed).with_suffix('.json'))
    ET = m.evaluator()
    ckpt = ET.selected_checkpoint(run)
    if not same_weights(ckpt, rec['build']['source_checkpoint_sha256']):
        raise SystemExit(f'seed {seed}: the checkpoint differs from the source of the stored round-1 table')
    with np.load(m.table_path('D1', 1, seed)) as z:
        if not (np.array_equal(z['2_4__target_rows'], m.view_index(S.d4))
                and np.array_equal(z['2_6__target_rows'], m.view_index(S.d6))):      # stored tables hold rows of the view
            raise SystemExit(f'seed {seed}: the day-4 / day-6 draws differ from the stored table')
    device = torch.device('cpu')
    model, _ = ET.load_our_model(run, S.Xr.shape[1], device, checkpoint_path=ckpt)
    wrapped = ScaledNoiseGenerator(model, 1.0, source_chunk=m.SOURCE_CHUNK).eval()
    base = base_seed(seed)
    out = sample_dir(seed)
    started = time.time()
    done = 0
    for step, rows, offset in (('val24', S.val2, 3), ('chain46', S.d4, 2)):
        for c, i in enumerate(range(0, len(rows), CHUNK)):
            path = out / step / f'chunk-{c:05d}.npy'
            if path.exists():
                continue
            p = ET.predict(wrapped, S.Xr[rows[i:i + CHUNK]], 2.0, K, device, base + offset + 1000003 * (c + 1))
            if not np.isfinite(p).all():
                raise SystemExit(f'non-finite predictions {step} chunk {c}')
            save_npy(path, p)
            done += 1
            log(f'seed {seed} {step} chunk {c} of {(len(rows) - 1) // CHUNK} ({time.time() - started:.0f} s, {done} new)')
    write_json(out / 'samples.json', {'seed': seed, 'k': K, 'chunk': CHUNK, 'n_val24_sources': int(len(S.val2)),
                                      'n_chain46_sources': int(len(S.d4)), 'base_seed': base,
                                      'chunk_seed_rule': 'base + 3 (val24) or base + 2 (chain46) + 1000003 (chunk + 1)',
                                      'checkpoint': str(ckpt), 'checkpoint_sha256': sha(ckpt), 'seconds_this_attempt': time.time() - started,
                                      'runtime': runtime()})
    log(f'seed {seed} samples complete ({done} new chunks, {time.time() - started:.0f} s)')


def load_samples(S, seed):
    out = {}
    for step, rows in (('val24', S.val2), ('chain46', S.d4)):
        n = (len(rows) - 1) // CHUNK + 1
        parts = [np.load(sample_dir(seed) / step / f'chunk-{c:05d}.npy') for c in range(n)]
        out[step] = np.concatenate(parts)
        if out[step].shape != (len(rows) * K, S.Xr.shape[1]):
            raise SystemExit(f'seed {seed} {step}: wrong sample shape {out[step].shape}')
    return out


# ------------------------------------------------------------------------------------------------ project


def rows_path(seed, arm):
    return ROOT / 'rows' / f's{seed}-{arm}.npz'


def project_arm(S, samples, Mp, arm, val2, d4, d6, k, device, source_pos):
    """tables_stage's kernel-density steps on the calibration context (the validation-split sources), with the coordinates
    of the cost chosen by the arm."""
    import torch
    m = S.m
    eps = float(S.params['epsilon'])
    T = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float64)).to(device)      # noqa: E731
    a, b, w, s = T(Mp.a), T(Mp.b), T(Mp.w), Mp.s
    linear = lambda x: x - a - (x @ w + Mp.c)[:, None] * b                                    # noqa: E731
    true_res = lambda x, rows: x - a - T(s[rows])[:, None] * b                                # noqa: E731
    Y4, Y6 = T(S.Xr[d4]), T(S.Xr[d6])
    sv, sc = T(samples['val24']), T(samples['chain46'])
    if arm == 'A':
        pass
    elif arm == 'B':
        sv, sc, Y4, Y6 = linear(sv), linear(sc), linear(Y4), linear(Y6)
    elif arm == 'Bp':
        sv, sc, Y4, Y6 = linear(sv), linear(sc), true_res(Y4, d4), true_res(Y6, d6)
    else:
        raise SystemExit(f'unknown arm {arm}')
    bunif = torch.full((len(d4),), 1.0 / len(d4), dtype=torch.float64, device=device)
    info, timing = {}, {}
    t0 = time.time()
    Kv, _, info['median_val24'] = m.model_kernels(sv, k, Y4, eps)
    timing['kernel_val24'] = time.time() - t0
    t0 = time.time()
    pi, info['step_val24'] = m.sinkhorn_kernel(m.growth_masses(S.g, val2, device), bunif, Kv, S.params)
    timing['sinkhorn_val24'] = time.time() - t0
    c24 = m.rownorm(pi)
    del pi, Kv
    t0 = time.time()
    Kc, _, info['median_chain46'] = m.model_kernels(sc, k, Y6, eps)
    timing['kernel_chain46'] = time.time() - t0
    t0 = time.time()
    pi46, info['step_chain46'] = m.sinkhorn_kernel(m.growth_masses(S.g, d4, device), bunif, Kc, S.params)
    timing['sinkhorn_chain46'] = time.time() - t0
    del Kc
    c26 = m.rownorm(c24 @ pi46)
    f4 = (c24 @ T(m.P2.onehot6(S.coarse[d4]))).cpu().numpy()
    f6 = (c26 @ T(m.P2.onehot6(S.coarse[d6]))).cpu().numpy()
    f6 = f6 / f6.sum(1, keepdims=True)
    return {'val_t4': f4[source_pos], 'val_t6': f6[source_pos]}, info, timing


def stage_project(seed, threads):
    import torch
    limit_threads(threads)
    S = setup()
    device = torch.device('cpu')
    todo = [a for a in ARMS if not rows_path(seed, a).exists()]
    if not todo:
        log(f'seed {seed}: all arms exist')
        return
    samples = load_samples(S, seed)
    Mp = fit_map(S)
    for arm in todo:
        t0 = time.time()
        with torch.no_grad():
            arrays, info, timing = project_arm(S, samples, Mp, arm, S.val2, S.d4, S.d6, K, device, S.source_pos)
        h = save_npz(rows_path(seed, arm), **arrays)
        write_json(rows_path(seed, arm).with_suffix('.json'),
                   {'seed': seed, 'arm': arm, 'sha256': h, 'info': info, 'timing': timing, 'seconds': time.time() - t0,
                    'n': {'val2': len(S.val2), 'd4': len(S.d4), 'd6': len(S.d6), 'source_pos': len(S.source_pos)},
                    'runtime': runtime()})
        log(f'seed {seed} arm {arm} done in {time.time() - t0:.0f} s')


# ------------------------------------------------------------------------------------------------ gates


def stage_gates():
    """On the class-fraction rows of the 342 calibration sources, per seed and day: A against the stored round-1 teacher rows
    and B against Bp.  Reads no clone and scores nothing."""
    binding = bound()
    teachers = FATE / 'W' / 'out' / 'teachers'
    out = {'tolerance': {'row_correlation_min': GATE_CORR, 'mean_absolute_difference_max': GATE_MAD}, 'A_vs_stored_teacher': {}, 'B_vs_Bp': {},
           'plan_binding': binding}
    for s_ in SEEDS:
        with np.load(teachers / f'D1-r1-s{s_}.npz') as z:
            stored = {k: z[k] for k in ('val_t4', 'val_t6')}
        rows = {a: np.load(rows_path(s_, a)) for a in ('A', 'B', 'Bp')}
        for key in ('val_t6', 'val_t4'):
            day = key.split('_t')[1]
            out['A_vs_stored_teacher'][f'seed{s_}_day{day}'] = compare(rows['A'][key], stored[key])
            out['B_vs_Bp'][f'seed{s_}_day{day}'] = compare(rows['B'][key], rows['Bp'][key])
    out['pass'] = {g: all(v['pass'] for v in out[g].values()) for g in ('A_vs_stored_teacher', 'B_vs_Bp')}
    out['stored_teachers_sha256'] = {str(s_): sha(teachers / f'D1-r1-s{s_}.npz') for s_ in SEEDS}
    out['runtime'] = runtime()
    write_json(ROOT / 'out' / 'gates.json', out)
    log(json.dumps(clean({g: out[g] for g in ('A_vs_stored_teacher', 'B_vs_Bp', 'pass')})))
    if not all(out['pass'].values()):
        raise SystemExit(f'a gate failed: {out["pass"]}')


# ------------------------------------------------------------------------------------------------ score (calibration clones)


def cal_contexts():
    """The calibration branch of the fate scorer's evaluation context (its calibration units, with the technical-duplicate
    partner cells dropped on the calibration side), without computing anything about the test clones.  The fold of each
    calibration clone is fixed from all eligible clones, so that a clone has one fold on both days."""
    d = FD()
    sc = d.SC()
    db = sc.DB()
    c_f, E = sc.cf(), sc.ro().M()['ef']
    partner = d.pool_masks()['partner']
    keep = ~partner
    val = db.npz(db.EF_ROOT / 'evalset-val.npz')
    coarse = db.npz(db.CF_EVALSET)['coarse_label']
    t = db.bench_metadata()['time'].to_numpy(dtype=float)
    vclone = val['clone_of']
    n_un = val['desc_t6'].shape[0]
    elig = val['exclusion_clones']
    order = np.random.default_rng(FOLD_SEED).permutation(elig)
    fold = np.full(n_un, -1, dtype=np.int64)
    fold[order] = np.arange(len(order)) % N_FOLDS
    out = {}
    for T in DAYS:
        tag = f't{int(T)}'
        mv = np.isclose(t, T) & (vclone >= 0) & keep
        vdesc = np.zeros((n_un, 6), dtype=np.int64)
        np.add.at(vdesc, (vclone[mv], coarse[mv]), 1)
        vsize = vdesc.sum(1)
        vsrc, vsrc_clone = val['source_rows'], val['source_clone']
        vkeep = keep[vsrc]
        vhas = np.zeros(vdesc.shape[0], dtype=bool)
        vhas[vsrc_clone[vkeep]] = True
        vclones = elig[(vsize[elig] >= 2) & vhas[elig]]
        vsrc_index = np.flatnonzero(np.isin(vsrc_clone, vclones) & vkeep)
        vposition = {c: k for k, c in enumerate(vclones)}
        vpos = np.array([vposition[c] for c in vsrc_clone[vsrc_index]], dtype=np.int64)
        vn = len(vclones)
        vq = (vdesc[vclones] / vsize[vclones, None])[vpos]
        vref = val[f'ref_rows_{tag}']
        vref = vref[keep[vref] & (vsize[val['clone_of'][vref]] >= 1)]
        vfr = vdesc[val['clone_of'][vref]] / vdesc[val['clone_of'][vref]].sum(1, keepdims=True)
        vprior_hat = E.smooth(np.repeat(vfr.mean(0, keepdims=True), len(vpos), 0))
        if (vn, len(vsrc_index)) != CAL_COUNTS[T]:
            raise SystemExit(f'day {T}: calibration units / sources {(vn, len(vsrc_index))} differ from the expected {CAL_COUNTS[T]}')
        out[T] = {'vsrc_index': vsrc_index, 'vpos': vpos, 'vn': vn, 'vq': vq, 'vprior_hat': vprior_hat, 'folds': fold[vclones][vpos],
                  'unit_folds': fold[vclones]}
        if (out[T]['folds'] < 0).any() or len(set(out[T]['unit_folds'].tolist())) != N_FOLDS:
            raise SystemExit(f'day {T}: bad folds')
    return out, c_f, E, sc


def cv_loss(c, c_f, E, arr=None, constant=False):
    """Per calibration unit: the cross-fitted calibrated cross entropy (temperature and class bias fitted on the other folds'
    units with clone weights; constant: the population composition as the prediction)."""
    folds, vpos, vq = c['folds'], c['vpos'], c['vq']
    vphat = c['vprior_hat'] if constant else E.smooth(np.asarray(arr, dtype=np.float64)[c['vsrc_index']])
    pc = np.empty_like(vphat)
    temps = []
    for f in range(N_FOLDS):
        tr, te = folds != f, folds == f
        if not te.any():
            continue
        units, pos = np.unique(vpos[tr], return_inverse=True)
        tb = E.tb_fit(np.log(vphat[tr]), vq[tr], E.clone_weights(pos, len(units)), c['vprior_hat'][0])
        pc[te] = E.tb_apply(vphat[te], tb)
        temps.append(tb['a'])
    return c_f.per_clone(c_f.cross_entropy(vq, pc), vpos, c['vn']), temps


def difference(c_f, sc, loss_first, loss_second, W):
    """first - second in information gain (= loss_second - loss_first per clone), paired over clones."""
    t = c_f.paired_clone_test(loss_second - loss_first, W)
    d_ = {'difference': t['estimate'], 'ci95': t['ci95'], 'se': t['se'], 'p_two_sided': t['p'],
          'p_one_sided_greater': sc.one_sided(t), 'n_clones': t['n_clones']}
    pg = d_['p_one_sided_greater']
    d_['p_one_sided_observed'] = pg if d_['difference'] > 0 else 1.0 - pg
    return d_


def stored_rows(s_):
    with np.load(FATE / 'W' / 'out' / 'teachers' / f'D1-r1-s{s_}.npz') as z:
        return {k: z[k] for k in ('val_t4', 'val_t6')}


def score_all(rows_by_seed, contexts, c_f, E, sc):
    """rows_by_seed: {seed: {row name: {val_t4, val_t6}}}.  Per day and row: per-seed and three-seed-mean information gain
    over the cross-fitted calibrated population composition, its clone bootstrap; B - A per seed and on the three-seed mean."""
    out = {}
    for T in DAYS:
        c = contexts[T]
        key = f'val_t{int(T)}'
        prior, ptemp = cv_loss(c, c_f, E, constant=True)
        W = c_f.bootstrap_weights(c['vn'])
        names = list(next(iter(rows_by_seed.values())))
        per = {n: {} for n in names}
        temps = {n: {} for n in names}
        for s_, rows in rows_by_seed.items():
            for n in names:
                per[n][s_], temps[n][s_] = cv_loss(c, c_f, E, rows[n][key])
        day = {'calibration_units': c['vn'], 'calibration_sources': int(len(c['vsrc_index'])), 'n_folds': N_FOLDS,
               'prior_cv_loss': float(prior.mean()), 'prior_temperatures': ptemp, 'rows': {}, 'B_minus_A': {}}
        seeds_ = list(rows_by_seed)
        for n in names:
            r = {}
            for s_ in seeds_:
                r[f'seed{s_}'] = ig_value(c_f.paired_clone_test(prior - per[n][s_], W))
                r[f'seed{s_}']['temperatures'] = temps[n][s_]
            m_ = np.mean([per[n][s_] for s_ in seeds_], 0)
            r['mean'] = ig_value(c_f.paired_clone_test(prior - m_, W))
            day['rows'][n] = r
        if 'A' in per and 'B' in per:
            for s_ in seeds_:
                day['B_minus_A'][f'seed{s_}'] = difference(c_f, sc, per['B'][s_], per['A'][s_], W)
            day['B_minus_A']['mean'] = difference(c_f, sc, np.mean([per['B'][s_] for s_ in seeds_], 0),
                                                  np.mean([per['A'][s_] for s_ in seeds_], 0), W)
        out[f'day{int(T)}'] = day
    return out


def stage_score(threads):
    """Once, after both gates pass: the cross-fitted scores of the stored teacher rows, A and B on the calibration clones."""
    from threadpoolctl import threadpool_limits
    binding = bound()
    target = ROOT / 'score' / 'score.json'
    if target.exists():
        raise SystemExit(f'{target} exists (written once)')
    gates = read_json(ROOT / 'out' / 'gates.json')
    if not all(gates['pass'].values()):
        raise SystemExit(f'the gates did not pass: {gates["pass"]}')
    with threadpool_limits(threads):
        contexts, c_f, E, sc = cal_contexts()
        rows = {}
        for s_ in SEEDS:
            r = {'stored teacher row': stored_rows(s_)}
            for arm in ('A', 'B'):
                with np.load(rows_path(s_, arm)) as z:
                    r[arm] = {k: z[k] for k in ('val_t4', 'val_t6')}
            rows[s_] = r
        res = score_all(rows, contexts, c_f, E, sc)
    write_json(target, {'days': res, 'bootstrap': {'n': c_f.N_BOOT, 'seed': c_f.BOOT_SEED}, 'fold_seed': FOLD_SEED, 'plan_binding': binding,
                        'gates_sha256': sha(ROOT / 'out' / 'gates.json'), 'utc': now(), 'runtime': runtime()})
    log(f'score written: {target}')


# ------------------------------------------------------------------------------------------------ report


def stage_report():
    """results.md from score.json and gates.json (tables only)."""
    s = read_json(ROOT / 'score' / 'score.json')
    g = read_json(ROOT / 'out' / 'gates.json')
    lines = ['# Projection cost in cell-cycle-regressed coordinates, LARRY: results (written by the report stage)', '']
    lines += ['## Gates', '', '| gate | seed | day | row correlation | mean absolute difference | max absolute difference | pass |',
              '|---|---|---|---|---|---|---|']
    for name, label in (('A_vs_stored_teacher', 'A against the stored teacher rows'), ('B_vs_Bp', 'B against the check arm Bp')):
        for k, v in g[name].items():
            sd, day = k.split('_')
            lines.append(f'| {label} | {sd[4:]} | {day[3:]} | {v["row_correlation"]:.4f} | {v["mean_absolute_difference"]:.4f} | '
                         f'{v["max_absolute_difference"]:.3f} | {"yes" if v["pass"] else "no"} |')
    for day in ('day6', 'day4'):
        d_ = s['days'][day]
        lines += ['', f'## {day} ({d_["calibration_units"]} calibration clones, {d_["calibration_sources"]} calibration sources, '
                      f'{d_["n_folds"]}-fold cross-fitting)', '',
                  '| row | seed 0 | seed 1 | seed 2 | three-seed mean |', '|---|---|---|---|---|']
        for n, r in d_['rows'].items():
            cells = [f'{r[k]["estimate"]:+.4f} (±{r[k]["half_width"]:.3f})' for k in ('seed0', 'seed1', 'seed2', 'mean')]
            lines.append(f'| {n} | ' + ' | '.join(cells) + ' |')
        lines += ['', '| B − A | difference | 95% interval | one-sided p (observed direction) | reading |', '|---|---|---|---|---|']
        for k in ('seed0', 'seed1', 'seed2', 'mean'):
            c = d_['B_minus_A'][k]
            lines.append(f'| {k} | {c["difference"]:+.4f} | [{c["ci95"][0]:+.4f}, {c["ci95"][1]:+.4f}] | {c["p_one_sided_observed"]:.3f} | {wording(c)} |')
    path = guard(ROOT / 'score' / 'results.md')
    path.write_text('\n'.join(lines) + '\n')
    log(f'report written: {path}')


# ------------------------------------------------------------------------------------------------ smoke


def stage_smoke(threads):
    """A tiny end-to-end run: real model and map, few sources and K = 4, the three arms, then the scorer on random rows.  No
    real row is scored."""
    import torch
    from cellworldmodel.evaluation.prediction import ScaledNoiseGenerator
    limit_threads(threads)
    S = setup()
    m = S.m
    device = torch.device('cpu')
    ET = m.evaluator()
    run = m.source_run(1, 0)
    ckpt = ET.selected_checkpoint(run)
    model, _ = ET.load_our_model(run, S.Xr.shape[1], device, checkpoint_path=ckpt)
    wrapped = ScaledNoiseGenerator(model, 1.0, source_chunk=m.SOURCE_CHUNK).eval()
    val2, d4, d6, k = S.val2[:60], S.d4[:300], S.d6[:300], 4
    t0 = time.time()
    samples = {'val24': ET.predict(wrapped, S.Xr[val2], 2.0, k, device, base_seed(0) + 3),
               'chain46': ET.predict(wrapped, S.Xr[d4], 2.0, k, device, base_seed(0) + 2)}
    log(f'smoke: samples {time.time() - t0:.0f} s')
    Mp = fit_map(S)
    pos = np.arange(20)
    res = {}
    for arm in ARMS:
        with torch.no_grad():
            arrays, info, timing = project_arm(S, samples, Mp, arm, val2, d4, d6, k, device, pos)
        if not all(np.isfinite(v).all() for v in arrays.values()):
            raise SystemExit(f'smoke arm {arm}: non-finite rows')
        res[arm] = {'val_t6_mean': arrays['val_t6'].mean(0), 'median_val24': info['median_val24'], 'timing': timing}
    from threadpoolctl import threadpool_limits
    with threadpool_limits(threads):
        contexts, c_f, E, sc = cal_contexts()
        rng = np.random.default_rng(1)
        rand = lambda: {f'val_t{d}': rng.dirichlet(np.ones(6), 342) for d in (4, 6)}              # noqa: E731
        rows = {s_: {'stored teacher row': rand(), 'A': rand(), 'B': rand()} for s_ in SEEDS}
        sres = score_all(rows, contexts, c_f, E, sc)
    write_json(ROOT / 'smoke' / 'smoke.json', {'arms': res, 'score_on_random_rows_day6_mean_A':
                                               sres['day6']['rows']['A']['mean'], 'cal_units': {str(T): contexts[T]['vn'] for T in DAYS},
                                               'cal_sources': {str(T): int(len(contexts[T]['vsrc_index'])) for T in DAYS},
                                               'runtime': runtime()})
    log('smoke passed (scores above are from random rows and mean nothing)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['probe', 'samples', 'project', 'seed', 'gates', 'score', 'report', 'smoke'])
    ap.add_argument('--seed', type=int, choices=SEEDS)
    ap.add_argument('--threads', type=int, default=8)
    args = ap.parse_args()
    if args.threads > 8:
        raise SystemExit('at most 8 threads')
    if args.stage == 'probe':
        stage_probe(args.threads)
    elif args.stage == 'samples':
        stage_samples(args.seed, args.threads)
    elif args.stage == 'project':
        stage_project(args.seed, args.threads)
    elif args.stage == 'seed':
        stage_samples(args.seed, args.threads)
        stage_project(args.seed, args.threads)
    elif args.stage == 'gates':
        stage_gates()
    elif args.stage == 'score':
        stage_score(args.threads)
    elif args.stage == 'report':
        stage_report()
    elif args.stage == 'smoke':
        stage_smoke(args.threads)


if __name__ == '__main__':
    main()
