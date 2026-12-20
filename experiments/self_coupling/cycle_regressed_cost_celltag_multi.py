#!/usr/bin/env python3
"""Projection cost in cell-cycle-regressed coordinates, CellTag-multi (CPU only; nothing is trained).

Question: does the self-coupling projection carry more per-cell fate information when its transport cost is computed in
cell-cycle-regressed coordinates?  Data: CellTag-multi (fibroblasts reprogrammed towards endoderm progenitors), the
CellTag-multi chain of the per-cell fate pipeline in the shared space, day 21, the three round-0 seeds.  Only the
calibration clones are scored.

The table definition is the self-coupling core's CellTag-multi tables_stage, reached through the fate pipeline's
CellTag-multi chain (read only): K = 64, uniform masses, the WOT draws of the second system (12,000 day-12 cells, the 4,387
annotated training day-21 cells outside the calibration clones), the kernel bandwidth rule, POT's unbalanced Sinkhorn with
the second-system parameters, the day-21 fate through the 12 -> 21 plan.  Its teacher row is one transport problem over
the 6,350 teacher sources (test-split day-3 cells and the 350 calibration sources together, as stored); this study solves
the same problem, keeps only the 350 calibration rows and never writes, reads or scores the other rows.

Arms (the same CPU samples for all three):
  A   the existing projection.
  B   the cost in the regressed coordinates T(x) = x - a - b (w.x + c) for samples and real later cells; a, b from least
      squares of the coordinates on [1, cycle score], w, c from least squares of the cycle score on the coordinates, both
      over the training-split cells.
  Bp  the check arm: samples through T, real later cells through R(y) = y - a - b s(y) with their computed score.
The cycle score is computed here with the rule the self-coupling core uses for LARRY (core.cycle_stage): the mean over
the Tirosh / Seurat S and G2/M genes present (mouse symbols) of log1p(CP10k) z-scored per gene over the training-split
cells, from the second-system counts of the cells that pass quality control (task order).

The linear map fitted here (fit_map on setup()) is the map of the CellTag-multi self-coupling rounds
(rounds_celltag_multi).  Every write lies under ROOT.

Stages (python -m experiments.self_coupling.cycle_regressed_cost_celltag_multi <stage>):
  cycle    the cycle score of every cell -> out/cycle.npz (+ json); alignment checks
  probe    the fit of the linear map on held-out validation-split cells (no clone, no fate label)
  samples  --seed S: K = 64 samples of the 6,350 teacher sources at day 12 and of the 12,000 day-12 draws at day 21
  project  --seed S: arms A, B, Bp -> rows/s<S>-<arm>.npz (the 350 calibration rows only)
  seed     --seed S: samples then project
  gates    the agreement gates on the calibration rows -> out/gates.json (no clone, no score)
  score    once, after the gates pass: cross-fitted calibrated information gain on the calibration clones
  report   results.md
  smoke    a tiny end-to-end run (nothing scored from real rows)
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
from experiments.common.io import array_sha, git_head, now, read_json
from experiments.self_coupling.cycle_regressed_cost_shared import (GATE_CORR, GATE_MAD, clean, compare, ig_value,
                                                                   limit_threads, r2, wording)
from experiments.self_coupling.helpers import FATE, sha

ROOT = Path(os.environ.get('CYCLECOST_C_ROOT', str(paths.work('cycle_regressed_cost', 'celltag'))))
MODULES = paths.repo('experiments')                      # the experiment modules (recorded in every output)
CORE = paths.repo('src', 'cellworldmodel')               # the core package (recorded in every output)
PLAN_DIR = (Path(os.environ['CW_PLAN_DIR']) / 'cycle_regressed_cost_celltag_multi' if os.environ.get('CW_PLAN_DIR')
            else None)
SEEDS = (0, 1, 2)
K = 64
CHUNK = 500
ARMS = ('A', 'B', 'Bp')
T_EARLY, T_MID, T_PRIMARY = 3.0, 12.0, 21.0
CAL_COUNTS = (147, 350)                                   # calibration clones / sources of the CellTag-multi scorer
_M = {}


def FD():
    """The per-cell fate pipeline module (experiments.fate.pipeline); its workspace must be FATE."""
    from experiments.fate import pipeline as d
    if Path(d.FATE) != FATE:
        raise SystemExit(f'the fate pipeline reads {d.FATE}, expected {FATE}')
    return d


def log(msg):
    print(f'[cycle-regressed cost, CellTag-multi {time.strftime("%H:%M:%S")}] {msg}', flush=True)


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
    plan, binding = PLAN_DIR / 'amendment-celltag.json', PLAN_DIR / 'binding-amendment-celltag.json'
    if not plan.exists() or not binding.exists():
        raise SystemExit('the plan is not bound')
    rec = read_json(binding)
    if sha(plan) != rec['files'][0]['sha256']:
        raise SystemExit('the plan differs from its binding')
    g = read_json(plan)['gates']
    if (g['row_correlation_min'], g['mean_absolute_difference_max']) != (GATE_CORR, GATE_MAD):
        raise SystemExit('the gates in the plan differ from this module')
    return rec


# ------------------------------------------------------------------------------------------------ setup


def setup():
    """The objects tables_stage builds before its predictions (same calls), checked against the stored CellTag files."""
    if 'S' in _M:
        return _M['S']
    d = FD()
    ct = d.CT(1)
    m = ct.WF
    diag = m.D()
    task = ct.task()
    design = diag.cm_design(diag.System('C', with_expr=False))
    if design['targets'] != [T_MID, T_PRIMARY]:
        raise SystemExit(f'unexpected CellTag chain {design["targets"]}')
    d12, d21 = ct.wot_draws(design)
    wot_steps = read_json(m.OUT / 'wot-C.json')['steps']
    if [array_sha(x) for x in (d12, d21)] != [st['draw_sha256'] for st in wot_steps]:
        raise SystemExit('the day-12 / day-21 draws differ from the WOT draws')
    srcT, cal_rows = design['src'], design['cal_rows']
    cal_pos = np.searchsorted(srcT, cal_rows)
    if not np.array_equal(srcT[cal_pos], cal_rows):
        raise SystemExit('calibration rows are not teacher sources')
    S = SimpleNamespace(d=d, ct=ct, m=m, diag=diag, task=task, design=design, d12=d12, d21=d21, srcT=srcT,
                        cal_rows=cal_rows, cal_pos=cal_pos, labels21=design['labels_of'][d21], C=task.C,
                        params=ct.ss().OT_PARAMS, X=ct.rep_array(), split=task.split)
    _M['S'] = S
    return S


def base_seed(seed):
    """The prediction seed tables_stage uses for the CellTag-multi round-1 tables (PRED_SEED + 7000 + 10 * seed);
    stage_samples adds its own chunk offsets."""
    S = setup()
    return S.m.PRED_SEED + S.ct.PRED_OFFSET + 10 * seed


# ------------------------------------------------------------------------------------------------ cycle score


def stage_cycle(threads):
    """The cycle score of the self-coupling core's cycle_stage, computed on the CellTag-multi counts: log1p(CP10k over all
    genes), the S and G2/M genes present (capitalized symbols), z-scored per gene over the training-split cells, mean over
    genes."""
    import pandas as pd
    import scipy.sparse as sp
    from threadpoolctl import threadpool_limits
    path = ROOT / 'out' / 'cycle.npz'
    if path.exists():
        raise SystemExit(f'{path} exists')
    S = setup()
    lp = S.diag.mods()['lp']
    with threadpool_limits(threads):
        x, genes = lp.counts_qc('celltagiep')
        dd = lp.SS_OUT / 'data' / 'celltagiep'
        obs = pd.read_csv(dd / 'obs.tsv', sep='\t', keep_default_na=False)
        obs_ids = obs.loc[obs['qc_pass'].to_numpy(), 'cell_id'].astype(str).to_numpy()
        task_ids = S.task.meta['cell_id'].astype(str).to_numpy()
        rep_meta = pd.read_csv(S.ct.rep_dir() / 'metadata.tsv', sep='\t', keep_default_na=False)
        checks = {'counts_rows_equal_task_rows': x.shape[0] == len(task_ids),
                  'counts_cell_ids_equal_task': bool(np.array_equal(obs_ids, task_ids)),
                  'reps_rows_equal_task_rows': len(rep_meta) == len(task_ids) == S.X.shape[0]}
        if 'cell_id' in rep_meta.columns:
            checks['reps_cell_ids_equal_task'] = bool(np.array_equal(rep_meta['cell_id'].astype(str).to_numpy(), task_ids))
        if not all(checks.values()):
            raise SystemExit(f'alignment failed: {checks}')
        x = sp.csr_matrix(x, dtype=np.float32)
        total = np.asarray(x.sum(1)).ravel()
        index = {g: i for i, g in enumerate(genes)}
        want = {'S': S.m.CC_S, 'G2M': S.m.CC_G2M}           # the core's S and G2/M gene lists
        found = {k: sorted({index[g.capitalize()] for g in v if g.capitalize() in index}) for k, v in want.items()}
        cols = sorted(set(found['S']) | set(found['G2M']))
        scale = np.divide(1e4, total, out=np.zeros_like(total, dtype=np.float64), where=total > 0)
        xn = sp.diags(scale.astype(np.float32)) @ x[:, cols]
        xn = sp.csr_matrix(xn)
        xn.data = np.log1p(xn.data)
        sub = xn.toarray().astype(np.float64)
        train = S.split == 'train'
        mu, sd = sub[train].mean(0), np.maximum(sub[train].std(0), 1e-6)
        z = (sub - mu) / sd
        score = z.mean(1)
        pos = {c: i for i, c in enumerate(cols)}
        s_score = z[:, [pos[c] for c in found['S']]].mean(1)
        g_score = z[:, [pos[c] for c in found['G2M']]].mean(1)
    h = save_npz(path, cycle=score, s_score=s_score, g2m_score=g_score, gene_cols=np.array(cols),
                 cell_ids_sha256=np.array(array_sha(task_ids.astype('U'))))
    write_json(path.with_suffix('.json'), {
        'utc': now(), 'sha256': h, 'definition': ('per cell: mean over the Tirosh 2016 / Seurat S and G2/M genes (mouse symbols, '
                                                  'those present) of log1p(CP10k) of the second-system counts, z-scored per '
                                                  'gene over the training-split cells (the rule of the LARRY cell-cycle '
                                                  'score, experiments/self_coupling/core.py)'),
        'genes_found': {k: [genes[i] for i in v] for k, v in found.items()}, 'n_found': {k: len(v) for k, v in found.items()},
        'missing': {k: [g for g in v if g.capitalize() not in index] for k, v in want.items()}, 'alignment': checks,
        'n_cells': int(len(score)), 'n_train': int(train.sum()), 'train_mean_sd': [float(score[train].mean()), float(score[train].std())],
        'zero_total_cells': int((total <= 0).sum()), 'runtime': runtime()})
    log(f'cycle score: {len(cols)} genes ({len(found["S"])} S, {len(found["G2M"])} G2/M); alignment {checks}')


def cycle_score():
    path = ROOT / 'out' / 'cycle.npz'
    if sha(path) != read_json(path.with_suffix('.json'))['sha256']:
        raise SystemExit(f'{path} changed')
    with np.load(path) as z:
        return z['cycle'].astype(np.float64)


def fit_map(S):
    s = cycle_score()
    X = np.asarray(S.X, dtype=np.float64)
    if len(s) != len(X):
        raise SystemExit('cycle score rows differ from the coordinates')
    tr = S.split == 'train'
    A = np.stack([np.ones(int(tr.sum())), s[tr]], 1)
    coef, *_ = np.linalg.lstsq(A, X[tr], rcond=None)
    B = np.concatenate([X[tr], np.ones((int(tr.sum()), 1))], 1)
    sol, *_ = np.linalg.lstsq(B, s[tr], rcond=None)
    return SimpleNamespace(s=s, X=X, tr=tr, a=coef[0], b=coef[1], w=sol[:-1], c=float(sol[-1]))


def stage_probe(threads):
    """The fit of the linear map on held-out validation-split cells; no clone and no fate label."""
    from threadpoolctl import threadpool_limits
    S = setup()
    with threadpool_limits(threads):
        Mp = fit_map(S)
        hat = Mp.X @ Mp.w + Mp.c
        va = S.split == 'val'
        res_true = Mp.X - Mp.a - Mp.s[:, None] * Mp.b
        res_map = Mp.X - Mp.a - hat[:, None] * Mp.b
        rng = np.random.default_rng(20261109)
        vrows = np.flatnonzero(va)
        i, j = rng.choice(vrows, 2000), rng.choice(vrows, 2000)
        d_raw, d_true, d_map = (((Z[i] - Z[j]) ** 2).sum(1) for Z in (Mp.X, res_true, res_map))
    out = {'n_cells': len(Mp.X), 'n_train': int(Mp.tr.sum()), 'n_val': int(va.sum()),
           'r2_score_from_coordinates_train': r2(Mp.s[Mp.tr], hat[Mp.tr]), 'r2_score_from_coordinates_val': r2(Mp.s[va], hat[va]),
           'corr_score_vs_linear_estimate_val': float(np.corrcoef(Mp.s[va], hat[va])[0, 1]),
           'w_dot_b': float(Mp.w @ Mp.b), 'b_norm': float(np.linalg.norm(Mp.b)), 'pairs': int(len(i)),
           'pair_sqdist_median_raw': float(np.median(d_raw)), 'pair_sqdist_median_true_residual': float(np.median(d_true)),
           'pair_sqdist_median_linear_residual': float(np.median(d_map)),
           'pair_sqdist_corr_true_vs_linear': float(np.corrcoef(d_true, d_map)[0, 1]),
           'pair_sqdist_corr_raw_vs_linear': float(np.corrcoef(d_raw, d_map)[0, 1]),
           'val_cycle_score_sd': float(Mp.s[va].std()), 'train_cycle_score_sd': float(Mp.s[Mp.tr].std()),
           'cycle_score_sd_by_day_train': {str(T): float(Mp.s[Mp.tr & np.isclose(S.task.t, T)].std()) for T in (T_EARLY, T_MID, T_PRIMARY)},
           'runtime': runtime()}
    write_json(ROOT / 'out' / 'probe.json', out)
    log(json.dumps(clean({k: v for k, v in out.items() if k != 'runtime'})))


# ------------------------------------------------------------------------------------------------ samples


def sample_dir(seed):
    return ROOT / 'samples' / f's{seed}'


def load_model(S, seed):
    import torch
    from cellworldmodel.evaluation.prediction import ScaledNoiseGenerator
    from experiments.common.weights import same_weights
    m = S.m
    run = m.RUNS / 'L-e-C' / f'seed{seed}'
    rec = read_json(S.ct.table_path(seed).with_suffix('.json'))
    ET = m.evaluator()
    ckpt = ET.selected_checkpoint(run)
    if not same_weights(ckpt, rec['build']['source_checkpoint_sha256']):
        raise SystemExit(f'seed {seed}: the checkpoint differs from the source of the stored round-1 table')
    model, _ = ET.load_our_model(run, S.X.shape[1], torch.device('cpu'), checkpoint_path=ckpt)
    return ET, ScaledNoiseGenerator(model, 1.0, source_chunk=m.SOURCE_CHUNK).eval(), ckpt, rec


def stage_samples(seed, threads):
    """K = 64 samples of the seed's round-0 model: teacher (the 6,350 teacher sources, day 3 -> 12) and chain (the 12,000
    day-12 draws, day 12 -> 21); one file per chunk of CHUNK sources, finished chunks are kept after a requeue."""
    import torch
    limit_threads(threads)
    S = setup()
    ET, wrapped, ckpt, rec = load_model(S, seed)
    n = rec['build']['n']
    if (n['teacher_sources'], n['d12'], n['d21']) != (len(S.srcT), len(S.d12), len(S.d21)):
        raise SystemExit(f'seed {seed}: source / draw counts differ from the stored table {n}')
    with np.load(S.ct.table_path(seed)) as z:
        if not (np.array_equal(z['3_12__target_rows'], S.d12) and np.array_equal(z['12_21__target_rows'], S.d21)):
            raise SystemExit(f'seed {seed}: the day-12 / day-21 draws differ from the stored table')
    with np.load(S.m.TEACHERS / f'D1C-r1-s{seed}.npz') as z:
        if not np.array_equal(z['cal_rows'], S.cal_rows):
            raise SystemExit(f'seed {seed}: calibration rows differ from the stored teacher row')
    device = torch.device('cpu')
    base = base_seed(seed)
    out = sample_dir(seed)
    started, done = time.time(), 0
    for step, rows, offset in (('teacher', S.srcT, 3), ('chain', S.d12, 2)):
        for c, i in enumerate(range(0, len(rows), CHUNK)):
            path = out / step / f'chunk-{c:05d}.npy'
            if path.exists():
                continue
            p = ET.predict(wrapped, S.X[rows[i:i + CHUNK]], T_MID - T_EARLY if step == 'teacher' else T_PRIMARY - T_MID,
                           K, device, base + offset + 1000003 * (c + 1))
            if not np.isfinite(p).all():
                raise SystemExit(f'non-finite predictions {step} chunk {c}')
            save_npy(path, p)
            done += 1
            log(f'seed {seed} {step} chunk {c} of {(len(rows) - 1) // CHUNK} ({time.time() - started:.0f} s, {done} new)')
    write_json(out / 'samples.json', {'seed': seed, 'k': K, 'chunk': CHUNK, 'n_teacher_sources': int(len(S.srcT)),
                                      'n_chain_sources': int(len(S.d12)), 'base_seed': base,
                                      'chunk_seed_rule': 'base + 3 (teacher) or base + 2 (chain) + 1000003 (chunk + 1)',
                                      'checkpoint': str(ckpt), 'checkpoint_sha256': sha(ckpt),
                                      'seconds_this_attempt': time.time() - started, 'runtime': runtime()})
    log(f'seed {seed} samples complete ({done} new chunks, {time.time() - started:.0f} s)')


def load_samples(S, seed):
    out = {}
    for step, rows in (('teacher', S.srcT), ('chain', S.d12)):
        n = (len(rows) - 1) // CHUNK + 1
        out[step] = np.concatenate([np.load(sample_dir(seed) / step / f'chunk-{c:05d}.npy') for c in range(n)])
        if out[step].shape != (len(rows) * K, S.X.shape[1]):
            raise SystemExit(f'seed {seed} {step}: wrong sample shape {out[step].shape}')
    return out


# ------------------------------------------------------------------------------------------------ project


def rows_path(seed, arm):
    return ROOT / 'rows' / f's{seed}-{arm}.npz'


def project_arm(S, samples, Mp, arm, src, d12, d21, labels21, k, keep_pos):
    """tables_stage's teacher-row pipeline (kernel_d1, sinkhorn_c with uniform masses, the 12 -> 21 chain plan, fates from
    the day-21 labels), with the coordinates of the cost chosen by the arm; returns the rows at keep_pos only."""
    import torch
    ct = S.ct
    device = torch.device('cpu')
    eps = float(S.params['epsilon'])
    T = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float64)).to(device)      # noqa: E731
    unif = lambda n: torch.full((n,), 1.0 / n, dtype=torch.float64, device=device)            # noqa: E731
    a, b, w = T(Mp.a), T(Mp.b), T(Mp.w)
    linear = lambda x: x - a - (x @ w + Mp.c)[:, None] * b                                    # noqa: E731
    true_res = lambda x, rows: x - a - T(Mp.s[rows])[:, None] * b                             # noqa: E731
    Y12, Y21 = T(S.X[d12]), T(S.X[d21])
    st, sc = T(samples['teacher']), T(samples['chain'])
    if arm == 'B':
        st, sc, Y12, Y21 = linear(st), linear(sc), linear(Y12), linear(Y21)
    elif arm == 'Bp':
        st, sc, Y12, Y21 = linear(st), linear(sc), true_res(Y12, d12), true_res(Y21, d21)
    elif arm != 'A':
        raise SystemExit(f'unknown arm {arm}')
    info, timing = {}, {}
    t0 = time.time()
    Kc, info['median_chain'] = ct.kernel_d1(sc, k, Y21, eps)
    del sc
    chain, info['step_chain'] = ct.sinkhorn_c(unif(len(d12)), unif(len(d21)), Kc, S.params)
    del Kc
    timing['chain'] = time.time() - t0
    t0 = time.time()
    Kt, info['median_teacher'] = ct.kernel_d1(st, k, Y12, eps)
    del st
    pi, info['step_teacher'] = ct.sinkhorn_c(unif(len(src)), unif(len(d12)), Kt, S.params)
    del Kt
    rows = S.m.rownorm(pi)[torch.from_numpy(keep_pos).to(device)]
    del pi
    mass = (rows @ chain @ T(S.ct.ss().onehot(labels21, S.C))).cpu().numpy()
    timing['teacher'] = time.time() - t0
    return mass / mass.sum(1, keepdims=True), info, timing


def stage_project(seed, threads):
    import torch
    limit_threads(threads)
    S = setup()
    todo = [a for a in ARMS if not rows_path(seed, a).exists()]
    if not todo:
        log(f'seed {seed}: all arms exist')
        return
    samples = load_samples(S, seed)
    Mp = fit_map(S)
    for arm in todo:
        t0 = time.time()
        with torch.no_grad():
            cal, info, timing = project_arm(S, samples, Mp, arm, S.srcT, S.d12, S.d21, S.labels21, K, S.cal_pos)
        h = save_npz(rows_path(seed, arm), cal=cal, cal_rows=S.cal_rows)
        write_json(rows_path(seed, arm).with_suffix('.json'),
                   {'seed': seed, 'arm': arm, 'sha256': h, 'info': info, 'timing': timing, 'seconds': time.time() - t0,
                    'n': {'teacher_sources': len(S.srcT), 'd12': len(S.d12), 'd21': len(S.d21), 'kept_rows': len(S.cal_pos)},
                    'kept': 'the 350 calibration rows only; the other teacher-source rows are not written', 'runtime': runtime()})
        log(f'seed {seed} arm {arm} done in {time.time() - t0:.0f} s')


# ------------------------------------------------------------------------------------------------ gates


def stored_cal(S, seed):
    path = S.m.TEACHERS / f'D1C-r1-s{seed}.npz'
    if sha(path) != read_json(path.with_suffix('.json'))['teacher_sha256']:
        raise SystemExit(f'{path} changed')
    with np.load(path) as z:
        if not np.array_equal(z['cal_rows'], S.cal_rows):
            raise SystemExit('calibration rows differ')
        return z['cal'].astype(np.float64), sha(path)


def stage_gates():
    """Per seed on the 350 calibration rows x 3 classes: A against the stored round-1 teacher rows, B against Bp."""
    binding = bound()
    S = setup()
    out = {'tolerance': {'row_correlation_min': GATE_CORR, 'mean_absolute_difference_max': GATE_MAD},
           'A_vs_stored_teacher': {}, 'B_vs_Bp': {}, 'stored_teachers_sha256': {}, 'binding': binding}
    for s_ in SEEDS:
        stored, h = stored_cal(S, s_)
        out['stored_teachers_sha256'][str(s_)] = h
        rows = {a: np.load(rows_path(s_, a)) for a in ARMS}
        for a in ARMS:
            if not np.array_equal(rows[a]['cal_rows'], S.cal_rows):
                raise SystemExit(f'seed {s_} arm {a}: calibration rows differ')
        out['A_vs_stored_teacher'][f'seed{s_}_day21'] = compare(rows['A']['cal'], stored)
        out['B_vs_Bp'][f'seed{s_}_day21'] = compare(rows['B']['cal'], rows['Bp']['cal'])
    out['pass'] = {g: all(v['pass'] for v in out[g].values()) for g in ('A_vs_stored_teacher', 'B_vs_Bp')}
    out['runtime'] = runtime()
    write_json(ROOT / 'out' / 'gates.json', out)
    log(json.dumps(clean({g: out[g] for g in ('A_vs_stored_teacher', 'B_vs_Bp', 'pass')})))
    if not all(out['pass'].values()):
        raise SystemExit(f'a gate failed: {out["pass"]}')


# ------------------------------------------------------------------------------------------------ score


def cal_context(S):
    """The calibration branch of the CellTag-multi scorer's context (cm_context('C') of the fate diagnostics, copied; the
    test side is not built): the 147 non-test clones, their 350 sources, the clone composition at day 21, the scorer's 5 folds and the leave-fold-out
    population composition."""
    M = S.diag.mods()
    cf, ss, ef, calib = M['cf'], M['ss'], M['ef'], M['calib']
    task = S.task
    T = task.spec['primary']
    if T != T_PRIMARY:
        raise SystemExit(f'unexpected primary day {T}')
    ref, Q, ref_pos = task.reference(T, 'train', 1)
    cs = calib.calibration_sets(task)
    cal_clones = cs['nontest']
    cal_rows = calib.source_rows(task, cal_clones)
    if not np.array_equal(cal_rows, S.cal_rows):
        raise SystemExit('calibration rows differ from the design')
    comp = task.comp[T][task.clone_pos[cal_rows]]
    units, vpos = np.unique(task.clone_pos[cal_rows], return_inverse=True)
    fold_of = dict(zip(cs['nontest'].tolist(), cs['fold'].tolist()))
    folds = np.array([fold_of[c] for c in task.clone_pos[cal_rows]], dtype=np.int64)
    pri = np.empty((len(cal_rows), task.C))
    for k in range(calib.N_FOLDS):
        fold_clones = cs['nontest'][cs['fold'] == k]
        keep = ~np.isin(ref_pos, fold_clones)
        pri[folds == k] = Q[keep].mean(0)
    c = {'q': comp / comp.sum(1, keepdims=True), 'pos': vpos, 'n': int(len(units)), 'folds': folds, 'n_folds': calib.N_FOLDS,
         'prior_hat': cf.smooth_probs(pri, ss.K_SCORE), 'k_score': ss.K_SCORE, 'n_boot': ss.N_BOOT, 'boot_seed': ss.SEED}
    if (c['n'], len(cal_rows)) != CAL_COUNTS:
        raise SystemExit(f'calibration clones / sources {(c["n"], len(cal_rows))} differ from {CAL_COUNTS}')
    return c, cf, ef, ss


def cv_loss(c, cf, ef, arr=None, constant=False):
    """Per calibration clone: the cross-fitted calibrated cross entropy (temperature and class bias fitted on the other
    folds' sources with clone weights, applied to the fold; constant: the leave-fold-out population composition)."""
    vphat = c['prior_hat'] if constant else cf.smooth_probs(np.asarray(arr, dtype=np.float64), c['k_score'])
    pc = np.empty_like(vphat)
    temps = []
    for f in range(c['n_folds']):
        tr, te = c['folds'] != f, c['folds'] == f
        if not te.any():
            continue
        units, pos = np.unique(c['pos'][tr], return_inverse=True)
        tb = ef.tb_fit(np.log(vphat[tr]), c['q'][tr], ef.clone_weights(pos, len(units)), c['prior_hat'][tr].mean(0))
        pc[te] = ef.tb_apply(vphat[te], tb)
        temps.append(tb['a'])
    return cf.per_clone(cf.cross_entropy(c['q'], pc), c['pos'], c['n']), temps


def difference(cf, loss_first, loss_second, W):
    t = cf.paired_clone_test(loss_second - loss_first, W)
    pg = float(cf.normal_sf(t['estimate'] / t['se'])) if t['se'] > 0 else (0.0 if t['estimate'] > 0 else 1.0)
    return {'difference': t['estimate'], 'ci95': t['ci95'], 'se': t['se'], 'p_two_sided': t['p'],
            'p_one_sided_greater': pg, 'p_one_sided_observed': pg if t['estimate'] > 0 else 1.0 - pg, 'n_clones': t['n_clones']}


def score_all(rows_by_seed, c, cf, ef):
    prior, ptemp = cv_loss(c, cf, ef, constant=True)
    W = cf.bootstrap_weights(c['n'], c['n_boot'], c['boot_seed'])
    names = list(next(iter(rows_by_seed.values())))
    per = {n: {} for n in names}
    temps = {n: {} for n in names}
    for s_, rows in rows_by_seed.items():
        for n in names:
            per[n][s_], temps[n][s_] = cv_loss(c, cf, ef, rows[n])
    day = {'calibration_clones': c['n'], 'calibration_sources': int(len(c['folds'])), 'n_folds': c['n_folds'],
           'prior_cv_loss': float(prior.mean()), 'prior_temperatures': ptemp, 'rows': {}, 'B_minus_A': {}}
    seeds_ = list(rows_by_seed)
    for n in names:
        r = {}
        for s_ in seeds_:
            r[f'seed{s_}'] = ig_value(cf.paired_clone_test(prior - per[n][s_], W))
            r[f'seed{s_}']['temperatures'] = temps[n][s_]
        r['mean'] = ig_value(cf.paired_clone_test(prior - np.mean([per[n][s_] for s_ in seeds_], 0), W))
        day['rows'][n] = r
    if 'A' in per and 'B' in per:
        for s_ in seeds_:
            day['B_minus_A'][f'seed{s_}'] = difference(cf, per['B'][s_], per['A'][s_], W)
        day['B_minus_A']['mean'] = difference(cf, np.mean([per['B'][s_] for s_ in seeds_], 0),
                                              np.mean([per['A'][s_] for s_ in seeds_], 0), W)
    return {'day21': day}


def stage_score(threads):
    from threadpoolctl import threadpool_limits
    binding = bound()
    target = ROOT / 'score' / 'score.json'
    if target.exists():
        raise SystemExit(f'{target} exists (written once)')
    gates = read_json(ROOT / 'out' / 'gates.json')
    if not all(gates['pass'].values()):
        raise SystemExit(f'the gates did not pass: {gates["pass"]}')
    S = setup()
    with threadpool_limits(threads):
        c, cf, ef, ss = cal_context(S)
        rows = {}
        for s_ in SEEDS:
            r = {'stored teacher row': stored_cal(S, s_)[0]}
            for arm in ('A', 'B'):
                with np.load(rows_path(s_, arm)) as z:
                    r[arm] = z['cal']
            rows[s_] = r
        res = score_all(rows, c, cf, ef)
    write_json(target, {'days': res, 'bootstrap': {'n': c['n_boot'], 'seed': c['boot_seed']}, 'k_score': c['k_score'],
                        'binding': binding, 'gates_sha256': sha(ROOT / 'out' / 'gates.json'), 'utc': now(), 'runtime': runtime()})
    log(f'score written: {target}')


def stage_report():
    s = read_json(ROOT / 'score' / 'score.json')
    g = read_json(ROOT / 'out' / 'gates.json')
    lines = ['# Projection cost in cell-cycle-regressed coordinates, CellTag-multi: results (written by the report stage)', '',
             '## Gates', '', '| gate | seed | row correlation | mean absolute difference | max absolute difference | pass |',
             '|---|---|---|---|---|---|']
    for name, label in (('A_vs_stored_teacher', 'A against the stored teacher rows'), ('B_vs_Bp', 'B against the check arm Bp')):
        for k, v in g[name].items():
            lines.append(f'| {label} | {k.split("_")[0][4:]} | {v["row_correlation"]:.4f} | {v["mean_absolute_difference"]:.4f} | '
                         f'{v["max_absolute_difference"]:.3f} | {"yes" if v["pass"] else "no"} |')
    d_ = s['days']['day21']
    lines += ['', f'## Day 21 ({d_["calibration_clones"]} calibration clones, {d_["calibration_sources"]} calibration sources, '
                  f'{d_["n_folds"]}-fold cross-fitting)', '',
              '| row | seed 0 | seed 1 | seed 2 | three-seed mean |', '|---|---|---|---|---|']
    for n, r in d_['rows'].items():
        lines.append(f'| {n} | ' + ' | '.join(f'{r[k]["estimate"]:+.4f} (±{r[k]["half_width"]:.3f})'
                                              for k in ('seed0', 'seed1', 'seed2', 'mean')) + ' |')
    lines += ['', '| B − A | difference | 95% interval | one-sided p (observed direction) | reading |', '|---|---|---|---|---|']
    for k in ('seed0', 'seed1', 'seed2', 'mean'):
        c = d_['B_minus_A'][k]
        lines.append(f'| {k} | {c["difference"]:+.4f} | [{c["ci95"][0]:+.4f}, {c["ci95"][1]:+.4f}] | {c["p_one_sided_observed"]:.3f} | {wording(c)} |')
    path = guard(ROOT / 'score' / 'results.md')
    path.write_text('\n'.join(lines) + '\n')
    log(f'report written: {path}')


# ------------------------------------------------------------------------------------------------ smoke


def stage_smoke(threads):
    """Real model and map, few sources, K = 4, the three arms; the scorer on random rows.  No real row is scored."""
    import torch
    from threadpoolctl import threadpool_limits
    limit_threads(threads)
    S = setup()
    ET, wrapped, _, _ = load_model(S, 0)
    device = torch.device('cpu')
    src, d12, d21, k = S.srcT[:80], S.d12[:300], S.d21[:200], 4
    t0 = time.time()
    samples = {'teacher': ET.predict(wrapped, S.X[src], T_MID - T_EARLY, k, device, base_seed(0) + 3),
               'chain': ET.predict(wrapped, S.X[d12], T_PRIMARY - T_MID, k, device, base_seed(0) + 2)}
    log(f'smoke: samples {time.time() - t0:.0f} s')
    Mp = fit_map(S)
    res = {}
    for arm in ARMS:
        with torch.no_grad():
            rows, info, timing = project_arm(S, samples, Mp, arm, src, d12, d21, S.labels21[:200], k, np.arange(20))
        if not np.isfinite(rows).all():
            raise SystemExit(f'smoke arm {arm}: non-finite rows')
        res[arm] = {'mean_row': rows.mean(0), 'median_teacher': info['median_teacher'], 'timing': timing}
    with threadpool_limits(threads):
        c, cf, ef, _ = cal_context(S)
        rng = np.random.default_rng(1)
        rand = lambda: rng.dirichlet(np.ones(S.C), len(S.cal_rows))      # noqa: E731
        sres = score_all({s_: {'stored teacher row': rand(), 'A': rand(), 'B': rand()} for s_ in SEEDS}, c, cf, ef)
    write_json(ROOT / 'smoke' / 'smoke.json', {'arms': res, 'score_on_random_rows_mean_A': sres['day21']['rows']['A']['mean'],
                                               'calibration_clones': c['n'], 'calibration_sources': int(len(c['folds'])),
                                               'fold_sizes': np.bincount(c['folds']).tolist(), 'runtime': runtime()})
    log(f'smoke passed: {c["n"]} calibration clones, {len(c["folds"])} sources, folds {np.bincount(c["folds"]).tolist()} '
        '(scores in smoke.json are from random rows and mean nothing)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['cycle', 'probe', 'samples', 'project', 'seed', 'gates', 'score', 'report', 'smoke'])
    ap.add_argument('--seed', type=int, choices=SEEDS)
    ap.add_argument('--threads', type=int, default=8)
    args = ap.parse_args()
    if args.threads > 8:
        raise SystemExit('at most 8 threads')
    {'cycle': lambda: stage_cycle(args.threads), 'probe': lambda: stage_probe(args.threads),
     'samples': lambda: stage_samples(args.seed, args.threads), 'project': lambda: stage_project(args.seed, args.threads),
     'seed': lambda: (stage_samples(args.seed, args.threads), stage_project(args.seed, args.threads)),
     'gates': stage_gates, 'score': lambda: stage_score(args.threads), 'report': stage_report,
     'smoke': lambda: stage_smoke(args.threads)}[args.stage]()


if __name__ == '__main__':
    main()
