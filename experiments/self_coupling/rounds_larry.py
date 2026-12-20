#!/usr/bin/env python3
"""Self-coupling rounds 1 and 2 on LARRY in vitro with the projection cost in cell-cycle-regressed coordinates.

Retrains self-coupling rounds 1 and 2 (the shared space, the training view of the per-cell fate pipeline) with the cost of
the projection computed in cell-cycle-regressed coordinates (arm B of cycle_regressed_cost: the same linear map and the
same steps), starting from the three round-0 runs of the fate pipeline, and reads the test clones once at the end of the
chain.  These are the rounds 1 and 2 of the main LARRY chain.

The fate pipeline (experiments.fate.pipeline), the self-coupling core and cycle_regressed_cost are used unchanged and
their workspaces are only read; every write lies under ROOT.

Chains (the self-coupling core bound to roots under ROOT/W through the fate pipeline's CH):
  r1t        round-1 targets of seeds 0-2, projected from the fate pipeline's round 0 with the cost in the regressed
             coordinates; teacher rows and criterion conditionals with them
  L<lam>     round 1 at lam on the r1t targets, round-2 targets projected from that round 1 (regressed cost), round 2 at
             lam.  Seed 0 at every lam of the grid {0.3, 1, 3}; seeds 1 and 2 at the chosen lam only.

Stages (python -m experiments.self_coupling.rounds_larry <stage>):
  tables   GPU --round R --seed S [--lam L|star]: tables_stage's K = 64 predictions (same calls, same seeds), stored under
           ROOT/samples; round 1 first runs the sample gate (the existing projection on these samples reproduces the stored
           round-1 teacher rows within 1e-9; otherwise the job fails and the chain stops; recorded as skipped when the
           fate pipeline's round-1 table of the seed is not in the work tree); then the targets, teacher rows and
           criterion conditionals with the cost in the regressed coordinates
  train    GPU --round R --seed S --lam L|star: the core's job (training, then the export) with the fate pipeline's command
           of the same round and seed (lambda-3 chain) with --output-dir, --psrc-targets and --lambda-psrc changed (checked)
  lam      CPU: the lambda selection rule on seed 0's round 2 (S_fit against its own targets, gate on S_pop)
           -> select/lam-choice.json
  score    CPU, once, after every selection: labels of the lambda* runs, then the pre-registered comparisons on the test
           clones with the fate pipeline's scorer -> score/score.json and score/results.md
  report   score/results.md from score/score.json
  smoke    CPU smoke of every stage

Order of the jobs: tables --round 1 for seeds 0-2; train --round 1 --seed 0 at each lambda of the grid; tables --round 2
and train --round 2 --seed 0 at each lambda; lam; train --round 1, tables --round 2 and train --round 2 for seeds 1 and 2
with --lam star; score.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import time
from types import SimpleNamespace

import numpy as np

from experiments.common import paths
from experiments.common.io import git_head, now, read_json
from experiments.self_coupling.helpers import FATE, sha
from experiments.self_coupling.rounds_shared import clean, lam_tag

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get('CYCLEFIT_ROOT', str(paths.work('self_coupling_rounds'))))
MODULES = paths.repo('experiments')                      # the experiment modules (recorded in every output)
CORE = paths.repo('src', 'cellworldmodel')               # the core package (recorded in every output)
PLAN_DIR = Path(os.environ['CW_PLAN_DIR']) / 'rounds_larry' if os.environ.get('CW_PLAN_DIR') else None
JOB_PREFIX = 'c1109-cfit-'                                # job-name prefix the chain modules use for their runs
SEEDS = (0, 1, 2)
LAM_GRID = (0.3, 1.0, 3.0)                                # lambda grid of the selection (seed 0, round 2)
GATE_SD = 1.5                                             # gate: S_pop(round 0, seed 0) + 1.5 x SD(three seeds)
TIE_FIT = 1e-4                                            # ties within 1e-4 -> the smaller lambda
SAMPLE_GATE = 1e-9                                        # sample gate: max |stored teacher row - reproduced row|
REF_LAM = 3.0                                             # the reference commands: the fate pipeline's lambda-3 chain
# the published lambda selection record of this chain (scripts/prepare_work.py, group fate_inputs): its round-0 S_pop
# and gate, which the chain shares with the fate pipeline's round 0
MAIN_LAM_CHOICE = FATE / 'W' / 'out' / 'lam-choice-main.json'
PAIRS = [('CF-r2', 'L-e'), ('CF-r2', 'D1-r2-L3'), ('CF-r2', 'WOT'), ('CF-r1', 'L-e')]
ROW_NAMES = {'L-e': 'round 0 (s2xe-fate)', 'D1-r2-L3': 'round 2, existing (s2xe-fate, lambda 3)', 'WOT': 'WOT (default)',
             'CF-r1': 'round 1, cost in cycle-regressed coordinates', 'CF-r2': 'round 2, cost in cycle-regressed coordinates'}
_M = {}


def FD():
    """The per-cell fate pipeline module (experiments.fate.pipeline); its workspace must be FATE."""
    from experiments.fate import pipeline as d
    if Path(d.FATE) != FATE:
        raise SystemExit(f'the fate pipeline reads {d.FATE}, expected {FATE}')
    return d


def CC():
    """The LARRY projection-cost module (cycle_regressed_cost): its setup() and fit_map() give the linear map of the
    cycle-regressed coordinates."""
    from experiments.self_coupling import cycle_regressed_cost as c
    c.FD()
    return c


def log(msg):
    print(f'[self-coupling rounds {time.strftime("%H:%M:%S")}] {msg}', flush=True)


def guard(path):
    """Every write of this study lies under ROOT, never in another study's workspace."""
    p = Path(path).resolve()
    if ROOT.resolve() not in p.parents:
        raise SystemExit(f'{p} lies outside {ROOT}')
    return Path(path)


def write_json(path, value, exist_ok=True):
    path = guard(path)
    if path.exists() and not exist_ok:
        raise SystemExit(f'{path} exists (written once)')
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
    return sha(path)


def save_npz(path, **arrays):
    path = guard(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.tmp{os.getpid()}.npz')
    np.savez(tmp, **arrays)
    tmp.replace(path)
    return sha(path)


def runtime():
    return {'utc': now(), 'host': os.uname().nodename, 'slurm_job': os.environ.get('SLURM_JOB_ID'),
            'slurm_job_name': os.environ.get('SLURM_JOB_NAME'), 'slurm_partition': os.environ.get('SLURM_JOB_PARTITION'),
            'slurm_restart': os.environ.get('SLURM_RESTART_COUNT'), 'modules_from': str(MODULES),
            'modules_head': git_head(MODULES), 'core_head': git_head(CORE),
            'script_sha256': sha(Path(__file__).resolve()), 'cyclecost_sha256': sha(HERE / 'cycle_regressed_cost.py'),
            'threads': os.environ.get('OMP_NUM_THREADS')}


def bound():
    """Check of the pre-registered plan, off unless CW_PLAN_DIR is set.  On: PLAN_DIR holds plan.json and binding.json,
    the plan matches its binding record and its constants are this module's.  Off: no check, and the returned record names
    no plan (sha256 None).  The chains call it before every stage, through the core's bound and addendum_bound."""
    if PLAN_DIR is None:
        return {'files': [{'sha256': None}], 'checked': False}
    plan, binding = PLAN_DIR / 'plan.json', PLAN_DIR / 'binding.json'
    if not plan.exists() or not binding.exists():
        raise SystemExit('the plan is not bound (plan.json and binding.json in PLAN_DIR)')
    rec = read_json(binding)
    if sha(plan) != rec['files'][0]['sha256']:
        raise SystemExit('plan.json differs from its binding')
    c = read_json(plan)['constants']
    if (tuple(c['lambda_grid']), c['gate_sd'], c['tie_fit'], c['sample_gate_max_abs']) != (LAM_GRID, GATE_SD, TIE_FIT, SAMPLE_GATE):
        raise SystemExit('the constants in the plan differ from this module')
    return rec


# ------------------------------------------------------------------------------------------------ chains


def chain(name):
    """The self-coupling core bound to ROOT/W/<name> through the fate pipeline's CH (the training view of the shared
    space).  Chain r1t holds the round-1 targets (sources: the fate pipeline's round-0 runs); chain L<lam> trains rounds 1
    and 2 at lam (round-1 targets from r1t, round-2 targets its own, projected from its round 1)."""
    if name in _M:
        return _M[name]
    d = FD()
    m = d.CH('s2xeX', sroot=ROOT / 'W' / name)
    m.ROOT = ROOT                                         # scratch of the smoke stages
    m.JOB_PREFIX = JOB_PREFIX
    m.bound = m.addendum_bound = bound
    r1t_tables = ROOT / 'W' / 'r1t' / 'tables'
    base_tp = m.table_path
    if name == 'r1t':
        m.source_run = lambda round_, seed: FATE / 'W' / 'runs' / 'L-e' / f'seed{seed}' if round_ == 1 else None  # noqa: E731
    elif name.startswith('L'):
        m.LAMBDA = float(name[1:])
        m.table_path = lambda design, round_, seed: (r1t_tables / f'D1-r1-s{seed}.npz' if (design, round_) == ('D1', 1)  # noqa: E731
                                                     else base_tp(design, round_, seed))
        m.source_run = lambda round_, seed: m.RUNS / 'D1-r1' / f'seed{seed}' if round_ == 2 else None  # noqa: E731
    m.wot_table = lambda: FATE / 'W' / 'tables' / 'WOT.npz'      # noqa: E731  (not used by the kernel-density arms)
    m._chain_name = name
    _M[name] = m
    return m


def lam_star():
    p_ = ROOT / 'select' / 'lam-choice.json'
    if not p_.exists():
        raise SystemExit('lambda* is not chosen yet (select/lam-choice.json)')
    return float(read_json(p_)['chosen_lambda'])


def resolve_lam(seed, lam_arg):
    """Seed 0 runs every grid point; seeds 1 and 2 only lambda* (written by the lam stage)."""
    if lam_arg in (None, 'star'):
        return lam_star()
    v = float(lam_arg)
    if v not in LAM_GRID:
        raise SystemExit(f'lambda {v} is not in the grid {LAM_GRID}')
    if seed != 0:
        raise SystemExit('seeds 1 and 2 run at lambda* only (--lam star)')
    return v


def requeue_clear(paths, tag):
    """A requeued attempt (Slurm restart count > 0) moves what an earlier attempt left to ROOT/trash and starts again."""
    rc = int(os.environ.get('SLURM_RESTART_COUNT') or 0)
    if rc == 0:
        return
    dest = ROOT / 'trash' / f'requeue-{os.environ.get("SLURM_JOB_ID", "job")}-{rc}-{tag}'
    moved = []
    for p_ in paths:
        p_ = Path(p_)
        if p_.exists() or p_.is_symlink():
            guard(p_)
            dest.mkdir(parents=True, exist_ok=True)
            shutil.move(str(p_), str(dest / p_.name))
            moved.append(str(p_))
    log(f'requeued attempt {rc}: moved {moved or "nothing"} to {dest}')


# ------------------------------------------------------------------------------------------------ the map (arm B of the cost study)


def the_map():
    """cycle_regressed_cost.fit_map on its setup(): least squares over the training cells of the view."""
    if 'map' not in _M:
        c = CC()
        Mp = c.fit_map(c.setup())
        _M['map'] = Mp
    return _M['map']


def map_record(Mp):
    return {'a_sha256': hashlib.sha256(np.ascontiguousarray(Mp.a).tobytes()).hexdigest(),
            'b_sha256': hashlib.sha256(np.ascontiguousarray(Mp.b).tobytes()).hexdigest(),
            'w_sha256': hashlib.sha256(np.ascontiguousarray(Mp.w).tobytes()).hexdigest(), 'c': float(Mp.c),
            'w_dot_b': float(Mp.w @ Mp.b), 'b_norm': float(np.linalg.norm(Mp.b)), 'n_train': int(Mp.tr.sum())}


def transforms(device):
    """identity: the existing projection; regressed: arm B's T(x) = x - a - (w.x + c) b of the cost study, float64."""
    import torch
    Mp = the_map()
    T = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float64)).to(device)      # noqa: E731
    a, b, w = T(Mp.a), T(Mp.b), T(Mp.w)
    linear = lambda x: x - a - (x @ w + Mp.c)[:, None] * b                                   # noqa: E731
    return {'identity': lambda x: x, 'regressed': linear}


# ------------------------------------------------------------------------------------------------ tables (GPU)


def prepare(m, smoke=False):
    """tables_stage's objects before its predictions (same calls, same draws; smoke: the same subsets as its smoke)."""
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
    src2 = np.where(np.isclose(t, m.SOURCE_TIME) & (split == 'train') & keep)[0]
    d4 = np.sort(np.random.default_rng(m.WOT_DRAW_SEEDS[0]).choice(pool4, m.WOT_DRAWS, replace=False))
    d6 = np.sort(np.random.default_rng(m.WOT_DRAW_SEEDS[1]).choice(pool6, m.WOT_DRAWS, replace=False))
    val2, test2 = vctx.test_rows, ctx.test_rows
    k = m.K_TABLE
    if smoke:
        src2, test2, val2, k = src2[:40], test2[:50], val2[:50], 4
        d4s = d4[:300]
        pool4 = np.unique(np.concatenate([d4s, pool4[:60]]))
        d4, d6 = d4s, d6[:300]
    pos_d4 = np.searchsorted(pool4, d4)
    if not np.array_equal(pool4[pos_d4], d4):
        raise SystemExit('the day-4 draws are not training day-4 cells')
    return SimpleNamespace(params=diag.PARAMETERS['wot'], g=ctx.growth(), coarse=ctx.coarse, Xr=m.rep_array(), meta=meta,
                           src2=src2, pool4=pool4, d4=d4, d6=d6, pos_d4=pos_d4, val2=val2, test2=test2, vctx=vctx, ctx=ctx,
                           rows_c=m.crit_rows(meta), k=k, smoke=smoke)


def predictions(m, P, run_dir, round_, seed, device):
    """tables_stage's four predict calls of the source model (same order, same seeds PRED_SEED + 1000 round + 10 seed +
    1..4)."""
    from cellworldmodel.evaluation.prediction import ScaledNoiseGenerator
    ET = m.evaluator()
    ckpt = ET.selected_checkpoint(run_dir)
    model, results = ET.load_our_model(run_dir, P.Xr.shape[1], device, checkpoint_path=ckpt)
    wrapped = ScaledNoiseGenerator(model, 1.0, source_chunk=m.SOURCE_CHUNK).eval()
    base = m.PRED_SEED + 1000 * round_ + 10 * seed
    t0 = time.time()
    pred = {'24': ET.predict(wrapped, P.Xr[P.src2], 2.0, P.k, device, base + 1),
            '46': ET.predict(wrapped, P.Xr[P.pool4], 2.0, P.k, device, base + 2),
            'val24': ET.predict(wrapped, P.Xr[P.val2], 2.0, P.k, device, base + 3),
            'test24': ET.predict(wrapped, P.Xr[P.test2], 2.0, P.k, device, base + 4)}
    seconds = time.time() - t0
    for key, value in pred.items():
        if not np.isfinite(value).all():
            raise SystemExit(f'non-finite predictions {key}')
    del model, wrapped
    info = {'source_run': str(run_dir), 'source_checkpoint': str(ckpt), 'source_checkpoint_sha256': sha(ckpt),
            'source_best_validation': results.get('best_validation'), 'k_table': P.k,
            'prediction_seeds': {'24': base + 1, '46': base + 2, 'val24': base + 3, 'test24': base + 4},
            'prediction_seconds': seconds}
    return pred, info


def project(m, P, pred, device, transform):
    """tables_stage's steps after the predictions (copy restricted to the kernel-density design), with the coordinates of
    the cost given by transform (applied to every sample and to the observed later cells; the median rule in those coordinates): the
    round's tables, the teacher rows of the validation and test sources and the criterion conditionals."""
    import torch
    T = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float64)).to(device)      # noqa: E731
    tr = transform
    eps = float(P.params['epsilon'])
    k = P.k
    Y4, Y6 = tr(T(P.Xr[P.d4])), tr(T(P.Xr[P.d6]))
    bunif = torch.full((len(P.d4),), 1.0 / len(P.d4), dtype=torch.float64, device=device)
    info = {'medians': {}, 'steps': {}}
    timing = {}
    t0 = time.time()
    K24, _, info['medians']['24'] = m.model_kernels(tr(T(pred['24'])), k, Y4, eps)
    K46a, _, info['medians']['46_all'] = m.model_kernels(tr(T(pred['46'])), k, Y6, eps)
    s46 = tr(T(pred['46'])).reshape(len(P.pool4), k, -1)[torch.from_numpy(P.pos_d4).to(device)].reshape(-1, Y6.shape[1])
    K46c, _, info['medians']['46_chain'] = m.model_kernels(s46, k, Y6, eps)
    del s46
    timing['kernels'] = time.time() - t0
    t0 = time.time()
    pi24, info['steps']['D1_24'] = m.sinkhorn_kernel(m.growth_masses(P.g, P.src2, device), bunif, K24, P.params)
    c24 = m.rownorm(pi24)
    del pi24, K24
    pi46c, info['steps']['D1_46_chain'] = m.sinkhorn_kernel(m.growth_masses(P.g, P.d4, device), bunif, K46c, P.params)
    c26 = m.rownorm(c24 @ pi46c)
    del K46c
    pi46a, info['steps']['D1_46_all'] = m.sinkhorn_kernel(m.growth_masses(P.g, P.pool4, device), bunif, K46a, P.params)
    c46 = m.rownorm(pi46a)
    del pi46a, K46a
    timing['plans'] = time.time() - t0
    teacher, crit = {}, {}
    t0 = time.time()
    for kind, rows_, key, c_ in (('val', P.val2, 'val24', P.vctx), ('test', P.test2, 'test24', P.ctx)):
        Kx, _, info['medians'][f'{kind}_24'] = m.model_kernels(tr(T(pred[key])), k, Y4, eps)
        pi, info['steps'][f'D1_{kind}_24'] = m.sinkhorn_kernel(m.growth_masses(P.g, rows_, device), bunif, Kx, P.params)
        c24x = m.rownorm(pi)
        del pi, Kx
        c26x = m.rownorm(c24x @ pi46c)
        f4 = (c24x @ T(m.P2.onehot6(P.coarse[P.d4]))).cpu().numpy()
        f6 = (c26x @ T(m.P2.onehot6(P.coarse[P.d6]))).cpu().numpy()
        f6 = f6 / f6.sum(1, keepdims=True)
        if not P.smoke:
            teacher[f'{kind}_t4'], teacher[f'{kind}_t6'] = f4[c_.source_pos], f6[c_.source_pos]
        if kind == 'val' and not P.smoke:
            pos = np.searchsorted(rows_, P.rows_c)
            if not np.array_equal(rows_[pos], P.rows_c):
                raise SystemExit('criterion rows are not validation day-2 cells')
            crit['cond_t4'] = c24x[torch.from_numpy(pos).to(device)].cpu().numpy()
            crit['cond_t6'] = c26x[torch.from_numpy(pos).to(device)].cpu().numpy()
        del c24x, c26x
    timing['teacher_rows'] = time.time() - t0
    del pi46c
    out = {'24': c24, '26': c26, '46': c46}
    return out, teacher, crit, info, timing


def write_round(m, P, round_, seed, out, teacher, crit, build, timing, device):
    """tables_stage's writes for the kernel-density design: the targets file, the teacher rows and the criterion
    conditionals."""
    import torch
    from cellworldmodel.training.source_ot import TARGETS_SCHEMA, conditional_self_term, transition_key
    path = guard(m.table_path('D1', round_, seed))
    stats = {name: m.conditional_stats(out[key], P.coarse[tg]) for name, key, tg in
             (('2_4', '24', P.d4), ('2_6', '26', P.d6), ('4_6', '46', P.d6))}
    tables = {transition_key(2.0, 4.0): (P.src2, P.d4, out['24'].cpu().numpy()),
              transition_key(2.0, 6.0): (P.src2, P.d6, out['26'].cpu().numpy()),
              transition_key(4.0, 6.0): (P.pool4, P.d6, out['46'].cpu().numpy())}
    digest_ = m.write_table(path, tables, TARGETS_SCHEMA, extra={'design': 'D1', 'round': round_, 'seed': seed,
                                                                   'build': build, 'conditional_stats': stats, 'timing': timing,
                                                                   'study': 'self-coupling rounds (LARRY)'})
    del tables
    tp = guard(m.TEACHERS / f'D1-r{round_}-s{seed}.npz')
    cp = guard(m.CRITERIA / f'D1-r{round_}-s{seed}.npz')
    tp.parent.mkdir(parents=True, exist_ok=True)
    cp.parent.mkdir(parents=True, exist_ok=True)
    np.savez(tp, **teacher)
    sd = m.train_std()[1]
    arrays = {'crit_rows': P.rows_c, 'targets_t4': P.d4, 'targets_t6': P.d6}
    for tag, tg in (('t4', P.d4), ('t6', P.d6)):
        cond = crit[f'cond_{tag}']
        arrays[f'cond_{tag}'] = cond
        arrays[f'self_{tag}'] = conditional_self_term(torch.from_numpy(m.rep_array()[tg]).to(device),
                                                      torch.from_numpy(cond).to(device),
                                                      torch.from_numpy(sd.reshape(-1)).to(device)).cpu().numpy()
        arrays[f'composition_{tag}'] = cond @ m.P2.onehot6(P.coarse[tg])
    np.savez(cp, **arrays)
    write_json(tp.with_suffix('.json'), {'utc': now(), 'table_sha256': digest_, 'teacher_sha256': sha(tp),
                                         'criterion_sha256': sha(cp), 'environment': m.env(), 'runtime': runtime()})
    log(f'D1 round {round_} seed {seed}: targets {path} ({digest_[:12]}); stats 2_6 {json.dumps(clean(stats["2_6"]))[:200]}')
    return digest_


def max_abs(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        return float('inf')
    return float(np.abs(a - b).max()) if a.size else 0.0


def gate_samples(m, P, seed, out, teacher, crit, info):
    """Sample gate (round 1): the existing projection (identity coordinates) on the regenerated samples against the fate
    pipeline's stored round-1 teacher rows (test and validation sources, days 4 and 6): max |difference| <= SAMPLE_GATE.
    The stored targets and criterion conditionals are compared too (described, not gated)."""
    main = FD().CH('s2xeX')
    tp = main.TEACHERS / f'D1-r1-s{seed}.npz'
    rec = read_json(tp.with_suffix('.json'))
    if sha(tp) != rec['teacher_sha256']:
        raise SystemExit(f'{tp} changed')
    res = {'stored_teacher': str(tp), 'stored_teacher_sha256': rec['teacher_sha256'], 'teacher_max_abs': {}}
    with np.load(tp) as z:
        for key in ('val_t4', 'val_t6', 'test_t4', 'test_t6'):
            res['teacher_max_abs'][key] = max_abs(teacher[key], z[key])
    tpath = main.table_path('D1', 1, seed)
    trec = main.table_record(tpath)
    res['stored_table'], res['stored_table_sha256'] = str(tpath), trec['sha256']
    res['prediction_seeds_equal_stored'] = trec['build']['prediction_seeds'] == info['prediction_seeds']
    res['checkpoint_equals_stored_source'] = trec['build']['source_checkpoint_sha256'] == info['source_checkpoint_sha256']
    res['table_max_abs_float32'] = {}
    with np.load(tpath) as z:
        for key, mine in (('2_4', out['24']), ('2_6', out['26']), ('4_6', out['46'])):
            res['table_max_abs_float32'][key] = max_abs(np.asarray(mine.cpu().numpy(), dtype=np.float32), z[f'{key}__conditional'])
    cpath = main.CRITERIA / f'D1-r1-s{seed}.npz'
    with np.load(cpath) as z:
        res['criterion_max_abs'] = {k: max_abs(crit[k], z[k]) for k in ('cond_t4', 'cond_t6')}
    res['medians'] = {'reproduced': info['medians'], 'stored': trec['build']['medians']}
    res['teacher_max_abs_all'] = max(res['teacher_max_abs'].values())
    res['pass'] = bool(res['teacher_max_abs_all'] <= SAMPLE_GATE and res['prediction_seeds_equal_stored']
                       and res['checkpoint_equals_stored_source'])
    return res


def sample_dir(m, round_, seed):
    return ROOT / 'samples' / m._chain_name / f'r{round_}-s{seed}'


def stage_tables(round_, seed, lam_arg):
    """GPU: one round's targets of one seed (see the module docstring)."""
    import torch
    if round_ == 1:
        if lam_arg is not None:
            raise SystemExit('round-1 targets do not depend on lambda')
        m = chain('r1t')
    else:
        m = chain(lam_tag(resolve_lam(seed, lam_arg)))
    device = m.gpu_checks()
    plan = bound()
    src = m.source_run(round_, seed)
    if not (src / 'results.json').exists():
        raise SystemExit(f'{src} has not finished')
    tpath = m.table_path('D1', round_, seed)
    sdir = sample_dir(m, round_, seed)
    gpath = ROOT / 'gate' / f'gt-samples-s{seed}.json'
    teacher_json = m.TEACHERS / f'D1-r{round_}-s{seed}.json'
    parts = [tpath, tpath.with_suffix('.json'), m.TEACHERS / f'D1-r{round_}-s{seed}.npz', teacher_json,
             m.CRITERIA / f'D1-r{round_}-s{seed}.npz', sdir] + ([gpath] if round_ == 1 else [])
    if int(os.environ.get('SLURM_RESTART_COUNT') or 0) and teacher_json.exists() and (sdir / 'samples.json').exists():
        log(f'requeued attempt: round {round_} seed {seed} is complete')
        return
    requeue_clear(parts, f'{m._chain_name}-tables-r{round_}-s{seed}')
    for p_ in parts:
        if Path(p_).exists():
            raise SystemExit(f'{p_} exists')
    started = time.time()
    P = prepare(m, smoke=False)
    pred, build = predictions(m, P, src, round_, seed, device)
    torch.cuda.empty_cache()
    t0 = time.time()
    rec = {'round': round_, 'seed': seed, 'chain': m._chain_name, 'k': P.k, 'layout': '(n_sources * K, dim), source-major',
           'rows': {}, 'files': {}, 'build': build}
    save_npz(sdir / 'rows.npz', src2=P.src2, pool4=P.pool4, val2=P.val2, test2=P.test2)
    for key, value in pred.items():
        rec['files'][key] = {'shape': list(value.shape), 'dtype': str(value.dtype), 'sha256': save_npy(sdir / f'{key}.npy', value)}
    rec['save_seconds'] = time.time() - t0
    build = dict(build, utc=now(), space=m.SPACE, round=round_, seed=seed, kernel={'eps': float(P.params['epsilon']),
                 'normalization': 'median squared distance of the sample-0 predictions to the step targets, in the cost coordinates'},
                 sinkhorn=P.params, n={'src2': int(len(P.src2)), 'pool4': int(len(P.pool4)), 'd4': int(len(P.d4)), 'd6': int(len(P.d6))},
                 cost_coordinates='cycle-regressed (arm B of cycle_regressed_cost.py: T(x) = x - a - (w.x + c) b)',
                 map=map_record(the_map()), samples_dir=str(sdir), plan_sha256=plan['files'][0]['sha256'])
    tf = transforms(device)
    if round_ == 1:
        stored = FD().CH('s2xeX').table_path('D1', 1, seed)     # the fate pipeline's round-1 table (read by the gate)
        if stored.exists():
            with torch.no_grad():
                outA, teachA, critA, infoA, _ = project(m, P, pred, device, tf['identity'])
            g = gate_samples(m, P, seed, outA, teachA, critA, dict(build, medians=infoA['medians']))
            del outA, teachA, critA
            torch.cuda.empty_cache()
            write_json(gpath, {'utc': now(), 'seed': seed, 'gate': 'GT-samples', 'tolerance': SAMPLE_GATE, **g,
                               'runtime': runtime()})
            log(f'sample gate seed {seed}: {"pass" if g["pass"] else "FAIL"}; teacher max {g["teacher_max_abs_all"]:.3e}; '
                f'table (float32) {g["table_max_abs_float32"]}; criteria {g["criterion_max_abs"]}')
            if not g['pass']:
                raise SystemExit(f'the sample gate failed for seed {seed}; the chain stops here')
            build['gate'] = {'file': str(gpath), 'sha256': sha(gpath)}
        else:
            write_json(gpath, {'utc': now(), 'seed': seed, 'gate': 'GT-samples', 'tolerance': SAMPLE_GATE,
                               'skipped': True, 'pass': None, 'stored_table': str(stored),
                               'reason': ('the fate pipeline\'s round-1 table of this seed is not in this work tree '
                                          '(python -m experiments.fate.pipeline tables --round 1 --seed <seed> '
                                          'writes it); the gate compares the samples with that table and its '
                                          'teacher rows'),
                               'runtime': runtime()})
            log(f'sample gate seed {seed}: skipped, no stored round-1 table ({stored})')
            build['gate'] = {'file': str(gpath), 'sha256': sha(gpath), 'skipped': True}
    with torch.no_grad():
        out, teacher, crit, info, timing = project(m, P, pred, device, tf['regressed'])
    build.update(medians=info['medians'], steps=info['steps'])
    timing['predictions'] = build['prediction_seconds']
    write_round(m, P, round_, seed, out, teacher, crit, build, timing, device)
    rec['seconds'] = time.time() - started
    rec['runtime'] = runtime()
    write_json(sdir / 'samples.json', rec)
    log(f'tables round {round_} seed {seed} ({m._chain_name}) done in {time.time() - started:.0f} s')


# ------------------------------------------------------------------------------------------------ train (GPU)


def reference_command(m, round_, seed, lam, run_dir, table):
    """The fate pipeline's executed command of the same round and seed in its lambda-3 chain, with --output-dir,
    --psrc-targets and --lambda-psrc changed."""
    d = FD()
    ref = m.P2.module_args((FATE / 'W' / 'lam' / lam_tag(REF_LAM) / 'runs' / f'D1-r{round_}' / f'seed{seed}' / 'command.txt').read_text())
    ref = d.replace_value(ref, '--output-dir', str(run_dir))
    ref = d.replace_value(ref, '--psrc-targets', str(table))
    return d.replace_value(ref, '--lambda-psrc', f'{lam:g}')


def check_recipe(m, round_, seed, lam):
    run_dir = m.RUNS / f'D1-r{round_}' / f'seed{seed}'
    table = m.table_path('D1', round_, seed)
    got, want = m.arm_argv(f'D1-r{round_}', seed, run_dir), reference_command(m, round_, seed, lam, run_dir, table)
    if got != want:
        diff = [(i, a, b) for i, (a, b) in enumerate(zip(got, want)) if a != b][:5]
        raise SystemExit(f'the command differs from the fate pipeline command beyond output, targets and lambda: {diff} '
                         f'(lengths {len(got)} / {len(want)})')
    return got


def stage_train(round_, seed, lam_arg):
    """GPU: one run (round 1 or 2, seed, lambda) = the core's job of the chain L<lam>: training with the checked command
    (early stopping on the validation energy, as in the fate pipeline), then the export of the selected checkpoint."""
    lam = resolve_lam(seed, lam_arg)
    m = chain(lam_tag(lam))
    m.gpu_checks()
    bound()
    arm = f'D1-r{round_}'
    run_dir, out_dir = m.RUNS / arm / f'seed{seed}', m.EXPORTS / f'{arm}-s{seed}'
    if int(os.environ.get('SLURM_RESTART_COUNT') or 0) and (run_dir / 'results.json').exists() \
            and (out_dir / 'summary.json').exists():
        log(f'requeued attempt: {run_dir} and {out_dir} are complete')
        return
    requeue_clear([run_dir, out_dir], f'{m._chain_name}-{arm}-s{seed}')
    if not m.table_path('D1', round_, seed).with_suffix('.json').exists():
        raise SystemExit(f'the targets of round {round_} seed {seed} do not exist')
    check_recipe(m, round_, seed, lam)
    m.job(arm, seed)


# ------------------------------------------------------------------------------------------------ lambda (CPU)


def fit_chain(m, threads):
    """The core's fit (S_fit against the run's own targets' criterion conditionals on the 1,024 validation criterion
    sources, S_wot, S_pop) for every export of the chain; the WOT criterion and the round-1 criteria are links (as the
    fate pipeline's stage_lam_fit does)."""
    r1t = chain('r1t')
    m.OUT.mkdir(parents=True, exist_ok=True)
    m.CRITERIA.mkdir(parents=True, exist_ok=True)
    links = {m.OUT / 'criterion-wot.npz': FATE / 'W' / 'out' / 'criterion-wot.npz'}
    for p_ in sorted(r1t.CRITERIA.glob('D1-r1-s*.npz')):
        links[m.CRITERIA / p_.name] = p_
    for dst, src in links.items():
        guard(dst.parent / '_')                       # the link lives under ROOT (its target is read only elsewhere)
        if not dst.exists():
            dst.symlink_to(src)
    with m.limit_threads(threads):
        m.fit(threads)
    return read_json(m.OUT / 'fit.json')['runs']


def lam_rule(table, thr):
    """Lambda selection: among the grid points whose round 2 passes the gate (S_pop <= thr), the smallest S_fit (ties
    within TIE_FIT: the smaller lambda); none passing: lambda = 1."""
    passing = [v for v in LAM_GRID if table[f'{v:g}']['round2']['S_pop'] <= thr]
    if not passing:
        return 1.0, passing
    best = min(table[f'{v:g}']['round2']['S_fit'] for v in passing)
    return min(v for v in passing if table[f'{v:g}']['round2']['S_fit'] <= best + TIE_FIT), passing


def round0_gate():
    """Round 0's S_pop of the three seeds (the selected validation energy in each run's record, which the export's
    summary and the fate pipeline's fit.json copy) and the gate; both must equal the main-chain record's."""
    le = [read_json(FATE / 'W' / 'runs' / 'L-e' / f'seed{s_}' / 'results.json')['best_validation']['best_validation_metric']
          for s_ in SEEDS]
    thr = le[0] + GATE_SD * float(np.std(le, ddof=1))
    ref = read_json(MAIN_LAM_CHOICE)
    if abs(thr - ref['gate']) > 1e-15 or le != ref['round0_S_pop']:
        raise SystemExit(f'the round-0 gate {thr} differs from the published gate ({ref["gate"]}, {MAIN_LAM_CHOICE})')
    return le, thr


def stage_lam(threads):
    """CPU, once: the lambda selection rule (lam_rule) on seed 0's round 2 of the three lambda chains
    -> select/lam-choice.json.  Reads no label and no test clone."""
    plan = bound()
    target = ROOT / 'select' / 'lam-choice.json'
    if target.exists():
        if int(os.environ.get('SLURM_RESTART_COUNT') or 0):
            log(f'requeued attempt: {target} exists')
            return
        raise SystemExit(f'{target} exists')
    for v in LAM_GRID:
        lab = chain(lam_tag(v)).LABELS
        if lab.exists() and any(lab.glob('*.npz')):
            raise SystemExit(f'labels of {lam_tag(v)} exist before the choice')
    le, thr = round0_gate()
    table = {}
    for v in LAM_GRID:
        fr = fit_chain(chain(lam_tag(v)), threads)
        r2, r1 = fr['D1-r2-s0'], fr.get('D1-r1-s0', {})
        table[f'{v:g}'] = {'round2': {'S_fit': r2['S_fit']['mean'], 'S_fit_per_day': r2['S_fit']['per_day'], 'S_pop': r2['S_pop'],
                                      'selected_update': r2.get('selected_update'), 'S_wot': r2.get('S_wot', {}).get('mean'),
                                      'passes_gate': bool(r2['S_pop'] <= thr)},
                           'round1': {'S_fit': (r1.get('S_fit') or {}).get('mean'), 'S_pop': r1.get('S_pop'),
                                      'selected_update': r1.get('selected_update')}}
    chosen, passing = lam_rule(table, thr)
    write_json(target, {'utc': now(), 'rule': lam_rule.__doc__, 'round0_S_pop': le, 'gate': thr, 'table': table,
                        'passing': passing, 'chosen_lambda': chosen, 'plan_sha256': plan['files'][0]['sha256'],
                        'runtime': runtime()}, exist_ok=False)
    log(f'lambda choice: {chosen}; gate {thr:.5f}; {json.dumps(clean(table))[:600]}')


# ------------------------------------------------------------------------------------------------ score (CPU, once)


def classify_star(m, threads):
    """Labels of the chain's exports with the fate pipeline's classifier (the reference atlas without the technical-duplicate
    partner cells), as its stage_classify does; the pipeline's classifier gate (out/gt-clf.json) must have passed."""
    d = FD()
    if not read_json(FATE / 'out' / 'gt-clf.json')['pass']:
        raise SystemExit('the classifier gate of the fate pipeline did not pass')
    base = m.Classifier
    m.Classifier = d.dedup_classifier(m)
    try:
        m.classify(threads)
    finally:
        m.Classifier = base
    for p_ in sorted(m.LABELS.glob('*.json')):
        rec = read_json(p_)
        if rec.get('classifier', {}).get('amendment_1') is None:
            rec['classifier'].update(atlas='atlas_main without the partner cells (84,219), amendment 1', amendment_1=True)
            write_json(p_, rec)


def labelled(mm, arm, seed):
    p_ = mm.LABELS / f'{arm}-s{seed}.npz'
    if sha(p_) != read_json(p_.with_suffix('.json'))['labels_sha256']:
        raise SystemExit(f'{p_} changed')
    return mm.row_arrays(arm, seed)


def score_rows_all(m, threads, stand_in=False):
    """The rows and the pre-registered comparisons with the fate pipeline's scorer (score_rows with its calibration
    units).  stand_in (smoke only): the new rounds are replaced by the existing lambda-3 rows, so nothing new is read."""
    d = FD()
    main, l3 = d.CH('s2xeX'), d.LAM('L3')
    rows = {'L-e': [(s_, labelled(main, 'L-e', s_)) for s_ in SEEDS],
            'D1-r2-L3': [(s_, labelled(l3, 'D1-r2', s_)) for s_ in SEEDS],
            'WOT': [(None, main.fixed_arrays('WOT'))]}
    src = l3 if stand_in else m
    rows['CF-r1'] = [(s_, labelled(src, 'D1-r1', s_)) for s_ in SEEDS]
    rows['CF-r2'] = [(s_, labelled(src, 'D1-r2', s_)) for s_ in SEEDS]
    sc = d.SC()
    with sc.ro().limit_threads(threads):
        cal = sc.CalEval(d.pool_masks()['partner'])
        res = sc.score_rows(rows, PAIRS, cal=cal)
    # score check (described): the existing rows and contrasts against the fate pipeline's score.json
    ref = read_json(FATE / 'score' / 'score.json')
    gt = {}
    for day in ('day6', 'day4'):
        for name in ('L-e', 'D1-r2-L3', 'WOT'):
            a, b = res['endpoints'][day]['rows'][name]['calibrated_ig'], ref['endpoints'][day]['rows'][name]['calibrated_ig']
            gt[f'{name}|{day}'] = max(abs(a['estimate'] - b['estimate']), *(abs(x - y) for x, y in zip(a['ci95'], b['ci95'])))
        if stand_in:                     # with the stand-in, the new round-2 contrasts equal the pipeline's contrasts
            for y in ('L-e', 'WOT'):
                a = ref['endpoints'][day]['comparisons'][f'D1-r2-L3 - {y}']['calibrated_ig']
                b = res['endpoints'][day]['comparisons'][f'CF-r2 - {y}']['calibrated_ig']
                gt[f'CF-r2 (stand-in) - {y}|{day}'] = max(abs(a['difference'] - b['difference']),
                                                          *(abs(u - v) for u, v in zip(a['ci95'], b['ci95'])))
    res['gt_score_off'] = {'max_abs_diff': gt, 'equal': all(v == 0.0 for v in gt.values()),
                           'reference': str(FATE / 'score' / 'score.json')}
    return res


def wording(c):
    """Reading of a paired difference: an interval that excludes 0 reads as better / worse; otherwise the difference and
    its one-sided p value in the observed direction are given."""
    lo, hi = c['ci95']
    if lo > 0:
        return 'better'
    if hi < 0:
        return 'worse'
    return f'{"higher" if c["difference"] > 0 else "lower"} by {abs(c["difference"]):.3f}, one-sided p = {c["p_one_sided_observed"]:.2g}'


def readings(res):
    out = {}
    for day, e in res['endpoints'].items():
        out[day] = {'rows': {}, 'comparisons': {}}
        for name in ROW_NAMES:
            r = e['rows'][name]['calibrated_ig']
            lo, hi = r['ci95']
            out[day]['rows'][name] = {'label': ROW_NAMES[name], 'estimate': r['estimate'], 'ci95': [lo, hi],
                                      'half_width': (hi - lo) / 2, 'per_seed': e['rows'][name].get('per_seed_ig')}
        for x, y in PAIRS:
            c = dict(e['comparisons'][f'{x} - {y}']['calibrated_ig'])
            pg = c['p_one_sided_greater']
            c['p_one_sided_observed'] = pg if c['difference'] > 0 else 1.0 - pg
            c['wording'] = wording(c)
            out[day]['comparisons'][f'{x} - {y}'] = c
    return out


def stage_score(threads):
    """CPU, once, after every selection of the chain is written: labels of the lambda* runs, then the pre-registered
    readings on the test clones (days 6 and 4) -> score/score.json (refuses to run twice) and score/results.md."""
    plan = bound()
    target = ROOT / 'score' / 'score.json'
    if target.exists():
        raise SystemExit(f'{target} exists (the test clones are read once)')
    lam = lam_star()
    m = chain(lam_tag(lam))
    selections = {}
    for r in (1, 2):
        for s_ in SEEDS:
            run_dir, ex = m.RUNS / f'D1-r{r}' / f'seed{s_}', m.EXPORTS / f'D1-r{r}-s{s_}'
            if not ((run_dir / 'results.json').exists() and (ex / 'summary.json').exists()):
                raise SystemExit(f'round {r} seed {s_} at lambda {lam:g} has not finished')
            bv = read_json(run_dir / 'results.json').get('best_validation') or {}
            selections[f'D1-r{r}-s{s_}'] = {'selected_update': bv.get('epoch'), 'S_pop': bv.get('best_validation_metric'),
                                            'checkpoint_sha256': read_json(ex / 'summary.json')['checkpoint_sha256']}
    classify_star(m, threads)
    res = score_rows_all(m, threads)
    res.update(readings=readings(res), lambda_choice=read_json(ROOT / 'select' / 'lam-choice.json'), selections=selections,
               plan_binding=plan, utc=now(), runtime=runtime(), rows=ROW_NAMES, pairs=PAIRS)
    write_json(target, res, exist_ok=False)
    log(f'score written: {target}')
    stage_report()


def stage_report():
    s = read_json(ROOT / 'score' / 'score.json')
    lines = ['# Self-coupling rounds, cost in cell-cycle-regressed coordinates, LARRY: test readings (written by the report stage)',
             '', f'λ* = {s["lambda_choice"]["chosen_lambda"]:g}; score check (existing rows against the fate pipeline score.json): '
             f'{"identical" if s["gt_score_off"]["equal"] else s["gt_score_off"]["max_abs_diff"]}', '']
    for day in ('day6', 'day4'):
        r = s['readings'][day]
        e = s['endpoints'][day]
        lines += [f'## {day} ({e["n_clones"]} test clones, {e["n_sources"]} test sources)', '',
                  '| row | calibrated IG (± half width of the 95% interval) | seed 0 / 1 / 2 |', '|---|---|---|']
        for name, v in r['rows'].items():
            ps = v['per_seed'] or {}
            lines.append(f'| {v["label"]} | {v["estimate"]:+.3f} (±{v["half_width"]:.3f}) | '
                         + ' / '.join(f'{ps[k]:+.3f}' for k in sorted(ps)) + ' |')
        lines += ['', '| comparison | difference [95% interval] | one-sided p (observed direction) | per seed | reading |',
                  '|---|---|---|---|---|']
        for k, c in r['comparisons'].items():
            lines.append(f'| {k} | {c["difference"]:+.3f} [{c["ci95"][0]:+.3f}, {c["ci95"][1]:+.3f}] | {c["p_one_sided_observed"]:.2g} | '
                         + ' / '.join(f'{x:+.3f}' for x in c.get('per_seed', [])) + f' | {c["wording"]} |')
        lines.append('')
    path = guard(ROOT / 'score' / 'results.md')
    path.write_text('\n'.join(lines) + '\n')
    log(f'report written: {path}')


# ------------------------------------------------------------------------------------------------ smoke (CPU)


def stage_smoke(threads, parts):
    """CPU smoke: chains and paths, the map, all 18 commands, the projection copy against tables_stage's
    own smoke (identity coordinates, same CPU predictions), the regressed projection, two training updates on the
    smoke targets, the lambda gate, and the scorer with stand-in rows (existing lambda-3 rows; nothing new is read)."""
    import torch
    torch.set_num_threads(threads)
    out = {'utc': now(), 'runtime': runtime()}
    sm = ROOT / 'smoke'
    if 'paths' in parts:
        r1t = chain('r1t')
        out['paths'] = {'r1t_table_s0': str(r1t.table_path('D1', 1, 0)), 'r1t_source_s0': str(r1t.source_run(1, 0))}
        for v in LAM_GRID:
            m = chain(lam_tag(v))
            out['paths'][lam_tag(v)] = {'r1_table': str(m.table_path('D1', 1, 0)), 'r2_table': str(m.table_path('D1', 2, 0)),
                                        'r2_source': str(m.source_run(2, 0)), 'lambda': m.LAMBDA, 'runs': str(m.RUNS)}
        Mp = the_map()
        out['map'] = map_record(Mp)
        probe = read_json(paths.work('cycle_regressed_cost', 'out', 'probe.json'))
        out['map']['w_dot_b_equals_cyclecost_probe'] = abs(out['map']['w_dot_b'] - probe['w_dot_b']) < 1e-12
        out['recipe'] = {}
        for v in LAM_GRID:
            m = chain(lam_tag(v))
            for r in (1, 2):
                for s_ in SEEDS:
                    argv = check_recipe(m, r, s_, v)
                    out['recipe'][f'{lam_tag(v)}|r{r}|s{s_}'] = shlex.join(argv)
        out['round0_gate'] = round0_gate()
        thr = out['round0_gate'][1]

        def tbl(fits, pops):
            return {f'{v:g}': {'round2': {'S_fit': f, 'S_pop': p}} for v, f, p in zip(LAM_GRID, fits, pops)}
        out['lam_rule_checks'] = {                       # expected: 3.0 (the fate pipeline's choice), 1.0, 1.0
            's2xe_fate_values': lam_rule(tbl((0.959, 0.584, 0.482), (0.0201, 0.0121, 0.0106)), thr),
            'none_pass': lam_rule(tbl((0.9, 0.5, 0.4), (1.0, 1.0, 1.0)), thr),
            'tie_smaller': lam_rule(tbl((0.5, 0.40005, 0.4), (0.0, 0.0, 0.0)), thr)}
        if [c[0] for c in out['lam_rule_checks'].values()] != [3.0, 1.0, 1.0]:
            raise SystemExit(f'lambda rule checks failed: {out["lam_rule_checks"]}')
        log(f'paths, map, 18 commands, lambda rule: {json.dumps(clean(out["lam_rule_checks"]))}')
    if 'tables' in parts:
        device = torch.device('cpu')
        r1t = chain('r1t')
        before = set((ROOT / 'scratch').glob('smoke-tables-*'))
        r1t.tables_stage(1, 0, smoke=True, source=r1t.source_run(1, 0))       # the core's own code path (both designs)
        new = sorted(set((ROOT / 'scratch').glob('smoke-tables-*')) - before)
        orig = new[-1] / 'D1-r1-s0.npz'
        P = prepare(r1t, smoke=True)
        pred, build = predictions(r1t, P, r1t.source_run(1, 0), 1, 0, device)
        tf = transforms(device)
        res = {}
        with torch.no_grad():
            outA, _, _, infoA, _ = project(r1t, P, pred, device, tf['identity'])
            outB, _, _, infoB, _ = project(r1t, P, pred, device, tf['regressed'])
        with np.load(orig) as z:
            res['copy_vs_tables_stage_max_abs_float32'] = {
                key: max_abs(np.asarray(o.cpu().numpy(), dtype=np.float32), z[f'{key}__conditional'])
                for key, o in (('2_4', outA['24']), ('2_6', outA['26']), ('4_6', outA['46']))}
        res['regressed_rows'] = {key: {'finite': bool(torch.isfinite(o).all()), 'row_sum_max_dev': float((o.sum(1) - 1).abs().max()),
                                       'max_abs_vs_identity': float((o - outA[key]).abs().max())} for key, o in outB.items()}
        res['medians'] = {'identity': infoA['medians'], 'regressed': infoB['medians']}
        res['original_smoke_table'] = str(orig)
        res['prediction_seeds'] = build['prediction_seeds']
        out['tables'] = res
        log(f'tables smoke: {json.dumps(clean(res))[:800]}')
        if max(res['copy_vs_tables_stage_max_abs_float32'].values()) != 0.0:
            raise SystemExit('the projection copy differs from tables_stage on the smoke subset')
    if 'train' in parts:
        m = chain('L3')
        before = set((ROOT / 'scratch').glob('smoke-table-*'))
        m.smoke_table()
        table = sorted(set((ROOT / 'scratch').glob('smoke-table-*')) - before)[-1] / 'uniform.npz'
        m.smoke('D1-r1', table)
        out['train'] = {'table': str(table), 'smoke_runs': sorted(str(p) for p in (ROOT / 'scratch').glob('smoke-D1-r1-*'))}
    if 'lamfit' in parts:                # fit check: fit and labels of an existing export (pipeline lambda 3, round 2, seed 0)
        m = chain('gtfit')
        m.bound = m.addendum_bound = lambda: {}      # smoke chain only (runs before the plan is bound)
        src_ex = FATE / 'W' / 'lam' / 'L3' / 'exports' / 'D1-r2-s0'
        m.EXPORTS.mkdir(parents=True, exist_ok=True)
        m.CRITERIA.mkdir(parents=True, exist_ok=True)
        for dst, src in ((m.EXPORTS / 'D1-r2-s0', src_ex),
                         (m.CRITERIA / 'D1-r2-s0.npz', FATE / 'W' / 'lam' / 'L3' / 'out' / 'criteria' / 'D1-r2-s0.npz')):
            if not dst.exists():
                guard(dst.parent / '_')
                dst.symlink_to(src)
        mine = fit_chain(m, threads)['D1-r2-s0']
        ref = read_json(FATE / 'W' / 'lam' / 'L3' / 'out' / 'fit.json')['runs']['D1-r2-s0']
        classify_star(m, threads)
        with np.load(m.LABELS / 'D1-r2-s0.npz') as a, np.load(FATE / 'W' / 'lam' / 'L3' / 'labels' / 'D1-r2-s0.npz') as b:
            lab_equal = {k: bool(np.array_equal(a[k], b[k])) for k in b.files}
        out['lamfit'] = {'S_fit': [mine['S_fit']['mean'], ref['S_fit']['mean']], 'S_pop': [mine['S_pop'], ref['S_pop']],
                         'S_wot': [mine['S_wot']['mean'], ref['S_wot']['mean']], 'labels_equal': lab_equal}
        log(f'lamfit smoke: {json.dumps(clean(out["lamfit"]))}')
        if mine['S_fit']['mean'] != ref['S_fit']['mean'] or mine['S_pop'] != ref['S_pop'] or not all(lab_equal.values()):
            raise SystemExit('the fit check failed')
    if 'score' in parts:
        res = score_rows_all(None, threads, stand_in=True)
        out['score_gt_score_off'] = res['gt_score_off']
        out['score_readings_keys'] = {day: list(r['comparisons']) for day, r in readings(res).items()}
        log(f'score smoke (stand-in rows): {json.dumps(clean(res["gt_score_off"]))}')
        if not res['gt_score_off']['equal']:
            raise SystemExit('the score check failed')
    write_json(sm / f'smoke-{"-".join(parts)}.json', out)
    log(f'smoke {parts} passed')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['tables', 'train', 'lam', 'score', 'report', 'smoke'])
    ap.add_argument('--round', type=int, choices=(1, 2))
    ap.add_argument('--seed', type=int, choices=SEEDS)
    ap.add_argument('--lam')
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--parts', default='paths,tables,train,score')
    args = ap.parse_args()
    if args.threads > 8:
        raise SystemExit('at most 8 threads')
    if args.stage == 'tables':
        stage_tables(args.round, args.seed, args.lam)
    elif args.stage == 'train':
        stage_train(args.round, args.seed, args.lam)
    elif args.stage == 'lam':
        stage_lam(args.threads)
    elif args.stage == 'score':
        stage_score(args.threads)
    elif args.stage == 'report':
        stage_report()
    elif args.stage == 'smoke':
        stage_smoke(args.threads, args.parts.split(','))


if __name__ == '__main__':
    main()
