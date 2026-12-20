#!/usr/bin/env python3
"""Ablations and the pretrained-start chain on the main LARRY chain (projection cost in cell-cycle-regressed coordinates).

The main LARRY in vitro chain is the chain of rounds_larry (projection cost in cell-cycle-regressed coordinates,
lambda = 1).  This driver retrains what rests on its rounds 1 and 2 with that projection and reads each new row's test
clones once:
  ablations of round 1 (permuted table, nearest-cell attachment, deterministic landscape, potential only, Sinkhorn
  divergence, no day 4, rebuilt encoder), round 2 trained on the permuted round-2 table, and the pretrained-start chain
  (rounds 1 and 2 from its stored round 0 with the new projection).

Every other setting is the per-cell fate pipeline's (experiments.fate.pipeline): the commands are the pipeline's executed
commands of the same arm and seed with only --output-dir, --psrc-targets and --lambda-psrc (now 1) changed; the tables are
copies of the self-coupling core's tables_stage / tables_direct_stage with the cost coordinates replaced by the map of
cycle_regressed_cost (T(x) = x - a - (w.x + c) b; for the rebuilt encoder the same map refitted in its space).  The fate
pipeline's and the main chain's files are read only; every write lies under ROOT.

Chains (the self-coupling core bound through the fate pipeline's CH):
  main  the training view of the shared space, ROOT/W/main: the permuted-table, deterministic-landscape, Sinkhorn and
        potential-only arms on the main chain's round-1 tables; the nearest-cell arm on its own tables (from the main
        chain's stored round-0 samples); round 2 on the main chain's permuted round-2 tables
  26    the view without day 4, ROOT/W26: direct 2 -> 6 tables from the fate pipeline's round 0 of that view, then round 1
  s1    the rebuilt (count VAE) encoder's view, ROOT/W1: round-1 tables from the fate pipeline's round 0 in that space (map
        refitted there), then round 1
  pt    the training view, ROOT/W/pt: round-1 tables from the fate pipeline's pretrained-start round 0, round 1
        (pretrained initialization), round-2 tables, round 2

Stages (python -m experiments.self_coupling.ablations <stage>): tables --kind K --seed S (GPU), train --kind K --seed S
(GPU), score --group fig4c|pretrain|q2 (CPU, once per group, after its runs), summary --group G, smoke (CPU, before the
plan is bound).  The kinds are the keys of TABLE_KEYS and TRAIN_KEYS; a train job needs its table job first (NCA after
T2D, R26 after T26, RS1 after T1S1, PT1 after TPT1, TPT2 after PT1, PT2 after TPT2); PERM, DET, SINK, NOCURL and Q2 use the
main chain's tables.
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
from experiments.self_coupling.rounds_shared import clean

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get('CFMAIN_ROOT', str(paths.work('self_coupling_ablations'))))
CF = paths.work('self_coupling_rounds')                  # the main chain (rounds_larry; read only)
MODULES = paths.repo('experiments')                      # the experiment modules (recorded in every output)
PLAN_DIR = Path(os.environ['CW_PLAN_DIR']) / 'ablations' if os.environ.get('CW_PLAN_DIR') else None
JOB_PREFIX = 'c1110-cfm-'                                 # job-name prefix the chain modules use for their runs
SEEDS = (0, 1, 2)
LAMBDA = 1.0
SAMPLE_GATE = 1e-9
CAP_TOTAL = 4                                             # GPU cap recorded in the plan (checked with the plan only)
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
    print(f'[self-coupling ablations {time.strftime("%H:%M:%S")}] {msg}', flush=True)


def guard(path):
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
            'slurm_job_name': os.environ.get('SLURM_JOB_NAME'), 'slurm_restart': os.environ.get('SLURM_RESTART_COUNT'),
            'modules_head': git_head(MODULES), 'script_sha256': sha(Path(__file__).resolve()),
            'cyclecost_sha256': sha(HERE / 'cycle_regressed_cost.py'), 'threads': os.environ.get('OMP_NUM_THREADS')}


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
    if (c['lambda'], c['sample_gate_max_abs'], c['gpu_cap_chreode']) != (LAMBDA, SAMPLE_GATE, CAP_TOTAL):
        raise SystemExit('the constants in the plan differ from this module')
    return rec


# ------------------------------------------------------------------------------------------------ chains


PT_ARMS = {'PT-r1': ('D1', 1, False), 'PT-r2': ('D1', 2, False)}
SPACE_OF = {'main': 's2xeX', 'pt': 's2xeX', '26': 's2xeX26', 's1': 's1xeX'}


def chain(name):
    """The self-coupling core bound to this study's root for the chain name (see the module docstring), lambda 1."""
    if name in _M:
        return _M[name]
    d = FD()
    sroot = {'main': ROOT / 'W' / 'main', 'pt': ROOT / 'W' / 'pt', '26': ROOT / 'W26', 's1': ROOT / 'W1'}[name]
    m = d.CH(SPACE_OF[name], sroot=sroot)
    m.ROOT = ROOT
    m.JOB_PREFIX = JOB_PREFIX
    m.bound = m.addendum_bound = bound
    m.LAMBDA = LAMBDA
    base_tp = m.table_path
    if name == 'main':
        def tp(design, round_, seed):
            if (design, round_) == ('D1', 1):
                return CF / 'W' / 'r1t' / 'tables' / f'D1-r1-s{seed}.npz'
            if (design, round_) == ('D1', 2):
                return CF / 'W' / 'L1' / 'tables' / f'D1-r2-s{seed}.npz'
            return base_tp(design, round_, seed)
        m.table_path = tp
        m.source_run = lambda round_, seed: FATE / 'W' / 'runs' / 'L-e' / f'seed{seed}'       # noqa: E731
    elif name == '26':
        m.source_run = lambda round_, seed: FATE / 'W26' / 'runs' / 'L-e' / f'seed{seed}'     # noqa: E731
    elif name == 's1':
        m.source_run = lambda round_, seed: FATE / 'W1' / 'runs' / 'L-e' / f'seed{seed}'      # noqa: E731
    elif name == 'pt':
        rec = d.pt_record('PT')
        m.ARMS.update(PT_ARMS)
        base_init = m.init_checkpoint
        m.init_checkpoint = lambda arm, seed: Path(rec['checkpoint']) if arm in PT_ARMS else base_init(arm, seed)  # noqa: E731
        m.source_run = lambda round_, seed: (FATE / 'W' / 'pt' / 'PT' / 'runs' / 'PT-r0' / f'seed{seed}' if round_ == 1  # noqa: E731
                                             else m.RUNS / 'PT-r1' / f'seed{seed}')
    m._chain_name = name
    _M[name] = m
    return m


def requeue_clear(paths, tag):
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


# ------------------------------------------------------------------------------------------------ maps


def fit_map_generic(X, s, tr):
    """cycle_regressed_cost.fit_map's least squares on given coordinates, score and training mask."""
    X = np.asarray(X, dtype=np.float64)
    A = np.stack([np.ones(int(tr.sum())), s[tr]], 1)
    coef, *_ = np.linalg.lstsq(A, X[tr], rcond=None)
    B = np.concatenate([X[tr], np.ones((int(tr.sum()), 1))], 1)
    sol, *_ = np.linalg.lstsq(B, s[tr], rcond=None)
    return SimpleNamespace(s=s, X=X, tr=tr, a=coef[0], b=coef[1], w=sol[:-1], c=float(sol[-1]))


def the_map(name):
    """Chains main, pt and 26: cycle_regressed_cost.fit_map(setup()) (the main chain's map: shared-space coordinates,
    training cells of its training view); chain s1: the same least squares in the rebuilt encoder's coordinates over the
    training cells of its view (the map refitted in that space)."""
    key = 'map-s1' if name == 's1' else 'map-s2xe'
    if key not in _M:
        if name == 's1':
            m = chain('s1')
            c = CC()
            s = c.cycle_score()
            X = m.rep_array()
            if len(s) != len(X):
                raise SystemExit('cycle score rows differ from the rebuilt-encoder coordinates')
            meta = m.metadata()
            tr = (meta['split'].astype(str).to_numpy() == 'train') & m.pool_keep(len(X))
            _M[key] = fit_map_generic(X, s, tr)
        else:
            c = CC()
            _M[key] = c.fit_map(c.setup())
    return _M[key]


def map_record(Mp):
    h = lambda a: hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()      # noqa: E731
    hat = Mp.X @ Mp.w + Mp.c
    tr = Mp.tr
    r2 = float(1 - ((Mp.s[tr] - hat[tr]) ** 2).sum() / ((Mp.s[tr] - Mp.s[tr].mean()) ** 2).sum())
    return {'a_sha256': h(Mp.a), 'b_sha256': h(Mp.b), 'w_sha256': h(Mp.w), 'c': float(Mp.c), 'w_dot_b': float(Mp.w @ Mp.b),
            'b_norm': float(np.linalg.norm(Mp.b)), 'n_train': int(tr.sum()), 'r2_train': r2}


def transforms(name, device):
    import torch
    Mp = the_map(name)
    T = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float64)).to(device)      # noqa: E731
    a, b, w = T(Mp.a), T(Mp.b), T(Mp.w)
    linear = lambda x: x - a - (x @ w + Mp.c)[:, None] * b                                   # noqa: E731
    return {'identity': lambda x: x, 'regressed': linear}


# ------------------------------------------------------------------------------------------------ table code (copies)


def prepare(m, smoke=False):
    """The core's tables_stage objects before its predictions (same calls and draws; smoke: its subsets)."""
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
    d4 = np.sort(np.random.default_rng(m.WOT_DRAW_SEEDS[0]).choice(pool4, m.WOT_DRAWS, replace=False)) if len(pool4) else pool4
    d6 = np.sort(np.random.default_rng(m.WOT_DRAW_SEEDS[1]).choice(pool6, m.WOT_DRAWS, replace=False))
    val2, test2 = vctx.test_rows, ctx.test_rows
    k = m.K_TABLE
    if smoke:
        src2, test2, val2, k = src2[:40], test2[:50], val2[:50], 4
        if len(pool4):
            d4s = d4[:300]
            pool4 = np.unique(np.concatenate([d4s, pool4[:60]]))
            d4 = d4s
        d6 = d6[:300]
    pos_d4 = np.searchsorted(pool4, d4)
    if len(pool4) and not np.array_equal(pool4[pos_d4], d4):
        raise SystemExit('the day-4 draws are not training day-4 cells')
    return SimpleNamespace(params=diag.PARAMETERS['wot'], g=ctx.growth(), coarse=ctx.coarse, Xr=m.rep_array(), meta=meta,
                           src2=src2, pool4=pool4, d4=d4, d6=d6, pos_d4=pos_d4, val2=val2, test2=test2, vctx=vctx, ctx=ctx,
                           rows_c=m.crit_rows(meta), k=k, smoke=smoke)


def predictions(m, P, run_dir, round_, seed, device):
    """tables_stage's four predict calls (seeds PRED_SEED + 1000 round + 10 seed + 1..4)."""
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
    return pred, {'source_run': str(run_dir), 'source_checkpoint': str(ckpt), 'source_checkpoint_sha256': sha(ckpt),
                  'source_best_validation': results.get('best_validation'), 'k_table': P.k,
                  'prediction_seeds': {'24': base + 1, '46': base + 2, 'val24': base + 3, 'test24': base + 4},
                  'prediction_seconds': seconds}


def project(m, P, pred, device, transform, design):
    """tables_stage's steps after the predictions for one design (D1: kernel density, unbalanced Sinkhorn, chain; D2: soft
    nearest-neighbour projection and rollout), with the cost coordinates given by transform (applied to the samples and to
    the observed later cells; the median rule in those coordinates); the tables, teacher rows and criterion conditionals."""
    import torch
    T = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float64)).to(device)      # noqa: E731
    tr = transform
    eps = float(P.params['epsilon'])
    k = P.k
    Y4, Y6 = tr(T(P.Xr[P.d4])), tr(T(P.Xr[P.d6]))
    bunif = torch.full((len(P.d4),), 1.0 / len(P.d4), dtype=torch.float64, device=device)
    info = {'medians': {}, 'steps': {}}
    K24, Q24, info['medians']['24'] = m.model_kernels(tr(T(pred['24'])), k, Y4, eps)
    K46a, Q46a, info['medians']['46_all'] = m.model_kernels(tr(T(pred['46'])), k, Y6, eps)
    s46 = tr(T(pred['46'])).reshape(len(P.pool4), k, -1)[torch.from_numpy(P.pos_d4).to(device)].reshape(-1, Y6.shape[1])
    K46c, Q46c, info['medians']['46_chain'] = m.model_kernels(s46, k, Y6, eps)
    del s46
    if design == 'D1':
        del Q24, Q46a, Q46c
        pi24, info['steps']['D1_24'] = m.sinkhorn_kernel(m.growth_masses(P.g, P.src2, device), bunif, K24, P.params)
        c24 = m.rownorm(pi24)
        del pi24, K24
        chain_, info['steps']['D1_46_chain'] = m.sinkhorn_kernel(m.growth_masses(P.g, P.d4, device), bunif, K46c, P.params)
        c26 = m.rownorm(c24 @ chain_)
        del K46c
        pi46a, info['steps']['D1_46_all'] = m.sinkhorn_kernel(m.growth_masses(P.g, P.pool4, device), bunif, K46a, P.params)
        c46 = m.rownorm(pi46a)
        del pi46a, K46a
    else:
        del K24, K46a, K46c
        chain_ = Q46c.exp()
        c24 = Q24.exp()
        c26 = c24 @ chain_
        c46 = Q46a.exp()
        del Q24, Q46a, Q46c
    teacher, crit = {}, {}
    for kind, rows_, key, c_ in (('val', P.val2, 'val24', P.vctx), ('test', P.test2, 'test24', P.ctx)):
        Kx, Qx, info['medians'][f'{kind}_24'] = m.model_kernels(tr(T(pred[key])), k, Y4, eps)
        if design == 'D1':
            pi, info['steps'][f'D1_{kind}_24'] = m.sinkhorn_kernel(m.growth_masses(P.g, rows_, device), bunif, Kx, P.params)
            c24x = m.rownorm(pi)
            del pi
            c26x = m.rownorm(c24x @ chain_)
        else:
            c24x = Qx.exp()
            c26x = c24x @ chain_
        del Kx, Qx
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
    del chain_
    return {'24': c24, '26': c26, '46': c46}, teacher, crit, info


def write_round(m, P, design, round_, seed, out, teacher, crit, build, device):
    import torch
    from cellworldmodel.training.source_ot import TARGETS_SCHEMA, conditional_self_term, transition_key
    path = guard(m.table_path(design, round_, seed))
    stats = {name: m.conditional_stats(out[key], P.coarse[tg]) for name, key, tg in
             (('2_4', '24', P.d4), ('2_6', '26', P.d6), ('4_6', '46', P.d6))}
    tables = {transition_key(2.0, 4.0): (P.src2, P.d4, out['24'].cpu().numpy()),
              transition_key(2.0, 6.0): (P.src2, P.d6, out['26'].cpu().numpy()),
              transition_key(4.0, 6.0): (P.pool4, P.d6, out['46'].cpu().numpy())}
    digest_ = m.write_table(path, tables, TARGETS_SCHEMA, extra={'design': design, 'round': round_, 'seed': seed, 'build': build,
                                                                   'conditional_stats': stats, 'study': 'cfmain-v1'})
    del tables
    stem = f'{design}-r{round_}-s{seed}'
    tp, cp = guard(m.TEACHERS / f'{stem}.npz'), guard(m.CRITERIA / f'{stem}.npz')
    tp.parent.mkdir(parents=True, exist_ok=True)
    cp.parent.mkdir(parents=True, exist_ok=True)
    np.savez(tp, **teacher)
    sd = m.train_std()[1]
    arrays = {'crit_rows': P.rows_c, 'targets_t4': P.d4, 'targets_t6': P.d6}
    for tag, tg in (('t4', P.d4), ('t6', P.d6)):
        cond = crit[f'cond_{tag}']
        arrays[f'cond_{tag}'] = cond
        arrays[f'self_{tag}'] = conditional_self_term(torch.from_numpy(m.rep_array()[tg]).to(device), torch.from_numpy(cond).to(device),
                                                      torch.from_numpy(sd.reshape(-1)).to(device)).cpu().numpy()
        arrays[f'composition_{tag}'] = cond @ m.P2.onehot6(P.coarse[tg])
    np.savez(cp, **arrays)
    write_json(tp.with_suffix('.json'), {'utc': now(), 'table_sha256': digest_, 'teacher_sha256': sha(tp), 'criterion_sha256': sha(cp),
                                         'environment': m.env(), 'runtime': runtime()})
    log(f'{stem} ({m._chain_name}): {path} ({digest_[:12]}); stats 2_6 {json.dumps(clean(stats["2_6"]))[:160]}')
    return digest_


def direct_prepare(m, smoke=False):
    """tables_direct_stage's objects (the view without day 4)."""
    mods = m.M()
    diag, ef = mods['diag'], mods['ef']
    ctx = diag.Context()
    evs = ef.load_evalsets()[0]
    vctx = ef.val_context(ctx, evs)
    meta = m.metadata()
    t = meta['time'].astype(float).to_numpy()
    split = meta['split'].astype(str).to_numpy()
    keep = m.pool_keep(len(t))
    pool6 = np.where(np.isclose(t, 6.0) & (split == 'train') & keep)[0]
    src2 = np.where(np.isclose(t, m.SOURCE_TIME) & (split == 'train') & keep)[0]
    d6 = np.sort(np.random.default_rng(m.WOT_DRAW_SEEDS[1]).choice(pool6, m.WOT_DRAWS, replace=False))
    k = m.K_TABLE
    test_rows, val_rows = ctx.test_rows, vctx.test_rows
    if smoke:
        src2, d6, test_rows, val_rows, k = src2[:40], d6[:300], test_rows[:30], val_rows[:30], 4
    return SimpleNamespace(params=diag.PARAMETERS['wot'], g=ctx.growth(), coarse=ctx.coarse, Xr=m.rep_array(), meta=meta,
                           src2=src2, d6=d6, val2=val_rows, test2=test_rows, vctx=vctx, ctx=ctx, rows_c=m.crit_rows(meta), k=k,
                           smoke=smoke)


def direct_predictions(m, P, run_dir, seed, device):
    from cellworldmodel.evaluation.prediction import ScaledNoiseGenerator
    ET = m.evaluator()
    ckpt = ET.selected_checkpoint(run_dir)
    model, results = ET.load_our_model(run_dir, P.Xr.shape[1], device, checkpoint_path=ckpt)
    wrapped = ScaledNoiseGenerator(model, 1.0, source_chunk=m.SOURCE_CHUNK).eval()
    base = m.PRED_SEED + 5000 + 10 * seed
    t0 = time.time()
    pred = {'26': ET.predict(wrapped, P.Xr[P.src2], 4.0, P.k, device, base + 1),
            'val26': ET.predict(wrapped, P.Xr[P.val2], 4.0, P.k, device, base + 3),
            'test26': ET.predict(wrapped, P.Xr[P.test2], 4.0, P.k, device, base + 4)}
    seconds = time.time() - t0
    for key, value in pred.items():
        if not np.isfinite(value).all():
            raise SystemExit(f'non-finite predictions {key}')
    del model, wrapped
    return pred, {'source_run': str(run_dir), 'source_checkpoint': str(ckpt), 'source_checkpoint_sha256': sha(ckpt), 'k_table': P.k,
                  'prediction_seeds': {'26': base + 1, 'val26': base + 3, 'test26': base + 4}, 'prediction_seconds': seconds,
                  'source_best_validation': results.get('best_validation')}


def direct_project(m, P, pred, device, transform):
    """tables_direct_stage's steps after the predictions (copy) with the cost coordinates given by transform."""
    import torch
    T = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float64)).to(device)      # noqa: E731
    tr = transform
    eps = float(P.params['epsilon'])
    Y6 = tr(T(P.Xr[P.d6]))
    b = torch.full((len(P.d6),), 1.0 / len(P.d6), dtype=torch.float64, device=device)

    def masses(rows):
        a = np.exp(4.0 * P.g[rows])
        return torch.from_numpy(a / a.sum()).to(device)
    info = {'medians': {}, 'steps': {}}
    logK, _, info['medians']['26'] = m.model_kernels(tr(T(pred['26'])), P.k, Y6, eps)
    pi, info['steps']['D1d_26'] = m.sinkhorn_kernel(masses(P.src2), b, logK, P.params)
    c26 = m.rownorm(pi)
    del pi, logK
    teacher, crit = {}, {}
    for kind, rows_, key, c_ in (('val', P.val2, 'val26', P.vctx), ('test', P.test2, 'test26', P.ctx)):
        lk, _, info['medians'][f'{kind}_26'] = m.model_kernels(tr(T(pred[key])), P.k, Y6, eps)
        px, info['steps'][f'D1d_{kind}_26'] = m.sinkhorn_kernel(masses(rows_), b, lk, P.params)
        cx = m.rownorm(px)
        f6 = (cx @ T(m.P2.onehot6(P.coarse[P.d6]))).cpu().numpy()
        f6 = f6 / f6.sum(1, keepdims=True)
        if not P.smoke:
            teacher[f'{kind}_t6'] = f6[c_.source_pos]
            teacher[f'{kind}_t4'] = np.full_like(teacher[f'{kind}_t6'], np.nan)
        if kind == 'val' and not P.smoke:
            pos = np.searchsorted(rows_, P.rows_c)
            crit['cond_t6'] = cx[torch.from_numpy(pos).to(device)].cpu().numpy()
        del lk, px, cx
    return c26, teacher, crit, info


def max_abs(a, b, rows=8192):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return float('inf')
    m = 0.0
    for i in range(0, a.shape[0], rows):
        x, y = a[i:i + rows].astype(np.float64), b[i:i + rows].astype(np.float64)
        both = np.isnan(x) & np.isnan(y)
        d = np.where(both, 0.0, np.abs(x - y))
        m = max(m, float(np.nanmax(d)) if d.size else 0.0)
    return m


def gate(stored_teacher, stored_table, teacher, tables32, build, keys):
    """Sample gate: the existing projection on the regenerated (or stored) samples reproduces the fate pipeline's stored
    teacher rows (max |difference| <= SAMPLE_GATE); the stored table's conditionals (float32) are compared too (described)."""
    rec = read_json(stored_teacher.with_suffix('.json'))
    if sha(stored_teacher) != rec['teacher_sha256']:
        raise SystemExit(f'{stored_teacher} changed')
    res = {'stored_teacher': str(stored_teacher), 'teacher_max_abs': {}}
    with np.load(stored_teacher) as z:
        for key in keys:
            res['teacher_max_abs'][key] = max_abs(teacher[key], z[key])
    trec = read_json(stored_table.with_suffix('.json'))
    res['stored_table'] = str(stored_table)
    seeds = trec['build'].get('prediction_seeds')
    res['prediction_seeds_equal_stored'] = (seeds == build['prediction_seeds']) if seeds is not None else 'not recorded'
    res['checkpoint_equals_stored_source'] = trec['build']['source_checkpoint_sha256'] == build['source_checkpoint_sha256']
    res['table_max_abs_float32'] = {}
    with np.load(stored_table) as z:
        for key, cond in tables32.items():
            res['table_max_abs_float32'][key] = max_abs(cond, z[f'{key}__conditional'])
    res['teacher_max_abs_all'] = max(res['teacher_max_abs'].values())
    res['pass'] = bool(res['teacher_max_abs_all'] <= SAMPLE_GATE and res['prediction_seeds_equal_stored'] in (True, 'not recorded')
                       and res['checkpoint_equals_stored_source'])
    return res


# ------------------------------------------------------------------------------------------------ tables (GPU)


TABLE_KEYS = {'T2D': ('main', 'D2', 1), 'T26': ('26', 'D1d', 1), 'T1S1': ('s1', 'D1', 1), 'TPT1': ('pt', 'D1', 1),
              'TPT2': ('pt', 'D1', 2)}


def table_files(m, design, round_, seed):
    tp = m.table_path(design, round_, seed)
    stem = f'{design}-r{round_}-s{seed}'
    return [tp, tp.with_suffix('.json'), m.TEACHERS / f'{stem}.npz', m.TEACHERS / f'{stem}.json', m.CRITERIA / f'{stem}.npz']


def stage_tables(kind, seed):
    """GPU: one table job (TABLE_KEYS); round-1 tables of a stored round 0 first pass the sample gate (exact-match check
    against the fate pipeline's stored teacher rows), then the tables with the cost in the regressed coordinates."""
    import torch
    name, design, round_ = TABLE_KEYS[kind]
    m = chain(name)
    device = m.gpu_checks()
    plan = bound()
    files = table_files(m, design, round_, seed)
    sdir = ROOT / 'samples' / name / f'{design}-r{round_}-s{seed}'
    gpath = ROOT / 'gate' / f'{kind}-s{seed}.json'
    if int(os.environ.get('SLURM_RESTART_COUNT') or 0) and files[3].exists():
        log(f'requeued attempt: {kind} seed {seed} is complete')
        if not (ROOT / 'tables-done' / f'{kind}-s{seed}.json').exists():
            write_json(ROOT / 'tables-done' / f'{kind}-s{seed}.json', {'utc': now(), 'note': 'completed by an earlier attempt'})
        return
    requeue_clear(files + [sdir, gpath], f'{kind}-s{seed}')
    for p_ in files + [gpath]:
        if Path(p_).exists():
            raise SystemExit(f'{p_} exists')
    started = time.time()
    tf = transforms(name, device)
    build = {'utc': now(), 'space': m.SPACE, 'design': design, 'round': round_, 'seed': seed, 'chain': name,
             'cost_coordinates': 'cycle-regressed (T(x) = x - a - (w.x + c) b)', 'map': map_record(the_map(name)),
             'plan_sha256': plan['files'][0]['sha256']}
    if kind == 'T26':
        P = direct_prepare(m)
        pred, b2 = direct_predictions(m, P, m.source_run(1, seed), seed, device)
        build.update(b2)
        for key, v in pred.items():
            build.setdefault('samples', {})[key] = save_npy(sdir / f'{key}.npy', v)
        with torch.no_grad():
            cA, tA, _, iA = direct_project(m, P, pred, device, tf['identity'])
        g = gate(FATE / 'W26' / 'out' / 'teachers' / f'D1d-r1-s{seed}.npz', FATE / 'W26' / 'tables' / f'D1d-r1-s{seed}.npz', tA,
                 {'2_6': cA.to(torch.float32).cpu().numpy()}, build, ('val_t6', 'test_t6'))
        del cA, tA
    else:
        P = prepare(m)
        if kind == 'T2D':                       # the main chain's stored round-0 samples (they reproduced its targets exactly)
            sd_ = CF / 'samples' / 'r1t' / f'r1-s{seed}'
            rec = read_json(sd_ / 'samples.json')
            with np.load(sd_ / 'rows.npz') as z:
                if not all(np.array_equal(z[k_], getattr(P, k_)) for k_ in ('src2', 'pool4', 'val2', 'test2')):
                    raise SystemExit('stored sample rows differ')
            pred = {}
            for key in ('24', '46', 'val24', 'test24'):
                if sha(sd_ / f'{key}.npy') != rec['files'][key]['sha256']:
                    raise SystemExit(f'{sd_}/{key}.npy changed')
                pred[key] = np.load(sd_ / f'{key}.npy')
            build.update({k_: rec['build'][k_] for k_ in ('source_run', 'source_checkpoint', 'source_checkpoint_sha256',
                                                            'prediction_seeds', 'k_table')}, samples_from=str(sd_))
        else:
            pred, b2 = predictions(m, P, m.source_run(round_, seed), round_, seed, device)
            build.update(b2)
            for key, v in pred.items():
                build.setdefault('samples', {})[key] = save_npy(sdir / f'{key}.npy', v)
        g = None
        if round_ == 1:
            with torch.no_grad():
                oA, tA, _, iA = project(m, P, pred, device, tf['identity'], design)
            stored = {'T2D': (FATE / 'W' / 'out' / 'teachers', FATE / 'W' / 'tables'), 'T1S1': (FATE / 'W1' / 'out' / 'teachers', FATE / 'W1' / 'tables'),
                      'TPT1': (FATE / 'W' / 'pt' / 'PT' / 'out' / 'teachers', FATE / 'W' / 'pt' / 'PT' / 'tables')}[kind]
            g = gate(stored[0] / f'{design}-r1-s{seed}.npz', stored[1] / f'{design}-r1-s{seed}.npz', tA,
                     {key: oA[k_].to(torch.float32).cpu().numpy() for key, k_ in (('2_4', '24'), ('2_6', '26'), ('4_6', '46'))}, build,
                     ('val_t4', 'val_t6', 'test_t4', 'test_t6'))
            del oA, tA
    torch.cuda.empty_cache()
    if g is not None:
        write_json(gpath, {'utc': now(), 'kind': kind, 'seed': seed, 'tolerance': SAMPLE_GATE, **g, 'runtime': runtime()})
        log(f'sample gate {kind} seed {seed}: {"pass" if g["pass"] else "FAIL"}; teacher max {g["teacher_max_abs_all"]:.3e}; '
            f'table {g["table_max_abs_float32"]}')
        if not g['pass']:
            raise SystemExit(f'the sample gate failed for {kind} seed {seed}; this job stops')
        build['gate'] = {'file': str(gpath), 'sha256': sha(gpath)}
    with torch.no_grad():
        if kind == 'T26':
            from cellworldmodel.training.source_ot import TARGETS_SCHEMA, conditional_self_term, transition_key
            c26, teacher, crit, info = direct_project(m, P, pred, device, tf['regressed'])
            build.update(medians=info['medians'], steps=info['steps'])
            path = guard(m.table_path('D1d', 1, seed))
            stats = {'2_6': m.conditional_stats(c26, P.coarse[P.d6])}
            digest_ = m.write_table(path, {transition_key(2.0, 6.0): (P.src2, P.d6, c26.cpu().numpy())}, TARGETS_SCHEMA,
                                    extra={'design': 'D1d', 'round': 1, 'seed': seed, 'build': build, 'conditional_stats': stats,
                                           'study': 'cfmain-v1'})
            tp, cp = guard(m.TEACHERS / f'D1d-r1-s{seed}.npz'), guard(m.CRITERIA / f'D1d-r1-s{seed}.npz')
            tp.parent.mkdir(parents=True, exist_ok=True)
            cp.parent.mkdir(parents=True, exist_ok=True)
            np.savez(tp, **teacher)
            sd = m.train_std()[1]
            T = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float64)).to(device)      # noqa: E731
            np.savez(cp, crit_rows=P.rows_c, targets_t6=P.d6, cond_t6=crit['cond_t6'],
                     self_t6=conditional_self_term(T(P.Xr[P.d6]), torch.from_numpy(crit['cond_t6']).to(device),
                                                   torch.from_numpy(sd.reshape(-1).astype(np.float64)).to(device)).cpu().numpy(),
                     composition_t6=crit['cond_t6'] @ m.P2.onehot6(P.coarse[P.d6]))
            write_json(tp.with_suffix('.json'), {'utc': now(), 'table_sha256': digest_, 'teacher_sha256': sha(tp),
                                                 'criterion_sha256': sha(cp), 'environment': m.env(), 'runtime': runtime()})
        else:
            out, teacher, crit, info = project(m, P, pred, device, tf['regressed'], design)
            build.update(medians=info['medians'], steps=info['steps'])
            write_round(m, P, design, round_, seed, out, teacher, crit, build, device)
    write_json(ROOT / 'tables-done' / f'{kind}-s{seed}.json', {'utc': now(), 'seconds': time.time() - started, 'runtime': runtime()})
    log(f'{kind} seed {seed} done in {time.time() - started:.0f} s')


# ------------------------------------------------------------------------------------------------ train (GPU)


TRAIN_KEYS = {'PERM': ('main', 'D1-r1-perm'), 'DET': ('main', 'D1-r1-det'), 'SINK': ('main', 'D1-r1-sink'),
              'NOCURL': ('main', 'D1-r1-nocurl'), 'NCA': ('main', 'D2-r1'), 'Q2': ('main', 'D1-r2-perm'),
              'R26': ('26', 'D1-26'), 'RS1': ('s1', 'D1-r1'), 'PT1': ('pt', 'PT-r1'), 'PT2': ('pt', 'PT-r2')}


def reference_command(kind, seed):
    """The fate pipeline's executed command of the same arm and seed (lambda* = 3 chains) with --output-dir, --psrc-targets and
    --lambda-psrc changed."""
    name, arm = TRAIN_KEYS[kind]
    base = {'main': FATE / 'W' / 'lam' / 'L3' / 'runs' / arm, '26': FATE / 'W26' / 'runs' / arm, 's1': FATE / 'W1' / 'runs' / arm,
            'pt': FATE / 'W' / 'pt' / 'PT' / 'runs' / arm}[name] / f'seed{seed}' / 'command.txt'
    m = chain(name)
    d = FD()
    design, round_, _ = m.ARMS[arm]
    run_dir = m.RUNS / arm / f'seed{seed}'
    ref = m.P2.module_args(base.read_text())
    ref = d.replace_value(ref, '--output-dir', str(run_dir))
    ref = d.replace_value(ref, '--psrc-targets', str(m.table_path(design, round_, seed)))
    return d.replace_value(ref, '--lambda-psrc', f'{LAMBDA:g}'), base


def check_recipe(kind, seed):
    name, arm = TRAIN_KEYS[kind]
    m = chain(name)
    got = m.arm_argv(arm, seed, m.RUNS / arm / f'seed{seed}')
    want, base = reference_command(kind, seed)
    if got != want:
        diff = [(i, a, b) for i, (a, b) in enumerate(zip(got, want)) if a != b][:5]
        raise SystemExit(f'{kind} seed {seed}: the command differs from {base} beyond output, targets and lambda: {diff} '
                         f'(lengths {len(got)} / {len(want)})')
    return got


def stage_train(kind, seed):
    name, arm = TRAIN_KEYS[kind]
    m = chain(name)
    m.gpu_checks()
    bound()
    run_dir, out_dir = m.RUNS / arm / f'seed{seed}', m.EXPORTS / f'{arm}-s{seed}'
    if int(os.environ.get('SLURM_RESTART_COUNT') or 0) and (run_dir / 'results.json').exists() and (out_dir / 'summary.json').exists():
        log(f'requeued attempt: {run_dir} and {out_dir} are complete')
        return
    requeue_clear([run_dir, out_dir], f'{kind}-s{seed}')
    design, round_, _ = m.ARMS[arm]
    if not m.table_path(design, round_, seed).with_suffix('.json').exists():
        raise SystemExit(f'the targets of {kind} seed {seed} do not exist')
    check_recipe(kind, seed)
    m.job(arm, seed)


# ------------------------------------------------------------------------------------------------ scores (CPU)


def labelled(m, arm, seed):
    p_ = m.LABELS / f'{arm}-s{seed}.npz'
    if sha(p_) != read_json(p_.with_suffix('.json'))['labels_sha256']:
        raise SystemExit(f'{p_} changed')
    return m.row_arrays(arm, seed)


def classify(m, threads):
    d = FD()
    if not read_json(FATE / 'out' / 'gt-clf.json')['pass']:
        raise SystemExit('the classifier gate of the fate pipeline did not pass')
    base = m.Classifier
    m.Classifier = d.dedup_classifier(m)
    try:
        with m.limit_threads(threads):
            m.classify(threads)
    finally:
        m.Classifier = base
    for p_ in sorted(m.LABELS.glob('*.json')):
        rec = read_json(p_)
        if rec.get('classifier', {}).get('amendment_1') is None:
            rec['classifier'].update(atlas='atlas_main without the partner cells (84,219), amendment 1', amendment_1=True)
            write_json(p_, rec)


def cf_rows():
    """The main chain's rounds 1 and 2 (rounds_larry, chain L1, lambda 1) as the reference rows."""
    m = FD().CH('s2xeX', sroot=CF / 'W' / 'L1')
    return {'CF-r1': [(s_, labelled(m, 'D1-r1', s_)) for s_ in SEEDS], 'CF-r2': [(s_, labelled(m, 'D1-r2', s_)) for s_ in SEEDS]}


GROUPS = {
    'fig4c': {'jobs': [f'{k}-s{s_}' for k in ('PERM', 'DET', 'SINK', 'NOCURL', 'NCA', 'R26', 'RS1') for s_ in SEEDS],
              'new': {'CF-r1-perm': ('main', 'D1-r1-perm'), 'CF-r1-det': ('main', 'D1-r1-det'), 'CF-r1-sink': ('main', 'D1-r1-sink'),
                      'CF-r1-nocurl': ('main', 'D1-r1-nocurl'), 'CF-D2-r1': ('main', 'D2-r1'), 'CF-26': ('26', 'D1-26'),
                      'CF-s1': ('s1', 'D1-r1')},
              'stored': ('L-e', 'D1-r1', 'L-e-26', 'L-e-s1'),
              'pairs': [(x, 'CF-r1') for x in ('CF-r1-perm', 'CF-D2-r1', 'CF-r1-det', 'CF-r1-nocurl', 'CF-r1-sink', 'CF-26', 'CF-s1',
                                               'D1-r1', 'L-e')] + [('CF-26', 'L-e-26'), ('CF-s1', 'L-e-s1'), ('CF-r1', 'L-e')],
              'pop': ('CF-r1', 'CF-r1-perm', 'CF-D2-r1', 'CF-r1-det', 'CF-r1-nocurl', 'CF-r1-sink', 'CF-26', 'D1-r1', 'L-e')},
    'pretrain': {'jobs': [f'{k}-s{s_}' for k in ('PT1', 'PT2') for s_ in SEEDS],
                 'new': {'CF-PT-r1': ('pt', 'PT-r1'), 'CF-PT-r2': ('pt', 'PT-r2')},
                 'stored': ('L-e', 'PT-r0'),
                 'pairs': [('CF-PT-r1', 'CF-r1'), ('CF-PT-r2', 'CF-r2'), ('CF-PT-r1', 'PT-r0'), ('CF-PT-r2', 'PT-r0'),
                           ('CF-PT-r2', 'CF-PT-r1'), ('PT-r0', 'L-e'), ('CF-r2', 'L-e'), ('CF-PT-r2', 'L-e')],
                 'pop': ('CF-PT-r1', 'CF-PT-r2', 'PT-r0', 'CF-r1', 'CF-r2', 'L-e')},
    'q2': {'jobs': [f'Q2-s{s_}' for s_ in SEEDS], 'new': {'CF-r2-perm': ('main', 'D1-r2-perm')}, 'stored': ('L-e',),
           'pairs': [('CF-r2', 'CF-r2-perm'), ('CF-r2-perm', 'L-e'), ('CF-r2', 'L-e')], 'pop': ()},
}
LABEL = {'CF-r1': 'round 1 (new main chain)', 'CF-r2': 'round 2 (new main chain)', 'CF-r1-perm': 'permuted table',
         'CF-D2-r1': 'nearest-cell attachment', 'CF-r1-det': 'deterministic landscape', 'CF-r1-nocurl': 'potential only',
         'CF-r1-sink': 'Sinkhorn divergence', 'CF-26': 'no day 4', 'CF-s1': 'rebuilt encoder',
         'D1-r1': 'projection without cycle regression (old lambda-1 round 1)', 'L-e': 'round 0', 'L-e-26': 'round 0 without day 4',
         'L-e-s1': 'round 0, rebuilt encoder', 'CF-PT-r1': 'pretrained start, round 1 (new)', 'CF-PT-r2': 'pretrained start, round 2 (new)',
         'PT-r0': 'pretrained start, round 0', 'CF-r2-perm': 'permuted table (round-2 table)'}


def group_rows(group):
    d = FD()
    sc = d.SC()
    g = GROUPS[group]
    avail = sc.available_rows(prefixes=('PT',) if group == 'pretrain' else ())
    rows = {n: avail[n] for n in g['stored']}
    rows.update(cf_rows())
    for name, (ch, arm) in g['new'].items():
        rows[name] = [(s_, labelled(chain(ch), arm, s_)) for s_ in SEEDS]
    return rows


def population_rows(group, threads):
    """The fate pipeline's population score (day-6 energy distance) for the group's rows (the forecasting table's
    subsampling rules, the stored cut length; new clouds from their pop8 exports); gate: the stored rows' energy equals
    population.json bit for bit."""
    d = FD()
    sc = d.SC()
    fp = sc.FP1()
    want = GROUPS[group]['pop']
    if not want:
        return None
    full = d.VIEWS / 'W' / 'reps' / 'weinrebs2xe'
    ctx = fp.table1_context(full / 'representations.npz', full / 'metadata.tsv')
    ET = ctx['ET']
    clouds = sc.population_clouds(prefixes=('PT',) if group == 'pretrain' else ())
    news = {**{'CF-r1': (FD().CH('s2xeX', sroot=CF / 'W' / 'L1'), 'D1-r1'), 'CF-r2': (FD().CH('s2xeX', sroot=CF / 'W' / 'L1'), 'D1-r2')},
            **{n: (chain(ch), arm) for n, (ch, arm) in GROUPS[group]['new'].items() if ch != 's1'}}
    for name, (m, arm) in news.items():
        for s_ in SEEDS:
            p_ = m.EXPORTS / f'{arm}-s{s_}' / 'pop8.npz'
            if sha(p_) != read_json(p_.parent / 'summary.json')['sha256']['pop8']:
                raise SystemExit(f'{p_} changed')
            with np.load(p_) as z:
                clouds[(name, s_)] = {'source_rows': z['source_rows'], 6.0: z['6.0'].astype(np.float32), 4.0: z['4.0'].astype(np.float32)}
    T = 6.0
    stored = read_json(FATE / 'score' / 'population.json')
    n_cut = int(min([c[T].shape[0] for c in clouds.values()] + [ctx['targets'][T].shape[0]]))
    if n_cut != stored['n_cut']['6.0']:
        raise SystemExit(f'cut length {n_cut} differs from the stored one')
    target_cut = ET.subsample(ctx['targets'][T], n_cut, f'target|{T}')
    rows, gatev = {}, {}
    for arm in want:
        if (arm, 0) not in clouds:
            continue
        for s_ in SEEDS:
            c = clouds[(arm, s_)]
            if 'source_rows' in c and not np.array_equal(c['source_rows'], ctx['source_ids']):
                raise SystemExit(f'{arm} seed {s_}: population sources differ')
            rows[f'{arm}|{s_}'] = fp.pop_metrics(ET.subsample(ctx['std'](c[T]), n_cut, f'{arm}|{s_}|{T}'), target_cut, s_)
            if f'{arm}|{s_}|{T}' in stored['rows']:
                gatev[f'{arm}|{s_}'] = abs(rows[f'{arm}|{s_}']['energy'] - stored['rows'][f'{arm}|{s_}|{T}']['energy'])
    summary = {a: {'mean': float(np.mean([rows[f'{a}|{s_}']['energy'] for s_ in SEEDS])),
                   'sd': float(np.std([rows[f'{a}|{s_}']['energy'] for s_ in SEEDS], ddof=1)),
                   'per_seed': [rows[f'{a}|{s_}']['energy'] for s_ in SEEDS]} for a in want if f'{a}|0' in rows}
    ref = 'CF-r1' if group == 'fig4c' else 'CF-r2'
    pairs = {}
    for a in summary:
        for b in (ref, 'L-e') if group == 'fig4c' else (ref, 'CF-r1', 'PT-r0', 'L-e'):
            if a != b and b in summary:
                t = fp.tint(np.array(summary[a]['per_seed']) - np.array(summary[b]['per_seed']))
                pairs[f'{a} - {b}'] = t
    return {'n_cut': n_cut, 'rows': rows, 'summary': summary, 'pairs': pairs, 'gate_max_abs_diff': gatev,
            'gate_pass': bool(all(v == 0.0 for v in gatev.values())), 'note': 'R2a lives in the s1xe coordinates and is left out (as stored)'}


def word(diff, lo, hi, p_obs):
    """Reading of a paired difference: an interval that excludes 0 reads as better / worse; otherwise the difference and
    its one-sided p value in the observed direction are given."""
    if lo > 0:
        return 'better'
    if hi < 0:
        return 'worse'
    return f'{"higher" if diff > 0 else "lower"} by {abs(diff):.3f}, one-sided p = {p_obs:.2g}'


def stage_score(group, threads):
    """CPU, once per group after its runs: labels, the stored scorer's rows and contrasts (days 6 and 4), the day-6 population
    energy distance -> score/<group>.json and ROOT/summary-<group>.md (written once)."""
    rec = bound()
    target = ROOT / 'score' / f'{group}.json'
    if target.exists():
        raise SystemExit(f'{target} exists (the test clones of these rows are read once)')
    g = GROUPS[group]
    missing = [k for k in g['jobs'] if not done(k)]
    if missing:
        raise SystemExit(f'{group}: runs not finished: {missing}')
    for ch in sorted({ch for ch, _ in g['new'].values()}):
        classify(chain(ch), threads)
    d = FD()
    sc = d.SC()
    with sc.ro().limit_threads(threads):
        rows = group_rows(group)
        cal = sc.CalEval(d.pool_masks()['partner'])
        res = sc.score_rows(rows, g['pairs'], other_pairs=[], cal=cal)
        pop = population_rows(group, threads)
    ref = read_json(FATE / 'score' / 'score.json')
    cfs = read_json(CF / 'score' / 'score.json')
    gt = {}
    for day in ('day6', 'day4'):
        for n in g['stored']:
            if n in ref['endpoints'][day]['rows']:
                a, b = res['endpoints'][day]['rows'][n]['calibrated_ig'], ref['endpoints'][day]['rows'][n]['calibrated_ig']
                gt[f'{n}|{day}'] = max(abs(a['estimate'] - b['estimate']), *(abs(x - y) for x, y in zip(a['ci95'], b['ci95'])))
        for n in ('CF-r1', 'CF-r2'):
            a, b = res['endpoints'][day]['rows'][n]['calibrated_ig'], cfs['endpoints'][day]['rows'][n]['calibrated_ig']
            gt[f'{n}|{day}'] = max(abs(a['estimate'] - b['estimate']), *(abs(x - y) for x, y in zip(a['ci95'], b['ci95'])))
    out = {'utc': now(), 'group': group, 'binding': rec, 'gt_score_off': {'max_abs_diff': gt, 'equal': all(v == 0.0 for v in gt.values())},
           'result': res, 'population': pop, 'runtime': runtime()}
    write_json(target, out, exist_ok=False)
    summary(group)


def summary(group):
    s = read_json(ROOT / 'score' / f'{group}.json')
    g = GROUPS[group]
    E = s['result']['endpoints']
    title = {'fig4c': 'ablations (reference: round 1 of the main chain)', 'pretrain': 'pretrained-start chain (new projection)',
             'q2': 'round 2 against the permuted round-2 table'}[group]
    L = [f'# Self-coupling ablations: {title} (written by the summary stage, {s["utc"]})', '',
         f'Score check (stored rows against the fate pipeline and main-chain readings): {"identical" if s["gt_score_off"]["equal"] else s["gt_score_off"]["max_abs_diff"]}'
         + (f'; population gate (energy distance of the stored rows): {"bit-identical" if s["population"]["gate_pass"] else s["population"]["gate_max_abs_diff"]}' if s['population'] else ''),
         '', '| row | calibrated IG, day 6 (±) | day 4 (±) | seed 0 / 1 / 2 (day 6) |', '|---|---|---|---|']
    names = list(dict.fromkeys([x for p in g['pairs'] for x in p]))
    for n in names:
        r6, r4 = E['day6']['rows'][n], E['day4']['rows'][n]
        a, b = r6['calibrated_ig'], r4['calibrated_ig']
        ps = r6.get('per_seed_ig') or {}
        L.append(f'| {LABEL.get(n, n)} | {a["estimate"]:+.3f} (±{(a["ci95"][1] - a["ci95"][0]) / 2:.3f}) | {b["estimate"]:+.3f} (±{(b["ci95"][1] - b["ci95"][0]) / 2:.3f}) | '
                 + ' / '.join(f'{ps[k]:+.3f}' for k in sorted(ps)) + ' |')
    for day in ('day6', 'day4'):
        L += ['', f'**{day} comparisons (paired over clones; per-seed differences)**', '',
              '| comparison | difference [95% interval] | one-sided p | per seed | reading |', '|---|---|---|---|---|']
        for x, y in g['pairs']:
            c = E[day]['comparisons'][f'{x} - {y}']['calibrated_ig']
            pg = c['p_one_sided_greater']
            p = pg if c['difference'] > 0 else 1 - pg
            L.append(f'| {LABEL.get(x, x)} − {LABEL.get(y, y)} | {c["difference"]:+.3f} [{c["ci95"][0]:+.3f}, {c["ci95"][1]:+.3f}] | {p:.2g} | '
                     + ' / '.join(f'{v:+.3f}' for v in c['per_seed']) + f' | {word(c["difference"], *c["ci95"], p)} |')
    if s['population']:
        P = s['population']
        L += ['', '**Day-6 population energy distance (lower is better; mean ± s.d. over three seeds; the rebuilt-encoder row lies in '
              'other coordinates and is not listed)**', '', '| row | energy distance | seed 0 / 1 / 2 |', '|---|---|---|']
        for a, v in P['summary'].items():
            L.append(f'| {LABEL.get(a, a)} | {v["mean"]:.4f} ± {v["sd"]:.4f} | ' + ' / '.join(f'{x:.4f}' for x in v['per_seed']) + ' |')
        L += ['', '| comparison (paired over seeds) | difference [t 95% interval] |', '|---|---|']
        for k, t in P['pairs'].items():
            a, b = k.split(' - ')
            L.append(f'| {LABEL.get(a, a)} − {LABEL.get(b, b)} | {t["mean"]:+.4f} [{t["ci95"][0]:+.4f}, {t["ci95"][1]:+.4f}] |')
    path = guard(ROOT / f'summary-{group}.md')
    path.write_text('\n'.join(L) + '\n')
    log(f'summary written: {path}')


# ------------------------------------------------------------------------------------------------ completion of a job


def done(key):
    """Whether a job (a TABLE_KEYS or TRAIN_KEYS kind and a seed, as '<kind>-s<seed>') has written its complete outputs
    (paths only; no module import)."""
    kind, seed = key.rsplit('-s', 1)
    s_ = int(seed)
    if kind in TABLE_KEYS:
        return (ROOT / 'tables-done' / f'{kind}-s{s_}.json').exists()
    name, arm = TRAIN_KEYS[kind]
    sroot = {'main': ROOT / 'W' / 'main', 'pt': ROOT / 'W' / 'pt', '26': ROOT / 'W26', 's1': ROOT / 'W1'}[name]
    return (sroot / 'runs' / arm / f'seed{s_}' / 'results.json').exists() and (sroot / 'exports' / f'{arm}-s{s_}' / 'summary.json').exists()


# ------------------------------------------------------------------------------------------------ smoke (CPU, before binding)


def stage_smoke(threads, parts):
    import torch
    torch.set_num_threads(threads)
    out = {'utc': now(), 'runtime': runtime()}
    if 'paths' in parts:
        out['maps'] = {'s2xe': map_record(the_map('main')), 's1': map_record(the_map('s1'))}
        probe = read_json(paths.work('cycle_regressed_cost', 'out', 'probe.json'))
        out['maps']['s2xe_w_dot_b_equals_cyclecost'] = abs(out['maps']['s2xe']['w_dot_b'] - probe['w_dot_b']) < 1e-12
        out['recipe'] = {}
        for kind in TRAIN_KEYS:
            for s_ in SEEDS:
                out['recipe'][f'{kind}|{s_}'] = shlex.join(check_recipe(kind, s_))
        out['tables'] = {k: str(chain(TABLE_KEYS[k][0]).table_path(TABLE_KEYS[k][1], TABLE_KEYS[k][2], 0)) for k in TABLE_KEYS}
        out['train_tables'] = {k: str(chain(TRAIN_KEYS[k][0]).table_path(*chain(TRAIN_KEYS[k][0]).ARMS[TRAIN_KEYS[k][1]][:2], 0)) for k in TRAIN_KEYS}
        log(f'paths: maps {json.dumps(clean(out["maps"]))[:500]}; 30 commands checked')
    if 'tables' in parts:
        device = torch.device('cpu')
        res = {}
        for name, kind in (('main', 'D2'), ('s1', 'D1'), ('26', 'direct')):
            m = chain(name)
            tf = transforms(name, device)
            if kind == 'direct':
                before = set((ROOT / 'scratch').glob('smoke-tables-direct-*'))
                m.addendum_bound = lambda: {}                    # smoke only (before the plan is bound)
                try:
                    m.tables_direct_stage(0, smoke=True, source=m.source_run(1, 0))
                finally:
                    m.addendum_bound = bound
                orig = sorted(set((ROOT / 'scratch').glob('smoke-tables-direct-*')) - before)[-1] / 'D1d-r1-s0.npz'
                P = direct_prepare(m, smoke=True)
                pred, _ = direct_predictions(m, P, m.source_run(1, 0), 0, device)
                with torch.no_grad():
                    cA, _, _, _ = direct_project(m, P, pred, device, tf['identity'])
                    cB, _, _, _ = direct_project(m, P, pred, device, tf['regressed'])
                with np.load(orig) as z:
                    res['direct'] = {'copy_max_abs': max_abs(cA.to(torch.float32).numpy(), z['2_6__conditional']),
                                     'regressed_finite': bool(torch.isfinite(cB).all()), 'regressed_vs_identity': float((cB - cA).abs().max())}
            else:
                before = set((ROOT / 'scratch').glob('smoke-tables-*'))
                m.tables_stage(1, 0, smoke=True, source=m.source_run(1, 0))
                new = sorted(p_ for p_ in set((ROOT / 'scratch').glob('smoke-tables-*')) - before if 'direct' not in p_.name)[-1]
                P = prepare(m, smoke=True)
                pred, _ = predictions(m, P, m.source_run(1, 0), 1, 0, device)
                with torch.no_grad():
                    oA, _, _, _ = project(m, P, pred, device, tf['identity'], kind)
                    oB, _, _, _ = project(m, P, pred, device, tf['regressed'], kind)
                with np.load(new / f'{kind}-r1-s0.npz') as z:
                    res[f'{name}-{kind}'] = {'copy_max_abs': {k_: max_abs(oA[x].to(torch.float32).numpy(), z[f'{k_}__conditional'])
                                                               for k_, x in (('2_4', '24'), ('2_6', '26'), ('4_6', '46'))},
                                             'regressed_finite': all(bool(torch.isfinite(v).all()) for v in oB.values())}
        out['tables_smoke'] = res
        log(f'tables smoke: {json.dumps(clean(res))}')
        flat = [res['direct']['copy_max_abs']] + [v for k_, r in res.items() if k_ != 'direct' for v in r['copy_max_abs'].values()]
        if max(flat) != 0.0:
            raise SystemExit('a table copy differs from the original on its smoke subset')
    if 'train' in parts:
        out['train'] = {}
        for name, arm in (('main', 'D1-r1-sink'), ('26', 'D1-26'), ('pt', 'PT-r1')):
            m = chain(name)
            before = set((ROOT / 'scratch').glob('smoke-table-*'))
            m.smoke_table()
            table = sorted(set((ROOT / 'scratch').glob('smoke-table-*')) - before)[-1] / 'uniform.npz'
            m.smoke(arm, table)
            out['train'][f'{name}|{arm}'] = str(table)
    if 'score' in parts:
        d = FD()
        sc = d.SC()
        with sc.ro().limit_threads(threads):
            avail = sc.available_rows(prefixes=('PT',))
            rows = {n: avail[n] for n in ('L-e', 'D1-r1', 'D1-r1-L3', 'D1-r1-perm-L3', 'D2-r1-L3', 'D1-r1-det-L3', 'D1-r1-nocurl-L3',
                                          'D1-r1-sink-L3', 'D1-26', 'D1-r1-s1', 'L-e-26', 'L-e-s1', 'PT-r0', 'PT-r1', 'PT-r2', 'D1-r2-L3', 'D1-r2-perm-L3')}
            pairs = [(x, 'D1-r1-L3') for x in ('D1-r1-perm-L3', 'D2-r1-L3', 'D1-r1-det-L3', 'D1-r1-nocurl-L3', 'D1-r1-sink-L3', 'D1-26', 'D1-r1-s1')] + \
                [('D1-26', 'L-e-26'), ('D1-r1-s1', 'L-e-s1'), ('PT-r1', 'D1-r1'), ('D1-r2-L3', 'D1-r2-perm-L3')]
            cal = sc.CalEval(d.pool_masks()['partner'])
            res = sc.score_rows(rows, pairs, other_pairs=[], cal=cal)
        ref = read_json(FATE / 'score' / 'score.json')
        gt = {}
        for day in ('day6', 'day4'):
            for x, y in pairs:
                k_ = f'{x} - {y}'
                if k_ in ref['endpoints'][day]['comparisons']:
                    a, b = res['endpoints'][day]['comparisons'][k_]['calibrated_ig'], ref['endpoints'][day]['comparisons'][k_]['calibrated_ig']
                    gt[f'{k_}|{day}'] = max(abs(a['difference'] - b['difference']), *(abs(u - v) for u, v in zip(a['ci95'], b['ci95'])))
        out['score_gt'] = {'max_abs_diff': gt, 'n': len(gt), 'equal': all(v == 0.0 for v in gt.values())}
        log(f'score smoke: {json.dumps(clean(out["score_gt"]))[:600]}')
        if not out['score_gt']['equal'] or not gt:
            raise SystemExit('score smoke failed')
    if 'pop' in parts:                  # the population path with stored rows only (the new arms do not exist yet)
        saved = GROUPS['fig4c']
        GROUPS['fig4c'] = dict(saved, new={}, pop=('CF-r1', 'D1-r1', 'L-e'))
        try:
            P_ = population_rows('fig4c', threads)
        finally:
            GROUPS['fig4c'] = saved
        out['pop'] = {'summary': P_['summary'], 'gate': P_['gate_max_abs_diff'], 'pass': P_['gate_pass'], 'pairs': P_['pairs']}
        log(f'pop smoke: {json.dumps(clean(out["pop"]))[:600]}')
        if not P_['gate_pass']:
            raise SystemExit('pop smoke failed')
    write_json(ROOT / 'smoke' / f'smoke-{"-".join(parts)}.json', out)
    log(f'smoke {parts} passed')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['tables', 'train', 'score', 'summary', 'smoke'])
    ap.add_argument('--kind')
    ap.add_argument('--seed', type=int, choices=SEEDS)
    ap.add_argument('--group', choices=list(GROUPS))
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--parts', default='paths,tables,train,score')
    args = ap.parse_args()
    if args.threads > 8:
        raise SystemExit('at most 8 threads')
    if args.stage == 'tables':
        stage_tables(args.kind, args.seed)
    elif args.stage == 'train':
        stage_train(args.kind, args.seed)
    elif args.stage == 'score':
        stage_score(args.group, args.threads)
    elif args.stage == 'summary':
        summary(args.group)
    elif args.stage == 'smoke':
        stage_smoke(args.threads, args.parts.split(','))


if __name__ == '__main__':
    main()
