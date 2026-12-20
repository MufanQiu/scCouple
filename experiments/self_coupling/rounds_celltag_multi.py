#!/usr/bin/env python3
"""Self-coupling rounds 1 and 2 on CellTag-multi with the projection cost in cell-cycle-regressed coordinates.

Retrains the CellTag-multi self-coupling rounds 1 and 2 with the cost of the projection computed in cell-cycle-regressed
coordinates (arm B of cycle_regressed_cost_celltag_multi: the same linear map and the same steps), starting from the
three CellTag-multi round-0 runs of the per-cell fate pipeline, and reads the 115 test clones once at day 21 at the end of
the chain.

The chain is the fate pipeline's CellTag-multi chain: day-12 targets are the 12,000 WOT draws, day-21 targets the 4,387
annotated training cells outside the calibration clones.  The fate pipeline (experiments.fate.pipeline), the
self-coupling core, its CellTag-multi module and cycle_regressed_cost_celltag_multi are used unchanged and their
workspaces are only read; every write lies under ROOT (by default the directory celltag inside the LARRY rounds' root).

Chains (the core's CellTag-multi module bound to roots under ROOT/C through the fate pipeline's CH, CellTag-multi space):
  r1t        round-1 targets of seeds 0-2, projected from the fate pipeline's CellTag-multi round 0 with the cost in the
             regressed coordinates
  L<lam>     round 1 at lam on the r1t targets
  L<lam>-r2  round-2 targets projected from L<lam>'s round 1 (regressed cost) and round 2 at lam
  Seed 0 runs every lam of the grid {0.3, 1, 3}; seeds 1 and 2 only the chosen lam.

Stages (python -m experiments.self_coupling.rounds_celltag_multi <stage>):
  tables   GPU --round R --seed S [--lam L|star]: tables_stage's K = 64 predictions (same calls, same seeds), stored; round 1
           first runs the sample gate (the existing projection on these samples reproduces the stored round-1 teacher
           rows within 1e-9, else the job fails and the chain stops; recorded as skipped when the fate pipeline's
           round-1 table of the seed is not in the work tree); then the targets and the teacher row with the regressed
           cost.  The test-clone score that tables_stage logs for a new teacher row is not computed.
  train    GPU --round R --seed S --lam L|star: the core's CellTag-multi job with the fate pipeline's executed command of
           the same round and seed (lambda-1 chain) with --output-dir, --psrc-targets and --lambda-psrc changed (checked)
  lam      CPU: the lambda selection rule (C_fit of seed 0's round 2, gate on the round-0 S_pop) -> select/lam-choice.json
  score    CPU, once, after every selection: labels of the lambda* runs, then the pre-registered day-21 comparisons on the
           115 test clones with the fate pipeline's CellTag-multi scorer -> score/score.json and score/results.md
  report   score/results.md from score/score.json
  smoke    CPU smoke of every stage

Order of the jobs: as in rounds_larry (tables --round 1 for seeds 0-2; train --round 1, tables --round 2 and train
--round 2 for seed 0 at each lambda; lam; the same three steps for seeds 1 and 2 with --lam star; score).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shlex
import shutil
import sys
import time
from types import SimpleNamespace

import numpy as np

from experiments.common import paths
from experiments.common.io import git_head, now, read_json
from experiments.self_coupling.helpers import FATE, sha
from experiments.self_coupling.rounds_shared import clean, lam_tag

HERE = Path(__file__).resolve().parent
LROOT = paths.work('self_coupling_rounds')               # the LARRY rounds (read only)
ROOT = Path(os.environ.get('CYCLEFIT_C_ROOT', str(LROOT / 'celltag')))
MODULES = paths.repo('experiments')                      # the experiment modules (recorded in every output)
CORE = paths.repo('src', 'cellworldmodel')               # the core package (recorded in every output)
PLAN_DIR = Path(os.environ['CW_PLAN_DIR']) / 'rounds_celltag_multi' if os.environ.get('CW_PLAN_DIR') else None
JOB_PREFIX = 'c1110-cfc-'                                 # job-name prefix the chain modules use for their runs
SEEDS = (0, 1, 2)
LAM_GRID = (0.3, 1.0, 3.0)                                # lambda grid of the selection (seed 0, round 2)
GATE_SD = 1.5                                             # gate: S_pop(round 0, seed 0) + 1.5 x SD(three seeds)
TIE_FIT = 1e-4                                            # ties within 1e-4 -> the smaller lambda
SAMPLE_GATE = 1e-9                                        # sample gate: max |stored teacher row - reproduced row|
REF_LAM = 1.0                                             # the reference commands: the fate pipeline's CellTag-multi chain
# the published lambda selection record of this chain (scripts/prepare_work.py, group fate_inputs): its round-0 S_pop
# and gate, which the chain shares with the fate pipeline's CellTag-multi round 0
MAIN_LAM_CHOICE = FATE / 'C' / 'out' / 'lam-choice-main.json'
CAP_TOTAL = 4                                             # GPU cap recorded in the plan (checked with the plan only)
PAIRS = [('CF-C-r2', 'L-e-C'), ('CF-C-r2', 'D1-C-r2'), ('CF-C-r2', 'WOT-C'), ('CF-C-r1', 'L-e-C')]
ROW_NAMES = {'L-e-C': 'round 0 (s2xe-fate)', 'D1-C-r2': 'round 2, existing (s2xe-fate, lambda 1)', 'WOT-C': 'WOT (default)',
             'CF-C-r1': 'round 1, cost in cycle-regressed coordinates',
             'CF-C-r2': 'round 2, cost in cycle-regressed coordinates'}
_M = {}


def FD():
    """The per-cell fate pipeline module (experiments.fate.pipeline); its workspace must be FATE."""
    from experiments.fate import pipeline as d
    if Path(d.FATE) != FATE:
        raise SystemExit(f'the fate pipeline reads {d.FATE}, expected {FATE}')
    return d


def log(msg):
    print(f'[self-coupling rounds, CellTag-multi {time.strftime("%H:%M:%S")}] {msg}', flush=True)


def guard(path):
    """Every write of this chain lies under ROOT, never in another study's or the LARRY chain's files."""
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
            'script_sha256': sha(Path(__file__).resolve()),
            'cyclecost_c_sha256': sha(HERE / 'cycle_regressed_cost_celltag_multi.py'),
            'threads': os.environ.get('OMP_NUM_THREADS')}


def load_module(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def CCC():
    """The CellTag-multi projection-cost module (cycle_regressed_cost_celltag_multi): its setup() and fit_map() give the
    linear map of the cycle-regressed coordinates."""
    from experiments.self_coupling import cycle_regressed_cost_celltag_multi as c
    c.FD()
    return c


def bound():
    """Check of the pre-registered plan, off unless CW_PLAN_DIR is set.  On: PLAN_DIR holds plan-celltag.json and
    binding-celltag.json, the plan matches its binding record and its constants are this module's.  Off: no check, and the
    returned record names no plan (sha256 None).  The chains call it before every stage, through the core's bound and
    addendum_bound."""
    if PLAN_DIR is None:
        return {'files': [{'sha256': None}], 'checked': False}
    plan, binding = PLAN_DIR / 'plan-celltag.json', PLAN_DIR / 'binding-celltag.json'
    if not plan.exists() or not binding.exists():
        raise SystemExit('the plan is not bound (plan-celltag.json and binding-celltag.json in PLAN_DIR)')
    rec = read_json(binding)
    if sha(plan) != rec['files'][0]['sha256']:
        raise SystemExit('plan-celltag.json differs from its binding')
    c = read_json(plan)['constants']
    if (tuple(c['lambda_grid']), c['gate_sd'], c['tie_fit'], c['sample_gate_max_abs'], c['gpu_cap_both_chains']) != \
            (LAM_GRID, GATE_SD, TIE_FIT, SAMPLE_GATE, CAP_TOTAL):
        raise SystemExit('the constants in the plan differ from this module')
    return rec


# ------------------------------------------------------------------------------------------------ chains


def cchain(name):
    """The core's CellTag-multi module bound to ROOT/C/<name> (r1t, L<lam>) or ROOT/C/L<lam>/r2 (L<lam>-r2), as the fate
    pipeline's CT and CTL bind it: sources, WOT and the CPU readiness are the fate pipeline's (FATE/C/out, read only); runs,
    exports, labels, tables and teacher rows are this chain's.  Each chain is a separate instance of the CellTag-multi
    module (loaded from its file under its own name), whose WF is the chain's core module."""
    if name in _M:
        return _M[name]
    d = FD()
    if name == 'r1t':
        sroot = ROOT / 'C' / 'r1t'
    elif name.endswith('-r2'):
        sroot = ROOT / 'C' / name[:-3] / 'r2'
    else:
        sroot = ROOT / 'C' / name
    m = d.CH('s2xeC', sroot=sroot)
    m.OUT = FATE / 'C' / 'out'
    m.TEACHERS, m.CRITERIA = m.SROOT / 'out' / 'teachers', m.SROOT / 'out' / 'criteria'
    if name.startswith('L') and not name.endswith('-r2'):
        m.TABLES = ROOT / 'C' / 'r1t' / 'tables'
        m.LAMBDA = float(name[1:])
    elif name.endswith('-r2'):
        m.LAMBDA = float(name[1:-3])
    m.ROOT = ROOT                                         # scratch of the smoke stages
    m.JOB_PREFIX = JOB_PREFIX
    m.bound = m.addendum_bound = bound
    m.CELLTAG_SMOKE_REF = d.WF_S2XA / 'runs' / 'L-e' / 'seed0' / 'results.json'
    ct = load_module(f'celltag_multi_rounds_{name.replace("-", "_").replace(".", "p")}',
                     paths.repo('experiments', 'self_coupling', 'celltag_multi.py'))
    ct.WF = m
    ct._chain_name = name
    _M[name] = ct
    return ct


def source_run(round_, seed, lam=None):
    """The model whose predictions build round r's targets: the fate pipeline's CellTag-multi round 0 (round 1), this
    chain's round 1 at lambda (round 2)."""
    if round_ == 1:
        return FATE / 'C' / 'runs' / 'L-e-C' / f'seed{seed}'
    return cchain(lam_tag(lam)).WF.RUNS / 'D1-C' / f'seed{seed}'


def table_chain(round_, lam=None):
    return cchain('r1t') if round_ == 1 else cchain(f'{lam_tag(lam)}-r2')


def run_chain(round_, lam):
    return cchain(lam_tag(lam)) if round_ == 1 else cchain(f'{lam_tag(lam)}-r2')


def lam_star():
    p_ = ROOT / 'select' / 'lam-choice.json'
    if not p_.exists():
        raise SystemExit('lambda* is not chosen yet (select/lam-choice.json)')
    return float(read_json(p_)['chosen_lambda'])


def resolve_lam(seed, lam_arg):
    if lam_arg in (None, 'star'):
        return lam_star()
    v = float(lam_arg)
    if v not in LAM_GRID:
        raise SystemExit(f'lambda {v} is not in the grid {LAM_GRID}')
    if seed != 0:
        raise SystemExit('seeds 1 and 2 run at lambda* only (--lam star)')
    return v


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


# ------------------------------------------------------------------------------------------------ the map (arm B of the cost study)


def the_map():
    if 'map' not in _M:
        c = CCC()
        _M['map'] = c.fit_map(c.setup())
    return _M['map']


def map_record(Mp):
    h = lambda a: hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()      # noqa: E731
    return {'a_sha256': h(Mp.a), 'b_sha256': h(Mp.b), 'w_sha256': h(Mp.w), 'c': float(Mp.c), 'w_dot_b': float(Mp.w @ Mp.b),
            'b_norm': float(np.linalg.norm(Mp.b)), 'n_train': int(Mp.tr.sum())}


def transforms(device):
    """identity: the existing projection; regressed: arm B's T(x) = x - a - (w.x + c) b (as in
    cycle_regressed_cost_celltag_multi.project_arm)."""
    import torch
    Mp = the_map()
    T = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float64)).to(device)      # noqa: E731
    a, b, w = T(Mp.a), T(Mp.b), T(Mp.w)
    linear = lambda x: x - a - (x @ w + Mp.c)[:, None] * b                                   # noqa: E731
    return {'identity': lambda x: x, 'regressed': linear}


# ------------------------------------------------------------------------------------------------ tables (GPU)


def prepare(ct, smoke=False):
    """The CellTag-multi tables_stage's objects before its predictions (same calls; smoke: the same subsets)."""
    WF = ct.WF
    diag = WF.D()
    t = ct.task()
    design = diag.cm_design(diag.System('C', with_expr=False))
    if design['targets'] != [ct.T_MID, ct.T_PRIMARY]:
        raise SystemExit(f'unexpected CellTag chain {design["targets"]}')
    d12, d21 = ct.wot_draws(design)
    wot_steps = WF.read_json(WF.OUT / 'wot-C.json')['steps']
    if [hashlib.sha256(x.tobytes()).hexdigest() for x in (d12, d21)] != [st['draw_sha256'] for st in wot_steps]:
        raise SystemExit('the day-12 / day-21 draws differ from the stored WOT draws')
    X = ct.rep_array()
    src3 = np.where(t.early & (t.split == 'train'))[0]
    all12 = np.where(np.isclose(t.t, ct.T_MID) & (t.split == 'train'))[0]
    srcT = design['src']
    k = WF.K_TABLE
    if smoke:
        src3, srcT, k = src3[:40], srcT[:50], 4
        d12, d21 = d12[:300], d21[:200]
        all12 = np.unique(np.concatenate([d12, all12[:60]]))
    pos12 = np.searchsorted(all12, d12)
    if not np.array_equal(all12[np.minimum(pos12, len(all12) - 1)], d12):
        raise SystemExit('the D12 draws are not training D12 cells')
    return SimpleNamespace(t=t, design=design, params=ct.ss().OT_PARAMS, X=X, src3=src3, all12=all12, srcT=srcT, d12=d12,
                           d21=d21, pos12=pos12, k=k, smoke=smoke)


def predictions(ct, P, run_dir, seed, device):
    """tables_stage's three predict calls (same order, same seeds PRED_SEED + 7000 + 10 seed + 1..3)."""
    from cellworldmodel.evaluation.prediction import ScaledNoiseGenerator
    WF = ct.WF
    ET = WF.evaluator()
    ckpt = ET.selected_checkpoint(run_dir)
    model, results = ET.load_our_model(run_dir, P.X.shape[1], device, checkpoint_path=ckpt)
    wrapped = ScaledNoiseGenerator(model, 1.0, source_chunk=WF.SOURCE_CHUNK).eval()
    base = WF.PRED_SEED + ct.PRED_OFFSET + 10 * seed
    t0 = time.time()
    pred = {'3_12': ET.predict(wrapped, P.X[P.src3], ct.T_MID - ct.T_EARLY, P.k, device, base + 1),
            '12_21': ET.predict(wrapped, P.X[P.all12], ct.T_PRIMARY - ct.T_MID, P.k, device, base + 2),
            'teacher_3_12': ET.predict(wrapped, P.X[P.srcT], ct.T_MID - ct.T_EARLY, P.k, device, base + 3)}
    seconds = time.time() - t0
    for key, value in pred.items():
        if not np.isfinite(value).all():
            raise SystemExit(f'non-finite predictions {key}')
    del model, wrapped
    return pred, {'source_run': str(run_dir), 'source_checkpoint': str(ckpt), 'source_checkpoint_sha256': WF.sha(ckpt),
                  'source_best_validation': results.get('best_validation'), 'k_table': P.k,
                  'prediction_seeds': {'3_12': base + 1, '12_21': base + 2, 'teacher_3_12': base + 3},
                  'prediction_seconds': seconds}


def project(ct, P, pred, device, transform):
    """tables_stage's steps after the predictions (copy), with the coordinates of the cost given by transform (applied to
    every sample and to the observed day-12 and day-21 targets; the median rule in those coordinates): the three transitions
    as float32 arrays, the teacher row (test and calibration sources) and the diagnostics.  The test-clone score that
    tables_stage computes for its teacher row is not computed here."""
    import torch
    WF = ct.WF
    T_ = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float64)).to(device)      # noqa: E731
    unif = lambda n: torch.full((n,), 1.0 / n, dtype=torch.float64, device=device)            # noqa: E731
    tr = transform
    params = P.params
    eps = float(params['epsilon'])
    k, X = P.k, P.X
    info, timing = {'medians': {}, 'steps': {}}, {}
    Y12, Y21 = tr(T_(X[P.d12])), tr(T_(X[P.d21]))
    t0 = time.time()
    s = tr(T_(pred['3_12']))
    K312, info['medians']['3_12'] = ct.kernel_d1(s, k, Y12, eps)
    del s
    pi, info['steps']['3_12'] = ct.sinkhorn_c(unif(len(P.src3)), unif(len(P.d12)), K312, params)
    del K312
    c312 = WF.rownorm(pi)
    del pi
    s12 = tr(T_(pred['12_21']))
    sc = s12.reshape(len(P.all12), k, -1)[torch.from_numpy(P.pos12).to(device)].reshape(-1, X.shape[1])
    K12c, info['medians']['12_21_chain'] = ct.kernel_d1(sc, k, Y21, eps)
    del sc
    chain, info['steps']['12_21_chain'] = ct.sinkhorn_c(unif(len(P.d12)), unif(len(P.d21)), K12c, params)
    del K12c
    c321 = WF.rownorm(c312 @ chain)
    K12a, info['medians']['12_21_all'] = ct.kernel_d1(s12, k, Y21, eps)
    del s12
    pi, info['steps']['12_21_all'] = ct.sinkhorn_c(unif(len(P.all12)), unif(len(P.d21)), K12a, params)
    del K12a
    c1221 = WF.rownorm(pi)
    del pi
    timing['plans'] = time.time() - t0
    t0 = time.time()
    labels21 = P.design['labels_of'][P.d21]
    oh21 = T_(ct.ss().onehot(labels21, P.t.C))
    s_all = tr(T_(pred['teacher_3_12'])).reshape(len(P.srcT), k, -1)
    if P.smoke:
        Kt, info['medians']['teacher_3_12'] = ct.kernel_d1(s_all.reshape(-1, X.shape[1]), k, Y12, eps)
        pi, info['steps']['teacher_3_12'] = ct.sinkhorn_c(unif(len(P.srcT)), unif(len(P.d12)), Kt, params)
        del Kt
        mass = (WF.rownorm(pi) @ chain @ oh21).cpu().numpy()
        del pi
        fates = mass / mass.sum(1, keepdims=True)
        teacher = {'test': fates, 'cal': fates}
    else:
        # Strict test-isolation: solve calibration and test teacher Sinkhorn projections disjointly
        # so zero test-split source states enter calibration lambda selection.
        cal_pos = np.searchsorted(P.srcT, P.design['cal_rows'])
        eval_pos = np.searchsorted(P.srcT, P.t.eval_rows)
        s_cal = s_all[torch.from_numpy(cal_pos).to(device)].reshape(-1, X.shape[1])
        K_cal, info['medians']['teacher_3_12_cal'] = ct.kernel_d1(s_cal, k, Y12, eps)
        del s_cal
        pi_cal, info['steps']['teacher_3_12_cal'] = ct.sinkhorn_c(unif(len(cal_pos)), unif(len(P.d12)), K_cal, params)
        del K_cal
        mass_cal = (WF.rownorm(pi_cal) @ chain @ oh21).cpu().numpy()
        del pi_cal
        fates_cal = mass_cal / mass_cal.sum(1, keepdims=True)

        s_test = s_all[torch.from_numpy(eval_pos).to(device)].reshape(-1, X.shape[1])
        K_test, info['medians']['teacher_3_12_test'] = ct.kernel_d1(s_test, k, Y12, eps)
        del s_test
        pi_test, info['steps']['teacher_3_12_test'] = ct.sinkhorn_c(unif(len(eval_pos)), unif(len(P.d12)), K_test, params)
        del K_test
        mass_test = (WF.rownorm(pi_test) @ chain @ oh21).cpu().numpy()
        del pi_test
        fates_test = mass_test / mass_test.sum(1, keepdims=True)
        teacher = {'test': fates_test, 'cal': fates_cal,
                   'eval_rows': P.t.eval_rows, 'cal_rows': P.design['cal_rows'], 'cal_clones': P.design['cal_clones']}
    del s_all, oh21
    timing['teacher'] = time.time() - t0
    stats = {'3_12': ct.conditional_stats(c312), '3_21': ct.conditional_stats(c321, labels21, P.t.C),
             '12_21': ct.conditional_stats(c1221, labels21, P.t.C)}
    f32 = lambda x: x.to(torch.float32).cpu().numpy()      # noqa: E731
    tables = {'3_12': (P.src3, P.d12, f32(c312)), '3_21': (P.src3, P.d21, f32(c321)), '12_21': (P.all12, P.d21, f32(c1221))}
    del c312, c321, c1221, chain
    return tables, teacher, stats, info, timing


def max_abs_chunked(a, b, rows=8192):
    if a.shape != b.shape:
        return float('inf')
    m = 0.0
    for i in range(0, a.shape[0], rows):
        m = max(m, float(np.abs(a[i:i + rows].astype(np.float64) - b[i:i + rows].astype(np.float64)).max()))
    return m


def gate_samples(ct, seed, tables, teacher, build):
    """Sample gate (round 1): the existing projection on the regenerated samples against the fate pipeline's stored
    round-1 teacher row (test and calibration sources): max |difference| <= SAMPLE_GATE, the prediction seeds and the source checkpoint
    equal to the stored table's record.  The stored targets (float32) are compared too (described)."""
    main = FD().CT(1)
    tp = main.WF.TEACHERS / f'D1C-r1-s{seed}.npz'
    rec = read_json(tp.with_suffix('.json'))
    if sha(tp) != rec['teacher_sha256']:
        raise SystemExit(f'{tp} changed')
    res = {'stored_teacher': str(tp), 'stored_teacher_sha256': rec['teacher_sha256'], 'teacher_max_abs': {}}
    with np.load(tp) as z:
        for key in ('test', 'cal'):
            res['teacher_max_abs'][key] = max_abs_chunked(np.asarray(teacher[key]), z[key])
        res['rows_equal'] = {key: bool(np.array_equal(teacher[key], z[key])) for key in ('eval_rows', 'cal_rows', 'cal_clones')}
    tpath = main.table_path(seed)
    trec = read_json(tpath.with_suffix('.json'))
    res['stored_table'], res['stored_table_sha256'] = str(tpath), trec['sha256']
    res['prediction_seeds_equal_stored'] = trec['build']['prediction_seeds'] == build['prediction_seeds']
    res['checkpoint_equals_stored_source'] = trec['build']['source_checkpoint_sha256'] == build['source_checkpoint_sha256']
    res['table_max_abs_float32'] = {}
    with np.load(tpath) as z:
        for key, (src, tgt, cond) in tables.items():
            res['table_max_abs_float32'][key] = max_abs_chunked(cond, z[f'{key}__conditional'])
            res.setdefault('table_rows_equal', {})[key] = bool(np.array_equal(src, z[f'{key}__source_rows'])
                                                              and np.array_equal(tgt, z[f'{key}__target_rows']))
    res['medians'] = {'reproduced': build.get('medians'), 'stored': trec['build']['medians']}
    res['teacher_max_abs_all'] = max(res['teacher_max_abs'].values())
    res['pass'] = bool(res['teacher_max_abs_all'] <= SAMPLE_GATE and all(res['rows_equal'].values())
                       and res['prediction_seeds_equal_stored'] and res['checkpoint_equals_stored_source'])
    return res


def sample_dir(name, round_, seed):
    return ROOT / 'samples' / name / f'r{round_}-s{seed}'


def stage_tables(round_, seed, lam_arg):
    """GPU: one round's targets of one seed (see the module docstring)."""
    import torch
    from cellworldmodel.training.source_ot import TARGETS_SCHEMA, transition_key
    lam = None if round_ == 1 else resolve_lam(seed, lam_arg)
    if round_ == 1 and lam_arg is not None:
        raise SystemExit('round-1 targets do not depend on lambda')
    ct = table_chain(round_, lam)
    WF = ct.WF
    device = WF.gpu_checks()
    plan = bound()
    src = source_run(round_, seed, lam)
    if not (src / 'results.json').exists():
        raise SystemExit(f'{src} has not finished')
    tpath = guard(ct.table_path(seed))
    sdir = sample_dir(ct._chain_name, round_, seed)
    gpath = ROOT / 'gate' / f'gt-samples-s{seed}.json'
    tjson = WF.TEACHERS / f'D1C-r1-s{seed}.json'
    parts = [tpath, tpath.with_suffix('.json'), WF.TEACHERS / f'D1C-r1-s{seed}.npz', tjson, sdir] + ([gpath] if round_ == 1 else [])
    if int(os.environ.get('SLURM_RESTART_COUNT') or 0) and tjson.exists() and (sdir / 'samples.json').exists():
        log(f'requeued attempt: round {round_} seed {seed} is complete')
        return
    requeue_clear(parts, f'{ct._chain_name}-tables-r{round_}-s{seed}')
    for p_ in parts:
        if Path(p_).exists():
            raise SystemExit(f'{p_} exists')
    started = time.time()
    P = prepare(ct, smoke=False)
    pred, build = predictions(ct, P, src, seed, device)
    torch.cuda.empty_cache()
    t0 = time.time()
    rec = {'round': round_, 'seed': seed, 'chain': ct._chain_name, 'k': P.k, 'layout': '(n_sources * K, dim), source-major',
           'files': {}, 'build': build}
    save_npz(sdir / 'rows.npz', src3=P.src3, all12=P.all12, srcT=P.srcT)
    for key, value in pred.items():
        rec['files'][key] = {'shape': list(value.shape), 'dtype': str(value.dtype), 'sha256': save_npy(sdir / f'{key}.npy', value)}
    rec['save_seconds'] = time.time() - t0
    build.update(utc=now(), space=WF.SPACE, system='C', design='D1C', round=round_, seed=seed,
                 kernel={'eps': float(P.params['epsilon']),
                         'normalization': 'median squared distance of the sample-0 predictions to the step targets, in the cost coordinates'},
                 sinkhorn=P.params, masses='uniform (the CellTag WOT)', draws='the WOT draws (sha256 equal)',
                 n={'src3': int(len(P.src3)), 'all12': int(len(P.all12)), 'd12': int(len(P.d12)), 'd21': int(len(P.d21)),
                    'teacher_sources': int(len(P.srcT))},
                 cost_coordinates='cycle-regressed (arm B of cycle_regressed_cost_celltag_multi.py: T(x) = x - a - (w.x + c) b)',
                 map=map_record(the_map()), samples_dir=str(sdir), plan_sha256=plan['files'][0]['sha256'])
    tf = transforms(device)
    if round_ == 1:
        stored = FD().CT(1).table_path(seed)                    # the fate pipeline's round-1 table (read by the gate)
        if stored.exists():
            with torch.no_grad():
                tabA, teachA, _, infoA, _ = project(ct, P, pred, device, tf['identity'])
            torch.cuda.empty_cache()
            g = gate_samples(ct, seed, tabA, teachA, dict(build, medians=infoA['medians']))
            del tabA, teachA
            write_json(gpath, {'utc': now(), 'seed': seed, 'gate': 'GT-samples', 'tolerance': SAMPLE_GATE, **g, 'runtime': runtime()})
            log(f'sample gate seed {seed}: {"pass" if g["pass"] else "FAIL"}; teacher max {g["teacher_max_abs_all"]:.3e}; '
                f'table (float32) {g["table_max_abs_float32"]}')
            if not g['pass']:
                raise SystemExit(f'the sample gate failed for seed {seed}; the chain stops here')
            build['gate'] = {'file': str(gpath), 'sha256': sha(gpath)}
        else:
            write_json(gpath, {'utc': now(), 'seed': seed, 'gate': 'GT-samples', 'tolerance': SAMPLE_GATE,
                               'skipped': True, 'pass': None, 'stored_table': str(stored),
                               'reason': ('the fate pipeline\'s CellTag-multi round-1 table of this seed is not in '
                                          'this work tree (python -m experiments.fate.pipeline c tables --round 1 '
                                          '--seed <seed> writes it); the gate compares the samples with that table '
                                          'and its teacher row'),
                               'runtime': runtime()})
            log(f'sample gate seed {seed}: skipped, no stored round-1 table ({stored})')
            build['gate'] = {'file': str(gpath), 'sha256': sha(gpath), 'skipped': True}
    with torch.no_grad():
        tab, teacher, stats, info, timing = project(ct, P, pred, device, tf['regressed'])
    torch.cuda.empty_cache()
    build.update(medians=info['medians'], steps=info['steps'])
    timing['predictions'] = build['prediction_seconds']
    tables = {transition_key(ct.T_EARLY, ct.T_MID): tab['3_12'], transition_key(ct.T_EARLY, ct.T_PRIMARY): tab['3_21'],
              transition_key(ct.T_MID, ct.T_PRIMARY): tab['12_21']}
    digest_ = ct.write_table(tpath, tables, TARGETS_SCHEMA, extra={'design': 'D1C', 'round': round_, 'seed': seed, 'build': build,
                                                                   'conditional_stats': stats, 'timing': timing,
                                                                   'study': 'self-coupling rounds (CellTag-multi)'})
    del tables, tab
    tp = guard(WF.TEACHERS / f'D1C-r1-s{seed}.npz')
    tp.parent.mkdir(parents=True, exist_ok=True)
    np.savez(tp, **teacher)
    write_json(tjson, {'utc': now(), 'table_sha256': digest_, 'teacher_sha256': sha(tp), 'environment': WF.env(),
                       'runtime': runtime(), 'note': 'no test-clone score of this teacher row is computed here'})
    rec['seconds'] = time.time() - started
    rec['runtime'] = runtime()
    write_json(sdir / 'samples.json', rec)
    log(f'tables round {round_} seed {seed} ({ct._chain_name}): {tpath} ({digest_[:12]}) in {time.time() - started:.0f} s')


# ------------------------------------------------------------------------------------------------ train (GPU)


def reference_command(ct, round_, seed, lam, run_dir, table):
    """The fate pipeline's executed CellTag-multi command of the same round and seed (lambda-1 chain: C/runs, C/r2/runs)
    with --output-dir, --psrc-targets and --lambda-psrc changed."""
    d = FD()
    base = FATE / 'C' / ('runs' if round_ == 1 else 'r2/runs') / 'D1-C' / f'seed{seed}' / 'command.txt'
    ref = ct.WF.P2.module_args(base.read_text())
    ref = d.replace_value(ref, '--output-dir', str(run_dir))
    ref = d.replace_value(ref, '--psrc-targets', str(table))
    return d.replace_value(ref, '--lambda-psrc', f'{lam:g}')


def check_recipe(round_, seed, lam):
    ct = run_chain(round_, lam)
    run_dir = ct.WF.RUNS / 'D1-C' / f'seed{seed}'
    table = ct.table_path(seed)
    got, want = ct.arm_argv('D1-C', seed, run_dir), reference_command(ct, round_, seed, lam, run_dir, table)
    if got != want:
        diff = [(i, a, b) for i, (a, b) in enumerate(zip(got, want)) if a != b][:5]
        raise SystemExit(f'the command differs from the fate pipeline command beyond output, targets and lambda: {diff} '
                         f'(lengths {len(got)} / {len(want)})')
    return got


def stage_train(round_, seed, lam_arg):
    """GPU: one run (round 1 or 2, seed, lambda): training with the checked command (early stopping on the validation
    energy, as in the fate pipeline), then the export of the selected checkpoint (the core's CellTag-multi job)."""
    lam = resolve_lam(seed, lam_arg)
    ct = run_chain(round_, lam)
    WF = ct.WF
    WF.gpu_checks()
    bound()
    run_dir, out_dir = WF.RUNS / 'D1-C' / f'seed{seed}', WF.EXPORTS / f'D1-C-s{seed}'
    if int(os.environ.get('SLURM_RESTART_COUNT') or 0) and (run_dir / 'results.json').exists() \
            and (out_dir / 'summary.json').exists():
        log(f'requeued attempt: {run_dir} and {out_dir} are complete')
        return
    requeue_clear([run_dir, out_dir], f'{ct._chain_name}-D1-C-s{seed}')
    if not ct.table_path(seed).with_suffix('.json').exists():
        raise SystemExit(f'the targets of round {round_} seed {seed} do not exist')
    check_recipe(round_, seed, lam)
    ct.job('D1-C', seed)


# ------------------------------------------------------------------------------------------------ lambda (CPU)


def c_fit(student_cal, teacher_cal):
    """C_fit: mean over the calibration sources of KL(teacher || student) between the smoothed 3-class compositions
    (64 p + 0.5) / 67 (as in the fate pipeline's stage_c_lam_select)."""
    sm = lambda f: (64 * f + 0.5) / (64 + 0.5 * f.shape[1])                                  # noqa: E731
    p_, q_ = sm(teacher_cal), sm(student_cal)
    return float(np.mean((p_ * (np.log(p_) - np.log(q_))).sum(1)))


def s_pop(ct, seed):
    return read_json(ct.WF.EXPORTS / f'D1-C-s{seed}' / 'summary.json')['best_validation']['best_validation_metric']


def lam_rule(table, thr):
    """Lambda selection: among the grid points whose round 2 passes the gate (S_pop <= thr), the smallest C_fit (ties
    within TIE_FIT: the smaller lambda); none passing: lambda = 1."""
    passing = [v for v in LAM_GRID if table[f'{v:g}']['round2']['S_pop'] <= thr]
    if not passing:
        return 1.0, passing
    best = min(table[f'{v:g}']['round2']['C_fit'] for v in passing)
    return min(v for v in passing if table[f'{v:g}']['round2']['C_fit'] <= best + TIE_FIT), passing


def round0_gate():
    """Round 0's S_pop of the three seeds (the selected validation energy in each run's record, which the export's
    summary copies) and the gate; both must equal the main-chain record's."""
    main = FD().CT(1)
    le = [read_json(main.WF.RUNS / 'L-e-C' / f'seed{s_}' / 'results.json')['best_validation']['best_validation_metric']
          for s_ in SEEDS]
    thr = le[0] + GATE_SD * float(np.std(le, ddof=1))
    ref = read_json(MAIN_LAM_CHOICE)
    if abs(thr - ref['gate']) > 1e-15 or le != ref['L_e_C_S_pop']:
        raise SystemExit(f'the round-0 gate {thr} differs from the published gate ({ref["gate"]}, {MAIN_LAM_CHOICE})')
    return le, thr


def lam_table(r1_of, r2_of, teacher1):
    """The rule's table from chain accessors (round-1 and round-2 chains by lambda; the round-1 teacher row of seed 0)."""
    table = {}
    for v in LAM_GRID:
        r2, r1 = r2_of(v), r1_of(v)
        table[f'{v:g}'] = {'round2': {'C_fit': c_fit(r2.label_arrays('D1-C', 0)['cal'], r2.teacher_arrays(0)['cal']),
                                      'S_pop': s_pop(r2, 0)},
                           'round1': {'C_fit': (c_fit(r1.label_arrays('D1-C', 0)['cal'], teacher1['cal'])
                                                if teacher1 is not None else None), 'S_pop': s_pop(r1, 0)}}
    return table


def stage_lam(threads):
    """CPU, once: labels of the grid runs (no score), then the lambda selection rule (lam_rule) on seed 0's round 2
    -> select/lam-choice.json."""
    plan = bound()
    target = ROOT / 'select' / 'lam-choice.json'
    if target.exists():
        if int(os.environ.get('SLURM_RESTART_COUNT') or 0):
            log(f'requeued attempt: {target} exists')
            return
        raise SystemExit(f'{target} exists')
    le, thr = round0_gate()
    for v in LAM_GRID:
        for name in (lam_tag(v), f'{lam_tag(v)}-r2'):
            ct = cchain(name)
            with ct.WF.limit_threads(threads):
                ct.classify(threads)
    table = lam_table(lambda v: cchain(lam_tag(v)), lambda v: cchain(f'{lam_tag(v)}-r2'), cchain('r1t').teacher_arrays(0))
    for v in LAM_GRID:
        table[f'{v:g}']['round2']['passes_gate'] = bool(table[f'{v:g}']['round2']['S_pop'] <= thr)
    chosen, passing = lam_rule(table, thr)
    write_json(target, {'utc': now(), 'rule': lam_rule.__doc__ + ' C_fit: ' + c_fit.__doc__, 'L_e_C_S_pop': le, 'gate': thr,
                        'table': table, 'passing': passing, 'chosen_lambda': chosen, 'plan_sha256': plan['files'][0]['sha256'],
                        'runtime': runtime()}, exist_ok=False)
    log(f'lambda choice: {chosen}; gate {thr:.5f}; {json.dumps(clean(table))[:600]}')


# ------------------------------------------------------------------------------------------------ score (CPU, once)


def score_rows_c(rows_in, pairs):
    """The fate pipeline's stage_c_score computation on the given rows and pairs (cm_calibrated of the fate diagnostics,
    summarize of the pretrained-adaptation module, paired clone bootstrap of the losses, per-seed contrasts, one-sided p,
    reading)."""
    d = FD()
    ct = d.CT(1)
    wf = ct.WF
    cf = wf.M()['cf']
    Dm = wf.D()
    P = ct.pac()
    c = ct.ctx()
    rows, scores, pers = {}, {}, {}
    for name, per in rows_in.items():
        res = [(s_, Dm.cm_calibrated('C', a)) for s_, a in per]
        rows[name], scores[name] = P.summarize(res, c)
        pers[name] = res
    sc = d.SC()
    contrasts = {}
    for x, y in pairs:
        t = {k: cf.paired_clone_test(scores[y][k] - scores[x][k], c['weights']) for k in ('uncal', 'cal')}
        t['cal']['p_one_sided_greater'] = sc.one_sided(t['cal'])
        if any(s_ is not None for s_, _ in pers[x]):
            t['per_seed'] = wf.per_seed_contrast(pers[x], pers[y], c)
        ps = [v['cal'] for v in t.get('per_seed', {}).values()]
        t['reading'] = sc.AV1().reading(*t['cal']['ci95'], ps or None)
        contrasts[f'{x} - {y}'] = t
    return {'unit': {'n_clones': int(c['n']), 'n_sources': int(len(c['q']))}, 'rows': rows, 'contrasts': contrasts,
            'calibrated_constant': {'ig': Dm.cm_constant('C')['ig']}}


def existing_rows():
    d = FD()
    r1, r2 = d.CT(1), d.CT(2)
    return {'L-e-C': [(s_, r1.label_arrays('L-e-C', s_)) for s_ in SEEDS],
            'D1-C-r2': [(s_, r2.label_arrays('D1-C', s_)) for s_ in SEEDS],
            'WOT-C': [(None, r1.wot_arrays())]}


def gt_score_off(res, stand_in):
    """The existing rows (and with stand-ins, the contrasts of the stand-in rows) against the fate pipeline's
    c-score.json."""
    ref = read_json(FATE / 'score' / 'c-score.json')
    gt = {}
    for name in ('L-e-C', 'D1-C-r2', 'WOT-C'):
        a, b = res['rows'][name]['cal'], ref['rows'][name]['cal']
        gt[name] = max(abs(a['estimate'] - b['estimate']), *(abs(x - y) for x, y in zip(a['ci95'], b['ci95'])))
    if stand_in:
        for mine, theirs in (('CF-C-r2 - L-e-C', 'D1-C-r2 - L-e-C'), ('CF-C-r2 - WOT-C', 'D1-C-r2 - WOT-C'),
                             ('CF-C-r1 - L-e-C', 'D1-C - L-e-C')):
            a, b = res['contrasts'][mine]['cal'], ref['contrasts'][theirs]['cal']
            gt[f'{mine} (stand-in)'] = max(abs(a['estimate'] - b['estimate']), *(abs(x - y) for x, y in zip(a['ci95'], b['ci95'])),
                                           abs(a['p_one_sided_greater'] - b['p_one_sided_greater']))
    return {'max_abs_diff': gt, 'equal': all(v == 0.0 for v in gt.values()), 'reference': str(FATE / 'score' / 'c-score.json')}


def wording(diff, lo, hi, p_obs):
    """Reading of a paired difference: an interval that excludes 0 reads as better / worse; otherwise the difference and
    its one-sided p value in the observed direction are given."""
    if lo > 0:
        return 'better'
    if hi < 0:
        return 'worse'
    return f'{"higher" if diff > 0 else "lower"} by {abs(diff):.3f}, one-sided p = {p_obs:.2g}'


def readings(res):
    out = {'rows': {}, 'comparisons': {}}
    for name in ROW_NAMES:
        r = res['rows'][name]['cal']
        lo, hi = r['ci95']
        ps = {str(p_['seed']): p_['cal']['estimate'] for p_ in res['rows'][name].get('per_seed', []) if p_.get('seed') is not None}
        out['rows'][name] = {'label': ROW_NAMES[name], 'estimate': r['estimate'], 'ci95': [lo, hi], 'half_width': (hi - lo) / 2,
                             'per_seed': ps}
    for x, y in PAIRS:
        t = res['contrasts'][f'{x} - {y}']
        c = t['cal']
        pg = c['p_one_sided_greater']
        p_obs = pg if c['estimate'] > 0 else 1.0 - pg
        out['comparisons'][f'{x} - {y}'] = {'difference': c['estimate'], 'ci95': c['ci95'], 'p_one_sided_observed': p_obs,
                                            'per_seed': {k: v['cal'] for k, v in t.get('per_seed', {}).items()},
                                            'wording': wording(c['estimate'], c['ci95'][0], c['ci95'][1], p_obs)}
    return out


def stage_score(threads):
    """CPU, once, after every selection is written: labels of the lambda* runs, then the pre-registered day-21 readings on
    the 115 test clones -> score/score.json (refuses to run twice) and score/results.md."""
    plan = bound()
    target = ROOT / 'score' / 'score.json'
    if target.exists():
        raise SystemExit(f'{target} exists (the test clones are read once)')
    lam = lam_star()
    chains = {1: cchain(lam_tag(lam)), 2: cchain(f'{lam_tag(lam)}-r2')}
    selections = {}
    for r, ct in chains.items():
        for s_ in SEEDS:
            run_dir, ex = ct.WF.RUNS / 'D1-C' / f'seed{s_}', ct.WF.EXPORTS / f'D1-C-s{s_}'
            if not ((run_dir / 'results.json').exists() and (ex / 'summary.json').exists()):
                raise SystemExit(f'round {r} seed {s_} at lambda {lam:g} has not finished')
            bv = read_json(run_dir / 'results.json').get('best_validation') or {}
            selections[f'r{r}-s{s_}'] = {'selected_update': bv.get('epoch'), 'S_pop': bv.get('best_validation_metric'),
                                         'checkpoint_sha256': read_json(ex / 'summary.json')['checkpoint_sha256']}
        with ct.WF.limit_threads(threads):
            ct.classify(threads)
    from threadpoolctl import threadpool_limits
    with threadpool_limits(threads):
        rows = existing_rows()
        rows['CF-C-r1'] = [(s_, chains[1].label_arrays('D1-C', s_)) for s_ in SEEDS]
        rows['CF-C-r2'] = [(s_, chains[2].label_arrays('D1-C', s_)) for s_ in SEEDS]
        res = score_rows_c(rows, PAIRS)
    res['gt_score_off'] = gt_score_off(res, stand_in=False)
    res.update(readings=readings(res), lambda_choice=read_json(ROOT / 'select' / 'lam-choice.json'), selections=selections,
               plan_binding=plan, utc=now(), runtime=runtime(), row_names=ROW_NAMES, pairs=PAIRS)
    write_json(target, res, exist_ok=False)
    log(f'score written: {target}')
    stage_report()


def stage_report():
    s = read_json(ROOT / 'score' / 'score.json')
    r = s['readings']
    lines = ['# Self-coupling rounds, cost in cell-cycle-regressed coordinates, CellTag-multi: test readings '
             '(written by the report stage)', '',
             f'Day 21, {s["unit"]["n_clones"]} test clones, {s["unit"]["n_sources"]} test sources; λ* = {s["lambda_choice"]["chosen_lambda"]:g}; '
             f'score check (existing rows against the fate pipeline c-score.json): {"identical" if s["gt_score_off"]["equal"] else s["gt_score_off"]["max_abs_diff"]}',
             '', '| row | calibrated IG (± half width of the 95% interval) | seed 0 / 1 / 2 |', '|---|---|---|']
    for name, v in r['rows'].items():
        ps = v['per_seed'] or {}
        lines.append(f'| {v["label"]} | {v["estimate"]:+.3f} (±{v["half_width"]:.3f}) | '
                     + ' / '.join(f'{ps[k]:+.3f}' for k in sorted(ps)) + ' |')
    lines += ['', '| comparison | difference [95% interval] | one-sided p (observed direction) | per seed | reading |',
              '|---|---|---|---|---|']
    for k, c in r['comparisons'].items():
        lines.append(f'| {k} | {c["difference"]:+.3f} [{c["ci95"][0]:+.3f}, {c["ci95"][1]:+.3f}] | {c["p_one_sided_observed"]:.2g} | '
                     + ' / '.join(f'{c["per_seed"][x]:+.3f}' for x in sorted(c['per_seed'])) + f' | {c["wording"]} |')
    path = guard(ROOT / 'score' / 'results.md')
    path.write_text('\n'.join(lines) + '\n')
    log(f'report written: {path}')


# ------------------------------------------------------------------------------------------------ smoke (CPU)


def stage_smoke(threads, parts):
    """CPU smoke (before the plan is bound): paths, the map, the 18 commands, the lambda rule on the fate pipeline's lambda
    runs, the projection copy against tables_stage's own smoke, the regressed projection, two training updates, and the
    scorer with stand-in rows (nothing new is read)."""
    import torch
    torch.set_num_threads(threads)
    out = {'utc': now(), 'runtime': runtime()}
    if 'paths' in parts:
        r1t = cchain('r1t')
        out['paths'] = {'r1t_table_s0': str(r1t.table_path(0)), 'r1t_source_s0': str(source_run(1, 0))}
        for v in LAM_GRID:
            a, b = cchain(lam_tag(v)), cchain(f'{lam_tag(v)}-r2')
            out['paths'][lam_tag(v)] = {'r1_table': str(a.table_path(0)), 'r1_runs': str(a.WF.RUNS), 'r2_table': str(b.table_path(0)),
                                        'r2_source': str(source_run(2, 0, v)), 'r2_runs': str(b.WF.RUNS),
                                        'lambda': [a.WF.LAMBDA, b.WF.LAMBDA], 'OUT': str(a.WF.OUT)}
        Mp = the_map()
        out['map'] = map_record(Mp)
        probe = read_json(paths.work('cycle_regressed_cost', 'celltag', 'out', 'probe.json'))
        out['map']['w_dot_b_equals_cyclecost_celltag_probe'] = abs(out['map']['w_dot_b'] - probe['w_dot_b']) < 1e-12
        out['recipe'] = {f'{lam_tag(v)}|r{r}|s{s_}': shlex.join(check_recipe(r, s_, v)) for v in LAM_GRID for r in (1, 2) for s_ in SEEDS}
        out['round0_gate'] = round0_gate()
        d = FD()
        ref = read_json(FATE / 'C' / 'out' / 'lam-choice.json')
        table = lam_table(lambda v: d.CT(1) if v == 1.0 else d.CTL(lam_tag(v), 1),
                          lambda v: d.CT(2) if v == 1.0 else d.CTL(lam_tag(v), 2), d.CT(1).teacher_arrays(0))
        same = {f'{v:g}': (table[f'{v:g}']['round2']['C_fit'] == ref['table'][f'{v:g}']['round2']['C_fit']
                           and table[f'{v:g}']['round2']['S_pop'] == ref['table'][f'{v:g}']['round2']['S_pop']) for v in LAM_GRID}
        chosen, passing = lam_rule(table, out['round0_gate'][1])
        out['lam_rule_on_amendment7'] = {'round2_values_equal': same, 'chosen': chosen, 'passing': passing,
                                         'amendment7_chosen': ref['chosen_lambda'],
                                         'round1_C_fit_lambda1': [table['1']['round1']['C_fit'], ref['table']['1']['round1']['C_fit']]}
        log(f'paths, map, 18 commands, lambda rule on the fate pipeline runs: {json.dumps(clean(out["lam_rule_on_amendment7"]))}')
        if not (all(same.values()) and chosen == ref['chosen_lambda']):
            raise SystemExit('the lambda rule does not reproduce the fate pipeline choice')
    if 'tables' in parts:
        device = torch.device('cpu')
        r1t = cchain('r1t')
        before = set((ROOT / 'scratch').glob('smoke-c-tables-*'))
        r1t.tables_stage(0, smoke=True, source=source_run(1, 0))            # the core's own code path
        orig = sorted(set((ROOT / 'scratch').glob('smoke-c-tables-*')) - before)[-1] / 'D1C-r1-s0.npz'
        P = prepare(r1t, smoke=True)
        pred, build = predictions(r1t, P, source_run(1, 0), 0, device)
        tf = transforms(device)
        res = {}
        with torch.no_grad():
            tabA, _, _, infoA, _ = project(r1t, P, pred, device, tf['identity'])
            tabB, _, _, infoB, _ = project(r1t, P, pred, device, tf['regressed'])
        with np.load(orig) as z:
            res['copy_vs_tables_stage_max_abs_float32'] = {k: max_abs_chunked(v[2], z[f'{k}__conditional']) for k, v in tabA.items()}
        res['regressed_rows'] = {k: {'finite': bool(np.isfinite(v[2]).all()),
                                     'row_sum_max_dev': float(np.abs(v[2].astype(np.float64).sum(1) - 1).max()),
                                     'max_abs_vs_identity': max_abs_chunked(v[2], tabA[k][2])} for k, v in tabB.items()}
        res['medians'] = {'identity': infoA['medians'], 'regressed': infoB['medians']}
        res['prediction_seeds'] = build['prediction_seeds']
        out['tables'] = res
        log(f'tables smoke: {json.dumps(clean(res))[:900]}')
        if max(res['copy_vs_tables_stage_max_abs_float32'].values()) != 0.0:
            raise SystemExit('the projection copy differs from tables_stage on the smoke subset')
    if 'train' in parts:
        ct = cchain('L1')
        before = set((ROOT / 'scratch').glob('smoke-c-table-*'))
        ct.smoke_table()
        table = sorted(set((ROOT / 'scratch').glob('smoke-c-table-*')) - before)[-1] / 'uniform.npz'
        ct.smoke('D1-C', table)
        out['train'] = {'table': str(table), 'smoke_runs': sorted(str(p_) for p_ in (ROOT / 'scratch').glob('smoke-c-D1-C-*'))}
    if 'score' in parts:
        d = FD()
        from threadpoolctl import threadpool_limits
        with threadpool_limits(threads):
            rows = existing_rows()
            rows['CF-C-r1'] = [(s_, d.CT(1).label_arrays('D1-C', s_)) for s_ in SEEDS]     # stand-ins: the existing rounds
            rows['CF-C-r2'] = rows['D1-C-r2']
            res = score_rows_c(rows, PAIRS)
        out['score_gt_score_off'] = gt_score_off(res, stand_in=True)
        out['score_readings_keys'] = list(readings(res)['comparisons'])
        log(f'score smoke (stand-in rows): {json.dumps(clean(out["score_gt_score_off"]))}')
        if not out['score_gt_score_off']['equal']:
            raise SystemExit('the score check failed')
    write_json(ROOT / 'smoke' / f'smoke-{"-".join(parts)}.json', out)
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
