#!/usr/bin/env python3
"""Scores, diagnostics and figure exports of the main self-coupling chains, computed on the CPU.

The main LARRY chain is round 0 (population training) followed by self-coupling rounds 1 and 2 with lambda* = 1 and the
projection cost in cell-cycle-regressed coordinates (experiments.self_coupling.rounds_larry); the main CellTag-multi chain
has lambda* = 3 (experiments.self_coupling.rounds_celltag_multi).  This module recomputes, with the scorers and exporters
of the fate pipeline (experiments.fate.pipeline, experiments.fate.figure_computations) and unchanged code paths, every
CPU-side quantity of those chains, and writes them under ROOT in the file formats and names that the figures read
(record/out/, record/exports/, record/explore/).  The rounds of the ablation module (experiments.self_coupling.ablations)
enter the final files once their labels exist (--final).

Stages (python -m experiments.analyses.main_chain_exports <stage> ...):
  grid         --seed S [--part main|k256|off|k256off]: the projection-sensitivity grid (the teacher-grid settings of
               experiments.self_coupling.diagnostics, same names) with the projection cost in the regressed coordinates
               T(x) = x - a - (w.x + c) b; the round-1 part from round 0, the round-2 part from the new round 1.  The K = 64
               and K = 16 samples are the stored table predictions of the self-coupling rounds (same seeds, identical GPU
               draws); the K = 256 samples come from stage k256-gpu.  Checks: the base rows equal the stored teacher rows
               of the rounds; part off: the identity map on the same samples reproduces the fate pipeline's stored grid
               base row; part k256off: the same for the K = 256 row (descriptive)
  k256-gpu     GPU, sampling only: the K = 256 samples of round 0, seeds 0-2 -> grid/k256gpu/
  grid-score   the fate pipeline's grid scoring on these grids -> record/out/grid-score.json
  r50          --seed S [--off]: exact refits (ten rounds) from the new round-1 table, kernel distances in the regressed
               coordinates -> record/out/r50-s<S>.json; --off: the unchanged code path on the fate pipeline's table
               (rounds 1-2) reproduces its stored r50-s<S>.json
  celltag      [--off]: record/out/c-score.json, the CellTag-multi rows (stored round 0 and WOT rows, the new rounds 1
               and 2 and the teacher rows of their tables); --off reproduces the fate pipeline's stored c-score.json
  score-partial, pop-partial, diag-partial   the fate pipeline's score, population and diagnostic stages on the rows of
               the new chain -> record/stage/*-partial.json (record/out/*.json with --final); rows that the new chain
               does not change must equal the stored files (1e-9)
  dist-exports the per-source fate distributions of every row -> record/exports/
  fig          --task t1|t2|t3|t6|t7 [--extra fig4e]: the figure computations on the rows of the new chain
  values-subset  --mirror <record dir> --fate-splits <fate-splits.json>: the values the exploratory analyses check
  pop-tagcheck the day-6 population energy of rounds 1 and 2 under both row-name spellings (a check, not a reading)
  gpu-ready    exit status 0 once every row of the ablation module is written

At most 8 threads; every write lies under ROOT (environment variable CFMAIN_CPU_ROOT, default work/main_chain_exports).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np

from experiments.common import paths
from experiments.common.io import git_head, now, read_json

ROOT = Path(os.environ.get('CFMAIN_CPU_ROOT', str(paths.work('main_chain_exports'))))
REC = ROOT / 'record'                                     # same layout as the fate pipeline's record
FATE = paths.work('fate')                                 # fate pipeline workspace (read only)
CF = paths.work('self_coupling_rounds')                   # LARRY and CellTag-multi self-coupling rounds (read only)
CF_LAM = 'L1'                                             # the main LARRY chain at lambda* = 1
CFC_LAM = 'L3'                                            # the main CellTag-multi chain at lambda* = 3
SEEDS = (0, 1, 2)
GATE_TOL = 1e-9
_M = {}


def log(msg):
    print(f'[main-chain-exports {time.strftime("%H:%M:%S")}] {msg}', flush=True)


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
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, Path):
        return str(v)
    return v


def guard(path):
    p = Path(path).resolve()
    if ROOT.resolve() not in p.parents:
        raise SystemExit(f'{p} lies outside {ROOT}')
    return Path(path)


def write_json(path, value, once=False):
    path = guard(path)
    if once and path.exists():
        raise SystemExit(f'{path} exists (written once)')
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.tmp{os.getpid()}')
    tmp.write_text(json.dumps(clean(value), indent=1, ensure_ascii=False) + '\n')
    tmp.replace(path)


def save_npz(path, once=True, **arrays):
    path = guard(path)
    if once and path.exists():
        raise SystemExit(f'{path} exists (written once)')
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.tmp{os.getpid()}.npz')
    np.savez(tmp, **arrays)
    tmp.replace(path)
    return sha(path)


def save_npy(path, a):
    path = guard(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.tmp{os.getpid()}.npy')
    np.save(tmp, a)
    tmp.replace(path)


def runtime():
    return {'utc': now(), 'host': os.uname().nodename, 'modules_from': str(paths.repo('experiments')),
            'modules_head': git_head(paths.repo()), 'core_head': git_head(paths.repo('src', 'cellworldmodel')),
            'script_sha256': sha(Path(__file__).resolve()),
            'threads': os.environ.get('OMP_NUM_THREADS')}


def load_module(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# The record stores the main chain's rows under the names the fate pipeline's scorer gives the rows at its selected
# lambda ('D1-r1-L3', 'D1-r2-L3', 'T-D1-r2-L3': NEW_ROWS, NAME_MAP). The lambda of those names is fixed here, so that
# assembling the record does not depend on the fate pipeline's own lambda selection (FATE/W/out/lam-choice.json).
RECORD_ROW_LAMBDA = 3.0


def FD():
    from experiments.fate import pipeline as d
    if Path(d.FATE) != FATE:
        raise SystemExit(f'the fate pipeline reads {d.FATE}, expected {FATE}')
    d.lam_star = lambda: RECORD_ROW_LAMBDA          # the scorer's star map and the figure rows follow these names
    return d


def CFM():
    """The LARRY self-coupling rounds module, used here only for its regressed-coordinate transform."""
    from experiments.self_coupling import rounds_larry
    return rounds_larry


def limit_threads(n):
    import torch
    torch.set_num_threads(n)
    from threadpoolctl import threadpool_limits
    return threadpool_limits(limits=n)


# ------------------------------------------------------------------------------------------------ teacher grid


def grid_setup():
    """The objects the teacher grid of the self-coupling diagnostics builds before its predictions (same calls), with
    the fate pipeline's scorer patched in as its teacher-grid stage does."""
    if 'G' in _M:
        return _M['G']
    d = FD()
    dg = d.DG()
    dg.WF.addendum_bound = d.bound
    WF = dg.WF
    from experiments.self_coupling import celltag_multi as C
    C.WF = WF
    mods = WF.M()
    diag, ef = mods['diag'], mods['ef']
    ctx = diag.Context()
    vctx = ef.val_context(ctx, ef.load_evalsets()[0])
    meta = WF.metadata()
    t = meta['time'].astype(float).to_numpy()
    split = meta['split'].astype(str).to_numpy()
    keep = WF.pool_keep(len(t))
    pool4 = np.where(np.isclose(t, 4.0) & (split == 'train') & keep)[0]
    pool6 = np.where(np.isclose(t, 6.0) & (split == 'train') & keep)[0]
    d4 = np.sort(np.random.default_rng(WF.WOT_DRAW_SEEDS[0]).choice(pool4, WF.WOT_DRAWS, replace=False))
    d6 = np.sort(np.random.default_rng(WF.WOT_DRAW_SEEDS[1]).choice(pool6, WF.WOT_DRAWS, replace=False))
    G = SimpleNamespace(d=d, dg=dg, WF=WF, C=C, params0=diag.PARAMETERS['wot'], ctx=ctx, vctx=vctx, g=ctx.growth(),
                        coarse=ctx.coarse, Xr=WF.rep_array(), pool4=pool4, d4=d4, d6=d6, pos_d4=np.searchsorted(pool4, d4))
    _M['G'] = G
    return G


SAMPLE_DIRS = {'L-e': lambda s: CF / 'samples' / 'r1t' / f'r1-s{s}', 'D1-r1': lambda s: CF / 'samples' / CF_LAM / f'r2-s{s}'}
SOURCE_RUNS = {'L-e': lambda s: FATE / 'W' / 'runs' / 'L-e' / f'seed{s}',
               'D1-r1': lambda s: CF / 'W' / CF_LAM / 'runs' / 'D1-r1' / f'seed{s}'}
ROUND_OF = {'L-e': 1, 'D1-r1': 2}


def stored_samples(G, model_name, seed):
    """The stored K = 64 table predictions of the self-coupling rounds for the model (val24, test24 and the pool4 ->
    chain46 subset), checked: file sha256, rows, prediction seeds and source checkpoint."""
    sd = SAMPLE_DIRS[model_name](seed)
    rec = read_json(sd / 'samples.json')
    with np.load(sd / 'rows.npz') as z:
        if not (np.array_equal(z['val2'], G.vctx.test_rows) and np.array_equal(z['test2'], G.ctx.test_rows)
                and np.array_equal(z['pool4'], G.pool4)):
            raise SystemExit(f'{sd}: rows differ from the grid setup')
    base = G.WF.PRED_SEED + 1000 * ROUND_OF[model_name] + 10 * seed
    seeds_rec = rec.get('prediction_seeds') or rec.get('build', {}).get('prediction_seeds')
    if seeds_rec is not None and (seeds_rec.get('val24'), seeds_rec.get('test24'), seeds_rec.get('46')) != (base + 3, base + 4, base + 2):
        raise SystemExit(f'{sd}: prediction seeds differ from the grid seeds')
    from experiments.common.weights import same_weights
    ckpt = G.WF.evaluator().selected_checkpoint(SOURCE_RUNS[model_name](seed))
    ck = rec.get('source_checkpoint_sha256') or rec.get('build', {}).get('source_checkpoint_sha256')
    if ck is not None and not same_weights(ckpt, ck):
        raise SystemExit(f'{sd}: source checkpoint differs')
    p = {}
    for key in ('val24', 'test24', '46'):
        path = sd / f'{key}.npy'
        if sha(path) != rec['files'][key]['sha256']:
            raise SystemExit(f'{path} changed')
        p[key] = np.load(path)
    k = int(rec['k'])
    p['chain46'] = p.pop('46').reshape(len(G.pool4), k, -1)[G.pos_d4].reshape(-1, G.Xr.shape[1])
    return p, {'dir': str(sd), 'k': k, 'base_seed': base, 'checkpoint_sha256': sha(ckpt),
               'files_sha256': {k_: rec['files'][k_]['sha256'] for k_ in ('val24', 'test24', '46')}}


K256_PLAN = (('val24_256', 'val', 103), ('test24_256', 'test', 104), ('chain46_256', 'chain', 102))


def k256_rows(G, which):
    return {'val': G.vctx.test_rows, 'test': G.ctx.test_rows, 'chain': G.d4}[which]


def stage_k256_gpu():
    """GPU (sampling only): the teacher grid's three K = 256 calls of round 0 for seeds 0-2, unchanged (one predict call
    each, seeds PRED_SEED + 1000 + 10 seed + 103 / 104 / 102) -> grid/k256gpu/s<seed>/<key>.npy and samples.json. No
    projection and no score here."""
    import torch
    from cellworldmodel.evaluation.prediction import ScaledNoiseGenerator
    if not torch.cuda.is_available():
        raise SystemExit('k256-gpu needs its GPU allocation')
    device = torch.device('cuda')
    G = grid_setup()
    ET = G.WF.evaluator()
    props = torch.cuda.get_device_properties(0)
    for seed in SEEDS:
        out_dir = ROOT / 'grid' / 'k256gpu' / f's{seed}'
        if (out_dir / 'samples.json').exists():
            log(f'k256 seed {seed}: exists')
            continue
        run = SOURCE_RUNS['L-e'](seed)
        ckpt = ET.selected_checkpoint(run)
        model, _ = ET.load_our_model(run, G.Xr.shape[1], device, checkpoint_path=ckpt)
        wrapped = ScaledNoiseGenerator(model, 1.0, source_chunk=G.WF.SOURCE_CHUNK).eval()
        base = G.WF.PRED_SEED + 1000 + 10 * seed
        files = {}
        t0 = time.time()
        for key, which, off in K256_PLAN:
            x = ET.predict(wrapped, G.Xr[k256_rows(G, which)], 2.0, 256, device, base + off)
            if not np.isfinite(x).all():
                raise SystemExit(f'non-finite K 256 samples {key}')
            save_npy(out_dir / f'{key}.npy', x)
            files[key] = {'shape': list(x.shape), 'dtype': str(x.dtype), 'sha256': sha(out_dir / f'{key}.npy'),
                          'seed': base + off, 'n_sources': int(len(k256_rows(G, which)))}
        del model, wrapped
        torch.cuda.empty_cache()
        write_json(out_dir / 'samples.json', {'seed': seed, 'base_seed': base, 'k': 256, 'files': files,
                                              'checkpoint': str(ckpt), 'checkpoint_sha256': sha(ckpt),
                                              'gpu': torch.cuda.get_device_name(0), 'sm_count': props.multi_processor_count,
                                              'seconds': time.time() - t0, 'slurm_job': os.environ.get('SLURM_JOB_ID'),
                                              'runtime': runtime()})
        log(f'k256 seed {seed}: {time.time() - t0:.0f} s')


def k256_samples(G, seed):
    """The GPU-generated K = 256 samples of the seed (sha256 checked)."""
    from experiments.common.weights import same_weights
    out_dir = ROOT / 'grid' / 'k256gpu' / f's{seed}'
    rec = read_json(out_dir / 'samples.json')
    if not same_weights(G.WF.evaluator().selected_checkpoint(SOURCE_RUNS['L-e'](seed)), rec['checkpoint_sha256']):
        raise SystemExit('K 256 samples: checkpoint differs')
    p = {}
    for key, which, _ in K256_PLAN:
        path = out_dir / f'{key}.npy'
        if sha(path) != rec['files'][key]['sha256']:
            raise SystemExit(f'{path} changed')
        p[key] = np.load(path)
        if p[key].shape[0] != len(k256_rows(G, which)) * 256:
            raise SystemExit(f'{path}: wrong shape')
    return p, rec


def grid_one(G, samples, k_of, name, spec, transform, Y4, Y6):
    """One GRID setting: the teacher grid's loop body (kernel_d1, sinkhorn_c, growth masses, the day-4 draws' chain)
    with the cost coordinates given by transform (samples and observed later cells)."""
    import torch
    WF, C = G.WF, G.C
    model_name, ef_, lam, k, gs = spec
    T_ = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float64))      # noqa: E731
    params = {**G.params0, 'lambda1': lam[0], 'lambda2': lam[1]}
    eps = float(G.params0['epsilon']) * ef_
    gg = G.g * gs

    def masses(rows):
        a = np.exp(2.0 * gg[rows])
        return torch.from_numpy(a / a.sum())

    def smp(key):
        if k == 256:
            return transform(T_(samples['k256'][f'{key}_256'])), 256
        arr = samples[model_name][key].reshape(-1, k_of[model_name], G.Xr.shape[1])[:, :k].reshape(-1, G.Xr.shape[1])
        return transform(T_(arr)), k
    started = time.time()
    bunif = torch.full((len(G.d4),), 1.0 / len(G.d4), dtype=torch.float64)
    onehot4, onehot6 = T_(WF.P2.onehot6(G.coarse[G.d4])), T_(WF.P2.onehot6(G.coarse[G.d6]))
    s46, kk = smp('chain46')
    K46, m46 = C.kernel_d1(s46, kk, Y6, eps)
    del s46
    chain, inf46 = C.sinkhorn_c(masses(G.d4), bunif, K46, params)
    del K46
    arrays, steps = {}, {'chain': {kk_: inf46.get(kk_) for kk_ in ('method', 'iterations_logged', 'mass')}, 'medians': {'chain46': m46}}
    for kind, c_, key in (('val', G.vctx, 'val24'), ('test', G.ctx, 'test24')):
        s24, kk = smp(key)
        K24, m24 = C.kernel_d1(s24, kk, Y4, eps)
        del s24
        pi, inf = C.sinkhorn_c(masses(c_.test_rows), bunif, K24, params)
        del K24
        c24 = WF.rownorm(pi)
        del pi
        f4 = (c24 @ onehot4).numpy()
        f6 = (c24 @ chain @ onehot6).numpy()
        f6 = f6 / f6.sum(1, keepdims=True)
        arrays[f'{kind}_t4'], arrays[f'{kind}_t6'] = f4[c_.source_pos], f6[c_.source_pos]
        steps[kind] = {kk_: inf.get(kk_) for kk_ in ('method', 'iterations_logged', 'mass')}
        steps['medians'][key] = m24
    rec = {'model': model_name, 'eps': eps, 'lambda': list(lam), 'K': k, 'growth_scale': gs, 'steps': steps,
           'seconds': round(time.time() - started, 1)}
    return arrays, rec


def teacher_file(name, seed):
    p = {'T-CF-r1': CF / 'W' / 'r1t' / 'out' / 'teachers' / f'D1-r1-s{seed}.npz',
         'T-CF-r2': CF / 'W' / CF_LAM / 'out' / 'teachers' / f'D1-r2-s{seed}.npz'}[name]
    if sha(p) != read_json(p.with_suffix('.json'))['teacher_sha256']:
        raise SystemExit(f'{p} changed')
    with np.load(p) as z:
        return {k: z[k] for k in ('test_t4', 'test_t6', 'val_t4', 'val_t6')}


def stage_grid(seed, part, threads):
    """See the module docstring. part main: every GRID setting except K 256 (-> grid/parts/s<seed>-main.npz); k256: the
    K 256 setting (-> grid/parts/s<seed>-k256.npz); off: the identity map's base row against the fate pipeline's stored
    grid of the seed (-> gate/grid-off-s<seed>.json). The full grid file out/teacher-grid/grid-s<seed>.npz (same format
    and setting order as the fate pipeline's) is assembled when both parts exist."""
    import torch
    with limit_threads(threads):
        G = grid_setup()
        GRID = G.dg.GRID
        tr = CFM().transforms(torch.device('cpu'))
        transform = tr['identity'] if part in ('off', 'k256off') else tr['regressed']
        T_ = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float64))      # noqa: E731
        Y4, Y6 = transform(T_(G.Xr[G.d4])), transform(T_(G.Xr[G.d6]))
        samples, k_of, src = {}, {}, {}
        names = {'main': [n for n, v in GRID.items() if v[3] != 256], 'k256': [n for n, v in GRID.items() if v[3] == 256],
                 'off': ['base (= T-D1-r1)'], 'k256off': ['K 256 (R61)']}[part]          # the stored round-2 base came from its own round 1
        for model_name in sorted({GRID[n][0] for n in names}):
            if part in ('k256', 'k256off'):
                continue
            samples[model_name], src[model_name] = stored_samples(G, model_name, seed)
            k_of[model_name] = src[model_name]['k']
        if part in ('k256', 'k256off'):
            samples['k256'], src['k256'] = k256_samples(G, seed)
        arrays_all, settings = {}, {}
        cache = ROOT / 'grid' / 'cache' / f's{seed}-{part}'
        for i, name in enumerate(names):
            cp = cache / f'{i:02d}.npz'
            if cp.exists():                                 # a setting finished by an earlier attempt of this part
                with np.load(cp) as z:
                    arrays_all[name] = {k: z[k] for k in z.files}
                settings[name] = read_json(cp.with_suffix('.json'))
                continue
            if (cache / f'{i:02d}.failed.json').exists():
                settings[name] = read_json(cache / f'{i:02d}.failed.json')
                continue
            try:
                arrays, rec = grid_one(G, samples, k_of, name, GRID[name], transform, Y4, Y6)
            except SystemExit as e:                           # as teacher_grid(skip_lost_mass=True): recorded, not fatal
                if 'lost all mass' not in str(e):
                    raise
                spec = GRID[name]
                settings[name] = {'model': spec[0], 'eps': float(G.params0['epsilon']) * spec[1], 'lambda': list(spec[2]),
                                  'K': spec[3], 'growth_scale': spec[4], 'failed': str(e)}
                write_json(cache / f'{i:02d}.failed.json', settings[name])
                log(f'grid seed {seed} {part} {name}: not computable ({e})')
                continue
            arrays_all[name], settings[name] = arrays, rec
            save_npz(cp, once=False, **arrays)
            write_json(cp.with_suffix('.json'), rec)
            log(f'grid seed {seed} {part} {name}: {rec["seconds"]} s')
    if part in ('off', 'k256off'):
        nm = names[0]
        with np.load(FATE / 'W' / 'lam' / 'L3' / 'out' / 'teacher-grid' / f'grid-s{seed}.npz') as z:
            order = read_json(FATE / 'W' / 'lam' / 'L3' / 'out' / 'teacher-grid' / f'grid-s{seed}.json')['arrays']['order']
            i = order.index(nm)
            diff = max(float(np.abs(arrays_all[nm][k] - z[f'{i}|{k}']).max()) for k in arrays_all[nm])
        res = {'seed': seed, 'setting': nm, 'max_abs_diff': diff, 'tolerance': GATE_TOL, 'pass': diff <= GATE_TOL,
               'fatal': part == 'off', 'samples': src, 'runtime': runtime()}
        write_json(ROOT / 'gate' / f'grid-{part}-s{seed}.json', res)
        log(f'grid {part} check, seed {seed}: {diff:.3g}')
        if part == 'off' and not res['pass']:
            raise SystemExit('grid check failed: the identity map does not reproduce the stored base row')
        return
    gates = {}
    for name, stored in (('base (= T-D1-r1)', 'T-CF-r1'), ('round 2 base (= T-D1-r2)', 'T-CF-r2')):
        if name in arrays_all:
            ref = teacher_file(stored, seed)
            gates[name] = max(float(np.abs(arrays_all[name][k] - ref[k]).max()) for k in ref)
    flat = {f'{name}|{k}': v for name, arrays in arrays_all.items() for k, v in arrays.items()}
    h = save_npz(ROOT / 'grid' / 'parts' / f's{seed}-{part}.npz', **flat)
    write_json(ROOT / 'grid' / 'parts' / f's{seed}-{part}.json', {'seed': seed, 'part': part, 'sha256': h, 'settings': settings,
                                                                  'gates': gates, 'samples': src, 'runtime': runtime()})
    log(f'grid seed {seed} {part}: gates {gates}')
    if any(v > GATE_TOL for v in gates.values()):
        raise SystemExit(f'grid base-row check failed: {gates}')
    assemble_grid(seed)


def assemble_grid(seed):
    """out/teacher-grid/grid-s<seed>.npz / .json in the fate pipeline's format (keys '<i>|<array>' in GRID order) once
    both parts exist."""
    parts = {p: ROOT / 'grid' / 'parts' / f's{seed}-{p}.npz' for p in ('main', 'k256')}
    if not all(p.exists() for p in parts.values()):
        return
    G = grid_setup()
    arrays, settings, gates = {}, {}, {}
    for p, path in parts.items():
        rec = read_json(path.with_suffix('.json'))
        if sha(path) != rec['sha256']:
            raise SystemExit(f'{path} changed')
        with np.load(path) as z:
            for key in z.files:
                name, arr = key.split('|')
                arrays.setdefault(name, {})[arr] = z[key]
        settings.update(rec['settings'])
        gates.update(rec['gates'])
    order = [n for n in G.dg.GRID if n in arrays]
    target = REC / 'out' / 'teacher-grid' / f'grid-s{seed}.npz'
    h = save_npz(target, **{f'{i}|{k}': v for i, n in enumerate(order) for k, v in arrays[n].items()})
    write_json(target.with_suffix('.json'), {'utc': now(), 'seed': seed, 'settings': settings, 'gates': gates,
                                             'arrays': {'file': str(target), 'sha256': h, 'order': order},
                                             'cost_coordinates': 'cycle-regressed (arm B map of cycle_regressed_cost.py)', 'runtime': runtime()})
    log(f'grid seed {seed} assembled: {len(order)} settings')


def stage_grid_score(threads):
    """The fate pipeline's grid scoring on this module's grid directory (the same scorer and pairs)."""
    gdir = REC / 'out' / 'teacher-grid'
    target = REC / 'out' / 'grid-score.json'
    if target.exists():
        raise SystemExit(f'{target} exists (written once)')
    with limit_threads(threads):
        d = FD()
        sc = d.SC()
        rows, gates, names, failed = {}, {}, None, {}
        for s_ in SEEDS:
            rec = read_json(gdir / f'grid-s{s_}.json')
            if sha(gdir / f'grid-s{s_}.npz') != rec['arrays']['sha256']:
                raise SystemExit(f'grid-s{s_}.npz changed')
            names = names or list(rec['arrays']['order'])
            if list(rec['arrays']['order']) != names:
                raise SystemExit('grid settings differ between seeds')
            with np.load(gdir / f'grid-s{s_}.npz') as z:
                for i, name in enumerate(names):
                    rows.setdefault(f'grid: {name}', []).append(
                        (s_, {k: z[f'{i}|{k}'] for k in ('test_t4', 'test_t6', 'val_t4', 'val_t6')}))
            gates[str(s_)] = rec['gates']
            for name, r_ in rec['settings'].items():
                if 'failed' in r_:
                    failed.setdefault(name, {})[str(s_)] = r_['failed']
        r1, r2, h2 = 'base (= T-D1-r1)', 'round 2 base (= T-D1-r2)', 'halving round 2: h^2 / 4 (R36)'
        pairs = [(f'grid: {n}', f'grid: {r1}') for n in names if n not in (r1, r2, h2)]
        pairs += [(f'grid: {h2}', f'grid: {r2}'), (f'grid: {r2}', f'grid: {r1}')]
        cal = sc.CalEval(d.pool_masks()['partner'])
        res = sc.score_rows(rows, pairs, cal=cal, other_pairs=[])
    res.update(utc=now(), runtime=runtime(), base_row_gates=gates, lam=f'new chain (self-coupling rounds, chain {CF_LAM})', grid_dir=str(gdir),
               settings=names, not_computable=failed, cost_coordinates='cycle-regressed (arm B map of cycle_regressed_cost.py)')
    write_json(target, res, once=True)
    log(f'grid scored -> {target}')


# ------------------------------------------------------------------------------------------------ exact refits


def stage_r50(seed, threads, off=False):
    """Exact refits of the self-coupling diagnostics (copied) with the fate pipeline's scorer; the table is the new
    round-1 table and the kernel distances between the day-4 / day-6 draws are taken in the regressed coordinates. off:
    the fate pipeline's table and raw coordinates, rounds 1-2, against its stored r50-s<seed>.json."""
    import torch
    from sklearn.neighbors import NearestNeighbors
    d = FD()
    dg = d.DG()
    WF = dg.WF
    rounds = 2 if off else 10
    target = (ROOT / 'gate' / f'r50-off-s{seed}.json') if off else (REC / 'out' / f'r50-s{seed}.json')
    if target.exists():
        raise SystemExit(f'{target} exists (written once)')
    with limit_threads(threads):
        undo = d.amendment1_diag(dg)
        try:
            Dm = WF.D()
            mods = WF.M()
            diag, ef = mods['diag'], mods['ef']
            params = diag.PARAMETERS['wot']
            eps0 = float(params['epsilon'])
            ctx = diag.Context()
            g = ctx.growth()
            vctx = ef.val_context(ctx, ef.load_evalsets()[0])
            Xr = WF.rep_array().astype(np.float64)
            if off:
                path = WF.TABLES / f'D1-r1-s{seed}.npz'
                transform = lambda x: x                                                  # noqa: E731
            else:
                path = CF / 'W' / 'r1t' / 'tables' / f'D1-r1-s{seed}.npz'
                transform = CFM().transforms(torch.device('cpu'))['regressed']
            with np.load(path) as z:
                src2, d4 = z['2_4__source_rows'], z['2_4__target_rows']
                d6 = z['2_6__target_rows']
                Q24 = torch.from_numpy(z['2_4__conditional'].astype(np.float64))
                pool4 = z['4_6__source_rows']
                pos = np.searchsorted(pool4, d4)
                Q46 = torch.from_numpy(z['4_6__conditional'][pos].astype(np.float64))
            kept = np.load(WF.SPACE_CFG[WF.SPACE]['kept_rows'])
            src2, d4, d6, pool4 = kept[src2], kept[d4], kept[d6], kept[pool4]
            mu, sd = WF.standardization(WF.rep_array(), WF.metadata()['split'].astype(str).to_numpy())
            zs = ((WF.rep_array() - mu) / sd).astype(np.float32)
            nn = NearestNeighbors(n_neighbors=20).fit(zs[src2])
            nbr = {kind: nn.kneighbors(zs[c.test_rows], return_distance=False) for kind, c in (('test', ctx), ('val', vctx))}

            def gram(Y):
                dd = torch.cdist(Y, Y) ** 2
                flat = dd.flatten()
                idx = torch.randperm(flat.numel(), generator=torch.Generator().manual_seed(0))[:2_000_000]
                return dd, float(flat[idx].median())
            D4, m4 = gram(transform(torch.from_numpy(Xr[d4])))
            D6, m6 = gram(transform(torch.from_numpy(Xr[d6])))
            a2 = torch.from_numpy(np.exp(2.0 * g[src2]) / np.exp(2.0 * g[src2]).sum())
            a4 = torch.from_numpy(np.exp(2.0 * g[d4]) / np.exp(2.0 * g[d4]).sum())
            b = torch.full((len(d4),), 1.0 / len(d4), dtype=torch.float64)
            onehot4 = torch.from_numpy(WF.P2.onehot6(ctx.coarse[d4]))
            onehot6 = torch.from_numpy(WF.P2.onehot6(ctx.coarse[d6]))
            out = {'utc': now(), 'seed': seed, 'halving': False, 'rounds': {}, 'm0': {'day4': m4, 'day6': m6},
                   'table': str(path), 'table_sha256': sha(path),
                   'cost_coordinates': 'identity (gate)' if off else 'cycle-regressed (arm B map of cycle_regressed_cost.py)'}
            chain = None
            for r in range(1, rounds + 1):
                started = time.time()
                if r > 1:
                    K24 = Q24 @ torch.exp(-D4 / (eps0 * m4))
                    pi, _ = WF.sinkhorn_kernel(a2, b, torch.log(K24), {**params, 'epsilon': eps0})
                    Q24 = pi / pi.sum(1, keepdim=True)
                    K46 = Q46 @ torch.exp(-D6 / (eps0 * m6))
                    pi46, _ = WF.sinkhorn_kernel(a4, b, torch.log(K46), {**params, 'epsilon': eps0})
                    Q46 = pi46 / pi46.sum(1, keepdim=True)
                    chain = pi46
                    del K24, K46, pi
                P46 = chain if chain is not None else (a4[:, None] * Q46)
                arrays = {}
                for kind, c in (('test', ctx), ('val', vctx)):
                    q24 = torch.stack([Q24[torch.from_numpy(nb)].mean(0) for nb in nbr[kind]])
                    f4 = (q24 @ onehot4).numpy()
                    f6 = (q24 @ P46 @ onehot6).numpy()
                    f6 = f6 / f6.sum(1, keepdims=True)
                    arrays[f'{kind}_t4'], arrays[f'{kind}_t6'] = f4[c.source_pos], f6[c.source_pos]
                ent = -(Q24 * torch.log(torch.where(Q24 > 0, Q24, torch.ones_like(Q24)))).sum(1)
                rec = {'eps': eps0, 'effective_targets_median': float(torch.median(ent.exp())),
                       'seconds': round(time.time() - started, 1)}
                for T in dg.ENDS:
                    rr = Dm.weinreb_calibrated(arrays, f'r50-{r}', T, 'first')
                    rec[f'day{int(T)}'] = {'cal': rr['cal']['estimate'], 'cal_ci95': rr['cal']['ci95'], 'uncal': rr['uncal']['estimate']}
                out['rounds'][str(r)] = rec
                log(f'r50{" off" if off else ""} seed {seed} round {r}: day 6 {rec["day6"]["cal"]:+.4f} ({rec["seconds"]} s)')
        finally:
            undo()
    if off:
        ref = read_json(FATE / 'W' / 'out' / f'r50-s{seed}.json')
        diff = max(abs(out['rounds'][r]['day' + str(T)]['cal'] - ref['rounds'][r]['day' + str(T)]['cal'])
                   for r in out['rounds'] for T in (6, 4))
        out.update(gate={'max_abs_diff_cal': diff, 'tolerance': GATE_TOL, 'pass': diff <= GATE_TOL})
        write_json(target, out, once=True)
        log(f'exact-refit reproduction check, seed {seed}: {diff:.3g}')
        if diff > GATE_TOL:
            raise SystemExit('exact-refit reproduction check failed')
        return
    out['runtime'] = runtime()
    write_json(target, out, once=True)


# ------------------------------------------------------------------------------------------------ CellTag-multi


CC = CF / 'celltag'                                       # CellTag-multi self-coupling rounds (read only)


def c_new_rows(ct):
    """The new CellTag-multi chain (lambda* = 3): rounds 1 and 2 from their labels (the label_arrays rule: K = 64 atlas
    labels -> class fractions), the teacher rows of its round-1 and round-2 tables (test and cal)."""
    lam = read_json(CC / 'select' / 'lam-choice.json')
    if float(lam.get('chosen_lambda', lam.get('lambda_star', -1))) != 3.0:
        raise SystemExit(f'lambda* of the new CellTag-multi chain is not 3: {lam.get("chosen_lambda")}')
    t = ct.task()
    src = ct.load_sources()
    ss = ct.ss()
    K = ct.WF.K
    out = {}
    for name, ldir in (('D1-C', CC / 'C' / CFC_LAM / 'labels'), ('D1-C-r2', CC / 'C' / CFC_LAM / 'r2' / 'labels')):
        per = []
        for s_ in SEEDS:
            p_ = ldir / f'D1-C-s{s_}.npz'
            if sha(p_) != read_json(p_.with_suffix('.json'))['labels_sha256']:
                raise SystemExit(f'{p_} changed')
            with np.load(p_) as z:
                per.append((s_, {'test': ss.counts_of(z['test'], t.C) / K, 'cal': ss.counts_of(z['cal'], t.C) / K,
                                 'cal_rows': src['cal_rows']}))
        out[name] = per
    for name, tdir in (('T-D1-C', CC / 'C' / 'r1t' / 'out' / 'teachers'), ('T-D1-C-r2', CC / 'C' / CFC_LAM / 'r2' / 'out' / 'teachers')):
        per = []
        for s_ in SEEDS:
            p_ = tdir / f'D1C-r1-s{s_}.npz'
            if sha(p_) != read_json(p_.with_suffix('.json'))['teacher_sha256']:
                raise SystemExit(f'{p_} changed')
            with np.load(p_) as z:
                a = {k: z[k] for k in z.files}
            if not (np.array_equal(a['eval_rows'], t.eval_rows) and np.array_equal(a['cal_rows'], src['cal_rows'])):
                raise SystemExit(f'{p_}: source rows differ')
            per.append((s_, a))
        out[name] = per
    return out


def c_score_from(d, rows_in):
    """The fate pipeline's CellTag-multi scoring body (copy) on the given rows."""
    ct = d.CT(1)
    wf = ct.WF
    cf = wf.M()['cf']
    Dm = wf.D()
    P = ct.pac()
    c = ct.ctx()
    rows, scores, pers = {}, {}, {}
    for name, per in rows_in.items():
        res = [(s, Dm.cm_calibrated('C', a)) for s, a in per]
        rows[name], scores[name] = P.summarize(res, c)
        pers[name] = res
    const = Dm.cm_constant('C')
    sc = d.SC()
    contrasts = {}
    for x, y in d.C_PAIRS:
        if x in scores and y in scores:
            t = {k: cf.paired_clone_test(scores[y][k] - scores[x][k], c['weights']) for k in ('uncal', 'cal')}
            t['cal']['p_one_sided_greater'] = sc.one_sided(t['cal'])
            if any(s is not None for s, _ in pers[x]):
                t['per_seed'] = wf.per_seed_contrast(pers[x], pers[y], c)
            ps = [v['cal'] for v in t.get('per_seed', {}).values()]
            t['reading'] = sc.AV1().reading(*t['cal']['ci95'], ps or None)
            contrasts[f'{x} - {y}'] = t
    return {'unit': {'n_clones': int(c['n']), 'n_sources': int(len(c['q']))}, 'rows': rows, 'contrasts': contrasts,
            'calibrated_constant': {'ig': const['ig'], 'tb': const['tb']}}


def leaves_diff(a, b):
    """Largest |difference| over the numeric leaves of two nested structures (non-numeric leaves must be equal)."""
    if isinstance(a, dict):
        if set(a) != set(b):
            return float('inf')
        return max([leaves_diff(a[k], b[k]) for k in a] or [0.0])
    if isinstance(a, (list, tuple)):
        if len(a) != len(b):
            return float('inf')
        return max([leaves_diff(x, y) for x, y in zip(a, b)] or [0.0])
    if isinstance(a, bool) or a is None or isinstance(a, str):
        return 0.0 if a == b else float('inf')
    if isinstance(a, (int, float)):
        if np.isnan(a) and np.isnan(b):
            return 0.0
        return abs(float(a) - float(b))
    return 0.0 if a == b else float('inf')


def stage_celltag(threads, off=False):
    """out/c-score.json in the fate pipeline's format: stored rows (round 0, WOT (default)) and the new
    chain's rounds 1-2 and their tables' teacher rows (the rows 'D1-C', 'D1-C-r2', 'T-D1-C', 'T-D1-C-r2' and every
    C_PAIRS contrast, including 'round - its table'). off: the fate pipeline's own rows through the copied body
    reproduce its stored c-score.json (no new reading)."""
    target = (ROOT / 'gate' / 'c-score-off.json') if off else (REC / 'out' / 'c-score.json')
    if target.exists():
        raise SystemExit(f'{target} exists (written once)')
    with limit_threads(threads):
        d = FD()
        stored = d.c_rows()
        if off:
            res = c_score_from(d, stored)
            ref = read_json(FATE / 'score' / 'c-score.json')
            diff = leaves_diff(clean({'rows': res['rows'], 'contrasts': res['contrasts']}),
                               {'rows': ref['rows'], 'contrasts': ref['contrasts']})
            out = {'utc': now(), 'max_abs_diff': diff, 'pass': diff <= GATE_TOL, 'reference': str(FATE / 'score' / 'c-score.json'),
                   'runtime': runtime()}
            write_json(target, out, once=True)
            log(f'CellTag-multi score reproduction check: {diff:.3g}')
            if diff > GATE_TOL:
                raise SystemExit('CellTag-multi score reproduction check failed')
            return
        rows_in = {n: stored[n] for n in ('L-e-C', 'WOT-C')}
        rows_in.update(c_new_rows(d.CT(1)))
        res = c_score_from(d, rows_in)
    res.update(utc=now(), plan_sha256=None, runtime=runtime(),
               chain=f'CellTag-multi self-coupling chain (rounds_celltag_multi, lambda {CFC_LAM}, lambda* = 3): D1-C = round 1, D1-C-r2 = round 2, '
                     'T-D1-C / T-D1-C-r2 = the teacher rows of their tables; L-e-C, WOT-C stored')
    write_json(target, res, once=True)
    log(f'C score written: {sorted(res["rows"])}')


# ------------------------------------------------------------------------------------------------ exports (LARRY)

NEW_ROWS = {'D1-r1-L3': 'CF round 1', 'D1-r2-L3': 'CF round 2', 'T-D1-r1': 'CF round-1 targets', 'T-D1-r2-L3': 'CF round-2 targets'}
PENDING_GPU = ('D1-r2-perm-L3', 'D1-r1-perm-L3', 'D1-r1-det-L3', 'D2-r1-L3', 'D2-r1-perm-L3', 'D1-r1-sink-L3',
               'D1-r1-nocurl-L3', 'D1-26', 'D1-r1-s1', 'PT-r1', 'PT-r2', 'T-D2-r1')
NAME_MAP = {'D1-r1-L3': 'new round 1 (self-coupling rounds, chain W/L1 D1-r1, lambda* = 1, cost in cycle-regressed coordinates)',
            'D1-r2-L3': 'new round 2 (self-coupling rounds, chain W/L1 D1-r2)',
            'T-D1-r1': 'teacher rows of the new round-1 targets (self-coupling rounds, chain W/r1t)',
            'T-D1-r2-L3': 'teacher rows of the new round-2 targets (self-coupling rounds, chain W/L1)',
            'D1-C / D1-C-r2 / T-D1-C / T-D1-C-r2': 'the new CellTag-multi chain (self-coupling rounds, CellTag-multi chain C/L3, lambda* = 3)',
            'rows waiting for the GPU worker (absent here until its labels exist)': list(PENDING_GPU),
            'other rows': 'stored s2xe-fate rows, unchanged (the lambda-1 rows D1-r1, D1-r2, D1-r2-perm, T-D1-r2 are the old chain at lambda 1)'}


GPU = paths.work('self_coupling_ablations')               # workspace of the ablation module (read only)
GPU_ROWS = {   # lambda* row name here -> (chain of the ablation module, space, arm)
    'D1-r1-perm-L3': ('W/main', 's2xeX', 'D1-r1-perm'), 'D1-r1-det-L3': ('W/main', 's2xeX', 'D1-r1-det'),
    'D1-r1-sink-L3': ('W/main', 's2xeX', 'D1-r1-sink'), 'D1-r1-nocurl-L3': ('W/main', 's2xeX', 'D1-r1-nocurl'),
    'D2-r1-L3': ('W/main', 's2xeX', 'D2-r1'), 'D1-r2-perm-L3': ('W/main', 's2xeX', 'D1-r2-perm'),
    'D1-26': ('W26', 's2xeX26', 'D1-26'), 'D1-r1-s1': ('W1', 's1xeX', 'D1-r1'),
    'PT-r1': ('W/pt', 's2xeX', 'PT-r1'), 'PT-r2': ('W/pt', 's2xeX', 'PT-r2')}
GPU_TEACHERS = {'T-D2-r1': ('W/main', 's2xeX', 'D2', 1)}
NOT_REDONE_ANYWHERE = ('D2-r1-perm-L3',)                    # not retrained by the ablation module: absent from the final files


def gpu_chain(sub, space):
    return FD().CH(space, sroot=GPU / sub)


def gpu_ready():
    """Every row of the ablation module (labels of three seeds, sha256 as recorded) exists."""
    for name, (sub, space, arm) in GPU_ROWS.items():
        for s_ in SEEDS:
            if not (GPU / sub / 'labels' / f'{arm}-s{s_}.npz').exists():
                return False
    return all((GPU / sub / 'out' / 'teachers' / f'{des}-r{rnd}-s{s_}.npz').exists()
               for _, (sub, _, des, rnd) in GPU_TEACHERS.items() for s_ in SEEDS)


def gpu_rows_larry():
    out = {}
    for name, (sub, space, arm) in GPU_ROWS.items():
        m = gpu_chain(sub, space)
        per = []
        for s_ in SEEDS:
            p_ = m.LABELS / f'{arm}-s{s_}.npz'
            if sha(p_) != read_json(p_.with_suffix('.json'))['labels_sha256']:
                raise SystemExit(f'{p_} changed')
            per.append((s_, m.row_arrays(arm, s_)))
        out[name] = per
    for name, (sub, space, des, rnd) in GPU_TEACHERS.items():
        per = []
        for s_ in SEEDS:
            p_ = GPU / sub / 'out' / 'teachers' / f'{des}-r{rnd}-s{s_}.npz'
            if sha(p_) != read_json(p_.with_suffix('.json'))['teacher_sha256']:
                raise SystemExit(f'{p_} changed')
            with np.load(p_) as z:
                per.append((s_, {k: z[k] for k in ('test_t4', 'test_t6', 'val_t4', 'val_t6')}))
        out[name] = per
    return out


def new_chain():
    d = FD()
    if float(read_json(CF / 'select' / 'lam-choice.json')['chosen_lambda']) != 1.0:
        raise SystemExit('lambda* of the new chain is not 1')
    return d.CH('s2xeX', sroot=CF / 'W' / CF_LAM)


def new_rows_larry():
    """name (the lambda* row name the figures read) -> [(seed, arrays)] of the new chain (labels -> class fractions as
    row_arrays; teacher files as stored; sha256 checked)."""
    m = new_chain()
    out = {}
    for name, arm in (('D1-r1-L3', 'D1-r1'), ('D1-r2-L3', 'D1-r2')):
        per = []
        for s_ in SEEDS:
            p_ = m.LABELS / f'{arm}-s{s_}.npz'
            if sha(p_) != read_json(p_.with_suffix('.json'))['labels_sha256']:
                raise SystemExit(f'{p_} changed')
            per.append((s_, m.row_arrays(arm, s_)))
        out[name] = per
    for name, stored in (('T-D1-r1', 'T-CF-r1'), ('T-D1-r2-L3', 'T-CF-r2')):
        out[name] = [(s_, teacher_file(stored, s_)) for s_ in SEEDS]
    return out


FINAL = {'on': False}


def patch_rows(d):
    """sc.available_rows and sc.population_clouds with the new chain at the lambda* names; the rows of the ablation
    module left out (partial) or at their lambda* names (final, FINAL['on']); d.read_json reads this module's score
    files where the figure code reads the fate pipeline's. Returns the scorer module."""
    sc = d.SC()
    if getattr(sc, '_main_chain_rows', False):
        return sc
    base_rows, base_clouds = sc.available_rows, sc.population_clouds
    new = new_rows_larry()
    if FINAL['on']:
        if not gpu_ready():
            raise SystemExit('the rows of the ablation module are not all written yet')
        new.update(gpu_rows_larry())

    def available_rows(prefixes=()):
        rows = base_rows(prefixes)
        for k in PENDING_GPU + NOT_REDONE_ANYWHERE:
            rows.pop(k, None)
        rows.update(new)
        return rows

    def population_clouds(prefixes=()):
        cl = base_clouds(prefixes)
        for k in list(cl):
            if k[0] in PENDING_GPU or k[0] in NEW_ROWS or k[0] in NOT_REDONE_ANYWHERE:
                cl.pop(k)
        srcs = [(name, new_chain(), arm) for name, arm in (('D1-r1-L3', 'D1-r1'), ('D1-r2-L3', 'D1-r2'))]
        if FINAL['on']:                      # the ablation module's rows with population exports (the rebuilt-encoder rows stay out, as before)
            srcs += [(name, gpu_chain(sub, space), arm) for name, (sub, space, arm) in GPU_ROWS.items() if space != 's1xeX']
        for name, m, arm in srcs:
            for s_ in SEEDS:
                p_ = m.EXPORTS / f'{arm}-s{s_}' / 'pop8.npz'
                if sha(p_) != read_json(p_.parent / 'summary.json')['sha256']['pop8']:
                    raise SystemExit(f'{p_} changed after export')
                with np.load(p_) as z:
                    cl[(name, s_)] = {'source_rows': z['source_rows'], 4.0: z['4.0'].astype(np.float32),
                                      6.0: z['6.0'].astype(np.float32)}
        return cl
    sc.available_rows, sc.population_clouds = available_rows, population_clouds
    base_read = d.read_json
    redirect = ({str(FATE / 'score' / 'score.json'): REC / 'out' / 'score.json',
                 str(FATE / 'score' / 'population.json'): REC / 'out' / 'population.json'} if FINAL['on'] else
                {str(FATE / 'score' / 'score.json'): REC / 'stage' / 'score-partial.json',
                 str(FATE / 'score' / 'population.json'): REC / 'stage' / 'population-partial.json'})

    def read_json_(path):
        q = redirect.get(str(Path(path)))
        if q is not None:
            if not q.exists():
                raise SystemExit(f'{q} is not written yet')
            return base_read(q)
        return base_read(path)
    d.read_json = read_json_
    sc._main_chain_rows = True
    return sc


GATE_KEYS = ('calibrated_ig', 'uncalibrated_ig', 'per_seed_ig', 'assignment', 'neu_mo')


def same_rows(mine, ref, names):
    """Built-in check: the unchanged rows of a recomputed score file equal the stored file on the checked fields (the
    decomposition bootstrap is recorded separately, it may depend on the set of rows)."""
    out = {}
    for n in names:
        if n in mine and n in ref:
            out[n] = {k: leaves_diff(clean(mine[n][k]), ref[n][k]) for k in GATE_KEYS if k in mine[n] and k in ref[n]}
    return out


def stage_score_partial(threads):
    """The fate pipeline's score stage on the patched rows -> record/stage/score-partial.json; the unchanged rows must
    equal the fate pipeline's score.json (<= 1e-9), otherwise the file is not written."""
    target = REC / 'out' / 'score.json' if FINAL['on'] else REC / 'stage' / 'score-partial.json'
    if target.exists():
        raise SystemExit(f'{target} exists (written once)')
    with limit_threads(threads):
        d = FD()
        sc = patch_rows(d)
        rows = sc.available_rows(('PT',))
        cal = sc.CalEval(d.pool_masks()['partner'])
        res = sc.score_rows(rows, sc.weinreb_pairs(('PT',)), cal=cal, old_rows=('D1-r2 (old scorer)', 'WOT (old scorer)'))
    res['amendment_1'] = {'calibration_cells_dropped': cal.n_dropped, 'classifier_reference_set': 84219}
    res['readings'] = sc.readings(res)
    res['lambda'] = d.lam_record(sc)
    ref = json.loads((FATE / 'score' / 'score.json').read_text())
    unchanged = [n for n in rows if n not in NEW_ROWS and n not in GPU_ROWS and n not in GPU_TEACHERS]
    gate = {day: same_rows(res['endpoints'][day]['rows'], ref['endpoints'][day]['rows'], unchanged) for day in ('day6', 'day4')}
    worst = max(v for g in gate.values() for r in g.values() for v in r.values())
    res.update(utc=now(), plan_sha256=None, runtime=runtime(), space='s2xe (view s2xeX)',
               prefixes=['PT'], name_map=NAME_MAP, gate_unchanged_rows={'max_abs_diff': worst, 'tolerance': GATE_TOL,
                                                                        'per_row': gate})
    if worst > GATE_TOL:
        write_json(ROOT / 'gate' / 'score-unchanged-failed.json', res['gate_unchanged_rows'])
        raise SystemExit(f'unchanged-row check failed: {worst}')
    write_json(target, res, once=True)
    log(f'score {"final" if FINAL["on"] else "partial"} written ({len(rows)} rows); unchanged rows max diff {worst:.3g}')


def stage_population_partial(threads):
    target = REC / 'out' / 'population.json' if FINAL['on'] else REC / 'stage' / 'population-partial.json'
    if target.exists():
        raise SystemExit(f'{target} exists (written once)')
    with limit_threads(threads):
        d = FD()
        sc = patch_rows(d)
        res = sc.population(('PT',))
    res['lambda'] = d.lam_record(sc)
    ref = json.loads((FATE / 'score' / 'population.json').read_text())
    keys = [k for k in res['rows'] if k.split('|')[0] not in NEW_ROWS and k.split('|')[0] not in GPU_ROWS]
    worst = max(leaves_diff(clean(res['rows'][k]), ref['rows'][k]) for k in keys if k in ref['rows'])
    res.update(utc=now(), runtime=runtime(), prefixes=['PT'], name_map=NAME_MAP,
               gate_unchanged_rows={'max_abs_diff_energy_mmd_vr': worst, 'note': 'energy is the bound gate (MMD^2 varies '
                                    'by about 1e-6 with the thread count)'})
    e_worst = max(abs(res['rows'][k]['energy'] - ref['rows'][k]['energy']) for k in keys if k in ref['rows'])
    res['gate_unchanged_rows']['max_abs_diff_energy'] = e_worst
    if e_worst > GATE_TOL:
        raise SystemExit(f'unchanged-row population check failed (energy): {e_worst}')
    write_json(target, res, once=True)
    log(f'population-partial written; unchanged energy max diff {e_worst:.3g}')


def stage_diag_partial(threads):
    """The fate pipeline's diagnostic stage with the patched rows (the rows at lambda* come from the patched
    available_rows; T-D1-r1 is the new chain's; the rows of the ablation module are left out); the diagnostics' maturity
    file is redirected under ROOT -> record/stage/diag-partial.json."""
    target = REC / 'out' / 'diag.json' if FINAL['on'] else REC / 'stage' / 'diag-partial.json'
    if target.exists():
        raise SystemExit(f'{target} exists (written once)')
    with limit_threads(threads):
        d = FD()
        sc = patch_rows(d)
        new = new_rows_larry()
        dg = d.DG()
        m = dg.WF
        Dm = m.D()
        r47_path = ROOT / 'stage-diag' / 'r47.json'
        base_w, base_r = m.write_json, m.read_json

        def write_(path, value, *a, **k):
            if Path(path) == m.OUT / 'r47.json':
                return write_json(r47_path, value)
            if FATE.resolve() in Path(path).resolve().parents:
                raise SystemExit(f'refusing to write {path} inside the fate pipeline workspace')
            return base_w(path, value, *a, **k)

        def read_(path):
            return read_json(r47_path) if Path(path) == m.OUT / 'r47.json' else base_r(path)
        m.write_json, m.read_json = write_, read_
        out = {'utc': now(), 'runtime': runtime()}
        out['classifier_heldout_old_scorer'] = dg.classifier_heldout(threads)
        out['classifier_heldout_old_scorer']['reference_set'] = 'atlas_main (88,390 cells, with the partners)'
        undo = d.amendment1_diag(dg)
        undo_lam = d.lam_diag(dg)
        base_psa = dg.per_seed_arrays

        def psa(name):
            if name in new:
                return new[name]
            if name in PENDING_GPU:
                return []
            return base_psa(name)
        dg.per_seed_arrays = psa
        try:
            out.update(d.diag_rows(dg, Dm, m, threads))
        finally:
            dg.per_seed_arrays = base_psa
            undo_lam()
            undo()
            m.write_json, m.read_json = base_w, base_r
    with np.load(m.P2.CF_EVALSET) as ev:
        n_ref = int((~d.pool_masks()['partner'][ev['atlas_main']]).sum())
    out['classifier_heldout']['reference_set'] = f'atlas_main without the partners ({n_ref:,} cells), amendment 1'
    out['name_map'] = NAME_MAP
    write_json(target, out, once=True)
    log(f'diag-partial written: rows {out["rows"]}')


def stage_dist_exports(threads):
    """The fate pipeline's distribution exports (copy) on the patched rows and the CellTag-multi rows of stage celltag
    -> record/exports/ (weinreb-sources.csv, weinreb-dist-day{6,4}.npz, celltag-sources.csv, celltag-dist-day21.npz,
    README-dist.md); the truth-side files (independent of the chain) are copied unchanged from the fate pipeline's
    distribution and truth exports (paths.work('fate', 'record-exports'))."""
    import pandas as pd
    import shutil
    rec_dir = REC / 'exports'
    if FINAL['on']:                               # the partial set is kept, moved aside, before the final set is written
        keep = REC / 'stage' / 'partial-exports'
        if not keep.exists():
            keep.mkdir(parents=True)
            for f in ('weinreb-dist-day6.npz', 'weinreb-dist-day4.npz', 'celltag-dist-day21.npz', 'weinreb-sources.csv',
                      'celltag-sources.csv', 'README-dist.md', 'manifest-dist.json'):
                if (rec_dir / f).exists():
                    (rec_dir / f).rename(keep / f)
    for f in ('weinreb-dist-day6.npz', 'weinreb-dist-day4.npz', 'celltag-dist-day21.npz'):
        if (rec_dir / f).exists():
            raise SystemExit(f'{rec_dir / f} exists (written once)')
    with limit_threads(threads):
        d = FD()
        sc = patch_rows(d)
        c_f, E = sc.cf(), sc.ro().M()['ef']
        m = d.CH('s2xeX')
        rec_dir.mkdir(parents=True, exist_ok=True)
        test_rows, _ = m.fate_sources()
        meta = m.metadata()
        with np.load(c_f.OUT / 'evalset.npz') as ev:
            clone_of, src_clone, neu_frac, ev_src = ev['clone_of'], ev['source_clone'], ev['clone_neu_fraction'], ev['source_rows']
        if not np.array_equal(ev_src, test_rows):
            raise SystemExit('evalset sources differ from the fate sources')
        Dm = sc.ro().D()
        flags = {}
        for T in (6.0, 4.0):
            sel = np.zeros(len(test_rows), dtype=bool)
            sel[np.asarray(Dm.weinreb_context('first', T)['sel']['src_index'])] = True
            flags[f'scored_day{int(T)}'] = sel
        sel6 = np.asarray(Dm.weinreb_context('first', 6.0)['sel']['src_index'])
        nm = np.zeros(len(test_rows), dtype=bool)
        nm[sel6[np.isfinite(neu_frac[src_clone[sel6]])]] = True
        with np.load(d.COSPAR_T3) as z:
            if not np.array_equal(z['sources'], test_rows):
                raise SystemExit('the CoSpar protocol sources differ from the fate sources')
            cos = np.zeros(len(test_rows), dtype=bool)
            cos[z['sel']] = True
        src_df = pd.DataFrame({'index': np.arange(len(test_rows)), 'metadata_row': test_rows,
                               'cell_id': meta['cell_id'].to_numpy()[test_rows], 'clone': clone_of[test_rows],
                               **flags, 'neu_mo_168': nm, 'cospar_protocol_252': cos})
        src_df.to_csv(guard(rec_dir / 'weinreb-sources.csv'), index=False)
        rows = sc.available_rows(('PT',))
        cal = sc.CalEval(d.pool_masks()['partner'])
        old_rows = ('D1-r2 (old scorer)', 'WOT (old scorer)')
        for T in (6.0, 4.0):
            arrays = {'classes': np.array(c_f.CLASSES)}
            for name, per in rows.items():
                for s_, a in per:
                    tag = f'{name}|{"none" if s_ is None else s_}'
                    sm = c_f.smooth_probs(a[f'test_t{int(T)}'], c_f.K)
                    tb = (Dm.weinreb_calibrated(a, name.split(' (')[0], T, 'first') if name in old_rows else
                          cal.calibrated(a, name, T))['tb']
                    arrays[f'{tag}|smoothed'] = sm.astype(np.float32)
                    arrays[f'{tag}|calibrated'] = E.tb_apply(sm, tb).astype(np.float32)
                    arrays[f'{tag}|temperature_a'] = np.array(tb['a'])
                    arrays[f'{tag}|class_bias_b'] = np.asarray(tb['b'])
            np.savez_compressed(guard(rec_dir / f'weinreb-dist-day{int(T)}.npz'), **arrays)
        stored = d.c_rows()
        crow = {n: stored[n] for n in ('L-e-C', 'WOT-C')}
        crow.update(c_new_rows(d.CT(1)))
        ct = d.CT(1)
        wf = ct.WF
        Dc, ss_ = wf.D(), wf.M()['ss']
        task = ct.task()
        cc = ct.ctx()
        scored = np.zeros(len(task.eval_rows), dtype=bool)
        scored[np.asarray(cc['src'])] = True
        pd.DataFrame({'index': np.arange(len(task.eval_rows)), 'export_row': task.eval_rows,
                      'clone': np.asarray(task.clone_pos)[task.eval_rows], 'scored_day21': scored}).to_csv(
            guard(rec_dir / 'celltag-sources.csv'), index=False)
        arrays = {'classes': np.array(list(task.classes))}
        for name, per in crow.items():
            for s_, a in per:
                tag = f'{name}|{"none" if s_ is None else s_}'
                tb = Dc.cm_calibrated('C', a)['tb']
                sm = c_f.smooth_probs(a['test'], ss_.K_SCORE)
                arrays[f'{tag}|smoothed'] = sm.astype(np.float32)
                arrays[f'{tag}|calibrated'] = E.tb_apply(sm, tb).astype(np.float32)
        np.savez_compressed(guard(rec_dir / 'celltag-dist-day21.npz'), **arrays)
    sf = paths.work('fate', 'record-exports')
    for f in ('truth-weinreb.csv', 'truth-celltag.csv', 'truth-cospar252.csv', 'truth.json', 'README-truth.md'):
        shutil.copyfile(sf / f, guard(rec_dir / f))
    readme = (sf / 'README-dist.md').read_text()
    readme += ('\n- Written by `python -m experiments.analyses.main_chain_exports dist-exports`; row names as in '
               'the fate pipeline, with the new chains at the lambda* names (name_map in record/stage/score-partial.json): '
               + json.dumps(NAME_MAP, ensure_ascii=False) + '\n')
    guard(rec_dir / 'README-dist.md').write_text(readme)
    write_json(rec_dir / 'manifest-dist.json', {'utc': now(), 'files': {f.name: sha(f) for f in sorted(rec_dir.glob('*')) if f.is_file()},
                                               'weinreb_rows': sorted(rows), 'celltag_rows': sorted(crow), 'runtime': runtime()})
    log(f'distribution exports written: {len(rows)} Weinreb rows, {len(crow)} CellTag-multi rows')


FIG_OUT = {'t1': 'fig-s2xe', 't2': 'fig-s2xe', 't6': 'fig-s2xe', 't7': 'fig-s2xe', 't3': 'fig3c-s2xe', 't3-fig4e': 'fig4e-s2xe'}


def stage_fig(task, threads, extra=None):
    """The fate figure tasks (unchanged code) with the patched rows: the rows at lambda* and the samples / labels of the
    round-1 and round-2 rows come from the new chain (fig.lam_chain), checks read record/stage/score-partial.json, the
    outputs go to record/exports/<the directory of that file in the fate pipeline's exports>."""
    d = FD()
    sc = patch_rows(d)
    key = 't3-fig4e' if (task == 't3' and extra == 'fig4e') else task
    if key == 't3-fig4e':                 # the fig4e branch runs in its own instance of the figure module
        fig_path = paths.repo('experiments', 'fate', 'figure_computations.py')
        fg = load_module('figure_computations_fig4e', fig_path)
        if 'fig4e' not in fig_path.read_text():
            raise SystemExit(f'{fig_path} has no fig4e branch')
    else:
        fig_path = paths.repo('experiments', 'fate', 'figure_computations.py')
        fg = importlib.import_module('experiments.fate.figure_computations')
    fg.D = d
    od = REC / 'exports' / FIG_OUT[key]
    od.mkdir(parents=True, exist_ok=True)
    if FINAL['on'] and task == 't6' and (od / 't6.json').exists():      # the partial t6 (without the ablation module's rows)
        (REC / 'stage' / 'partial-exports').mkdir(parents=True, exist_ok=True)
        (od / 't6.json').rename(REC / 'stage' / 'partial-exports' / 't6.json')
    fg.out_dir = lambda space: od
    base_lam = fg.lam_chain
    m_new = new_chain()

    def lam_chain(name):
        if name in ('D1-r1', 'D1-r2'):
            return m_new, name
        if name in ('D1-r1-det',):
            if not FINAL['on']:
                raise SystemExit(f'{name} waits for the ablation module')
            return gpu_chain('W/main', 's2xeX'), name
        return base_lam(name)
    fg.lam_chain = lam_chain
    fg.run(task, 's2xe', threads, extra)
    if key == 't3-fig4e' and not (od / 't3-fig4e.json').exists():
        raise SystemExit('the fig4e branch did not write t3-fig4e.json')
    log(f'fig {task} {extra or ""} -> {od} (figure module {fig_path}, sha256 {sha(fig_path)[:12]})')


def M_(value, src, **kw):
    """The figure values' measured-entry constructor M (copy)."""
    d = {'value': value, 'status': 'measured', 'src': src}
    d.update({k: v for k, v in kw.items() if v is not None})
    return d


def test_entries(node, src):
    """The figure values' test_entries (copy)."""
    if isinstance(node, dict):
        if 'estimate' in node and 'ci95' in node:
            return M_(node['estimate'], src, ci95=node['ci95'], **{k: v for k, v in node.items() if k not in ('estimate', 'ci95')})
        return {k: test_entries(v, src) for k, v in node.items()}
    if isinstance(node, list):
        return [test_entries(v, src) for v in node]
    if isinstance(node, float):
        return M_(node, src)
    return node


def stage_values_subset(mirror, fate_splits):
    """The figure values that the exploratory analyses check, by the rules of the figure values (fate_ig day 6 rows L-e
    and D1-r2, fate_contrasts.calibrated_ig.round2_minus_round0, fate_splits.terciles.day6), from this module's score /
    population files and its fate-splits.json -> explore/pass1/inputs/values_subset.json,
    explore/pass4/inputs/values_subset_f1_f13.json."""
    sc = read_json(Path(mirror) / 'out' / 'score.json')
    star = read_json(Path(mirror) / 'out' / 'population.json')['lambda']['star_map']
    ss = str(Path(mirror) / 'out' / 'score.json')
    rows6 = sc['endpoints']['day6']['rows']

    def seeds_list(dd):
        if not isinstance(dd, dict) or 'None' in dd or not dd:
            return None
        return [dd[k] for k in sorted(dd, key=int)]
    fig = {}
    for key in ('L-e', 'D1-r2'):
        name = star.get(key, key)
        r = rows6[name]['calibrated_ig']
        fig[key] = {'score_row': name, 'ig': M_(r['estimate'], ss, ci95=r['ci95'], per_seed=seeds_list(rows6[name].get('per_seed_ig')))}
    r2 = star.get('D1-r2', 'D1-r2')
    c = sc['endpoints']['day6']['comparisons'][f'{r2} - L-e']['calibrated_ig']
    p1 = c['p_one_sided_greater'] if c['difference'] >= 0 else 1.0 - c['p_one_sided_greater']
    fs = read_json(fate_splits)
    v1 = {'fate_ig_day6': fig, 'note': 'cfmain-v1 CPU: values.py rules on the new chain files', 'name_map': NAME_MAP}
    v4 = {'fate_contrasts.calibrated_ig.round2_minus_round0': M_(c['difference'], ss, ci95=c['ci95'], p_one_sided=p1, space='s2xe'),
          'fate_splits.terciles.day6': test_entries(fs['terciles'], str(fate_splits))['day6'], 'name_map': NAME_MAP}
    write_json(REC / 'explore' / 'pass1' / 'inputs' / 'values_subset.json', v1)
    write_json(REC / 'explore' / 'pass4' / 'inputs' / 'values_subset_f1_f13.json', v4)
    log('values subsets written')


def stage_pop_tagcheck(threads):
    """Check (not a new reading): the day-6 population energy of the new rounds 1 and 2 with this module's code path,
    the subsample tag spelled with the row names of the self-coupling test read ('CF-r1|<seed>|6.0', 'CF-r2|...') and
    with this module's ('D1-r1-L3|...', 'D1-r2-L3|...'); per seed against the test read's pop.json and
    record/stage/population-partial.json (bit for bit expected). Also checks that both runs read the same pop8 files,
    target cut and cut length."""
    target = ROOT / 'gate' / 'pop-tagcheck.json'
    if target.exists():
        raise SystemExit(f'{target} exists (written once)')
    with limit_threads(threads):
        d = FD()
        sc = patch_rows(d)
        fp = sc.FP1()
        full = d.VIEWS / 'W' / 'reps' / 'weinrebs2xe'
        ctx = fp.table1_context(full / 'representations.npz', full / 'metadata.tsv')
        ET = ctx['ET']
        T = 6.0
        mine = read_json(REC / 'stage' / 'population-partial.json')
        cfr = read_json(CF / 'read' / 'pop.json')
        n_cut = int(mine['n_cut']['6.0'])
        if n_cut != int(cfr['n_cut']):
            raise SystemExit(f'cut lengths differ: {n_cut} vs {cfr["n_cut"]}')
        target_cut = ET.subsample(ctx['targets'][T], n_cut, f'target|{T}')
        m = new_chain()
        out = {'n_cut': n_cut, 'rows': {}, 'pop8_sha256': {}}
        worst = {'cyclefit_tags_vs_cyclefit_pop': 0.0, 'own_tags_vs_population_partial': 0.0}
        for mine_name, cf_name, arm in (('D1-r1-L3', 'CF-r1', 'D1-r1'), ('D1-r2-L3', 'CF-r2', 'D1-r2')):
            for s_ in SEEDS:
                p_ = m.EXPORTS / f'{arm}-s{s_}' / 'pop8.npz'
                out['pop8_sha256'][f'{arm}-s{s_}'] = sha(p_)
                with np.load(p_) as z:
                    if not np.array_equal(z['source_rows'], ctx['source_ids']):
                        raise SystemExit('population sources differ')
                    cloud = ctx['std'](z['6.0'].astype(np.float32))
                rec = {}
                for tagname, ref, key in ((cf_name, cfr['rows'], 'cyclefit_tags_vs_cyclefit_pop'),
                                          (mine_name, mine['rows'], 'own_tags_vs_population_partial')):
                    cut = ET.subsample(cloud, n_cut, f'{tagname}|{s_}|{T}')
                    e = float(fp.pop_metrics(cut, target_cut, s_)['energy'])
                    r = float(ref[f'{tagname}|{s_}|{T}']['energy'])
                    rec[f'tag {tagname}'] = {'energy': e, 'stored': r, 'abs_diff': abs(e - r), 'bit_equal': e == r}
                    worst[key] = max(worst[key], abs(e - r))
                out['rows'][f'{mine_name} seed {s_}'] = rec
                log(f'{mine_name} s{s_}: ' + '; '.join(f'{k} {v["energy"]:.6f} (stored {v["stored"]:.6f})' for k, v in rec.items()))
        means = {}
        for mine_name, cf_name in (('D1-r1-L3', 'CF-r1'), ('D1-r2-L3', 'CF-r2')):
            for tagname in (cf_name, mine_name):
                means[f'{mine_name}, tag {tagname}'] = float(np.mean([out['rows'][f'{mine_name} seed {s_}'][f'tag {tagname}']['energy']
                                                                       for s_ in SEEDS]))
        out.update(max_abs_diff=worst, means=means, utc=now(), runtime=runtime(),
                   pass_=bool(max(worst.values()) == 0.0))
    write_json(target, out, once=True)
    log(f'pop tag check: {worst}; means {means}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=['grid', 'grid-score', 'r50', 'celltag', 'k256-gpu', 'score-partial', 'pop-partial', 'diag-partial', 'dist-exports', 'fig', 'values-subset', 'gpu-ready', 'pop-tagcheck'])
    ap.add_argument('--seed', type=int, choices=SEEDS)
    ap.add_argument('--part', choices=['main', 'k256', 'off', 'k256off'], default='main')
    ap.add_argument('--off', action='store_true')
    ap.add_argument('--task')
    ap.add_argument('--extra')
    ap.add_argument('--mirror')
    ap.add_argument('--fate-splits')
    ap.add_argument('--final', action='store_true')
    ap.add_argument('--threads', type=int, default=8)
    args = ap.parse_args()
    FINAL['on'] = bool(args.final)
    if args.threads > 8:
        raise SystemExit('at most 8 threads')
    if args.stage == 'grid':
        stage_grid(args.seed, args.part, args.threads)
    elif args.stage == 'grid-score':
        stage_grid_score(args.threads)
    elif args.stage == 'r50':
        stage_r50(args.seed, args.threads, off=args.off)
    elif args.stage == 'score-partial':
        stage_score_partial(args.threads)
    elif args.stage == 'pop-partial':
        stage_population_partial(args.threads)
    elif args.stage == 'diag-partial':
        stage_diag_partial(args.threads)
    elif args.stage == 'dist-exports':
        stage_dist_exports(args.threads)
    elif args.stage == 'fig':
        stage_fig(args.task, args.threads, args.extra)
    elif args.stage == 'pop-tagcheck':
        stage_pop_tagcheck(args.threads)
    elif args.stage == 'gpu-ready':
        ok = gpu_ready()
        log(f'rows of the ablation module ready: {ok}')
        raise SystemExit(0 if ok else 1)
    elif args.stage == 'values-subset':
        stage_values_subset(args.mirror, args.fate_splits)
    elif args.stage == 'k256-gpu':
        stage_k256_gpu()
    elif args.stage == 'celltag':
        stage_celltag(args.threads, off=args.off)


if __name__ == '__main__':
    main()
