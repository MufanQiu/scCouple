#!/usr/bin/env python3
"""Toy double well with an exact per-cell answer: published cell world models against the exact fate of every cell.

Process: dX = -grad U dt + 0.6 dW, U(x, y) = (x^2 - 1)^2 - 0.15 x + 2 y^2.  Design (fixed before any model was trained):
start cells x0 ~ N(saddle, 0.25^2), y0 ~ N(0, 0.2^2) (saddle = the middle root of 4x^3 - 4x - 0.15 = 0, -0.0376);
unpaired snapshots at t = 0, 1, 2, 4, each from fresh paths, 3,000 training, 500 validation and 1,000 test cells per time,
plus 1,000 more cells per time that only measure the finite-sample floor; the fate of a cell is its well at t = 4
(X: x < 0).  Every validation and test start cell (t = 0) gets its exact fate probability from 4,000 Monte Carlo paths
(Euler-Maruyama, dt 1e-3; checked against dt 5e-4); the first 256 paths of each are kept as the exact process's own
samples, and one more path per test start gives the exact process's population at t = 1, 2, 4.

Stages (outputs under $CWM_TOY_ROOT, default paths.work('toy_double_well')):
  data     snapshots, exact fates, the input formats of every model, the data-only references (floor, ceilings)
  plan     the readings, thresholds and tolerances, with the sha256 of every input file, written to out/ before any
           score (the scoring reads the tolerances and the population prior from this file)
  score    every row's per-cell fate and population scores: out/results.json, out/results.md, out/per_start.npz
  tables   out/tables.md, the tables rendered from results.json
  figure   the summary figure (population fit next to per-cell fate, published models first)

All stages run on CPU (the Monte Carlo of the data stage uses $CWM_TOY_THREADS processes, default 8).  The models are
trained and sampled in their own environments by experiments.toy.train_models, which also writes the WOT reference
(out/wot.npz).  No lineage or fate label enters any training: the models see positions, times and splits only.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np

from experiments.common import paths
from experiments.common.io import now, read_json, sha

HERE = Path(__file__).resolve().parent
WORK = paths.repo()
ROOT = Path(os.environ.get('CWM_TOY_ROOT', str(paths.work('toy_double_well'))))
DATA, RUNS, OUT, LOGS = ROOT / 'data', ROOT / 'runs', ROOT / 'out', ROOT / 'logs'
REP_NAME = 'toy2d'
REP_DIR = DATA / 'reps' / REP_NAME

# ------------------------------------------------------------------------------------------------ design (fixed)
SIGMA, TILT, KY = 0.6, 0.15, 2.0
SADDLE = float(np.sort(np.roots([4.0, 0.0, -4.0, -TILT]).real)[1])
WELLS = tuple(float(v) for v in np.sort(np.roots([4.0, 0.0, -4.0, -TILT]).real)[[0, 2]])
TIMES = (0.0, 1.0, 2.0, 4.0)
T_FATE = 4.0
LATER = (1.0, 2.0, 4.0)
START = {'x_mean': SADDLE, 'x_sd': 0.25, 'y_mean': 0.0, 'y_sd': 0.2}
SPLITS = ('train', 'val', 'test', 'floor')
N_SPLIT = {'train': 3000, 'val': 500, 'test': 1000, 'floor': 1000}
DT_SIM, DT_CHECK = 1e-3, 5e-4
N_PATHS, K_EXACT, N_CHECK = 4000, 256, 200
DATA_SEED = 20261013
K = 256                       # model samples per start cell at t = 4
K_SHARE = (16, 64)            # single-fate share: all K samples of a start in one well (16 primary)
SEEDS = (0, 1, 2)
BOOT, BOOT_SEED = 2000, 20261014
THREADS = int(os.environ.get('CWM_TOY_THREADS', '8'))


def log(msg):
    print(f'[double-well {time.strftime("%H:%M:%S")}] {msg}', flush=True)


def write_json(path, value, exist_ok=True):
    path = Path(path)
    if path.exists() and not exist_ok:
        raise SystemExit(f'{path} exists')
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f'.tmp{os.getpid()}')
    tmp.write_text(json.dumps(clean(value), indent=1, default=str) + '\n')
    os.replace(tmp, path)


def clean(v):
    if isinstance(v, dict):
        return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, (np.floating, float)):
        return None if not np.isfinite(v) else float(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.ndarray):
        return clean(v.tolist())
    return v


def env():
    out = {'python': sys.version.split()[0], 'host': platform.node(), 'utc': now(), 'numpy': np.__version__,
           'script_sha256': sha(Path(__file__).resolve()), 'threads': THREADS}
    for mod in ('scipy', 'ot', 'torch'):
        try:
            out[mod] = __import__(mod).__version__
        except Exception as e:                               # noqa: BLE001
            out[mod] = f'unavailable: {type(e).__name__}'
    return out


# ------------------------------------------------------------------------------------------------ simulation


def grad_u(x, y):
    return 4.0 * x * x * x - 4.0 * x - TILT, 2.0 * KY * y


def em(x, y, t_end, rng, dt=DT_SIM, record=()):
    """Euler-Maruyama of dX = -grad U dt + SIGMA dW from (x, y) (float64 arrays of any shape) to t_end; returns the end
    state and a dict time -> (..., 2) of the states at the marked times."""
    steps = int(round(t_end / dt))
    if abs(steps * dt - t_end) > 1e-9:
        raise ValueError('t_end must be a multiple of dt')
    marks = {int(round(r / dt)): float(r) for r in record}
    rec = {}
    s = SIGMA * np.sqrt(dt)
    x, y = np.array(x, dtype=np.float64), np.array(y, dtype=np.float64)
    for k in range(1, steps + 1):
        gx, gy = grad_u(x, y)
        x = x - gx * dt + s * rng.standard_normal(x.shape)
        y = y - gy * dt + s * rng.standard_normal(y.shape)
        if k in marks:
            rec[marks[k]] = np.stack([x, y], -1)
    return np.stack([x, y], -1), rec


def draw_starts(n, rng):
    return np.stack([rng.normal(START['x_mean'], START['x_sd'], n), rng.normal(START['y_mean'], START['y_sd'], n)], -1)


def _mc_chunk(task):
    """Monte Carlo from a block of start cells: n_paths paths each; returns P(x_T < 0), the first k_keep end states."""
    starts, n_paths, k_keep, dt, seed_words = task
    rng = np.random.default_rng(np.random.SeedSequence(seed_words))
    x = np.repeat(starts[:, 0:1], n_paths, 1)
    y = np.repeat(starts[:, 1:2], n_paths, 1)
    end, _ = em(x, y, T_FATE, rng, dt=dt)
    return (end[..., 0] < 0).mean(1), end[:, :k_keep].astype(np.float32)


def monte_carlo(starts, n_paths, k_keep, dt, tag, block=25):
    from multiprocessing import get_context
    tasks = [(starts[i:i + block], n_paths, k_keep, dt, [DATA_SEED, tag, i]) for i in range(0, len(starts), block)]
    with get_context('fork').Pool(THREADS) as pool:
        res = pool.map(_mc_chunk, tasks)
    return np.concatenate([r[0] for r in res]), np.concatenate([r[1] for r in res])


# ------------------------------------------------------------------------------------------------ metrics (shared)


def energy_distance(a, b):
    """Energy distance between two point clouds (U-statistic within each cloud, raw toy positions):
    2 E|A - B| - E|A - A'| - E|B - B'| with i != j in the within terms."""
    from scipy.spatial.distance import cdist, pdist
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(2.0 * cdist(a, b).mean() - pdist(a).mean() - pdist(b).mean())


def well_x(points):
    return np.asarray(points)[..., 0] < 0.0


def binary_entropy(p):
    p = np.clip(np.asarray(p, np.float64), 1e-300, 1.0)
    q = np.clip(1.0 - np.asarray(p, np.float64), 1e-300, 1.0)
    return -(p * np.log(p) + q * np.log(q))


def expected_log_score(p, q):
    """Expected log score of predicted P(X) = q when the truth is P(X) = p (per start; natural log)."""
    q = np.clip(np.asarray(q, np.float64), 1e-12, 1 - 1e-12)
    return p * np.log(q) + (1.0 - p) * np.log(1.0 - q)


def information_gain(p, q, prior):
    """Per-start information gain (nats) of prediction q over the population fate composition prior, under the exact p."""
    return expected_log_score(p, q) - expected_log_score(p, np.full_like(np.asarray(p, np.float64), prior))


def logit(q):
    q = np.clip(np.asarray(q, np.float64), 1e-12, 1 - 1e-12)
    return np.log(q) - np.log1p(-q)


def fit_calibration(q_val, p_val):
    """Temperature a and bias b of sigmoid(a logit(q) + b), maximizing the expected log score on the calibration starts
    against their exact probabilities (damped Newton on the concave objective).  A constant prediction fits b alone."""
    z = logit(q_val)
    p_val = np.asarray(p_val, np.float64)

    def objective(a, b):
        return float(expected_log_score(p_val, 1.0 / (1.0 + np.exp(-(a * z + b)))).sum())
    if np.ptp(z) < 1e-9:
        m = float(np.clip(p_val.mean(), 1e-12, 1 - 1e-12))
        return 0.0, float(np.log(m) - np.log1p(-m))
    a, b = 1.0, 0.0
    f = objective(a, b)
    for _ in range(200):
        s_ = 1.0 / (1.0 + np.exp(-(a * z + b)))
        r = p_val - s_
        g = np.array([(r * z).sum(), r.sum()])
        w = s_ * (1 - s_)
        h = np.array([[(w * z * z).sum(), (w * z).sum()], [(w * z).sum(), w.sum()]]) + 1e-9 * np.eye(2)
        step = np.linalg.solve(h, g)
        lr = 1.0
        while lr > 1e-6:
            a2, b2 = a + lr * step[0], b + lr * step[1]
            f2 = objective(a2, b2)
            if f2 >= f - 1e-12:
                break
            lr *= 0.5
        a, b, done = a2, b2, abs(f2 - f) < 1e-12
        f = f2
        if done or np.abs(lr * step).max() < 1e-10:
            break
    return float(a), float(b)


def apply_calibration(q, ab):
    a, b = ab
    return 1.0 / (1.0 + np.exp(-(a * logit(q) + b)))


def smoothed(n_x, k):
    return (np.asarray(n_x, np.float64) + 0.5) / (k + 1.0)


def single_fate_share(in_x, group):
    """in_x: (n_starts, K) booleans; the share of (start, disjoint group of `group` samples) in which every sample of the
    group lies in one well, averaged over the K / group groups of each start: (n_starts,)."""
    n, k = in_x.shape
    g = in_x[:, :(k // group) * group].reshape(n, k // group, group)
    s = g.sum(2)
    return ((s == 0) | (s == group)).mean(1)


def exact_single_fate_share(p, group):
    p = np.asarray(p, np.float64)
    return p ** group + (1.0 - p) ** group


# ------------------------------------------------------------------------------------------------ data stage


def data_stage():
    """Snapshots, exact fates and every model input format (CPU, deterministic from DATA_SEED)."""
    if (DATA / 'build.json').exists():
        raise SystemExit(f'{DATA}/build.json exists')
    DATA.mkdir(parents=True, exist_ok=True)
    started = time.time()
    rows = {'X': [], 't': [], 'split': []}
    for ti, t in enumerate(TIMES):
        for si, s in enumerate(SPLITS):
            rng = np.random.default_rng(np.random.SeedSequence([DATA_SEED, 1, ti, si]))
            z0 = draw_starts(N_SPLIT[s], rng)
            z = z0 if t == 0 else em(z0[:, 0], z0[:, 1], t, rng)[0]
            rows['X'].append(z)
            rows['t'].append(np.full(len(z), t))
            rows['split'].append(np.array([s] * len(z)))
    X, tt, split = (np.concatenate(rows[k]) for k in ('X', 't', 'split'))
    np.savez(DATA / 'cells.npz', X=X, t=tt, split=split)
    log(f'snapshots: {len(X)} cells in {time.time() - started:.0f}s')
    t0 = time.time()
    starts = {s: X[(tt == 0) & (split == s)] for s in ('val', 'test')}
    p, ends = {}, {}
    for tag, s in ((11, 'val'), (12, 'test')):
        p[s], ends[s] = monte_carlo(starts[s], N_PATHS, K_EXACT, DT_SIM, tag)
        log(f'Monte Carlo {s}: {len(p[s])} starts x {N_PATHS} paths, {time.time() - t0:.0f}s')
    p_check, _ = monte_carlo(starts['test'][:N_CHECK], N_PATHS, 1, DT_CHECK, 13)
    rng = np.random.default_rng(np.random.SeedSequence([DATA_SEED, 14]))
    _, rec = em(starts['test'][:, 0], starts['test'][:, 1], T_FATE, rng, record=LATER)
    pop_exact = np.stack([rec[t] for t in LATER], 1)                       # (1000, 3, 2): one true path per test start
    se = {s: np.sqrt(np.maximum(p[s] * (1 - p[s]), 1.0 / N_PATHS) / N_PATHS) for s in p}
    diff = p_check - p['test'][:N_CHECK]
    se_pair = np.sqrt(se['test'][:N_CHECK] ** 2 + np.maximum(p_check * (1 - p_check), 1.0 / N_PATHS) / N_PATHS)
    gate_dt = {'n': N_CHECK, 'mean_diff': float(diff.mean()), 'rms_diff': float(np.sqrt((diff ** 2).mean())),
               'rms_expected_from_mc': float(np.sqrt((se_pair ** 2).mean())),
               'mean_diff_se': float(np.sqrt((se_pair ** 2).sum()) / N_CHECK)}
    gate_dt['pass'] = bool(abs(gate_dt['mean_diff']) < 3 * gate_dt['mean_diff_se'] + 1e-3
                           and gate_dt['rms_diff'] < 1.3 * gate_dt['rms_expected_from_mc'])
    np.savez(DATA / 'exact.npz', p_val=p['val'], p_test=p['test'], se_val=se['val'], se_test=se['test'],
             ends_val=ends['val'], ends_test=ends['test'], pop_exact=pop_exact, p_check=p_check,
             check_rows=np.arange(N_CHECK))
    log(f'exact fates done {time.time() - t0:.0f}s; time-step check {gate_dt}')
    if not gate_dt['pass']:
        raise SystemExit(f'time-step check failed: {gate_dt}')
    exports = export_formats(X, tt, split)
    refs = references(X, tt, split, p, ends, pop_exact)
    build = {'utc': now(), 'design': design(), 'gate_dt': gate_dt, 'counts': counts(tt, split),
             'seconds': round(time.time() - started, 1), 'files': {n: sha(DATA / n) for n in ('cells.npz', 'exact.npz')},
             'exports': exports, 'references': refs, 'environment': env()}
    write_json(DATA / 'build.json', build, exist_ok=False)
    log(f'data done in {time.time() - started:.0f}s')


def design():
    return {'process': 'dX = -grad U dt + sigma dW, U(x, y) = (x^2 - 1)^2 - 0.15 x + 2 y^2', 'sigma': SIGMA, 'tilt': TILT,
            'ky': KY, 'saddle_x': SADDLE, 'wells_x': WELLS, 'times': TIMES, 't_fate': T_FATE,
            'fate': 'X = x < 0 at t = 4 (left, shallower well), Y = x >= 0', 'start': START, 'n_per_split': N_SPLIT,
            'dt_sim': DT_SIM, 'dt_check': DT_CHECK, 'n_paths': N_PATHS, 'k_exact': K_EXACT, 'n_check': N_CHECK,
            'data_seed': DATA_SEED, 'k_model': K, 'k_share': K_SHARE, 'seeds': SEEDS,
            'snapshots': 'unpaired: every (time, split) block starts from its own fresh start cells'}


def counts(tt, split):
    return {f'{t:g}': {s: int(((tt == t) & (split == s)).sum()) for s in SPLITS} for t in TIMES}


def export_formats(X, tt, split):
    """The core / OT-CFM paper-bench directory (train, val, test cells; floor cells left out), the PRESCIENT / PI-SDE
    torch files (training cells per time), and a plain npz for the other runners."""
    import pandas as pd
    import torch
    keep = np.where(split != 'floor')[0]
    order = np.lexsort((np.array([SPLITS.index(s) for s in split[keep]]), tt[keep]))
    keep = keep[order]
    REP_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(REP_DIR / 'representations.npz', scvi128=X[keep].astype(np.float32))
    meta = pd.DataFrame({'cell_id': [f'toy{i:05d}' for i in keep], 'time': tt[keep], 'split': split[keep],
                         'parent_row_id': keep})
    meta.to_csv(REP_DIR / 'metadata.tsv', sep='\t', index=False)
    write_json(REP_DIR / 'split_manifest.json', {
        'representation_is_native_space': True, 'dataset': REP_NAME, 'source': 'toy-v1 data stage (simulation)',
        'splits': 'per time: train / val / test as simulated; floor cells excluded', 'n_rows': int(len(keep)),
        'key': 'scvi128 holds the raw 2-D toy coordinates (the adapter reads this key)'})
    rep_sha = {n: sha(REP_DIR / n) for n in ('representations.npz', 'metadata.tsv', 'split_manifest.json')}
    write_json(REP_DIR / 'build.json', {'utc': now(), 'representations_sha256': rep_sha['representations.npz'],
                                        'metadata_sha256': rep_sha['metadata.tsv'], 'rows': 'cells.npz row ids in parent_row_id'})
    sde = DATA / 'sde'
    sde.mkdir(parents=True, exist_ok=True)
    xp = [torch.from_numpy(X[(tt == t) & (split == 'train')].astype(np.float32)) for t in TIMES]
    torch.save({'xp': xp, 'y': [float(t) for t in TIMES]}, sde / 'fate_train.pt')
    torch.save({'w': [np.zeros(len(x), dtype=np.float64) for x in xp]}, sde / 'uniform_weights.pt')
    np.savez(DATA / 'inputs.npz', **{f'train_t{t:g}': X[(tt == t) & (split == 'train')].astype(np.float32) for t in TIMES},
             **{f'val_t{t:g}': X[(tt == t) & (split == 'val')].astype(np.float32) for t in TIMES},
             test_starts=X[(tt == 0) & (split == 'test')].astype(np.float32),
             val_starts=X[(tt == 0) & (split == 'val')].astype(np.float32), times=np.array(TIMES))
    return {'paper_bench': {'dir': str(REP_DIR), **rep_sha}, 'sde': {n: sha(sde / n) for n in ('fate_train.pt', 'uniform_weights.pt')},
            'inputs.npz': sha(DATA / 'inputs.npz')}


def references(X, tt, split, p, ends, pop_exact):
    """Data-only references (no model): the finite-sample floor, the no-movement scale and the exact process's own
    population error at t = 1, 2, 4; the fate composition; the information ceiling and the exact single-fate shares."""
    test = {t: X[(tt == t) & (split == 'test')] for t in TIMES}
    floor = {t: X[(tt == t) & (split == 'floor')] for t in TIMES}
    prior = float(well_x(X[(tt == T_FATE) & (split == 'train')]).mean())
    out = {'population': {}, 'fate': {}}
    for i, t in enumerate(LATER):
        out['population'][f'{t:g}'] = {
            'floor': energy_distance(floor[t], test[t]),
            'exact_process': energy_distance(pop_exact[:, i], test[t]),
            'no_movement': energy_distance(test[0.0], test[t]),
            'share_x_test_cells': float(well_x(test[t]).mean())}
    ig = information_gain(p['test'], p['test'], prior)
    out['fate'] = {
        'prior_share_x_train_t4': prior, 'mean_exact_p_test': float(p['test'].mean()),
        'mean_exact_p_val': float(p['val'].mean()), 'share_x_test_cells_t4': float(well_x(test[T_FATE]).mean()),
        'entropy_prior': float(binary_entropy(prior)), 'ig_ceiling_exact_p': float(ig.mean()),
        'exact_p_quantiles_test': np.quantile(p['test'], [0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0]).tolist(),
        'share_test_starts_p_between_0.1_0.9': float(((p['test'] > 0.1) & (p['test'] < 0.9)).mean()),
        'exact_single_fate_share': {str(g): float(exact_single_fate_share(p['test'], g).mean()) for g in K_SHARE},
        'exact_process_single_fate_share_256': {str(g): float(single_fate_share(well_x(ends['test']), g).mean())
                                                for g in K_SHARE},
        'mc_se_test_max': float(np.sqrt(p['test'] * (1 - p['test']) / N_PATHS).max())}
    return out


# ------------------------------------------------------------------------------------------------ rows and readings

PUBLISHED = ('otcfm', 'prescient', 'pisde', 'scdiffeq', 'mioflow', 'tigon')
FIX = ('chreode-r2', 'chreode-r1')
DESCRIPTIVE = ('chreode-r0',)
REFERENCES = ('exact', 'wot', 'prior')
LABELS = {'otcfm': 'OT-CFM', 'prescient': 'PRESCIENT', 'pisde': 'PI-SDE', 'scdiffeq': 'scDiffEq', 'mioflow': 'MIOFlow',
          'tigon': 'TIGON', 'chreode-r2': 'Chreode, self-coupling round 2', 'chreode-r1': 'Chreode, self-coupling round 1',
          'chreode-r0': 'Chreode round 0 (population objective; start of self-coupling)',
          'exact': 'exact process (256 Monte Carlo paths per start)', 'wot': 'WOT (transport reference)',
          'prior': 'population prior (one constant probability)',
          'perm:exact': 'exact process, start cells shuffled (same pooled samples)'}
TRAINED = PUBLISHED + FIX + DESCRIPTIVE
IG_MISS, IG_RECOVER = 0.8, 0.9               # shares of the information ceiling
SHARE_MISS, SHARE_RECOVER = 0.15, 0.10       # single-fate share (16 samples) minus the exact share
MISPLACE = (0.05, 0.10)                      # population tolerances: a 5% (primary) or 10% misplacement of cells
N_MISPLACE_DRAWS, MISPLACE_SEED = 20, 20261016


def misplacement_references(X, tt, split):
    """tau(t): the energy distance between the held-out test cells at t and the floor cells at t after moving a share of
    all cells into the other well (cells drawn from one well and reflected, x -> -x; X -> Y on even draws, Y -> X on odd),
    mean over 20 draws (data only, no model).  A model within tau5 is as close to the snapshot as a population with 5% of
    its cells in the wrong well."""
    test = {t: X[(tt == t) & (split == 'test')] for t in LATER}
    floor = {t: X[(tt == t) & (split == 'floor')] for t in LATER}
    rng = np.random.default_rng(MISPLACE_SEED)
    out = {}
    for share in MISPLACE:
        vals = {}
        for t in LATER:
            draws = []
            for i in range(N_MISPLACE_DRAWS):
                f = floor[t].copy()
                pool = np.where(well_x(f) if i % 2 == 0 else ~well_x(f))[0]
                idx = rng.choice(pool, int(round(share * len(f))), replace=False)
                f[idx, 0] = -f[idx, 0]
                draws.append(energy_distance(test[t], f))
            vals[f'{t:g}'] = float(np.mean(draws))
        vals['mean_over_t'] = float(np.mean([vals[f'{t:g}'] for t in LATER]))
        out[f'{share:g}'] = vals
    return out


PLAN_TEXT = {
    'question': 'On a toy double well with an exact per-cell answer, do well-known published cell world models, each trained '
                'with its own objective and released settings, fit the population but miss per-cell fate; and does the model '
                'with the stochastic landscape and self-coupling (rounds 1-2) recover it?',
    'decision_words': ('the examples of the failure are well-known published models, each trained with its own objective, '
                       'so that a failure shown on the toy concerns cell world models trained on snapshots in general and '
                       'not one method'),
    'rows': {'published (primary, in this order)': list(PUBLISHED), 'fix': list(FIX), 'descriptive': list(DESCRIPTIVE),
             'references': list(REFERENCES)},
    'tigon': 'TIGON enters only if its environment (TorchDiffEqPack) can be built in a uv venv in the workspace and its released '
             'TIGON.py loop runs on the 2-D toy within the budget; otherwise the results say why it was not run.',
    'samples': 'every trained row: 256 samples at t = 4 of each of the 1,000 test and 500 calibration start cells; one sample per '
               'test start at t = 1, 2, 4 (population); deterministic flows repeat their endpoint; fate of a sample = x < 0',
    'fate_scores': {
        'prediction': 'p_hat = share of the 256 samples with x < 0; q = (n_X + 0.5) / 257',
        'calibration': 'temperature a and bias b of sigmoid(a logit q + b) fitted on the 500 calibration starts against their '
                       'exact probabilities (expected log score; equivalent to infinitely many relatives per calibration clone)',
        'IG': 'information gain (nats) over the population prior (share of X among the 3,000 training cells at t = 4), under '
              'the exact probability: p log(q / prior) + (1 - p) log((1 - q) / (1 - prior)), mean over the 1,000 test starts; '
              'calibrated IG primary, raw IG (q without calibration) secondary',
        'ceiling': 'IG of the exact probabilities themselves (data stage: 0.200 nats); readings use shares of it',
        'calibration_scores': 'fitted temperature a (1 = calibrated, < 1 overconfident, > 1 underconfident), mean |p_hat - p| '
                              'and ECE (10 equal-width bins of p_hat), Pearson r(p_hat, p)',
        'single_fate_share': 'share of (start, disjoint group of 16 samples) in which all 16 lie in one well, mean over the 16 '
                             'groups of each start and the 1,000 starts; exact share = mean of p^16 + (1 - p)^16 (data stage: '
                             '0.114); 64 samples secondary (exact 0.019); WOT: the same expectation from its probabilities'},
    'population_scores': 'energy distance (U-statistic, raw coordinates) between the 1,000 one-sample-per-test-start cells at '
                         't = 1, 2, 4 and the 1,000 held-out test cells at that time; mean over the three times primary; the '
                         'share of X at t = 4 versus the held-out share; finite-sample floor and the exact process as references',
    'statistics': 'per-start values bootstrapped over the 1,000 test starts (2,000 resamples, seed 20261014; the same resample '
                  'indices for every row and seed); a row\'s estimate is the mean over its seeds; interval = 2.5-97.5 '
                  'percentiles of the bootstrap distribution of that mean; contrasts paired on the same indices; calibration '
                  'refitted per seed on the calibration starts (not resampled); population energy distance: seed mean and SD',
    'readings': {
        'fits_population': 'established if the seed-mean energy distance (mean over t = 1, 2, 4) is <= tau5 and every seed is '
                           '<= tau5; established not if every seed is > tau5; otherwise not established.  tau5 = the energy '
                           'distance of a 5% misplacement of cells into the wrong well (data-only reference, in the plan); '
                           'tau10 (10%) reported as "approximate fit"',
        'misses_per_cell_fate': 'established if (a) the calibrated IG as a share of the ceiling (ratio of the means over the '
                                'test starts, numerator and ceiling resampled with the same indices) is below 0.8 (interval '
                                'upper bound < 0.8 and every seed < 0.8) or (b) single-fate share minus the exact share >= '
                                '+0.15 or <= -0.15 (interval entirely beyond and every seed beyond)',
        'recovers_per_cell_fate': 'established if the calibrated IG share of the ceiling is >= 0.9 (interval lower bound >= 0.9 '
                                  'and every seed >= 0.9) and |single-fate share - exact share| <= 0.10 (interval within '
                                  '[-0.10, +0.10] and every seed within)',
        'H1_published_fit_population_but_miss_fate': 'per published model: fits_population established and '
                                                     'misses_per_cell_fate established; reported model by model',
        'H2_chreode_recovers': 'chreode-r2: fits_population established and recovers_per_cell_fate established (primary); '
                               'chreode-r1 the same reading (secondary)',
        'well_per_cell': 'a published model that meets recovers_per_cell_fate is reported as doing well per cell',
        'between': 'a row meeting neither misses nor recovers is reported as between, with its numbers',
        'descriptive': 'chreode-r0 (the start of self-coupling, not a published-model example), WOT, raw IG, calibration '
                       'scores, per-time energy distances, contrasts of chreode-r2 with each published model, WOT and '
                       'chreode-r0'},
    'failures': 'a run that crashes or gives non-finite samples is rerun once with the same settings; a second failure is '
                'reported as a failed seed and its row uses the remaining seeds (every remaining seed must agree)',
    'chreode_budget_rule': 'the rounds of the model use one recipe (at most 20,000 updates, early stopping 2,000 updates '
                           'after the 1,000-update warm-up).  If a short GPU test shows that the nine runs of the model '
                           'cannot fit the GPU budget left after the other rows, the maximum is lowered to the largest '
                           'multiple of 1,000 updates that fits (from the measured seconds per update), the same for every '
                           'round and seed, and fixed before any training of the model starts',
    'devices': 'models whose released code runs on CPU in reasonable time (OT-CFM, PRESCIENT, PI-SDE, MIOFlow) may train on '
               'CPU; scDiffEq, TIGON and the model on GPU; the device is recorded per run and changes no setting',
    'known_before_binding': 'data-stage references (ceiling 0.200 nats, exact single-fate share 0.114, floor, tolerances); '
                            'CPU smoke runs (2-4 epochs, not scored, moved to trash); WOT\'s mean predicted probability over '
                            'the test starts (0.517, printed by the wot stage; no per-start score computed)',
    'not_used': 'no fate label, lineage or exact probability enters any training or model selection; exact probabilities '
                'enter only calibration (on the calibration starts) and scoring',
}


def plan_stage():
    """Write the plan file to OUT (the readings, the thresholds, the tolerances and every input's sha256) before any
    score.  Refuses when any score file exists."""
    if list(OUT.glob('results*.json')):
        raise SystemExit('a results file exists before the plan')
    z = np.load(DATA / 'cells.npz')
    build = read_json(DATA / 'build.json')
    plan = {'utc': now(), 'study': 'toy double well', 'design': design(), **PLAN_TEXT,
            'tolerances': misplacement_references(z['X'], z['t'], z['split']),
            'data_references': build['references'],
            'thresholds': {'ig_miss_share': IG_MISS, 'ig_recover_share': IG_RECOVER, 'share_miss': SHARE_MISS,
                           'share_recover': SHARE_RECOVER, 'k_share': K_SHARE[0], 'misplace_primary': MISPLACE[0]},
            'model_settings_file': 'experiments/toy/train_models.py (MODELS, LE_ARGV, WOT, K_TABLE, LAMBDA_PSRC)',
            'scripts_sha256': {n: sha(paths.repo('experiments', *n.split('/')))
                               for n in ('toy/double_well.py', 'toy/train_models.py', 'forecasting/unified_evaluator.py')},
            'outer_commit': git_head(WORK), 'core_commit': git_head(WORK / 'src' / 'cellworldmodel'),
            'runs_at_binding': sorted(str(p.relative_to(ROOT)) for p in RUNS.rglob('run.json')),
            'inputs_sha256': {str(p.relative_to(ROOT)): sha(p) for p in sorted(DATA.rglob('*')) if p.is_file()}}
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / 'plan.json', plan, exist_ok=False)
    log(f'plan written: {sha(OUT / "plan.json")[:16]}; tolerances {plan["tolerances"]}; runs so far {plan["runs_at_binding"]}')


def git_head(path):
    import subprocess
    r = subprocess.run(['git', '-C', str(path), 'rev-parse', 'HEAD'], capture_output=True, text=True)
    return r.stdout.strip() or None


# ------------------------------------------------------------------------------------------------ scoring


def row_seeds(row):
    """{seed: samples dict} of a trained row (only finished runs)."""
    out = {}
    for seed in SEEDS:
        d = RUNS / row / f'seed{seed}'
        if (d / 'run.json').exists() and (d / 'samples.npz').exists():
            rec = read_json(d / 'run.json')
            if rec.get('samples_sha256') and rec['samples_sha256'] != sha(d / 'samples.npz'):
                raise SystemExit(f'{d}/samples.npz differs from the sha256 in its run.json')
            z = np.load(d / 'samples.npz')
            out[seed] = {k: z[k] for k in z.files}
    return out


def per_start(samples, p_test, p_val, prior):
    """Per-start arrays and fitted calibration of one seed of a sampled row."""
    inx = well_x(samples['test_T']).reshape(len(p_test), -1)
    inv = well_x(samples['val_T']).reshape(len(p_val), -1)
    k = inx.shape[1]
    q, qv = smoothed(inx.sum(1), k), smoothed(inv.sum(1), k)
    ab = fit_calibration(qv, p_val)
    qc = apply_calibration(q, ab)
    return {'p_hat': inx.mean(1), 'q': q, 'q_cal': qc, 'ig_cal': information_gain(p_test, qc, prior),
            'ig_raw': information_gain(p_test, q, prior), 'abs_err': np.abs(inx.mean(1) - p_test),
            **{f'share{g}': single_fate_share(inx, g) for g in K_SHARE}}, ab


def per_start_probability(prob_test, prob_val, p_test, p_val, prior, k=K):
    """The same for a row that gives probabilities (WOT, the prior): q floored like a 256-sample row, shares = expectation."""
    lo = 0.5 / (k + 1.0)
    q, qv = np.clip(prob_test, lo, 1 - lo), np.clip(prob_val, lo, 1 - lo)
    ab = fit_calibration(qv, p_val)
    qc = apply_calibration(q, ab)
    return {'p_hat': np.asarray(prob_test, np.float64), 'q': q, 'q_cal': qc, 'ig_cal': information_gain(p_test, qc, prior),
            'ig_raw': information_gain(p_test, q, prior), 'abs_err': np.abs(prob_test - p_test),
            **{f'share{g}': exact_single_fate_share(prob_test, g) for g in K_SHARE}}, ab


def ece(p_hat, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p_hat, edges[1:-1]), 0, bins - 1)
    tot = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            tot += m.mean() * abs(p_hat[m].mean() - p[m].mean())
    return float(tot)


def interval(per_seed_arrays, boot_idx, denominator=None):
    """Seed-mean of per-start means, its bootstrap interval (same indices for all seeds), and the per-seed values.
    denominator (per-start array, e.g. the exact IG): report the ratio of means, the denominator resampled with the
    same indices."""
    stack = np.stack(per_seed_arrays)                                    # (n_seeds, n_starts)
    est, seeds = float(stack.mean()), stack.mean(1)
    boots = stack[:, boot_idx].mean(2).mean(0)                           # (B,)
    if denominator is not None:
        den = np.asarray(denominator, np.float64)
        est, seeds, boots = est / den.mean(), seeds / den.mean(), boots / den[boot_idx].mean(1)
    return {'estimate': float(est), 'ci95': [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            'seeds': [float(v) for v in seeds], '_boots': boots}


def verdict_le(stat, thr):
    """'yes' if interval upper < thr and every seed < thr; 'no' if interval lower > thr and every seed > thr."""
    lo, hi = stat['ci95']
    if hi < thr and all(v < thr for v in stat['seeds']):
        return 'yes'
    if lo > thr and all(v > thr for v in stat['seeds']):
        return 'no'
    return 'not established'


def score_stage(dest=None):
    """Score every finished row (dest: an interim directory instead of OUT; the final scoring writes OUT).  The population
    prior and the tolerances come from the plan file that the plan stage wrote."""
    plan = read_json(OUT / 'plan.json')
    dest = Path(dest) if dest else OUT
    dest.mkdir(parents=True, exist_ok=True)
    z = np.load(DATA / 'cells.npz')
    X, tt, split = z['X'], z['t'], z['split']
    ex = np.load(DATA / 'exact.npz')
    p_test, p_val = ex['p_test'], ex['p_val']
    prior = plan['data_references']['fate']['prior_share_x_train_t4']
    ceiling_i = information_gain(p_test, p_test, prior)
    ceiling = float(ceiling_i.mean())
    exact_share = {g: exact_single_fate_share(p_test, g) for g in K_SHARE}
    test_cells = {t: X[(tt == t) & (split == 'test')] for t in LATER}
    tau = {s: plan['tolerances'][f'{s:g}']['mean_over_t'] for s in MISPLACE}
    rng = np.random.default_rng(BOOT_SEED)
    boot_idx = rng.integers(0, len(p_test), size=(BOOT, len(p_test)))
    rows, per = {}, {}
    sources = {}
    for row in TRAINED:
        sd = row_seeds(row)
        if sd:
            sources[row] = sd
    sources['exact'] = {0: {'test_T': ex['ends_test'].reshape(-1, 2), 'val_T': ex['ends_val'].reshape(-1, 2),
                            **{f'pop_t{t:g}': ex['pop_exact'][:, i] for i, t in enumerate(LATER)}}}
    perm_seed = 20261017
    prng = np.random.default_rng(perm_seed)
    perm_test, perm_val = prng.permutation(len(p_test)), prng.permutation(len(p_val))
    for base in PERMUTED:
        if base in sources:
            sources[f'perm:{base}'] = {s_: permute_samples(v, perm_test, perm_val) for s_, v in sources[base].items()}
    wot_path = OUT / 'wot.npz'
    for row, sd in sources.items():
        seeds = sorted(sd)
        arrays, cal, pop = [], [], []
        for s_ in seeds:
            a_, ab = per_start(sd[s_], p_test, p_val, prior)
            arrays.append(a_)
            cal.append({'a': ab[0], 'b': ab[1], 'ece_raw': ece(a_['p_hat'], p_test),
                        'pearson_r': float(np.corrcoef(a_['p_hat'], p_test)[0, 1]) if np.ptp(a_['p_hat']) > 0 else None})
            e = {f'{t:g}': energy_distance(sd[s_][f'pop_t{t:g}'], test_cells[t]) for t in LATER}
            e['mean_over_t'] = float(np.mean([e[f'{t:g}'] for t in LATER]))
            e['share_x_t4_minus_heldout'] = float(well_x(sd[s_]['pop_t4']).mean() - well_x(test_cells[4.0]).mean())
            pop.append(e)
        per[row] = arrays
        rows[row] = summarize_row(row, seeds, arrays, cal, pop, boot_idx, ceiling, exact_share, tau, ceiling_i)
    if wot_path.exists():
        w = np.load(wot_path)
        a_, ab = per_start_probability(w['p_test'], w['p_val'], p_test, p_val, prior)
        per['wot'] = [a_]
        rows['wot'] = summarize_row('wot', [0], [a_], [{'a': ab[0], 'b': ab[1], 'ece_raw': ece(a_['p_hat'], p_test),
                                                        'pearson_r': float(np.corrcoef(a_['p_hat'], p_test)[0, 1])}],
                                    None, boot_idx, ceiling, exact_share, tau, ceiling_i)
    a_, ab = per_start_probability(np.full_like(p_test, prior), np.full_like(p_val, prior), p_test, p_val, prior)
    per['prior'] = [a_]
    rows['prior'] = summarize_row('prior', [0], [a_], [{'a': ab[0], 'b': ab[1], 'ece_raw': ece(a_['p_hat'], p_test),
                                                        'pearson_r': None}], None, boot_idx, ceiling, exact_share, tau,
                                ceiling_i)
    contrasts = {}
    for other in [r for r in PUBLISHED + ('wot', 'chreode-r0', 'chreode-r1') if r in per]:
        for main_row in [r for r in ('chreode-r2',) if r in per]:
            contrasts[f'{main_row} - {other}'] = paired(per[main_row], per[other], boot_idx)
    res = {'utc': now(), 'plan_sha256': None, 'ceiling_ig': ceiling,
           'prior': prior, 'exact_share': {str(g): float(v.mean()) for g, v in exact_share.items()}, 'tolerances': tau,
           'rows': rows, 'contrasts': contrasts, 'readings': readings(rows), 'environment': env()}
    write_json(dest / 'results.json', strip(res))
    np.savez(dest / 'per_start.npz', p_test=p_test, **{f'{r}__s{i}__{k_}': v for r, arrs in per.items()
                                                        for i, a_ in enumerate(arrs) for k_, v in a_.items()})
    (dest / 'results.md').write_text(markdown(res))
    log(f'scored {len(rows)} rows; readings {json.dumps(res["readings"])[:600]}')


PERMUTED = ('exact',)                                # the descriptive row with the start cells shuffled


def permute_samples(samples, perm_test, perm_val):
    """The same samples with the start cells shuffled (start i gets the K samples of start perm[i]); the one-sample
    population clouds at t = 1, 2, 4 are permuted too, so every pooled cloud and population score is unchanged."""
    k = samples['test_T'].shape[0] // len(perm_test)
    kv = samples['val_T'].shape[0] // len(perm_val)
    out = {'test_T': samples['test_T'].reshape(len(perm_test), k, 2)[perm_test].reshape(-1, 2),
           'val_T': samples['val_T'].reshape(len(perm_val), kv, 2)[perm_val].reshape(-1, 2)}
    for t in LATER:
        out[f'pop_t{t:g}'] = samples[f'pop_t{t:g}'][perm_test]
    return out


def strip(v):
    if isinstance(v, dict):
        return {k: strip(x) for k, x in v.items() if not str(k).startswith('_')}
    if isinstance(v, list):
        return [strip(x) for x in v]
    return v


def summarize_row(row, seeds, arrays, cal, pop, boot_idx, ceiling, exact_share, tau, ceiling_i=None):
    g0 = K_SHARE[0]
    out = {'label': LABELS.get(row, row), 'seeds': seeds,
           'ig_cal': interval([a['ig_cal'] for a in arrays], boot_idx),
           'ig_raw': interval([a['ig_raw'] for a in arrays], boot_idx),
           'ig_cal_share_of_ceiling': interval([a['ig_cal'] for a in arrays], boot_idx, ceiling_i),
           'mae': interval([a['abs_err'] for a in arrays], boot_idx),
           **{f'share{g}': interval([a[f'share{g}'] for a in arrays], boot_idx) for g in K_SHARE},
           **{f'share{g}_minus_exact': interval([a[f'share{g}'] - exact_share[g] for a in arrays], boot_idx)
              for g in K_SHARE},
           'calibration': cal}
    if pop is not None:
        m = np.array([e['mean_over_t'] for e in pop])
        out['population'] = {'per_seed': pop, 'mean_over_t': {'mean': float(m.mean()), 'sd': float(m.std(ddof=1))
                                                              if len(m) > 1 else None},
                             **{f'{t:g}': {'mean': float(np.mean([e[f'{t:g}'] for e in pop])),
                                           'sd': float(np.std([e[f'{t:g}'] for e in pop], ddof=1)) if len(pop) > 1 else None}
                                for t in LATER},
                             'share_x_t4_minus_heldout': float(np.mean([e['share_x_t4_minus_heldout'] for e in pop]))}
        fp = []
        for s_ in MISPLACE:
            if m.mean() <= tau[s_] and (m <= tau[s_]).all():
                fp.append('yes')
            elif (m > tau[s_]).all():
                fp.append('no')
            else:
                fp.append('not established')
        out['fits_population'], out['fits_population_approx'] = fp
    ig = out['ig_cal_share_of_ceiling']
    d16 = out[f'share{g0}_minus_exact']
    miss_ig = verdict_le({'ci95': ig['ci95'], 'seeds': ig['seeds']}, IG_MISS) == 'yes'
    lo, hi = d16['ci95']
    miss_share = (lo >= SHARE_MISS and all(v >= SHARE_MISS for v in d16['seeds'])) or \
                 (hi <= -SHARE_MISS and all(v <= -SHARE_MISS for v in d16['seeds']))
    rec_ig = ig['ci95'][0] >= IG_RECOVER and all(v >= IG_RECOVER for v in ig['seeds'])
    rec_share = lo >= -SHARE_RECOVER and hi <= SHARE_RECOVER and all(abs(v) <= SHARE_RECOVER for v in d16['seeds'])
    out['misses'] = {'ig': miss_ig, 'share': miss_share, 'any': miss_ig or miss_share}
    out['recovers'] = {'ig': rec_ig, 'share': rec_share, 'all': rec_ig and rec_share}
    out['per_cell'] = 'misses' if out['misses']['any'] else ('recovers' if out['recovers']['all'] else 'between')
    return out


def paired(a_rows, b_rows, boot_idx):
    """Calibrated IG difference (row a minus row b) on the same test starts: seed means, paired bootstrap."""
    da = np.stack([a['ig_cal'] for a in a_rows]).mean(0)
    db = np.stack([b['ig_cal'] for b in b_rows]).mean(0)
    d = da - db
    boots = d[boot_idx].mean(1)
    return {'estimate': float(d.mean()), 'ci95': [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]}


def readings(rows):
    out = {}
    for r in PUBLISHED:
        if r in rows:
            row = rows[r]
            out[f'H1 {r}'] = {'fits_population': row.get('fits_population'), 'per_cell': row['per_cell'],
                              'holds': row.get('fits_population') == 'yes' and row['per_cell'] == 'misses',
                              'does_well_per_cell': row['per_cell'] == 'recovers'}
    for r in FIX:
        if r in rows:
            row = rows[r]
            out[f'H2 {r}'] = {'fits_population': row.get('fits_population'), 'per_cell': row['per_cell'],
                              'holds': row.get('fits_population') == 'yes' and row['per_cell'] == 'recovers'}
    return out


def fmt(stat, digits=3, pct=False):
    if stat is None:
        return 'n.d.'
    f = (lambda v: f'{100 * v:+.1f}') if pct else (lambda v: f'{v:.{digits}f}')
    return f'{f(stat["estimate"])} [{f(stat["ci95"][0])}, {f(stat["ci95"][1])}]'


def markdown(res):
    lines = ['# Toy double-well results (machine summary)', '',
             f'ceiling IG {res["ceiling_ig"]:.3f} nats; prior {res["prior"]:.3f}; exact single-fate share (16) '
             f'{res["exact_share"]["16"]:.3f}; tolerance tau5 {res["tolerances"][0.05]:.4f}, tau10 '
             f'{res["tolerances"][0.1]:.4f}', '',
             '| row | seeds | energy distance (mean over t) | fits pop. | calibrated IG | share of ceiling | raw IG | '
             'single-fate share (16) − exact | temperature a | per cell |', '|---|---|---|---|---|---|---|---|---|---|']
    for r in PUBLISHED + FIX + DESCRIPTIVE + REFERENCES + tuple(f'perm:{b}' for b in PERMUTED):
        row = res['rows'].get(r)
        if row is None:
            continue
        pop = row.get('population')
        e = f'{pop["mean_over_t"]["mean"]:.4f} ± {pop["mean_over_t"]["sd"] or 0:.4f}' if pop else '—'
        a = np.mean([c['a'] for c in row['calibration']])
        lines.append(f'| {row["label"]} | {len(row["seeds"])} | {e} | {row.get("fits_population", "—")} | '
                     f'{fmt(row["ig_cal"])} | {fmt(row["ig_cal_share_of_ceiling"], pct=True)} | {fmt(row["ig_raw"])} | '
                     f'{fmt(row["share16_minus_exact"], pct=True)} | {a:.2f} | {row["per_cell"]} |')
    lines += ['', '## contrasts (calibrated IG, nats, paired bootstrap)', '']
    for k_, v in res['contrasts'].items():
        lines.append(f'- {k_}: {fmt(v)}')
    lines += ['', '## readings', '', '```', json.dumps(res['readings'], indent=1), '```', '']
    return '\n'.join(lines)


# ------------------------------------------------------------------------------------------------ tables

ZH = {'yes': 'yes', 'no': 'no', 'not established': 'not established', 'misses': 'misses', 'recovers': 'recovers',
      'between': 'between'}
TABLE_ROWS = PUBLISHED + FIX + ('chreode-r0', 'wot', 'exact', 'prior', 'perm:exact')
ZH_LABEL = {'otcfm': 'OT-CFM', 'prescient': 'PRESCIENT', 'pisde': 'PI-SDE', 'scdiffeq': 'scDiffEq', 'mioflow': 'MIOFlow',
            'tigon': 'TIGON', 'chreode-r2': 'Model, round 2 (self-coupling)', 'chreode-r1': 'Model, round 1 (self-coupling)',
            'chreode-r0': 'Model, round 0 (population loss, descriptive)', 'wot': 'WOT (reference)',
            'exact': 'exact process (256 paths per start cell)', 'prior': 'population prior (constant)',
            'perm:exact': 'exact process, start cells shuffled (descriptive)'}


def zfmt(stat, digits=3, pct=False):
    if stat is None:
        return '—'
    f = (lambda v: f'{100 * v:+.1f}') if pct else (lambda v: f'{v:+.{digits}f}')
    return f'{f(stat["estimate"])} [{f(stat["ci95"][0])}, {f(stat["ci95"][1])}]'


def tables_stage():
    """out/tables.md: the result tables rendered from results.json (numbers copied, never retyped)."""
    res = read_json(OUT / 'results.json')
    R = res['rows']
    L = []
    L += ['## 1. Per-start fate and population fit (mean of three seeds; 95% intervals from a bootstrap over the test '
          'start cells)', '',
          '| row | seeds | energy distance (mean of t = 1, 2, 4; mean ± SD) | fits population | calibrated information gain '
          '(nats) | share of the ceiling (%) | raw information gain (nats) | single-fate share minus exact (points) | '
          'per-start reading |', '|---|---|---|---|---|---|---|---|---|']
    for r in TABLE_ROWS:
        if r not in R:
            continue
        row = R[r]
        pop = row.get('population')
        e = f'{pop["mean_over_t"]["mean"]:.4f} ± {pop["mean_over_t"]["sd"]:.4f}' if pop and pop['mean_over_t']['sd'] is not None \
            else (f'{pop["mean_over_t"]["mean"]:.4f}' if pop else '—')
        L.append(f'| {ZH_LABEL.get(r, r)} | {len(row["seeds"])} | {e} | {ZH.get(row.get("fits_population"), "—")} | '
                 f'{zfmt(row["ig_cal"])} | {zfmt(row["ig_cal_share_of_ceiling"], pct=True).replace("+", "")} | '
                 f'{zfmt(row["ig_raw"])} | {zfmt(row["share16_minus_exact"], pct=True)} | {ZH.get(row["per_cell"], row["per_cell"])} |')
    L += ['', f'Ceiling (information gain of the exact probabilities themselves) {res["ceiling_ig"]:.3f} nats; population '
              f'prior {res["prior"]:.3f}; exact single-fate share {100 * float(res["exact_share"]["16"]):.1f}%; '
              f'τ5 = {res["tolerances"]["0.05"]:.4f}, τ10 = {res["tolerances"]["0.1"]:.4f}.', '']
    L += ['## 2. Population fit per time point (energy distance, mean ± SD over three seeds) and the error of the '
          'share of X at t = 4', '',
          '| row | t = 1 | t = 2 | t = 4 | share of X minus held-out cells (points) | approximate fit (τ10) |',
          '|---|---|---|---|---|---|']
    for r in TABLE_ROWS:
        row = R.get(r)
        if not row or not row.get('population'):
            continue
        pop = row['population']
        cell = lambda t: f'{pop[t]["mean"]:.4f}' + (f' ± {pop[t]["sd"]:.4f}' if pop[t]['sd'] is not None else '')  # noqa: E731
        L.append(f'| {ZH_LABEL.get(r, r)} | {cell("1")} | {cell("2")} | {cell("4")} | '
                 f'{100 * pop["share_x_t4_minus_heldout"]:+.1f} | {ZH.get(row.get("fits_population_approx"), "—")} |')
    L += ['', '## 3. Calibration (fitted per seed on the 500 calibration start cells)', '',
          '| row | temperature a (per seed) | bias b (per seed) | ECE (uncalibrated) | mean absolute error \\|p̂ − p\\| | '
          'Pearson r(p̂, p) | single-fate share (16) | single-fate share (64) |', '|---|---|---|---|---|---|---|---|']
    for r in TABLE_ROWS:
        row = R.get(r)
        if not row:
            continue
        cal = row['calibration']
        rr = [c['pearson_r'] for c in cal if c['pearson_r'] is not None]
        a_s = ', '.join('%.2f' % c['a'] for c in cal)
        b_s = ', '.join('%+.2f' % c['b'] for c in cal)
        ece_s = '%.3f' % np.mean([c['ece_raw'] for c in cal])
        r_s = ('%.3f' % np.mean(rr)) if rr else '—'
        L.append(f'| {ZH_LABEL.get(r, r)} | {a_s} | {b_s} | {ece_s} | {zfmt(row["mae"]).replace("+", "")} | {r_s} | '
                 f'{100 * row["share16"]["estimate"]:.1f}% | {100 * row["share64"]["estimate"]:.1f}% |')
    L += ['', '## 4. Calibrated information gain of the model, round 2, minus each row (nats, paired bootstrap)', '',
          '| contrast | difference [95%] |', '|---|---|']
    for k_, v in res['contrasts'].items():
        L.append(f'| {k_} | {zfmt(v)} |')
    L += ['', '## 5. Readings stated before scoring', '', '| reading | row | fits population | per-start reading | holds |',
          '|---|---|---|---|---|']
    for k_, v in res['readings'].items():
        h, r = k_.split(' ', 1)
        L.append(f'| {h} | {ZH_LABEL.get(r, r)} | {ZH.get(v["fits_population"], "—")} | {ZH.get(v["per_cell"], v["per_cell"])} | '
                 f'{"yes" if v["holds"] else "no"} |')
    (OUT / 'tables.md').write_text('\n'.join(L) + '\n')
    log(f'tables written: {OUT / "tables.md"}')


# ------------------------------------------------------------------------------------------------ figure

FIG_ROWS = PUBLISHED + ('chreode-r1', 'chreode-r2', 'chreode-r0', 'wot', 'exact')
INK, MUTED, GRID, SURFACE = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
C_PUBLISHED, C_CHREODE, C_WOT, C_EXACT = '#8c8b87', '#2a78d6', '#eb6834', '#0b0b0b'


def row_color(r):
    if r == 'chreode-r0':
        return '#86b6ef'
    return C_CHREODE if r.startswith('chreode') else C_WOT if r == 'wot' else C_EXACT if r == 'exact' else C_PUBLISHED


def figure_stage():
    """Summary figure: (a) population energy distance, (b) calibrated IG share of the exact ceiling, (c) single-fate share
    minus the exact share, published models first; (d) predicted against exact fate probability per test start."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    res = read_json(OUT / 'results.json')
    per = np.load(OUT / 'per_start.npz')
    p_test = per['p_test']
    rows = [r for r in FIG_ROWS if r in res['rows']]
    short = {'chreode-r1': 'Chreode, self-coupling r1', 'chreode-r2': 'Chreode, self-coupling r2',
             'chreode-r0': 'Chreode r0 (pop. loss)', 'wot': 'WOT (reference)', 'exact': 'Exact process'}
    names = [short.get(r, LABELS.get(r, r)) for r in rows]
    plt.rcParams.update({'font.size': 7, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED,
                         'ytick.color': INK, 'axes.linewidth': 0.6, 'font.family': 'DejaVu Sans'})
    fig = plt.figure(figsize=(7.1, 6.2), facecolor='white')
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 0.95], hspace=0.38, wspace=0.12, left=0.215, right=0.985, top=0.93,
                          bottom=0.08)
    y = np.arange(len(rows))[::-1]
    panels = [('a', 'Population fit\nenergy distance, mean of t = 1, 2, 4', 'pop'),
              ('b', 'Per-cell fate\ncalibrated IG, % of the exact ceiling', 'ig'),
              ('c', 'Samples all in one well (16 per cell)\nshare minus exact share, points', 'share')]
    for j, (tag, title, kind) in enumerate(panels):
        ax = fig.add_subplot(gs[0, j])
        for yi, r in zip(y, rows):
            row = res['rows'][r]
            col = row_color(r)
            if kind == 'pop':
                pop = row.get('population')
                if not pop:
                    ax.text(1.3e-4, yi, 'n.a. (a coupling)', va='center', fontsize=6, color=MUTED)
                    continue
                vals = [max(e['mean_over_t'], 2e-4) for e in pop['per_seed']]
                est = max(pop['mean_over_t']['mean'], 2e-4)
                lo = hi = None
            elif kind == 'ig':
                st = row['ig_cal_share_of_ceiling']
                vals, est, (lo, hi) = [100 * v for v in st['seeds']], 100 * st['estimate'], [100 * v for v in st['ci95']]
            else:
                st = row['share16_minus_exact']
                vals, est, (lo, hi) = [100 * v for v in st['seeds']], 100 * st['estimate'], [100 * v for v in st['ci95']]
            left = 1e-4 if kind == 'pop' else 0
            ax.barh(yi, est - left, left=left, height=0.55, color=col, alpha=0.85 if r != 'exact' else 0.35, zorder=2,
                    linewidth=0)
            if lo is not None:
                ax.plot([lo, hi], [yi, yi], color=INK, lw=0.8, zorder=3)
            if len(vals) > 1:
                ax.scatter(vals, [yi] * len(vals), s=9, color=INK, edgecolor='white', linewidth=0.6, zorder=4)
        if kind == 'pop':
            tau = res['tolerances']['0.05']
            ax.set_xscale('log')
            pmax = max([max(e['mean_over_t'] for e in res['rows'][r_]['population']['per_seed'])
                        for r_ in rows if res['rows'][r_].get('population')] + [0.1])
            ax.set_xlim(1e-4, 10 ** np.ceil(np.log10(pmax * 1.5)))
            ax.axvline(tau, color=INK, ls='--', lw=0.7)
            ax.text(tau * 1.08, -0.55, '5% of cells in\nthe wrong well', fontsize=5.5, color=MUTED, va='bottom')
        elif kind == 'ig':
            for v, lab in ((80, 'misses'), (90, 'recovers')):
                ax.axvline(v, color=INK, ls='--' if v == 90 else ':', lw=0.7)
            ax.set_xlim(min(0, ax.get_xlim()[0]), 105)
        else:
            ax.axvline(0, color=INK, lw=0.7)
            for v in (-15, 15):
                ax.axvline(v, color=INK, ls=':', lw=0.7)
            for v in (-10, 10):
                ax.axvline(v, color=INK, ls='--', lw=0.7)
        ax.set_yticks(y)
        ax.set_yticklabels(names if j == 0 else [])
        ax.tick_params(axis='y', length=0)
        ax.grid(axis='x', color=GRID, lw=0.6, zorder=0)
        ax.set_axisbelow(True)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
        ax.set_title(title, fontsize=7, loc='left', color=INK)
        bb = ax.get_position()
        fig.text(bb.x0 - (0.012 if j else 0.19), bb.y1 + 0.045, tag, fontsize=9, fontweight='bold', va='bottom')
        ax.set_ylim(-0.6, len(rows) - 0.4)
    from matplotlib.patches import Patch
    handles = [Patch(color=C_PUBLISHED, label='published models'), Patch(color=C_CHREODE, label='Chreode (self-coupling)'),
               Patch(color='#86b6ef', label='Chreode round 0 (descriptive)'), Patch(color=C_WOT, label='WOT'),
               Patch(color=C_EXACT, alpha=0.35, label='exact process')]
    fig.legend(handles=handles, loc='upper center', ncol=6, frameon=False, fontsize=5.6, bbox_to_anchor=(0.58, 0.505),
               handlelength=1.2, columnspacing=0.9)
    # (d) predicted vs exact per test start (seed 0)
    show = [r for r in PUBLISHED + ('wot', 'chreode-r0', 'chreode-r1', 'chreode-r2') if r in res['rows']]
    ncol = 5
    sub = gs[1, :].subgridspec(2, ncol, hspace=0.45, wspace=0.18)
    for i, r in enumerate(show[:2 * ncol]):
        ax = fig.add_subplot(sub[i // ncol, i % ncol])
        key = f'{r}__s0__p_hat'
        if key in per.files:
            ax.scatter(p_test, per[key], s=2, color=row_color(r), alpha=0.35, linewidth=0, rasterized=True)
        ax.plot([0, 1], [0, 1], color=INK, lw=0.7)
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.03, 1.03)
        ax.set_xticks([0, 0.5, 1])
        ax.set_yticks([0, 0.5, 1])
        ax.tick_params(labelsize=6, length=2)
        if i % ncol:
            ax.set_yticklabels([])
        if i < ncol and len(show) > ncol:
            ax.set_xticklabels([])
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
        tiny = {'chreode-r0': 'Chreode r0', 'chreode-r1': 'Chreode r1', 'chreode-r2': 'Chreode r2', 'wot': 'WOT'}
        ax.set_title(tiny.get(r, short.get(r, LABELS.get(r, r))), fontsize=6.5, loc='left', color=INK)
        if i == 0:
            bb = ax.get_position()
            fig.text(bb.x0 - 0.19, bb.y1 + 0.03, 'd', fontsize=9, fontweight='bold', va='bottom')
    fig.text(0.58, 0.012, 'exact probability of fate X (Monte Carlo, 4,000 paths)', ha='center', fontsize=7)
    fig.text(0.13, 0.25, 'predicted probability\n(share of 256 samples)', rotation=90, va='center', ha='center', fontsize=7)
    for ext in ('png', 'svg'):
        fig.savefig(OUT / f'fig-double-well.{ext}', dpi=300, facecolor='white')
    log(f'figure written: {OUT / "fig-double-well.png"}')


# ------------------------------------------------------------------------------------------------ main


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=['data', 'plan', 'score', 'tables', 'figure'])
    ap.add_argument('--interim', action='store_true', help='score: write to out/interim/<time>/ (rows finished so far)')
    args = ap.parse_args()
    log(f'{args.stage} start {now()} root {ROOT}')
    if args.stage == 'data':
        data_stage()
    elif args.stage == 'plan':
        plan_stage()
    elif args.stage == 'score':
        score_stage(OUT / 'interim' / time.strftime('%Y%m%dT%H%M%SZ', time.gmtime()) if args.interim else None)
    elif args.stage == 'tables':
        tables_stage()
    elif args.stage == 'figure':
        figure_stage()


if __name__ == '__main__':
    main()
