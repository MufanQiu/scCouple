#!/usr/bin/env python3
"""CPU smoke test of the method's code path.

Runs the whole method end to end on a small simulated data set in a few minutes on a CPU:

  1. simulate   unpaired snapshots of a two-dimensional double well (the process of Fig. 3a,b and Extended Data Fig. 5):
                dX = -grad U dt + 0.6 dW,  U(x, y) = (x^2 - 1)^2 - 0.15 x + 2 y^2,  snapshots at t = 0, 1, 2, 4;
                each start cell's exact fate probability (left well at t = 4) from Monte Carlo paths
  2. round 0    train the model (stochastic landscape generator, energy-distance population objective; the recipe of the
                paper's population configuration) for a few updates, sample, score
  3. table      self-coupling: the round-0 model's samples of every training cell, the kernel to the next snapshot's
                training cells, unbalanced Sinkhorn and the chain to t = 4 (the destination tables of round 1)
  4. round 1    train again with the per-source energy score on those tables (lambda = 1), sample, score

Scores: energy distance of the predicted population to held-out cells at t = 1, 2, 4, and the per-cell fate information
gain (nats) of each held-out start cell's predicted left-well share against its exact probability, relative to the
training prior.  With a few updates the numbers only show that the path runs; they are not the paper's results.

  python smoke/smoke_test.py --out /tmp/smoke                      (from the repository root; PYTHONPATH=src:.)

The data, training recipe and table construction follow experiments/toy/double_well.py and experiments/toy/train_models.py
(the toy double-well study) at a smaller size: fewer cells, fewer Monte Carlo paths, a coarser time step.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import runpy
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
PKG = HERE.parent
for _p in (PKG, PKG / 'src'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# process and design of the toy study, reduced sizes
SIGMA, TILT, KY = 0.6, 0.15, 2.0
SADDLE = float(np.sort(np.roots([4.0, 0.0, -4.0, -TILT]).real)[1])
TIMES = (0.0, 1.0, 2.0, 4.0)
LATER = (1.0, 2.0, 4.0)
T_FATE = 4.0
N_SPLIT = {'train': 400, 'val': 100, 'test': 150}
DT = 1e-2
N_PATHS = 200
DATA_SEED = 20261020
REP_NAME = 'toy2d'

# population configuration of the toy study (experiments/toy/train_models.py), updates set by --updates
STOCHLAND_EXPERIMENT = 'g2a_m10_wdit_stochland_time2vecu_lowfreqcurl_uncertainty_adamw'
WOT = {'epsilon': 0.05, 'lambda1': 1.0, 'lambda2': 50.0, 'numItermax': 1000000, 'stopThr': 1e-9}


def log(msg):
    print(f'[smoke {time.strftime("%H:%M:%S")}] {msg}', flush=True)


# ------------------------------------------------------------------------------------------------ 1. data


def grad_u(x, y):
    return 4.0 * x ** 3 - 4.0 * x - TILT, 2.0 * KY * y


def euler_maruyama(x, y, t_end, rng, record=()):
    x, y = x.copy(), y.copy()
    n_steps = int(round(t_end / DT))
    rec = {}
    for i in range(1, n_steps + 1):
        gx, gy = grad_u(x, y)
        x = x - gx * DT + SIGMA * np.sqrt(DT) * rng.standard_normal(x.shape)
        y = y - gy * DT + SIGMA * np.sqrt(DT) * rng.standard_normal(y.shape)
        t = i * DT
        for r in record:
            if abs(t - r) < DT / 2:
                rec[r] = np.stack([x, y], -1)
    return np.stack([x, y], -1), rec


def draw_starts(n, rng):
    return np.stack([rng.normal(SADDLE, 0.25, n), rng.normal(0.0, 0.2, n)], -1)


def simulate(out):
    import pandas as pd
    rows = {'X': [], 't': [], 'split': []}
    for ti, t in enumerate(TIMES):
        for si, s in enumerate(N_SPLIT):
            rng = np.random.default_rng(np.random.SeedSequence([DATA_SEED, 1, ti, si]))
            z0 = draw_starts(N_SPLIT[s], rng)
            z = z0 if t == 0 else euler_maruyama(z0[:, 0], z0[:, 1], t, rng)[0]
            rows['X'].append(z)
            rows['t'].append(np.full(len(z), t))
            rows['split'].append(np.array([s] * len(z)))
    X, tt, split = (np.concatenate(rows[k]) for k in ('X', 't', 'split'))
    starts = X[(tt == 0) & (split == 'test')]
    rng = np.random.default_rng(np.random.SeedSequence([DATA_SEED, 2]))
    paths = np.repeat(starts, N_PATHS, 0)
    end, _ = euler_maruyama(paths[:, 0], paths[:, 1], T_FATE, rng)
    p_exact = (end[:, 0] < 0).reshape(len(starts), N_PATHS).mean(1)
    rep = out / 'data' / 'reps' / REP_NAME
    rep.mkdir(parents=True, exist_ok=True)
    order = np.lexsort((np.array([list(N_SPLIT).index(s) for s in split]), tt))
    X, tt, split = X[order], tt[order], split[order]
    np.savez(rep / 'representations.npz', scvi128=X.astype(np.float32))
    pd.DataFrame({'cell_id': [f'toy{i:05d}' for i in range(len(X))], 'time': tt, 'split': split,
                  'parent_row_id': np.arange(len(X))}).to_csv(rep / 'metadata.tsv', sep='\t', index=False)
    (rep / 'split_manifest.json').write_text(json.dumps({
        'representation_is_native_space': True, 'dataset': REP_NAME, 'source': 'smoke test simulation',
        'n_rows': int(len(X)), 'key': 'scvi128 holds the raw 2-D coordinates (the adapter reads this key)'}, indent=1))
    log(f'simulated {len(X)} cells, {len(starts)} test starts x {N_PATHS} paths; mean exact left-well probability '
        f'{p_exact.mean():.3f}')
    return {'X': X, 't': tt, 'split': split, 'p_exact': p_exact, 'rep': rep}


# ------------------------------------------------------------------------------------------------ 2./4. the model


def ensure_git_checkout():
    """Record git root if present; for unpacked non-git archives, enable non-mutating archive provenance mode."""
    import subprocess
    inside = subprocess.run(['git', '-C', str(PKG), 'rev-parse', '--show-toplevel'], capture_output=True, text=True)
    if inside.returncode == 0:
        return inside.stdout.strip()
    os.environ['CWM_ALLOW_NON_GIT'] = '1'
    log(f'{PKG} is an unpacked non-git archive; enabling CWM_ALLOW_NON_GIT=1 without mutating the directory')
    return str(PKG)

def register_dataset(out):
    """The toy data set gets the Weinreb benchmark's dataset config with 2 dimensions (as the toy study does)."""
    from cellworldmodel.benchmark import configs
    os.environ['CWM_PAPER_BENCH_STANDARDIZE_METRICS'] = '1'
    os.environ['CWM_PAPER_BENCH_REPRESENTATION_ROOT'] = str(out / 'data' / 'reps')
    os.environ['WANDB_MODE'] = 'disabled'
    configs.DATASET_CONFIGS['paper_native_toy2d'] = dict(configs.DATASET_CONFIGS['paper_weinreb_scvi128'])
    configs.DEFAULT_PCS['paper_native_toy2d'] = 2


def train(out_dir, updates, seed, dit_size, batch_size, table=None):
    argv = ['--experiment', STOCHLAND_EXPERIMENT, '--dataset', 'paper_native_toy2d', '--seed', str(seed),
            '--split-seed', '42', '--epochs', str(updates), '--lr', '3e-4', '--dit-size', dit_size,
            '--batch-size', str(batch_size),
            '--wdit-time-delta-scale', '19', '--wdit-curl-time-delta-scale', '19', '--output-dir', str(out_dir),
            '--save-checkpoint', '--val-every', str(max(1, updates // 2)), '--validation-metric',
            'val_energy_standardized_mean', '--validation-source-subsample', '512', '--validation-max-target', '1024',
            '--validation-max-preds', '1024', '--early-stopping-patience', '2000', '--early-stopping-min-delta', '9e-06',
            '--log-every', str(max(1, updates // 4)), '--transport-objective', 'energy', '--transport-blur', '0.05',
            '--selection-after-warmup']
    if table is not None:
        argv += ['--lambda-psrc', '1', '--psrc-targets', str(table)]
    (out_dir.parent / f'{out_dir.name}-command.txt').parent.mkdir(parents=True, exist_ok=True)
    (out_dir.parent / f'{out_dir.name}-command.txt').write_text(
        'python -m cellworldmodel.script.run_intermediate_eval ' + ' '.join(argv) + '\n')
    saved = sys.argv
    sys.argv = ['cellworldmodel.script.run_intermediate_eval', *argv]
    try:
        runpy.run_module('cellworldmodel.script.run_intermediate_eval', run_name='__main__')
    finally:
        sys.argv = saved


def evaluator():
    from experiments.forecasting import unified_evaluator
    return unified_evaluator


def load(run_dir):
    import torch
    from cellworldmodel.evaluation.prediction import ScaledNoiseGenerator
    ET = evaluator()
    ckpt = ET.selected_checkpoint(run_dir)
    net, _ = ET.load_our_model(run_dir, 2, torch.device('cpu'), checkpoint_path=ckpt)
    return net, ScaledNoiseGenerator(net, 1.0, source_chunk=8).eval(), ckpt


def energy_distance(a, b):
    def mean_dist(u, v):
        return float(np.sqrt(((u[:, None, :] - v[None, :, :]) ** 2).sum(-1)).mean())
    return 2.0 * mean_dist(a, b) - mean_dist(a, a) - mean_dist(b, b)


def score(run_dir, d, k, seed):
    ET = evaluator()
    net, wrapped, ckpt = load(run_dir)
    import torch
    dev = torch.device('cpu')
    starts = d['X'][(d['t'] == 0) & (d['split'] == 'test')].astype(np.float32)
    res = {'checkpoint': ckpt.name, 'energy_distance': {}}
    for i, t in enumerate(LATER):
        pred = ET.predict(net, starts, t, 1, dev, seed + 10 + i)
        obs = d['X'][(d['t'] == t) & (d['split'] == 'test')]
        res['energy_distance'][f't{t:g}'] = energy_distance(pred, obs)
    samples = ET.predict(wrapped, starts, T_FATE, k, dev, seed + 20).reshape(len(starts), k, 2)
    q = np.clip(((samples[:, :, 0] < 0).sum(1) + 0.5) / (k + 1.0), 1e-6, 1 - 1e-6)
    p = d['p_exact']
    prior = float((d['X'][(d['t'] == T_FATE) & (d['split'] == 'train')][:, 0] < 0).mean())

    def expected_log(r):
        return p * np.log(r) + (1 - p) * np.log(1 - r)
    res['fate_information_gain_nats'] = float((expected_log(q) - expected_log(np.full_like(q, prior))).mean())
    res['fate_corr_with_exact'] = float(np.corrcoef(q, p)[0, 1]) if q.std() > 0 else None
    res['finite'] = bool(np.isfinite(samples).all() and all(np.isfinite(v) for v in res['energy_distance'].values()))
    return res


# ------------------------------------------------------------------------------------------------ 3. self-coupling table


def sqdist(x, y):
    import torch
    c = -2.0 * (x @ y.T)
    c += (x * x).sum(1)[:, None]
    c += (y * y).sum(1)[None, :]
    return torch.clamp(c, min=0.0)


def model_log_kernel(samples, k, targets, eps):
    """log K_ij = log 1/k sum_k exp(-|yhat_ik - y_j|^2 / (eps m0)), m0 = median squared distance of the sample-0
    predictions to the targets (experiments/toy/train_models.py, model_log_kernel)."""
    import torch
    n = samples.shape[0] // k
    s3 = samples.reshape(n, k, -1)
    med = float(torch.median(sqdist(s3[:, 0], targets).reshape(-1)))
    e = (sqdist(samples, targets) * (-1.0 / (eps * med))).reshape(n, k, targets.shape[0])
    return torch.logsumexp(e, 1) - float(np.log(k))


def chain_tables(kernels):
    """Unbalanced Sinkhorn per consecutive pair (WOT's default parameters, uniform masses), then the chain:
    adjacent = rownorm(plan), longer = rownorm(previous conditional @ next plan) (experiments/toy/train_models.py)."""
    import ot
    import torch
    plans = {}
    for (s, t), lk in kernels.items():
        a = torch.full((lk.shape[0],), 1.0 / lk.shape[0], dtype=torch.float64)
        b = torch.full((lk.shape[1],), 1.0 / lk.shape[1], dtype=torch.float64)
        eps = WOT['epsilon']
        plan = ot.unbalanced.sinkhorn_unbalanced(a, b, -eps * lk, reg=eps, reg_m=(WOT['lambda1'], WOT['lambda2']),
                                                 method='sinkhorn', reg_type='entropy', numItermax=WOT['numItermax'],
                                                 stopThr=WOT['stopThr'])
        if not bool((plan.sum(1) > 0).all()):
            raise SystemExit('a coupling row lost all mass')
        plans[(s, t)] = plan
    cond = {}
    for i, s in enumerate(TIMES):
        c = None
        for j in range(i + 1, len(TIMES)):
            p = plans[(TIMES[j - 1], TIMES[j])]
            c = p / p.sum(1, keepdim=True) if c is None else (c @ p) / (c @ p).sum(1, keepdim=True)
            cond[(s, TIMES[j])] = c
    return cond


def build_table(run_dir, d, path, k, seed):
    import torch
    from cellworldmodel.training.source_ot import TARGETS_SCHEMA, transition_key
    import hashlib
    ET = evaluator()
    _, wrapped, _ = load(run_dir)
    X = d['X'].astype(np.float32)
    rows = {t: np.where(np.isclose(d['t'], t) & (d['split'] == 'train'))[0] for t in TIMES}
    T = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float64))     # noqa: E731
    kernels = {}
    for i, (s, t) in enumerate(zip(TIMES[:-1], TIMES[1:])):
        pred = ET.predict(wrapped, X[rows[s]], t - s, k, torch.device('cpu'), seed + 100 + i)
        kernels[(s, t)] = model_log_kernel(T(pred), k, T(X[rows[t]]), WOT['epsilon'])
    cond = chain_tables(kernels)
    rep = d['rep']
    digest = {n: hashlib.sha256((rep / n).read_bytes()).hexdigest() for n in ('metadata.tsv', 'representations.npz')}
    arrays = {'schema': np.array(TARGETS_SCHEMA), 'metadata_sha256': np.array(digest['metadata.tsv']),
              'representations_sha256': np.array(digest['representations.npz']),
              'transitions': np.array([transition_key(s, t) for (s, t) in cond])}
    for (s, t), c in cond.items():
        key = transition_key(s, t)
        cn = c.numpy().astype(np.float32)
        arrays[f'{key}__source_rows'], arrays[f'{key}__target_rows'] = rows[s], rows[t]
        arrays[f'{key}__conditional'] = cn / cn.sum(1, keepdims=True)
    np.savez(path, **arrays)
    share = float((cond[(0.0, 4.0)].numpy() @ (X[rows[4.0], 0] < 0)).mean())
    log(f'self-coupling table {path.name}: {len(cond)} transitions; mean left-well share from t = 0: {share:.3f}')
    return share


# ------------------------------------------------------------------------------------------------ main


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True, type=Path, help='new or empty output directory')
    ap.add_argument('--updates', type=int, default=40, help='training updates per round (paper: 20,000)')
    ap.add_argument('--k', type=int, default=16, help='samples per start cell for the fate score and the table')
    ap.add_argument('--dit-size', default='tiny', choices=['tiny', 'small'],
                    help='generator size (paper: small, 41.3M parameters; too slow for a CPU smoke test)')
    ap.add_argument('--batch-size', type=int, default=32, help='source cells per update (paper: 512, 8 samples each)')
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = ''           # CPU only
    import torch
    torch.set_num_threads(args.threads)
    out = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f'{out} is not empty')
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    report = {'python': sys.version.split()[0], 'platform': platform.platform(), 'torch': torch.__version__,
              'numpy': np.__version__, 'args': {k: str(v) for k, v in vars(args).items()}, 'stages': {}}

    def stage(name, fn):
        t0 = time.time()
        log(f'{name} ...')
        value = fn()
        report['stages'][name] = {'seconds': round(time.time() - t0, 1)}
        return value

    report['code_checkout'] = ensure_git_checkout()
    d = stage('simulate', lambda: simulate(out))
    register_dataset(out)
    r0 = out / 'runs' / 'round0'
    stage('train round 0', lambda: train(r0, args.updates, args.seed, args.dit_size, args.batch_size))
    report['round0'] = stage('score round 0', lambda: score(r0, d, args.k, 1000))
    table = out / 'tables' / 'round1.npz'
    table.parent.mkdir(parents=True, exist_ok=True)
    report['table_share_left'] = stage('self-coupling table', lambda: build_table(r0, d, table, args.k, 2000))
    r1 = out / 'runs' / 'round1'
    stage('train round 1', lambda: train(r1, args.updates, args.seed, args.dit_size, args.batch_size, table=table))
    report['round1'] = stage('score round 1', lambda: score(r1, d, args.k, 3000))
    report['exact'] = {'mean_left_probability': float(d['p_exact'].mean())}
    report['seconds'] = round(time.time() - started, 1)
    ok = report['round0']['finite'] and report['round1']['finite']
    report['status'] = 'pass' if ok else 'fail'
    (out / 'smoke_result.json').write_text(json.dumps(report, indent=1))
    for r in ('round0', 'round1'):
        e = report[r]['energy_distance']
        log(f'{r}: energy distance ' + ', '.join(f'{k} {v:.4f}' for k, v in e.items())
            + f'; fate information gain {report[r]["fate_information_gain_nats"]:+.4f} nats')
    log(f'{report["status"].upper()} in {report["seconds"]:.0f} s; report {out / "smoke_result.json"}')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
