#!/usr/bin/env python3
"""Trains and samples scDiffEq under our protocol, in scDiffEq's own environment.

scDiffEq (Vinyard et al., Nat. Mach. Intell. 2025) runs in its own Python environment: scdiffeq 0.1.10rc0 (GitHub
commit 759ee4f13961a38d3643c419cc4ca1bb1a1ee6f4, the release the paper cites) with torch 2.10.0+cu128.  Run this script
with that environment's interpreter (``$CW_SCDIFFEQ_PYTHON``) and with the repository root on ``PYTHONPATH`` (the
script imports ``experiments.common``).

The model and its training follow the authors' Task-1 (fate prediction) pipeline as released in scdiffeq-analyses
v0.1.0rc0 (commit 0c630b3d): scdiffeq_analyses.fate_prediction.run_fate_prediction with the values of
docker/fate_prediction-linux/config.yaml (scDiffEq(...) with these parameters, sdq.callbacks.StochasticWeightAveraging
(swa_lrs = 1e-5), fit(train_epochs = 2500, ckpt_frequency = 1, save_last_ckpt = True, keep_ckpts = 3, monitor =
"epoch_validation_loss", mode = "min"), then a checkpoint saved after training).  Changes forced by our protocol: the
input is the raw embedding of our training pool in the encoder space of the run (128 dims, so latent_dim = 128 and no
VAE) instead of the authors' 50-PC LARRY space of wells 0 / 1; no wandb logger and no LARRY FatePredictionCallback (it
scores lineage labels during training and changes nothing in the model); monitor_hardware off (logging only).

  smoke   a few epochs on the real training pool, then the sampling path on a few sources; timings and checks
  train   one seed: train, save the candidate checkpoints, then sample every candidate (see sample)
  sample  sample every candidate checkpoint of a trained seed: 64 samples per fate source (test 939, validation 342) at
          days 4 and 6, one sample per population source (5,650 test day-2 cells) and per validation day-2 cell (2,825;
          the secondary checkpoint rule), 64 samples per cell of scDiffEq's own metric (859) at day 6

Inputs (written by ``experiments.baselines.scdiffeq prep``, or by the fate pipeline for the shared-space run):
$SCDIFFEQ_ROOT/inputs/train-cells.npz and $SCDIFFEQ_ROOT/inputs/sources.npz.  $SCDIFFEQ_ROOT defaults to
``work/scdiffeq``.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import sys
import time

# Started by path (python experiments/baselines/<file>.py), Python puts this folder first on sys.path, where
# experiments/baselines/scdiffeq.py, the module of our protocol, would shadow the scDiffEq package this script imports.
# The script reaches the repository through its root on PYTHONPATH, so the folder is taken off the path.
if __name__ == '__main__' and sys.path and \
        os.path.realpath(sys.path[0] or os.curdir) == os.path.dirname(os.path.realpath(__file__)):
    del sys.path[0]

import numpy as np

from experiments.common import paths
from experiments.common.io import now, read_json, sha

ROOT = Path(os.environ.get('SCDIFFEQ_ROOT', str(paths.work('scdiffeq'))))
INPUTS = ROOT / 'inputs'
RUNS = ROOT / 'runs'
USE_KEY, TIME_KEY, WEIGHT_KEY = 'X_s2xa', 't', 'W'   # AnnData keys; stored in the checkpoints' hyperparameters
K = 64
SCDIFFEQ_COMMIT = '759ee4f13961a38d3643c419cc4ca1bb1a1ee6f4'
# The authors' Task-1 values (run_fate_prediction defaults overridden by docker/fate_prediction-linux/config.yaml; the
# published version_* hparams.yaml of manuscript/models/LARRY.fate_prediction agree on lr, step size, widths, dropout,
# batch size).  dt = 0.1, train_val_split = [0.9, 0.1], gradient_clip_val = 0.5, RMSprop, StepLR are scDiffEq defaults.
MODEL = {'DiffEq_type': 'SDE', 'potential_type': 'fixed', 'mu_hidden': [512, 512], 'sigma_hidden': [32, 32],
         'mu_dropout': 0.0, 'sigma_dropout': 0.0, 'coef_diffusion': 1.0, 'batch_size': 2048, 'train_lr': 1e-4,
         'train_step_size': 1500, 'velocity_ratio_params': {'target': 2.5, 'enforce': 100, 'method': 'square'}}
FIT = {'train_epochs': 2500, 'ckpt_frequency': 1, 'save_last_ckpt': True, 'keep_ckpts': 3,
       'monitor': 'epoch_validation_loss', 'mode': 'min'}
SWA_LRS = 1e-5
SETS = ('fate_test', 'fate_val', 'pop', 'valsrc', 't3')
REPEAT = {'fate_test': K, 'fate_val': K, 'pop': 1, 'valsrc': 1, 't3': K}
TIMES = {'fate_test': (4.0, 6.0), 'fate_val': (4.0, 6.0), 'pop': (4.0, 6.0), 'valsrc': (4.0, 6.0), 't3': (6.0,)}
SAMPLE_SEED = 20261011                  # + 1000 * seed + 10 * candidate index + set index


def log(msg):
    print(f'[scdiffeq-run {time.strftime("%H:%M:%S")}] {msg}', flush=True)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f'.tmp{os.getpid()}')
    tmp.write_text(json.dumps(value, indent=1, default=str) + '\n')
    os.replace(tmp, path)


def env():
    import torch
    out = {'python': sys.version.split()[0], 'host': platform.node(), 'utc': now(), 'numpy': np.__version__,
           'torch': torch.__version__, 'torch_cuda': torch.version.cuda, 'script_sha256': sha(Path(__file__).resolve()),
           'slurm_job': os.environ.get('SLURM_JOB_ID'), 'slurm_job_name': os.environ.get('SLURM_JOB_NAME'),
           'slurm_partition': os.environ.get('SLURM_JOB_PARTITION'), 'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES')}
    for mod in ('scdiffeq', 'lightning', 'geomloss', 'torchsde', 'pykeops', 'neural_diffeqs', 'torch_adata', 'ABCParse',
                'anndata', 'scanpy', 'pandas'):
        try:
            out[mod] = __import__(mod).__version__
        except Exception as e:                               # noqa: BLE001
            out[mod] = f'unavailable: {type(e).__name__}'
    if torch.cuda.is_available():
        out['gpu'] = torch.cuda.get_device_name(0)
        out['gpu_capability'] = list(torch.cuda.get_device_capability(0))
    return out


def build_adata(path, subsample=None):
    """AnnData of the training pool: obsm[X_s2xa] = the raw embedding (the key name is the same for every encoder
    space), obs t (days 2 / 4 / 6), obs W (KEGG log growth per day on day-2 cells, 1 elsewhere), obs train = True for
    every cell (scDiffEq draws its own 90 / 10 split). subsample (code-path checks only): a random subset of that many
    cells per day."""
    import anndata
    import pandas as pd
    z = np.load(path)
    keep = np.arange(len(z['rows']))
    if subsample:
        rng = np.random.default_rng(0)
        keep = np.sort(np.concatenate([rng.choice(np.where(np.isclose(z['time'], d))[0], subsample, replace=False)
                                       for d in (2.0, 4.0, 6.0)]))
    n = len(keep)
    obs = pd.DataFrame({TIME_KEY: z['time'][keep].astype(np.float64), WEIGHT_KEY: z['W'][keep].astype(np.float64),
                        'row': z['rows'][keep].astype(np.int64), 'train': np.ones(n, dtype=bool)},
                       index=pd.Index([str(i) for i in range(n)]))
    adata = anndata.AnnData(X=np.zeros((n, 1), dtype=np.float32), obs=obs)
    adata.obsm[USE_KEY] = z['coords'][keep].astype(np.float32)
    return adata


class EpochClock:
    """Wall-clock time of every training epoch (a Lightning callback that reads nothing from the model)."""

    def __new__(cls):
        import lightning

        class _Clock(lightning.pytorch.Callback):
            def __init__(self):
                self.t0, self.ends = None, []

            def on_train_epoch_start(self, trainer, pl_module):
                if self.t0 is None:
                    self.t0 = time.time()

            def on_train_epoch_end(self, trainer, pl_module):
                self.ends.append(time.time() - self.t0)
        return _Clock()


def make_model(adata, seed, workdir, num_workers=0):
    """num_workers: DataLoader worker processes (the authors' published hparams use 12; the sampler stays in the main
    process, so the batches are the same as with 0)."""
    import scdiffeq as sdq
    if sdq.__version__ != '0.1.10rc0':
        raise SystemExit(f'scdiffeq {sdq.__version__}, expected 0.1.10rc0')
    return sdq.scDiffEq(adata=adata, latent_dim=adata.obsm[USE_KEY].shape[1], use_key=USE_KEY, time_key=TIME_KEY,
                        weight_key=WEIGHT_KEY, seed=seed, working_dir=str(workdir), monitor_hardware=False,
                        num_workers=num_workers, **MODEL)


def local_workdir(tag):
    """Node-local scratch for the training run (checkpoints are written every epoch, which is slow on a network file
    system); the finished run directory is copied to $SCDIFFEQ_ROOT.  $SCDIFFEQ_LOCAL sets the scratch directory."""
    base = Path(os.environ.get('SCDIFFEQ_LOCAL', '/tmp'))
    d = base / f'scdiffeq-v1-{os.environ.get("SLURM_JOB_ID", "nojob")}-{os.getpid()}-{tag}'
    d.mkdir(parents=True, exist_ok=False)
    return d


def model_checks(model):
    """What the configured model actually is (class, loss settings, widths), recorded in the run record."""
    d = model.DiffEq
    sk = d.sinkhorn_divergence
    out = {'lightning_model': type(d).__name__, 'diffeq': type(d.DiffEq).__name__,
           'sinkhorn': {k: getattr(sk, k, None) for k in ('loss', 'backend', 'p', 'blur', 'scaling', 'debias')},
           'hparams': {k: (v if isinstance(v, (int, float, str, bool, list, dict, type(None))) else repr(v))
                       for k, v in dict(d.hparams).items()},
           'n_parameters': int(sum(p.numel() for p in d.parameters())),
           't': [float(x) for x in model.t], 'data_dim': int(model._data_dim)}
    return out


def candidates(run_dir):
    """The candidate checkpoints of a finished run (from its train.json): best, top2, top3 (the three lowest
    epoch_validation_loss), last, swa (scDiffEq's StochasticWeightAveraging average saved after training)."""
    rec = read_json(run_dir / 'train.json')
    return rec['candidates']


def load_ckpt(path, device):
    import scdiffeq as sdq
    cls = sdq.core.lightning_models.LightningSDE_FixedPotential_RegularizedVelocityRatio
    m = cls.load_from_checkpoint(str(path), map_location=device)
    m.to(device)
    m.eval()
    return m


def simulate(diffeq, z0, t, chunk, device, keep):
    """diffeq.forward (torchsde.sdeint, Euler, dt 0.1) from z0 over t; returns the states at the grid indices keep."""
    import torch
    out = []
    for i in range(0, len(z0), chunk):
        y0 = torch.as_tensor(z0[i:i + chunk], device=device)
        with torch.enable_grad():
            zh = diffeq.forward(y0, t)
        out.append(zh[list(keep)].detach().cpu().numpy().astype(np.float32))
        del zh, y0
    return np.concatenate(out, axis=1)


def sample_candidates(run_dir, seed, chunk, only=None):
    import lightning
    import torch
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    src = np.load(INPUTS / 'sources.npz')
    src_sha = sha(INPUTS / 'sources.npz')
    t = torch.linspace(2.0, 6.0, 41, device=device)            # the authors' Simulation grid: t_min..t_max, dt 0.1
    tidx = {4.0: 20, 6.0: 40}
    if not all(abs(float(t[i]) - v) < 1e-5 for v, i in tidx.items()):
        raise SystemExit('time grid')
    recs = {}
    for ci_, (name, c) in enumerate(candidates(run_dir).items()):
        if only and name not in only:
            continue
        target = run_dir / f'samples-{name}.npz'
        if target.exists():
            recs[name] = read_json(run_dir / f'samples-{name}.json')
            continue
        started = time.time()
        diffeq = load_ckpt(c['path'], device)
        arrays = {}
        for si, s in enumerate(SETS):
            lightning.seed_everything(SAMPLE_SEED + 1000 * seed + 10 * ci_ + si, workers=False)
            z0 = np.repeat(src[f'{s}_coords'], REPEAT[s], axis=0)
            zh = simulate(diffeq, z0, t, chunk, device, [tidx[T] for T in TIMES[s]])
            for j, T in enumerate(TIMES[s]):
                arrays[f'{s}_t{int(T)}'] = zh[j]
            arrays[f'{s}_rows'] = src[f'{s}_rows']
            if not np.isfinite(zh).all():
                raise SystemExit(f'{name} {s}: non-finite samples')
        np.savez(target, **arrays)
        rec = {'utc': now(), 'candidate': name, 'checkpoint': c, 'sources_sha256': src_sha, 'samples_sha256': sha(target),
               'k': {s: REPEAT[s] for s in SETS}, 'times': {s: list(TIMES[s]) for s in SETS},
               'layout': 'source-major: rows i*k ... i*k + k - 1 are the k samples of source i',
               'grid': 'torch.linspace(2, 6, 41), dt 0.1 (the authors\' sdq.tl.simulate grid)',
               'seconds': round(time.time() - started, 1), 'chunk': chunk,
               'seed_rule': f'lightning.seed_everything({SAMPLE_SEED} + 1000 seed + 10 candidate_index + set_index)'}
        write_json(run_dir / f'samples-{name}.json', rec)
        recs[name] = rec
        log(f'seed {seed} {name}: samples written ({rec["seconds"]} s)')
        del diffeq
        torch.cuda.empty_cache()
    return recs


def stage_train(seed, epochs, chunk, lr_step=None, num_workers=0):
    import shutil
    import torch
    import scdiffeq as sdq
    run_dir = RUNS / f'seed{seed}'
    if (run_dir / 'train.json').exists():
        log(f'{run_dir}/train.json exists: sampling only')
    else:
        run_dir.mkdir(parents=True, exist_ok=True)
        train_path = INPUTS / 'train-cells.npz'
        adata = build_adata(train_path)
        started = time.time()
        if lr_step:
            MODEL['train_step_size'] = lr_step
        work = local_workdir(f's{seed}')
        model = make_model(adata, seed, work, num_workers)
        checks = model_checks(model)
        log(f'model {checks["lightning_model"]} params {checks["n_parameters"]} sinkhorn {checks["sinkhorn"]} t {checks["t"]} '
            f'workdir {work}')
        clock = EpochClock()
        swa = sdq.callbacks.StochasticWeightAveraging(swa_lrs=SWA_LRS)
        fit = dict(FIT, train_epochs=epochs)
        model.fit(train_callbacks=[swa, clock], **fit)
        d = model.DiffEq
        cb = d.trainer.checkpoint_callback
        ckpt_dir = Path(cb.dirpath)
        swa_path = ckpt_dir / f'on_train_end.epoch_{d.current_epoch}.ckpt'
        d.trainer.save_checkpoint(swa_path)           # the authors' Runner.fit_model: the SWA-averaged weights
        version_dir = Path(model.logger[0].log_dir)
        dest = run_dir / 'model'
        shutil.copytree(version_dir, dest)
        moved = lambda p: str(dest / Path(p).resolve().relative_to(version_dir.resolve()))      # noqa: E731
        topk = sorted(((float(v), str(p)) for p, v in cb.best_k_models.items()), key=lambda x: (x[0], x[1]))
        cands = {}
        for i, (score, path) in enumerate(topk):
            cands[('best', 'top2', 'top3')[i]] = {'path': moved(path), 'epoch_validation_loss': score,
                                                  'name': Path(path).name}
        cands['last'] = {'path': moved(cb.last_model_path), 'name': Path(cb.last_model_path).name}
        cands['swa'] = {'path': moved(swa_path), 'name': swa_path.name, 'n_averaged': int(swa.n_averaged)}
        for c in cands.values():
            c['sha256'] = sha(c['path'])
            c['epoch'] = int(torch.load(c['path'], map_location='cpu', weights_only=False)['epoch'])
        metrics = dest / 'metrics.csv'
        rec = {'utc': now(), 'seed': seed, 'epochs': epochs, 'model': MODEL, 'fit': fit, 'swa_lrs': SWA_LRS,
               'num_workers': num_workers, 'checks': checks, 'local_workdir': str(work),
               'best_model_path': moved(cb.best_model_path),
               'best_model_score': float(cb.best_model_score) if cb.best_model_score is not None else None,
               'candidates': cands, 'metrics_csv': str(metrics), 'metrics_sha256': sha(metrics),
               'train_cells_sha256': sha(train_path), 'seconds_total': round(time.time() - started, 1),
               'epoch_wallclock_s': [round(x, 2) for x in clock.ends], 'scdiffeq_commit': SCDIFFEQ_COMMIT,
               'environment': env()}
        write_json(run_dir / 'train.json', rec)
        log(f'seed {seed}: trained {epochs} epochs in {rec["seconds_total"]:.0f} s; best {cands["best"]["name"]} '
            f'({cands["best"]["epoch_validation_loss"]:.4f})')
        del model
        torch.cuda.empty_cache()
    sample_candidates(run_dir, seed, chunk)
    log(f'seed {seed}: done')


def stage_smoke(epochs, chunk, subsample=None, batch_size=None, num_workers=0):
    """Short run on the real pool (node-local workdir; record in $ROOT/smoke, not scored), then sampling of 8 sources x 64
    from its best checkpoint.  subsample / batch_size: CPU code-path checks only."""
    import shutil
    import torch
    import scdiffeq as sdq
    out = ROOT / 'smoke' / f'run-{time.strftime("%Y%m%dT%H%M%S")}-{os.getpid()}'
    out.mkdir(parents=True)
    adata = build_adata(INPUTS / 'train-cells.npz', subsample)
    if batch_size:
        MODEL['batch_size'] = batch_size
    t0 = time.time()
    work = local_workdir('smoke')
    model = make_model(adata, 0, work, num_workers)
    checks = model_checks(model)
    clock = EpochClock()
    swa = sdq.callbacks.StochasticWeightAveraging(swa_lrs=SWA_LRS)
    model.fit(train_callbacks=[swa, clock], **dict(FIT, train_epochs=epochs))
    train_s = time.time() - t0
    d = model.DiffEq
    cb = d.trainer.checkpoint_callback
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    m = load_ckpt(cb.best_model_path, device)
    src = np.load(INPUTS / 'sources.npz')
    z0 = np.repeat(src['fate_test_coords'][:8], K, axis=0)
    t = torch.linspace(2.0, 6.0, 41, device=device)
    t1 = time.time()
    zh = simulate(m, z0, t, chunk, device, [0, 20, 40])
    sim_s = time.time() - t1
    big = np.repeat(src['fate_test_coords'][:256], K, axis=0)
    t2 = time.time()
    simulate(m, big, t, chunk, device, [20, 40])
    big_s = time.time() - t2
    rec = {'utc': now(), 'epochs': epochs, 'train_seconds': round(train_s, 1),
           'epoch_wallclock_s': [round(x, 2) for x in clock.ends], 'checks': checks,
           'best_model_path': str(cb.best_model_path), 'best_k': {str(k): float(v) for k, v in cb.best_k_models.items()},
           'sample_shape': list(zh.shape), 'sample_finite': bool(np.isfinite(zh).all()),
           'sample_spread_day6': float(zh[2].reshape(8, K, -1).std(1).mean()), 'sample_start_equals_source': float(np.abs(zh[0] - z0).max()), 'sim_seconds_512': round(sim_s, 2),
           'sim_seconds_16384': round(big_s, 2), 'max_memory_gb': round(torch.cuda.max_memory_allocated() / 2**30, 2)
           if torch.cuda.is_available() else None, 'metrics_csv': str(model._metrics_path), 'num_workers': num_workers,
           'local_workdir': str(work), 'tmp_free_gb': round(shutil.disk_usage(work).free / 2**30, 1),
           'cpus': len(os.sched_getaffinity(0)), 'environment': env()}
    write_json(out / 'smoke.json', rec)
    log(json.dumps({k: rec[k] for k in ('train_seconds', 'epoch_wallclock_s', 'sim_seconds_512', 'sim_seconds_16384',
                                        'max_memory_gb', 'sample_finite', 'sample_spread_day6')}))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=['smoke', 'train', 'sample'])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=None)
    ap.add_argument('--chunk', type=int, default=16384)
    ap.add_argument('--only', nargs='*', default=None)
    ap.add_argument('--subsample', type=int, default=None, help='smoke only: cells per day')
    ap.add_argument('--batch-size', type=int, default=None, help='smoke only')
    ap.add_argument('--num-workers', type=int, default=0)
    ap.add_argument('--lr-step', type=int, default=None, help='StepLR step size (default: the authors\' 1,500)')
    args = ap.parse_args()
    log(f'{args.stage} start {now()}')
    if args.stage == 'smoke':
        stage_smoke(args.epochs or 3, args.chunk, args.subsample, args.batch_size, args.num_workers)
    elif args.stage == 'train':
        stage_train(args.seed, args.epochs or FIT['train_epochs'], args.chunk, args.lr_step, args.num_workers)
    else:
        sample_candidates(RUNS / f'seed{args.seed}', args.seed, args.chunk, args.only)


if __name__ == '__main__':
    main()
