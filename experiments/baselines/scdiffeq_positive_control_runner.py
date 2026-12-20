#!/usr/bin/env python3
"""Trains and samples scDiffEq in the authors' own Task-1 representation (the positive control), in scDiffEq's own
environment.

Run with scDiffEq's environment (scdiffeq 0.1.10rc0, GitHub commit 759ee4f, torch 2.10.0+cu128; interpreter
``$CW_SCDIFFEQ_PYTHON``) and with the repository root on ``PYTHONPATH`` (the script imports ``experiments.common``).
The code is that of ``experiments.baselines.scdiffeq_runner`` changed to the authors' own Task-1 representation.

Input: $SCDIFFEQ_ROOT/pc/inputs/task1.h5ad, written by ``experiments.baselines.scdiffeq_positive_control prep`` from
the authors' Task-1 AnnData (adata.Weinreb2020.in_vitro.task_02.fate_prediction.h5ad, figshare file 41591139): all
130,887 cells, obsm X_pca (50 PCs, the LARRY-dataset scaler and PCA fitted on wells 0 / 1), obs Time point, Well, train
(= Well in {0, 1}, the authors' load_adata), W (KEGG log growth on day-2 cells, the authors'
annotate_adata_with_growth_weights), Cell type annotation.

The model and its training are the authors' Task-1 pipeline (scdiffeq-analyses v0.1.0rc0, commit 0c630b3d:
run_fate_prediction with the docker config values): scDiffEq(...) with MODEL below, StochasticWeightAveraging(swa_lrs
1e-5), fit(train_epochs 2,500, ckpt_frequency 1, save_last_ckpt, monitor epoch_validation_loss, mode min), then a
checkpoint saved after training (on_train_end, the SWA weights).  keep_ckpts = 5 as in the released Rv 2.5 runs that
gave 54.8% (the docker config says 3).  No wandb logger; the LARRY FatePredictionCallback is not attached during
training (it only scores at the end); its scoring runs from the saved samples in
``experiments.baselines.scdiffeq_positive_control score``.  The reported runs trained 2,500 epochs with StepLR step
1,500 (``train --epochs 2500 --lr-step 1500``).

  smoke   a few epochs on the real Task-1 training cells (timings; not scored)
  train   one seed: train, keep the candidates (5 lowest-validation-loss checkpoints, last, on_train_end), then sample
  sample  every candidate of a trained seed: the authors' FateBias simulation, N = 2,000 trajectories from each of the
          2,081 F_obs day-2 cells over t = [2, 4, 6] (Euler, dt 0.1), final (day-6) state, saved as float32 (2,081 x
          2,000 x 50).  Cells are simulated in batches of several cells (each trajectory is independent; the authors
          loop one cell at a time).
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
PC = ROOT / 'pc'
INPUT = PC / 'inputs' / 'task1.h5ad'
RUNS = PC / 'runs'
# the authors' LARRY-dataset 0.1.0.dev5 wheel, unpacked (its cached F_obs table gives the 2,081 start cells)
LARRY_SRC = paths.third_party('LARRY-dataset', 'larry-src')
USE_KEY, TIME_KEY, WEIGHT_KEY = 'X_pca', 'Time point', 'W'
N_EVAL = 2000
SCDIFFEQ_COMMIT = '759ee4f13961a38d3643c419cc4ca1bb1a1ee6f4'
MODEL = {'DiffEq_type': 'SDE', 'potential_type': 'fixed', 'mu_hidden': [512, 512], 'sigma_hidden': [32, 32],
         'mu_dropout': 0.0, 'sigma_dropout': 0.0, 'coef_diffusion': 1.0, 'batch_size': 2048, 'train_lr': 1e-4,
         'train_step_size': 1500, 'velocity_ratio_params': {'target': 2.5, 'enforce': 100, 'method': 'square'}}
FIT = {'train_epochs': 2500, 'ckpt_frequency': 1, 'save_last_ckpt': True, 'keep_ckpts': 5,
       'monitor': 'epoch_validation_loss', 'mode': 'min'}
SWA_LRS = 1e-5
TOPK = ('best', 'top2', 'top3', 'top4', 'top5')
SAMPLE_SEED = 20261012                  # + 1000 * seed + 10 * candidate index


def log(msg):
    print(f'[scdiffeq-pc {time.strftime("%H:%M:%S")}] {msg}', flush=True)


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
           'slurm_partition': os.environ.get('SLURM_JOB_PARTITION'), 'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
           'mps_pipe': os.environ.get('CUDA_MPS_PIPE_DIRECTORY')}
    for mod in ('scdiffeq', 'lightning', 'geomloss', 'torchsde', 'pykeops', 'neural_diffeqs', 'torch_adata', 'ABCParse',
                'anndata', 'scanpy', 'pandas', 'adata_query'):
        try:
            out[mod] = __import__(mod).__version__
        except Exception as e:                               # noqa: BLE001
            out[mod] = f'unavailable: {type(e).__name__}'
    if torch.cuda.is_available():
        out['gpu'] = torch.cuda.get_device_name(0)
        out['gpu_capability'] = list(torch.cuda.get_device_capability(0))
    return out


def build_adata():
    import anndata
    return anndata.read_h5ad(INPUT)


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
    """num_workers: DataLoader worker processes (scDiffEq 0.1.10rc0 default 0; the released runs record 12)."""
    import scdiffeq as sdq
    if sdq.__version__ != '0.1.10rc0':
        raise SystemExit(f'scdiffeq {sdq.__version__}, expected 0.1.10rc0')
    return sdq.scDiffEq(adata=adata, latent_dim=adata.obsm[USE_KEY].shape[1], use_key=USE_KEY, time_key=TIME_KEY,
                        weight_key=WEIGHT_KEY, seed=seed, working_dir=str(workdir), monitor_hardware=False,
                        num_workers=num_workers, **MODEL)


def local_workdir(tag):
    """Node-local scratch for the training run (checkpoints are written every epoch); copied to $SCDIFFEQ_ROOT after."""
    base = Path(os.environ.get('SCDIFFEQ_LOCAL', '/tmp'))
    d = base / f'scdiffeq-pc-{os.environ.get("SLURM_JOB_ID", "nojob")}-{os.getpid()}-{tag}'
    d.mkdir(parents=True, exist_ok=False)
    return d


def model_checks(model):
    d = model.DiffEq
    sk = d.sinkhorn_divergence
    return {'lightning_model': type(d).__name__, 'diffeq': type(d.DiffEq).__name__,
            'sinkhorn': {k: getattr(sk, k, None) for k in ('loss', 'backend', 'p', 'blur', 'scaling', 'debias')},
            'hparams': {k: (v if isinstance(v, (int, float, str, bool, list, dict, type(None))) else repr(v))
                        for k, v in dict(d.hparams).items()},
            'n_parameters': int(sum(p.numel() for p in d.parameters())),
            't': [float(x) for x in model.t], 'data_dim': int(model._data_dim)}


def load_ckpt(path, device):
    import scdiffeq as sdq
    cls = sdq.core.lightning_models.LightningSDE_FixedPotential_RegularizedVelocityRatio
    m = cls.load_from_checkpoint(str(path), map_location=device)
    m.to(device)
    m.eval()
    return m


def f_obs_index():
    """Index (str) of the authors' cached F_obs table (2,081 day-2 cells), the t0 cells of FatePredictionCallback."""
    sys.path.insert(0, str(LARRY_SRC))
    import larry
    return larry.tasks.fate_prediction.F_obs.index.astype(str)


def sample_candidates(run_dir, seed, cells_per_batch, only=None, max_cells=None):
    """max_cells: code-path checks only (the first cells of F_obs)."""
    import adata_query
    import lightning
    import torch
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    adata = build_adata()
    idx = f_obs_index()
    if max_cells:
        idx = idx[:max_cells]
    t_list = sorted(adata.obs[TIME_KEY].unique().tolist())          # FatePredictionData.t: [2.0, 4.0, 6.0]
    t = torch.Tensor(t_list).to(device)
    x0 = adata_query.fetch(adata=adata[idx], key=USE_KEY, torch=True, groupby=None, device=device)
    n, dim = x0.shape
    rec_all = {}
    for ci_, (name, c) in enumerate(read_json(run_dir / 'train.json')['candidates'].items()):
        if only and name not in only:
            continue
        target = run_dir / f'xhat-{name}.npy'
        if (run_dir / f'xhat-{name}.json').exists():
            rec_all[name] = read_json(run_dir / f'xhat-{name}.json')
            continue
        started = time.time()
        diffeq = load_ckpt(c['path'], device)
        lightning.seed_everything(SAMPLE_SEED + 1000 * seed + 10 * ci_, workers=False)
        out = np.lib.format.open_memmap(str(target) + '.part', mode='w+', dtype=np.float32, shape=(n, N_EVAL, dim))
        for i in range(0, n, cells_per_batch):
            j = min(n, i + cells_per_batch)
            y0 = x0[i:j, None, :].expand(-1, N_EVAL, -1).reshape(-1, dim)
            with torch.enable_grad():
                zh = diffeq(y0, t=t)[-1]
            out[i:j] = zh.detach().reshape(j - i, N_EVAL, dim).cpu().numpy().astype(np.float32)
            del zh, y0
        out.flush()
        finite = bool(np.isfinite(out).all())
        del out
        os.replace(str(target) + '.part', target)
        if not finite:
            raise SystemExit(f'{name}: non-finite samples')
        rec = {'utc': now(), 'candidate': name, 'checkpoint': c, 'n_cells': int(n), 'n_eval': N_EVAL, 'dim': int(dim),
               't': t_list, 'x0_dtype': str(x0.dtype), 'f_obs_index_sha256': hashlib.sha256('\n'.join(idx).encode()).hexdigest(),
               'input_sha256': sha(INPUT), 'xhat_sha256': sha(target), 'cells_per_batch': cells_per_batch,
               'layout': 'xhat[i, k] = day-6 state of trajectory k of F_obs cell i (F_obs index order)',
               'seconds': round(time.time() - started, 1),
               'seed_rule': f'lightning.seed_everything({SAMPLE_SEED} + 1000 seed + 10 candidate_index)'}
        write_json(run_dir / f'xhat-{name}.json', rec)
        rec_all[name] = rec
        log(f'seed {seed} {name}: {n} x {N_EVAL} samples written ({rec["seconds"]} s)')
        del diffeq
        torch.cuda.empty_cache()
    return rec_all


def stage_train(seed, epochs, cells_per_batch, num_workers=0, lr_step=None, max_cells=None):
    import shutil
    import torch
    import scdiffeq as sdq
    run_dir = RUNS / f'seed{seed}'
    if (run_dir / 'train.json').exists():
        log(f'{run_dir}/train.json exists: sampling only')
    else:
        run_dir.mkdir(parents=True, exist_ok=True)
        adata = build_adata()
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
            cands[TOPK[i]] = {'path': moved(path), 'epoch_validation_loss': score, 'name': Path(path).name}
        cands['last'] = {'path': moved(cb.last_model_path), 'name': Path(cb.last_model_path).name}
        cands['swa'] = {'path': moved(swa_path), 'name': swa_path.name, 'n_averaged': int(swa.n_averaged)}
        for c in cands.values():
            c['sha256'] = sha(c['path'])
            ck = torch.load(c['path'], map_location='cpu', weights_only=False)
            c['epoch'], c['global_step'] = int(ck['epoch']), int(ck['global_step'])
        metrics = dest / 'metrics.csv'
        rec = {'utc': now(), 'seed': seed, 'epochs': epochs, 'model': MODEL, 'fit': fit, 'swa_lrs': SWA_LRS,
               'num_workers': num_workers, 'checks': checks, 'local_workdir': str(work),
               'best_model_path': moved(cb.best_model_path),
               'best_model_score': float(cb.best_model_score) if cb.best_model_score is not None else None,
               'global_step': int(d.global_step), 'candidates': cands, 'metrics_csv': str(metrics),
               'metrics_sha256': sha(metrics), 'input_sha256': sha(INPUT), 'seconds_total': round(time.time() - started, 1),
               'epoch_wallclock_s': [round(x, 2) for x in clock.ends], 'scdiffeq_commit': SCDIFFEQ_COMMIT,
               'environment': env()}
        write_json(run_dir / 'train.json', rec)
        log(f'seed {seed}: trained {epochs} epochs in {rec["seconds_total"]:.0f} s; best {cands["best"]["name"]} '
            f'({cands["best"]["epoch_validation_loss"]:.4f}); global step {rec["global_step"]}')
        del model
        torch.cuda.empty_cache()
    sample_candidates(run_dir, seed, cells_per_batch, max_cells=max_cells)
    log(f'seed {seed}: done')


def stage_smoke(epochs, tag, cells_per_batch, num_workers=0):
    """Short run on the real Task-1 training cells (node-local workdir; record in $SCDIFFEQ_ROOT/pc/smoke, not scored),
    then the sampling path on 64 F_obs cells from the best checkpoint (timing only)."""
    import adata_query
    import shutil
    import torch
    import scdiffeq as sdq
    out = PC / 'smoke' / f'{tag}-{os.environ.get("SLURM_JOB_ID", "nojob")}-{os.getpid()}'
    out.mkdir(parents=True)
    adata = build_adata()
    t0 = time.time()
    work = local_workdir(f'smoke-{tag}')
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
    idx = f_obs_index()[:cells_per_batch]
    t = torch.Tensor(sorted(adata.obs[TIME_KEY].unique().tolist())).to(device)
    x0 = adata_query.fetch(adata=adata[idx], key=USE_KEY, torch=True, groupby=None, device=device)
    t1 = time.time()
    with torch.enable_grad():
        zh = m(x0[:, None, :].expand(-1, N_EVAL, -1).reshape(-1, x0.shape[1]), t=t)
    sim_s = time.time() - t1
    ends = clock.ends
    per_epoch = np.diff([0.0] + ends)
    rec = {'utc': now(), 'tag': tag, 'epochs': epochs, 'train_seconds': round(train_s, 1),
           'epoch_wallclock_s': [round(x, 2) for x in ends], 'median_epoch_s_after_first': float(np.median(per_epoch[1:]))
           if len(per_epoch) > 1 else None, 'global_step': int(d.global_step), 'checks': checks,
           'best_k': {str(k): float(v) for k, v in cb.best_k_models.items()}, 'sample_shape': list(zh.shape),
           'sample_finite': bool(torch.isfinite(zh).all()), 'sim_seconds_cells': round(sim_s, 2),
           'sim_cells': len(idx), 'max_memory_gb': round(torch.cuda.max_memory_allocated() / 2**30, 2)
           if torch.cuda.is_available() else None, 'num_workers': num_workers, 'local_workdir': str(work),
           'tmp_free_gb': round(shutil.disk_usage(work).free / 2**30, 1), 'cpus': len(os.sched_getaffinity(0)),
           'environment': env()}
    write_json(out / 'smoke.json', rec)
    log(json.dumps({k: rec[k] for k in ('tag', 'train_seconds', 'median_epoch_s_after_first', 'global_step',
                                        'sim_seconds_cells', 'max_memory_gb', 'sample_finite', 'num_workers')}))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=['smoke', 'train', 'sample'])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=None)
    ap.add_argument('--cells-per-batch', type=int, default=8)
    ap.add_argument('--only', nargs='*', default=None)
    ap.add_argument('--tag', default='smoke')
    ap.add_argument('--num-workers', type=int, default=0)
    ap.add_argument('--lr-step', type=int, default=None, help='StepLR step size (default: the authors\' 1,500)')
    ap.add_argument('--max-cells', type=int, default=None, help='code-path checks only')
    args = ap.parse_args()
    log(f'{args.stage} start {now()}')
    if args.stage == 'smoke':
        stage_smoke(args.epochs or 3, args.tag, args.cells_per_batch, args.num_workers)
    elif args.stage == 'train':
        stage_train(args.seed, args.epochs or FIT['train_epochs'], args.cells_per_batch, args.num_workers, args.lr_step,
                    args.max_cells)
    else:
        sample_candidates(RUNS / f'seed{args.seed}', args.seed, args.cells_per_batch, args.only, args.max_cells)


if __name__ == '__main__':
    main()
