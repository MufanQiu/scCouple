#!/usr/bin/env python3
"""Model runners of the toy double well: train one published model, or the model (rounds 0-2 of self-coupling), on the
toy snapshots with its own objective and settings (fixed in MODELS before any score), then draw the samples every row is
scored on.  Each model runs in its own environment (ENVS); the data come from the data stage of
experiments.toy.double_well ($CWM_TOY_ROOT/data, default paths.work('toy_double_well')).

  python -m experiments.toy.train_models train --model <name> --seed S [--smoke]
  python -m experiments.toy.train_models tables --round R --seed S   (self-coupling tables of round R from round R - 1)
  python -m experiments.toy.train_models chain --seed S              (rounds 0, 1 and 2 of the model for one seed)
  python -m experiments.toy.train_models wot                         (the WOT reference: out/wot.npz)

Outputs: $CWM_TOY_ROOT/runs/<model>/seed<S>/run.json and samples.npz:
  test_T  (1000 * K, 2)  K = 256 samples at t = 4 of every test start cell (source-major: rows i K .. i K + K - 1)
  val_T   (500 * K, 2)   the same for the calibration (validation) start cells
  pop_t1, pop_t2, pop_t4 (1000, 2)  one sample per test start cell at t = 1, 2, 4 (population scores)
Deterministic models (ODE flows) repeat their single endpoint K times.  Sampling seeds: SAMPLE_SEED + 1000 seed + set.

The training of the model stops at the number of updates in $CWM_TOY_ROOT/rt/CHREODE_MAX_UPDATES when that file exists,
otherwise at the recipe's 20,000; the reported runs used a file with 4,000 (the largest multiple of 1,000 updates that
fit the GPU budget, the same for every round and seed).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import runpy
import shlex
import shutil
import sys
import time
from types import SimpleNamespace

import numpy as np

from experiments.common import paths
from experiments.common.io import now, read_json, sha

HERE = Path(__file__).resolve().parent
WORK = paths.repo()
ROOT = Path(os.environ.get('CWM_TOY_ROOT', str(paths.work('toy_double_well'))))
DATA, RUNS, TABLES = ROOT / 'data', ROOT / 'runs', ROOT / 'tables'
REP_DIR = DATA / 'reps' / 'toy2d'
TIMES = (0.0, 1.0, 2.0, 4.0)
LATER = (1.0, 2.0, 4.0)
T_FATE = 4.0
K = 256
SAMPLE_SEED = 20261015
SEEDS = (0, 1, 2)

# Third-party code and environments (read only).  OT-CFM runs through experiments.baselines.otcfm_runner (torchcfm from
# paths.third_party('OTCFM')); PRESCIENT, PI-SDE, MIOFlow and TIGON are imported from their checkouts under
# paths.third_party().  OT-CFM, PRESCIENT, PI-SDE and the model run in the project's environment; scDiffEq (0.1.10rc0),
# MIOFlow and TIGON each in their own.
PRESCIENT_SRC = paths.third_party('prescient-analysis', 'src')
PISDE_ROOT = paths.third_party('PI-SDE')
MIOFLOW_ROOT = paths.third_party('MIOFlow')
TIGON_ROOT = paths.third_party('TIGON')
ENVS = {
    'branchsbm': Path(sys.executable),
    'scdiffeq': paths.third_party('envs', 'scdiffeq', 'bin', 'python'),
    'mioflow': paths.third_party('envs', 'mioflow', 'bin', 'python'),
    'tigon': paths.third_party('envs', 'tigon', 'bin', 'python'),
}

# The settings of every model (each model's own objective; values from its released code, cited per entry).
MODELS = {
    'otcfm': {'env': 'branchsbm', 'kind': 'ode',
              'source': 'TorchCFM ExactOptimalTransportConditionalFlowMatcher through the project\'s OT-CFM runner '
                        '(experiments.baselines.otcfm_runner) with the command of the reported adjacent-pairing LARRY '
                        'runs, representation and output paths changed',
              'argv': ['--batch-size', '128', '--device', 'cuda', '--early-stopping-patience', '10', '--eval-batch-size',
                       '512', '--eval-every', '500', '--grad-clip', '1.0', '--log-every', '100', '--lr', '0.001',
                       '--max-steps', '10000', '--sigma', '0.1', '--solver-steps', '40', '--space', 'scvi128',
                       '--validation-cells', '512', '--weight-decay', '1e-05', '--width', '256', '--validation-seed',
                       '20260906', '--validation-space', 'raw', '--time-pairing', 'adjacent'],
              'checkpoint': 'lowest validation W2 (the runner\'s own rule)'},
    'prescient': {'env': 'branchsbm', 'kind': 'sde',
                  'source': 'PRESCIENT training defaults of the released package (prescient 50971c7, '
                            'commands/train_model.py) run through the analysis driver (prescient-analysis 6696054, '
                            'veres.py with train_t = every later snapshot, as experiments.baselines.prescient_runner), '
                            'because the package indexes snapshots by their time label',
                  'args': {'k_dim': 500, 'activation': 'softplus', 'layers': 1, 'pretrain_lr': 1e-9, 'pretrain_epochs': 500,
                           'train_epochs': 2500, 'train_lr': 0.01, 'train_dt': 0.1, 'train_sd': 0.5, 'train_tau': 1e-6,
                           'train_batch': 0.1, 'train_clip': 0.25, 'save': 100},
                  'checkpoint': 'epoch 2,500 (train.epoch_002500.pt; the package\'s simulate_trajectories default)'},
    'pisde': {'env': 'branchsbm', 'kind': 'sde',
              'source': 'PI-SDE (c61b322) src/config_Veres.py defaults through src/train.run (the generic path of '
                        'experiments.baselines.pisde_runner)',
              'args': {'k_dims': [400, 400], 'activation': 'softplus', 'sigma_type': 'const', 'sigma_const': 0.1,
                       'train_epochs': 3000, 'train_lr': 0.005, 'train_lambda': 0.5, 'train_batch': 0.1,
                       'train_clip': 0.1, 'save': 500, 'sinkhorn_scaling': 0.7, 'sinkhorn_blur': 0.1, 'ns': 2000},
              'checkpoint': 'train.best.pt (lowest training loss; the evaluation the runner uses)'},
    'scdiffeq': {'env': 'scdiffeq', 'kind': 'sde',
                 'source': 'scDiffEq 0.1.10rc0 (759ee4f) with the authors\' Task-1 values (scdiffeq-analyses 0c630b3d, '
                           'docker/fate_prediction-linux/config.yaml), as in experiments.baselines.scdiffeq; '
                           'latent_dim = 2 (no VAE); '
                           'uniform weights',
                 'model': {'DiffEq_type': 'SDE', 'potential_type': 'fixed', 'mu_hidden': [512, 512],
                           'sigma_hidden': [32, 32], 'mu_dropout': 0.0, 'sigma_dropout': 0.0, 'coef_diffusion': 1.0,
                           'batch_size': 2048, 'train_lr': 1e-4, 'train_step_size': 1500,
                           'velocity_ratio_params': {'target': 2.5, 'enforce': 100, 'method': 'square'}},
                 'fit': {'train_epochs': 2500, 'ckpt_frequency': 1, 'save_last_ckpt': True, 'keep_ckpts': 3,
                         'monitor': 'epoch_validation_loss', 'mode': 'min'},
                 'swa_lrs': 1e-5,
                 'checkpoint': 'lowest epoch_validation_loss (the primary rule of experiments.baselines.scdiffeq)'},
    'mioflow': {'env': 'mioflow', 'kind': 'ode',
                'source': 'MIOFlow (ec4b8ba) MIOFlow class with the settings of tutorials/01_mioflow_vanilla.ipynb; no GAGA '
                          'model (the input is already 2-D, the class then reads obsm X_pca directly); ODE (use_sde False, '
                          'the default)',
                'args': {'hidden_dim': 64, 'momentum_beta': 0.0, 'n_epochs': 300, 'use_density_loss': True,
                         'lambda_ot': 1.0, 'lambda_density': 0.1, 'lambda_energy': 0.01, 'energy_time_steps': 20,
                         'sample_size': 100, 'n_trajectories': 100, 'n_bins': 100},
                'checkpoint': 'final (the class keeps the trained model)'},
    'tigon': {'env': 'tigon', 'kind': 'ode',
              'source': 'TIGON (1ed92cf) TIGON.py with the defaults of utility.create_args (niters 5000, lr 3e-3, '
                        'num_samples 100, hidden_dim 16, n_hiddens 4, Tanh), timepoints 0, 1, 2, 4',
              'args': {'niters': 5000, 'lr': 3e-3, 'num_samples': 100, 'hidden_dim': 16, 'n_hiddens': 4,
                       'activation': 'Tanh'},
              'checkpoint': 'final (TIGON.py saves the last model)'},
    'chreode-r0': {'env': 'branchsbm', 'kind': 'chreode', 'round': 0,
                   'source': 'round 0 of the model: the round-0 training command of the self-coupling study '
                             '(stochastic landscape, energy objective), --dataset paper_native_toy2d (dataset config '
                             'copied from paper_weinreb_scvi128, as the self-coupling study does for each new space)',
                   'checkpoint': 'checkpoint_best_val.pt (val_energy_standardized_mean after warm-up)'},
    'chreode-r1': {'env': 'branchsbm', 'kind': 'chreode', 'round': 1,
                   'source': 'round 1: the round-0 command + --lambda-psrc 1 --psrc-targets <self-coupling table of '
                             'round 1 from chreode-r0 of the same seed>, from scratch', 'checkpoint': 'best val'},
    'chreode-r2': {'env': 'branchsbm', 'kind': 'chreode', 'round': 2,
                   'source': 'round 2: as round 1 with the table built from chreode-r1 of the same seed',
                   'checkpoint': 'best val'},
}
# The model's round-0 training command (the one the self-coupling study ran), with --dataset and --output-dir changed.
STOCHLAND_EXPERIMENT = 'g2a_m10_wdit_stochland_time2vecu_lowfreqcurl_uncertainty_adamw'
LE_ARGV = ['--experiment', STOCHLAND_EXPERIMENT, '--dataset', 'paper_native_toy2d', '--seed', '{seed}', '--split-seed', '42',
           '--epochs', '20000', '--lr', '3e-4', '--dit-size', 'small', '--wdit-time-delta-scale', '19',
           '--wdit-curl-time-delta-scale', '19', '--output-dir', '{out}', '--save-checkpoint', '--val-every', '100',
           '--validation-metric', 'val_energy_standardized_mean', '--validation-source-subsample', '512',
           '--validation-max-target', '1024', '--validation-max-preds', '1024', '--early-stopping-patience', '2000',
           '--early-stopping-min-delta', '9e-06', '--log-every', '100', '--transport-objective', 'energy',
           '--transport-blur', '0.05', '--selection-after-warmup']
LAMBDA_PSRC = 1.0
K_TABLE = 64                                  # predictions per training source for the self-coupling tables
WOT = {'epsilon': 0.05, 'lambda1': 1.0, 'lambda2': 50.0, 'numItermax': 1000000, 'stopThr': 1e-9}   # WOT defaults
SOURCE_CHUNK = 8
SMOKE = {'otcfm': ['--max-steps', '20', '--eval-every', '10'], 'chreode_updates': 30}


def log(msg):
    print(f'[toy-run {time.strftime("%H:%M:%S")}] {msg}', flush=True)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f'.tmp{os.getpid()}')
    tmp.write_text(json.dumps(value, indent=1, default=str) + '\n')
    os.replace(tmp, path)


def env_record():
    out = {'python': sys.version.split()[0], 'executable': sys.executable, 'host': platform.node(), 'utc': now(),
           'numpy': np.__version__, 'script_path': str(Path(__file__).resolve()), 'script_sha256': sha(Path(__file__).resolve()),
           'slurm_job': os.environ.get('SLURM_JOB_ID'), 'slurm_job_name': os.environ.get('SLURM_JOB_NAME'),
           'slurm_partition': os.environ.get('SLURM_JOB_PARTITION'),
           'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES')}
    try:
        import torch
        out.update(torch=torch.__version__, torch_cuda=torch.version.cuda, cuda=torch.cuda.is_available())
        if torch.cuda.is_available():
            out['gpu'] = torch.cuda.get_device_name(0)
    except Exception as e:                                   # noqa: BLE001
        out['torch'] = f'unavailable: {type(e).__name__}'
    return out


_SMOKE = {'on': False}


def k_samples():
    return 4 if _SMOKE['on'] else K


def inputs():
    """The toy inputs; a smoke run samples only 8 test and 8 calibration starts (code path only, never scored)."""
    z = np.load(DATA / 'inputs.npz')
    d = {k: z[k] for k in z.files}
    if _SMOKE['on']:
        d['test_starts'], d['val_starts'] = d['test_starts'][:8], d['val_starts'][:8]
    return d


def device():
    import torch
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def smoke_root():
    return Path(os.environ.get('CWM_TOY_SMOKE_ROOT', str(ROOT / 'smoke')))


def run_dir(model, seed, smoke=False):
    return (smoke_root() if smoke else RUNS) / model / f'seed{seed}'


def save_samples(out, test_T, val_T, pop, extra=None):
    """test_T (1000 K, 2), val_T (500 K, 2), pop {t: (1000, 2)}; checks shapes and finiteness."""
    arrays = {'test_T': np.asarray(test_T, np.float32), 'val_T': np.asarray(val_T, np.float32),
              **{f'pop_t{t:g}': np.asarray(pop[t], np.float32) for t in LATER}}
    for k_, v in arrays.items():
        if v.ndim != 2 or v.shape[1] != 2 or not np.isfinite(v).all():
            raise SystemExit(f'{k_}: bad samples {v.shape}, finite={np.isfinite(v).all()}')
    np.savez(out / 'samples.npz', **arrays, **(extra or {}))
    return sha(out / 'samples.npz')


def repeat_k(x, k=None):
    return np.repeat(np.asarray(x, np.float32), k or k_samples(), axis=0)


# ------------------------------------------------------------------------------------------------ OT-CFM


def train_otcfm(seed, out, smoke):
    import torch
    runner = paths.repo('experiments', 'baselines', 'otcfm_runner.py')
    sys.path.insert(0, str(paths.third_party('OTCFM')))
    from experiments.baselines import otcfm_runner as R
    argv = list(MODELS['otcfm']['argv'])
    if smoke:
        for i in range(0, len(SMOKE['otcfm']), 2):
            argv[argv.index(SMOKE['otcfm'][i]) + 1] = SMOKE['otcfm'][i + 1]
    argv += ['--representations', str(REP_DIR / 'representations.npz'), '--metadata', str(REP_DIR / 'metadata.tsv'),
             '--output-dir', str(out / 'otcfm'), '--seed', str(seed)]
    saved = sys.argv
    sys.argv = [str(runner), *argv]
    try:
        R.main()
    finally:
        sys.argv = saved
    ck = torch.load(out / 'otcfm' / 'model.pt', map_location='cpu', weights_only=False)
    from torchcfm.models import MLP
    dev = device()
    width = int(argv[argv.index('--width') + 1])
    solver_steps = int(argv[argv.index('--solver-steps') + 1])
    model = MLP(dim=2, time_varying=True, w=width).to(dev)
    model.load_state_dict(ck['model_state_dict'])
    model.eval()
    summary = read_json(out / 'otcfm' / 'summary.json')
    max_delta = float(ck['max_delta'])

    def push(x, t):
        return R.predict_tensor(model, torch.from_numpy(np.asarray(x, np.float32)).to(dev), target_time=t,
                                max_time=max_delta, solver_steps=solver_steps).cpu().numpy()
    d = inputs()
    test_T, val_T = push(d['test_starts'], T_FATE), push(d['val_starts'], T_FATE)
    pop = {t: push(d['test_starts'], t) for t in LATER}
    check = np.load(out / 'otcfm' / 'predictions.npz')
    gate = float(np.abs(check[str(T_FATE)][:len(test_T)] - test_T).max()) if str(T_FATE) in check.files else None
    digest = save_samples(out, repeat_k(test_T), repeat_k(val_T), pop)
    return {'runner': str(runner), 'runner_sha256': sha(runner), 'argv': argv, 'max_delta': max_delta,
            'best_validation_step': summary.get('best_validation_step'), 'steps_completed': summary.get('steps_completed'),
            'n_params': summary.get('n_params'), 'deterministic': True,
            'gate_runner_predictions_equal_samples_max_abs': gate, 'samples_sha256': digest}


# ------------------------------------------------------------------------------------------------ PRESCIENT


def train_prescient(model, seed, out, smoke):
    import torch
    sys.path.insert(0, str(PRESCIENT_SRC))
    import veres
    import train as ptrain
    a = dict(MODELS['prescient']['args'])
    if smoke:
        a.update(pretrain_epochs=2, train_epochs=4, save=2)
    args = SimpleNamespace(seed=seed, no_cuda=not torch.cuda.is_available(), device=0, out_dir=str(out / 'prescient'),
                           data_path=None, data_dir=str(DATA / 'sde'), weight_path=str(DATA / 'sde' / 'uniform_weights.pt'),
                           loss='euclidean', evaluate_n=4000, evaluate_data=None, evaluate_baseline=False, task='fate',
                           train=True, pretrain=True, evaluate=None, config=None, **a)
    orig = veres.train_fate

    def train_fate_generic(args_):                 # train_t = every later snapshot (as the PRESCIENT runner does)
        x, y, w, config = orig(args_)
        config.train_t = list(range(1, len(x)))
        config.test_t = []
        log(f'PRESCIENT: {len(x)} snapshots, y = {y}, train_t = {config.train_t}')
        return x, y, w, config
    cwd = os.getcwd()
    os.chdir(str(DATA))                                     # load_data joins base_dir '.' with absolute paths
    try:
        ptrain.run(args, train_fate_generic)
    finally:
        os.chdir(cwd)
    cfgs = list((out / 'prescient').rglob('config.pt'))
    if len(cfgs) != 1:
        raise SystemExit(f'expected one config.pt, found {cfgs}')
    config = SimpleNamespace(**torch.load(cfgs[0], map_location='cpu', weights_only=False))
    epoch = int(a['train_epochs'])
    ckpt = Path(config.train_pt.format(f'epoch_{str(epoch).rjust(6, "0")}'))
    net = ptrain.AutoGenerator(config)
    net.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=False)['model_state_dict'])
    dev = device()
    net.to(dev)
    sd, dt = float(config.train_sd), float(config.train_dt)

    def simulate(x0, record, seed_):
        g = torch.Generator(device='cpu').manual_seed(seed_)
        steps = {int(round(t / dt)): t for t in record}
        n_steps = max(steps)
        res = {t: [] for t in record}
        for i in range(0, len(x0), 65536):
            x = torch.from_numpy(np.asarray(x0[i:i + 65536], np.float32)).to(dev)
            for s in range(1, n_steps + 1):
                z = (torch.randn(x.shape, generator=g) * sd).to(dev)
                with torch.enable_grad():
                    x = net._step(x, dt=dt, z=z).detach()
                if s in steps:
                    res[steps[s]].append(x.cpu().numpy())
        return {t: np.concatenate(v) for t, v in res.items()}
    d = inputs()
    base = SAMPLE_SEED + 1000 * seed
    test_T = simulate(repeat_k(d['test_starts']), (T_FATE,), base + 1)[T_FATE]
    val_T = simulate(repeat_k(d['val_starts']), (T_FATE,), base + 2)[T_FATE]
    pop = simulate(d['test_starts'], LATER, base + 3)
    digest = save_samples(out, test_T, val_T, pop)
    return {'args': {k: v for k, v in vars(args).items()}, 'config_pt': str(cfgs[0]), 'checkpoint': str(ckpt),
            'checkpoint_sha256': sha(ckpt), 'train_sd': sd, 'train_dt': dt, 'samples_sha256': digest,
            'simulation': 'x <- x + drift(x) dt + sd sqrt(dt) N(0, I) (AutoGenerator._step, the package simulate loop)'}


# ------------------------------------------------------------------------------------------------ PI-SDE


def train_pisde(model, seed, out, smoke):
    import torch
    sys.path.insert(0, str(PISDE_ROOT))
    saved = sys.argv
    sys.argv = [saved[0]]                                    # config() parses known args from sys.argv
    try:
        from src.config_Veres import config, init_config
        cfg = config()
    finally:
        sys.argv = saved
    import src.train as ptrain
    from src.model import ForwardSDE
    a = dict(MODELS['pisde']['args'])
    if smoke:
        a.update(train_epochs=4, save=2)
    for k_, v in a.items():
        setattr(cfg, k_, v)
    cfg.seed, cfg.use_cuda, cfg.device = seed, torch.cuda.is_available(), 0
    cfg.out_dir, cfg.data_path, cfg.data, cfg.task = str(out / 'pisde'), str(DATA / 'sde' / 'fate_train.pt'), 'toy2d', 'fate'
    cfg.start_t, cfg.train_t = 0, [1, 2, 3]
    cfg.layers = len(cfg.k_dims)
    result_cfg = ptrain.run(cfg, init_config)
    cfgp = Path(result_cfg.config_pt) if result_cfg is not None and hasattr(result_cfg, 'config_pt') else \
        next((out / 'pisde').rglob('config.pt'))
    c = SimpleNamespace(**torch.load(cfgp, map_location='cpu', weights_only=False))
    c.x_dim = 2
    net = ForwardSDE(c)
    ckpt = Path(c.train_pt.format('best'))
    net.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=False)['model_state_dict'])
    dev = device()
    net.to(dev)
    net.eval()

    def simulate(x0, record, seed_):
        torch.manual_seed(seed_)
        ts = [np.float64(0.0)] + [np.float64(t) for t in record]
        res = {t: [] for t in record}
        for i in range(0, len(x0), 32768):
            x = torch.from_numpy(np.asarray(x0[i:i + 32768], np.float32))
            xr = torch.cat([x, torch.zeros(len(x), 1)], 1).to(dev)
            with torch.enable_grad():
                path = net(ts, xr)
            for j, t in enumerate(record):
                res[t].append(path[j + 1][:, :-1].detach().cpu().numpy())
            del path
        return {t: np.concatenate(v) for t, v in res.items()}
    d = inputs()
    base = SAMPLE_SEED + 1000 * seed
    test_T = simulate(repeat_k(d['test_starts']), (T_FATE,), base + 1)[T_FATE]
    val_T = simulate(repeat_k(d['val_starts']), (T_FATE,), base + 2)[T_FATE]
    pop = simulate(d['test_starts'], LATER, base + 3)
    digest = save_samples(out, test_T, val_T, pop)
    best_epoch = int(torch.load(ckpt, map_location='cpu', weights_only=False).get('epoch', -1))
    return {'settings': a, 'config_pt': str(cfgp), 'checkpoint': str(ckpt), 'checkpoint_sha256': sha(ckpt),
            'best_epoch': best_epoch, 'samples_sha256': digest,
            'simulation': 'ForwardSDE: torchsde sdeint_adjoint euler dt 0.1 over [0, t] (the model\'s own forward)'}


# ------------------------------------------------------------------------------------------------ scDiffEq


def train_scdiffeq(seed, out, smoke):
    import anndata
    import lightning
    import pandas as pd
    import torch
    import scdiffeq as sdq
    if sdq.__version__ != '0.1.10rc0':
        raise SystemExit(f'scdiffeq {sdq.__version__}')
    m = MODELS['scdiffeq']
    d = inputs()
    X = np.concatenate([d[f'train_t{t:g}'] for t in TIMES])
    tt = np.concatenate([np.full(len(d[f'train_t{t:g}']), t) for t in TIMES])
    obs = pd.DataFrame({'t': tt.astype(np.float64), 'W': np.ones(len(X)), 'train': np.ones(len(X), dtype=bool)},
                       index=pd.Index([str(i) for i in range(len(X))]))
    adata = anndata.AnnData(X=np.zeros((len(X), 1), dtype=np.float32), obs=obs)
    adata.obsm['X_toy'] = X.astype(np.float32)
    work = Path(os.environ.get('TMPDIR', '/tmp')) / f'toy-scdiffeq-{os.environ.get("SLURM_JOB_ID", "nojob")}-{os.getpid()}'
    work.mkdir(parents=True)
    model = sdq.scDiffEq(adata=adata, latent_dim=2, use_key='X_toy', time_key='t', weight_key='W', seed=seed,
                         working_dir=str(work), monitor_hardware=False, num_workers=0, **m['model'])
    swa = sdq.callbacks.StochasticWeightAveraging(swa_lrs=m['swa_lrs'])
    fit = dict(m['fit'], train_epochs=3 if smoke else m['fit']['train_epochs'])
    started = time.time()
    model.fit(train_callbacks=[swa], **fit)
    d_ = model.DiffEq
    cb = d_.trainer.checkpoint_callback
    version_dir = Path(model.logger[0].log_dir)
    shutil.copytree(version_dir, out / 'model')
    best = Path(cb.best_model_path)
    best_local = out / 'model' / best.resolve().relative_to(version_dir.resolve())
    cls = sdq.core.lightning_models.LightningSDE_FixedPotential_RegularizedVelocityRatio
    dev = device()
    net = cls.load_from_checkpoint(str(best_local), map_location=dev)
    net.to(dev)
    net.eval()
    grid = torch.linspace(0.0, T_FATE, 41, device=dev)
    idx = {1.0: 10, 2.0: 20, 4.0: 40}

    def simulate(x0, record, seed_):
        lightning.seed_everything(seed_, workers=False)
        res = {t: [] for t in record}
        for i in range(0, len(x0), 16384):
            y0 = torch.as_tensor(np.asarray(x0[i:i + 16384], np.float32), device=dev)
            with torch.enable_grad():
                zh = net.forward(y0, grid)
            for t in record:
                res[t].append(zh[idx[t]].detach().cpu().numpy())
            del zh
        return {t: np.concatenate(v) for t, v in res.items()}
    base = SAMPLE_SEED + 1000 * seed
    test_T = simulate(repeat_k(d['test_starts']), (T_FATE,), base + 1)[T_FATE]
    val_T = simulate(repeat_k(d['val_starts']), (T_FATE,), base + 2)[T_FATE]
    pop = simulate(d['test_starts'], LATER, base + 3)
    digest = save_samples(out, test_T, val_T, pop)
    return {'model': m['model'], 'fit': fit, 'swa_lrs': m['swa_lrs'], 'best_model_path': str(best_local),
            'best_model_score': float(cb.best_model_score) if cb.best_model_score is not None else None,
            'best_sha256': sha(best_local), 'lightning_model': type(d_).__name__, 'train_seconds': time.time() - started,
            't_model': [float(x) for x in model.t], 'samples_sha256': digest, 'workdir': str(work),
            'simulation': 'LightningSDE.forward (torchsde, dt 0.1) on torch.linspace(0, 4, 41)'}


# ------------------------------------------------------------------------------------------------ MIOFlow


def train_mioflow(seed, out, smoke):
    import anndata
    import pandas as pd
    import torch
    from torchdiffeq import odeint
    sys.path.insert(0, str(MIOFLOW_ROOT))
    from mioflow.mioflow import MIOFlow
    torch.manual_seed(seed)
    np.random.seed(seed)
    d = inputs()
    X = np.concatenate([d[f'train_t{t:g}'] for t in TIMES])
    tb = np.concatenate([np.full(len(d[f'train_t{t:g}']), i) for i, t in enumerate(TIMES)])
    adata = anndata.AnnData(X=np.zeros((len(X), 1), dtype=np.float32),
                            obs=pd.DataFrame({'time_bin': tb}, index=[str(i) for i in range(len(X))]))
    adata.obsm['X_pca'] = X.astype(np.float32)
    a = dict(MODELS['mioflow']['args'])
    if smoke:
        a['n_epochs'] = 2
    mf = MIOFlow(adata, gaga_model=None, obs_time_key='time_bin', debug_level='info',
                 use_cuda=torch.cuda.is_available(), exp_dir=str(out), **a)
    mf.fit()
    dev = mf.device
    ode = mf.ode_model.eval()

    def push(x0, record):
        xn = torch.from_numpy(((np.asarray(x0, np.float64) - mf.mean_vals) / mf.std_vals).astype(np.float32)).to(dev)
        tl = torch.tensor([0.0] + [float(TIMES.index(t)) for t in record], device=dev)
        with torch.no_grad():
            ode.reset_momentum() if hasattr(ode, 'reset_momentum') else None
            traj = odeint(ode, xn, tl).cpu().numpy()
        return {t: traj[j + 1] * mf.std_vals + mf.mean_vals for j, t in enumerate(record)}
    test_T = push(d['test_starts'], (T_FATE,))[T_FATE]
    val_T = push(d['val_starts'], (T_FATE,))[T_FATE]
    pop = push(d['test_starts'], LATER)
    torch.save(ode.state_dict(), out / 'ode_state.pt')
    digest = save_samples(out, repeat_k(test_T), repeat_k(val_T), pop)
    return {'args': a, 'time_labels': 'factorized snapshot index 0, 1, 2, 3 (MIOFlow._encode); integration from label 0',
            'normalization': {'mean': mf.mean_vals.tolist(), 'std': mf.std_vals.tolist()},
            'final_losses': {k_: v[-1] for k_, v in mf.losses.items() if v}, 'deterministic': True,
            'samples_sha256': digest, 'ode_state_sha256': sha(out / 'ode_state.pt')}


# ------------------------------------------------------------------------------------------------ TIGON


def train_tigon(seed, out, smoke):
    """TIGON.py's main loop (utility.train_model, Adam with weight decay 0.01, MultiStepLR at niters - 400 / - 200, the
    Dopri5 options of TIGON.py) on the toy training snapshots; positions follow the learned velocity (UOT.hyper_net1) forward
    from each start (TorchDiffEqPack odesolve, the same options); growth is not needed for positions."""
    import random
    import torch
    import torch.nn as nn
    import torch.optim as optim
    sys.path.insert(0, str(TIGON_ROOT))
    import utility as U
    a = dict(MODELS['tigon']['args'])
    if smoke:
        a['niters'] = 3
    args = SimpleNamespace(dataset='toy2d', timepoints=list(TIMES), seed=seed, gpu=0, input_dir=None,
                           save_dir=str(out / 'tigon'), **a)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    dev = device()
    d = inputs()
    data_train = [torch.from_numpy(d[f'train_t{t:g}']).type(torch.float32).to(dev) for t in TIMES]
    integral_time = args.timepoints
    train_time = list(range(len(data_train)))
    func = U.UOT(in_out_dim=2, hidden_dim=args.hidden_dim, n_hiddens=args.n_hiddens, activation=args.activation).to(dev)
    func.apply(U.initialize_weights)
    options = {'method': 'Dopri5', 'h': None, 'rtol': 1e-3, 'atol': 1e-5, 'print_neval': False, 'neval_max': 1000000,
               'safety': None}
    optimizer = optim.Adam(func.parameters(), lr=args.lr, weight_decay=0.01)
    lr_adjust = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[args.niters - 400, args.niters - 200], gamma=0.5,
                                               last_epoch=-1)
    mse = nn.MSELoss()
    losses, sigmas, times_ = [], [], []
    sigma_now = 1
    started = time.time()
    for itr in range(1, args.niters + 1):
        optimizer.zero_grad()
        loss, loss1, sigma_now, l21, l22 = U.train_model(mse, func, args, data_train, train_time, integral_time, sigma_now,
                                                         options, dev, itr)
        loss.backward()
        optimizer.step()
        lr_adjust.step()
        losses.append(float(loss.item()))
        sigmas.append(float(sigma_now))
        if itr in (1, 2, 3, 10, 50, 100) or itr % 500 == 0:
            times_.append([itr, time.time() - started])
            log(f'TIGON iter {itr}: loss {losses[-1]:.4f} sigma {sigma_now} {time.time() - started:.0f}s')
    Path(args.save_dir).mkdir(parents=True, exist_ok=True)
    torch.save({'func_state_dict': func.state_dict(), 'LOSS': losses, 'Sigma': sigmas}, Path(args.save_dir) / 'ckpt.pth')
    func.eval()

    def push(x0, record):
        res = {}
        for t in record:
            outs = []
            for i in range(0, len(x0), 20000):
                z = torch.from_numpy(np.asarray(x0[i:i + 20000], np.float32)).to(dev)
                g0 = torch.zeros(z.shape[0], 1).to(dev)
                lp = torch.zeros(z.shape[0], 1).to(dev)
                o = dict(options, t0=0.0, t1=float(t))
                with torch.no_grad():
                    zt, _, _ = U.odesolve(func, y0=(z, g0, lp), options=o)
                outs.append(zt.detach().cpu().numpy())
            res[t] = np.concatenate(outs)
        return res
    test_T = push(d['test_starts'], (T_FATE,))[T_FATE]
    val_T = push(d['val_starts'], (T_FATE,))[T_FATE]
    pop = push(d['test_starts'], LATER)
    digest = save_samples(out, repeat_k(test_T), repeat_k(val_T), pop)
    return {'args': vars(args), 'iter_seconds': times_, 'final_loss': losses[-1], 'final_sigma': sigma_now,
            'deterministic': True, 'samples_sha256': digest,
            'simulation': 'TorchDiffEqPack odesolve (Dopri5, rtol 1e-3, atol 1e-5) of the learned velocity from 0 to t'}


# ------------------------------------------------------------------------------------------------ the model


def chreode_environment():
    """The toy dataset := paper_weinreb_scvi128's dataset config (a run-time copy, as the self-coupling study makes for
    each new space; the core package is unchanged) with 2 dimensions, and its representation root."""
    from cellworldmodel.benchmark import configs
    os.environ['CWM_PAPER_BENCH_STANDARDIZE_METRICS'] = '1'
    os.environ['CWM_PAPER_BENCH_REPRESENTATION_ROOT'] = str(DATA / 'reps')
    os.environ['WANDB_MODE'] = 'disabled'
    configs.DATASET_CONFIGS['paper_native_toy2d'] = dict(configs.DATASET_CONFIGS['paper_weinreb_scvi128'])
    configs.DEFAULT_PCS['paper_native_toy2d'] = 2
    return {'registered_dataset_config': dict(configs.DATASET_CONFIGS['paper_native_toy2d']), 'pcs': 2,
            'representation_root': str(DATA / 'reps')}


def evaluator():
    import importlib
    return importlib.import_module('experiments.forecasting.unified_evaluator')


def table_path(round_, seed, smoke=False):
    return (smoke_root() / 'tables' if smoke else TABLES) / f'D1-r{round_}-s{seed}.npz'


def chreode_max_updates():
    """The recipe's 20,000, or the value of rt/CHREODE_MAX_UPDATES under the work directory (the GPU-budget cap of the
    plan's chreode_budget_rule, fixed before any training of the model started; the reported runs used 4,000)."""
    f = ROOT / 'rt' / 'CHREODE_MAX_UPDATES'
    return int(f.read_text().strip()) if f.exists() else 20000


def chreode_argv(round_, seed, out_dir, smoke):
    argv = [a.format(seed=seed, out=out_dir) for a in LE_ARGV]
    argv[argv.index('--epochs') + 1] = str(chreode_max_updates())
    if round_ > 0:
        tp = table_path(round_, seed, smoke)
        argv += ['--lambda-psrc', f'{LAMBDA_PSRC:g}', '--psrc-targets', str(tp)]
    if smoke:
        argv += ['--stop-after-update', os.environ.get('CWM_TOY_SMOKE_UPDATES', str(SMOKE['chreode_updates']))]
    return argv


def train_chreode(model, seed, out, smoke):
    import torch
    from cellworldmodel.evaluation.prediction import ScaledNoiseGenerator
    round_ = MODELS[model]['round']
    info = chreode_environment()
    train_dir = out / 'train'
    argv = chreode_argv(round_, seed, str(train_dir), smoke)
    rec = {'round': round_, 'argv': argv, **info}
    if round_ > 0:
        tp = table_path(round_, seed, smoke)
        rec['table'], rec['table_sha256'] = str(tp), sha(tp)
        if read_json(tp.with_suffix('.json'))['sha256'] != rec['table_sha256']:
            raise SystemExit(f'{tp} differs from the sha256 in its .json')
    import cellworldmodel
    rec['cellworldmodel_file'] = cellworldmodel.__file__
    (out / 'command.txt').write_text(shlex.join(['python', '-m', 'cellworldmodel.script.run_intermediate_eval', *argv]) + '\n')
    started = time.time()
    saved = sys.argv
    sys.argv = ['cellworldmodel.script.run_intermediate_eval', *argv]
    try:
        runpy.run_module('cellworldmodel.script.run_intermediate_eval', run_name='__main__')
    finally:
        sys.argv = saved
    rec['train_seconds'] = time.time() - started
    ET = evaluator()
    dev = device()
    ckpt = ET.selected_checkpoint(train_dir)
    net, results = ET.load_our_model(train_dir, 2, dev, checkpoint_path=ckpt)
    wrapped = ScaledNoiseGenerator(net, 1.0, source_chunk=SOURCE_CHUNK).eval()
    d = inputs()
    base = SAMPLE_SEED + 1000 * seed + 100 * round_
    test_T = ET.predict(wrapped, d['test_starts'], T_FATE, k_samples(), dev, base + 1)
    val_T = ET.predict(wrapped, d['val_starts'], T_FATE, k_samples(), dev, base + 2)
    pop = {t: ET.predict(net, d['test_starts'], t, 1, dev, base + 3 + i) for i, t in enumerate(LATER)}
    digest = save_samples(out, test_T, val_T, pop)
    rec.update(checkpoint=str(ckpt), checkpoint_sha256=sha(ckpt), best_validation=results.get('best_validation'),
               samples_sha256=digest, prediction='unified_evaluator.predict with ScaledNoiseGenerator(1.0, chunk 8) '
               '(fate) and the plain model (population, one sample per start)')
    return rec


# ------------------------------------------------------------------------------------------------ self-coupling tables


def sqdist(x, y):
    """ot.dist(x, y): POT's squared euclidean distances, float64 (as sqdist of experiments.self_coupling.core)."""
    import torch
    c = -2.0 * (x @ y.T)
    c += (x * x).sum(1)[:, None]
    c += (y * y).sum(1)[None, :]
    return torch.clamp(c, min=0.0)


def exact_median(values):
    import torch
    flat = values.reshape(-1)
    n = flat.numel()
    s = torch.sort(flat).values
    return float(s[n // 2]) if n % 2 else float(0.5 * (s[n // 2 - 1] + s[n // 2]))


def model_log_kernel(samples, k, targets, eps, chunk=256):
    """The model kernel of the self-coupling tables (as model_kernels of experiments.self_coupling.core):
    log K_ij = log 1/k sum_k exp(-|yhat_ik - y_j|^2 / (eps m0)), m0 = the median squared distance of the sample-0
    predictions to the targets."""
    import torch
    n = samples.shape[0] // k
    m = targets.shape[0]
    s3 = samples.reshape(n, k, -1)
    med = exact_median(sqdist(s3[:, 0], targets))
    scale = 1.0 / (eps * med)
    logk = torch.empty((n, m), dtype=torch.float64, device=samples.device)
    lk = float(np.log(k))
    for s in range(0, n, chunk):
        x = s3[s:s + chunk].reshape(-1, samples.shape[1])
        c = x.shape[0] // k
        e = (sqdist(x, targets) * (-scale)).reshape(c, k, m)
        logk[s:s + c] = torch.logsumexp(e, 1) - lk
    return logk, med


def sinkhorn_kernel(a, b, logkernel, params=WOT):
    """WOT's unbalanced Sinkhorn on a given kernel (M = -eps log kernel), as sinkhorn_kernel of
    experiments.self_coupling.core."""
    import ot
    import torch
    eps = float(params['epsilon'])
    plan_, log_ = ot.unbalanced.sinkhorn_unbalanced(a, b, -eps * logkernel, reg=eps, reg_m=(params['lambda1'], params['lambda2']),
                                                    method='sinkhorn', reg_type='entropy', numItermax=params['numItermax'],
                                                    stopThr=params['stopThr'], log=True)
    err = log_.get('err', [])
    rows = plan_.sum(1)
    info = {'iterations_logged': len(err), 'final_err': float(err[-1]) if len(err) else None, 'mass': float(plan_.sum()),
            'row_mass_min_max': [float(rows.min()), float(rows.max())], 'finite': bool(torch.isfinite(plan_).all())}
    if not bool((rows > 0).all()):
        raise SystemExit('a coupling row lost all mass (kernel underflow)')
    return plan_, info


def rownorm(p):
    return p / p.sum(1, keepdim=True)


def chain_tables(step_kernels, sources, params=WOT):
    """step_kernels {(s, t): log kernel (n_s, n_t)} for the consecutive snapshot pairs; returns the conditionals of every
    pair (s < t): adjacent = rownorm(plan); longer = rownorm(previous conditional @ next step's plan) (the chain of the
    self-coupling tables, with uniform masses: the toy has no growth)."""
    import torch
    plans, info = {}, {}
    for (s, t), lk in step_kernels.items():
        dev = lk.device
        a = torch.full((lk.shape[0],), 1.0 / lk.shape[0], dtype=torch.float64, device=dev)
        b = torch.full((lk.shape[1],), 1.0 / lk.shape[1], dtype=torch.float64, device=dev)
        plans[(s, t)], info[f'{s:g}_{t:g}'] = sinkhorn_kernel(a, b, lk, params)
    times = sorted({s for s, _ in step_kernels} | {t for _, t in step_kernels})
    cond = {}
    for i, s in enumerate(times):
        c = None
        for j in range(i + 1, len(times)):
            p = plans[(times[j - 1], times[j])]
            c = rownorm(p) if c is None else rownorm(c @ p)
            cond[(s, times[j])] = c
    return cond, info


def tables_stage(round_, seed, smoke=False, identity=False):
    """Round r's self-coupling table of one seed from its source model (round 1: the model's round 0, round 2: its
    round 1): the model's K = 64 predictions of every training cell at each snapshot to the next snapshot, the model
    kernel to the training cells of the next snapshot, WOT's unbalanced Sinkhorn and chain.  identity = WOT's own table
    (every sample at its source; the WOT reference)."""
    import pandas as pd
    import torch
    from cellworldmodel.training.source_ot import TARGETS_SCHEMA, transition_key
    meta = pd.read_csv(REP_DIR / 'metadata.tsv', sep='\t')
    Xr = np.load(REP_DIR / 'representations.npz')['scvi128'].astype(np.float32)
    t_ = meta['time'].astype(float).to_numpy()
    split = meta['split'].astype(str).to_numpy()
    rows = {t: np.where(np.isclose(t_, t) & (split == 'train'))[0] for t in TIMES}
    dev = device()
    started = time.time()
    T = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float64)).to(dev)     # noqa: E731
    k = 2 if smoke else K_TABLE
    info = {'utc': now(), 'round': round_, 'seed': seed, 'identity': identity, 'k_table': k, 'wot_parameters': WOT,
            'kernel': 'D1: log 1/k sum_k exp(-|yhat_ik - y_j|^2 / (0.05 m0)), m0 = median squared distance of the sample-0 '
                      'predictions to the step targets', 'medians': {}}
    kernels = {}
    if identity:
        for s, t in zip(TIMES[:-1], TIMES[1:]):
            kernels[(s, t)], info['medians'][f'{s:g}_{t:g}'] = model_log_kernel(T(Xr[rows[s]]), 1, T(Xr[rows[t]]), WOT['epsilon'])
    else:
        from cellworldmodel.evaluation.prediction import ScaledNoiseGenerator
        chreode_environment()
        ET = evaluator()
        src = run_dir(f'chreode-r{round_ - 1}', seed, smoke) / 'train'
        ckpt = ET.selected_checkpoint(src)
        net, results = ET.load_our_model(src, 2, dev, checkpoint_path=ckpt)
        wrapped = ScaledNoiseGenerator(net, 1.0, source_chunk=SOURCE_CHUNK).eval()
        info.update(source_run=str(src), source_checkpoint=str(ckpt), source_checkpoint_sha256=sha(ckpt),
                    source_best_validation=results.get('best_validation'), prediction_seeds={})
        for i, (s, t) in enumerate(zip(TIMES[:-1], TIMES[1:])):
            ps = SAMPLE_SEED + 50000 + 1000 * round_ + 10 * seed + i
            pred = ET.predict(wrapped, Xr[rows[s]], t - s, k, dev, ps)
            if not np.isfinite(pred).all():
                raise SystemExit('non-finite table predictions')
            info['prediction_seeds'][f'{s:g}_{t:g}'] = ps
            kernels[(s, t)], info['medians'][f'{s:g}_{t:g}'] = model_log_kernel(T(pred), k, T(Xr[rows[t]]), WOT['epsilon'])
        del net, wrapped
    cond, info['sinkhorn'] = chain_tables(kernels, rows)
    info['seconds'] = time.time() - started
    path = (TABLES / 'WOT.npz') if identity else table_path(round_, seed, smoke)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise SystemExit(f'{path} exists')
    rep_build = read_json(REP_DIR / 'build.json')
    arrays = {'schema': np.array(TARGETS_SCHEMA), 'metadata_sha256': np.array(rep_build['metadata_sha256']),
              'representations_sha256': np.array(rep_build['representations_sha256']),
              'transitions': np.array([transition_key(s, t) for (s, t) in cond])}
    stats = {}
    for (s, t), c in cond.items():
        key = transition_key(s, t)
        cn = c.cpu().numpy().astype(np.float32)
        cn = cn / cn.sum(1, keepdims=True)
        arrays[f'{key}__source_rows'], arrays[f'{key}__target_rows'], arrays[f'{key}__conditional'] = rows[s], rows[t], cn
        ent = -(c * torch.log(torch.where(c > 0, c, torch.ones_like(c)))).sum(1)
        stats[key] = {'effective_targets_mean': float(ent.exp().mean()), 'max_weight_median': float(c.max(1).values.median()),
                      'share_x_mean': float((c @ T((Xr[rows[t], 0] < 0).astype(np.float64))).mean())}
    np.savez(path, **arrays)
    digest = sha(path)
    write_json(path.with_suffix('.json'), {**info, 'path': str(path), 'sha256': digest, 'stats': stats,
                                           'environment': env_record()})
    log(f'table {path} ({digest[:12]}) in {info["seconds"]:.0f}s; stats {json.dumps(stats)[:400]}')
    return path


def wot_fates():
    """WOT's per-start fate probabilities for the test and validation starts (the WOT reference row): the start cells' own
    one-step plan to the training cells at t = 1, then WOT's training plans 1 -> 2 -> 4, each step row-normalized after
    multiplying by the next unnormalized plan (the chain of the tables): rownorm(rownorm(rownorm(P_01) P_12) P_24);
    WOT = the code path of the self-coupling tables with the identity model (every sample at its source); default
    parameters."""
    import pandas as pd
    import torch
    meta = pd.read_csv(REP_DIR / 'metadata.tsv', sep='\t')
    Xr = np.load(REP_DIR / 'representations.npz')['scvi128'].astype(np.float32)
    t_ = meta['time'].astype(float).to_numpy()
    split = meta['split'].astype(str).to_numpy()
    rows = {t: np.where(np.isclose(t_, t) & (split == 'train'))[0] for t in TIMES}
    dev = device()
    T = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float64)).to(dev)     # noqa: E731

    def plan(src, tgt):
        lk, med = model_log_kernel(T(src), 1, T(tgt), WOT['epsilon'])
        a = torch.full((lk.shape[0],), 1.0 / lk.shape[0], dtype=torch.float64, device=dev)
        b = torch.full((lk.shape[1],), 1.0 / lk.shape[1], dtype=torch.float64, device=dev)
        pl, inf = sinkhorn_kernel(a, b, lk)
        return pl, {**inf, 'median': med}
    info = {}
    p12, info['1_2'] = plan(Xr[rows[1.0]], Xr[rows[2.0]])
    p24, info['2_4'] = plan(Xr[rows[2.0]], Xr[rows[4.0]])
    fate_x = T((Xr[rows[4.0], 0] < 0).astype(np.float64))
    d = inputs()
    out = {}
    for name in ('test', 'val'):
        p01, info[f'start_{name}'] = plan(d[f'{name}_starts'], Xr[rows[1.0]])
        c = rownorm(rownorm(rownorm(p01) @ p12) @ p24)
        out[f'p_{name}'] = (c @ fate_x).cpu().numpy()
        ent = -(c * torch.log(torch.where(c > 0, c, torch.ones_like(c)))).sum(1)
        out[f'effective_targets_{name}'] = ent.exp().cpu().numpy()
    return out, info


# ------------------------------------------------------------------------------------------------ main


TRAINERS = {'otcfm': lambda m, s, o, sm: train_otcfm(s, o, sm), 'prescient': train_prescient,
            'pisde': train_pisde, 'scdiffeq': lambda m, s, o, sm: train_scdiffeq(s, o, sm),
            'mioflow': lambda m, s, o, sm: train_mioflow(s, o, sm), 'tigon': lambda m, s, o, sm: train_tigon(s, o, sm),
            'chreode-r0': train_chreode,
            'chreode-r1': train_chreode, 'chreode-r2': train_chreode}


def stage_train(model, seed, smoke):
    if model not in TRAINERS:
        raise SystemExit(f'no trainer for {model}')
    out = run_dir(model, seed, smoke)
    if out.exists():
        raise SystemExit(f'{out} exists')
    out.mkdir(parents=True)
    _SMOKE['on'] = bool(smoke)
    started = time.time()
    write_json(out / 'launch.json', {'utc': now(), 'model': model, 'seed': seed, 'smoke': smoke, 'settings': MODELS[model],
                                     'environment': env_record()})
    log(f'train {model} seed {seed} smoke={smoke} -> {out}')
    rec = TRAINERS[model](model, seed, out, smoke)
    try:
        import torch
        if torch.cuda.is_available():
            rec['cuda_max_memory_allocated_gb'] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
            rec['cuda_max_memory_reserved_gb'] = round(torch.cuda.max_memory_reserved() / 2 ** 30, 2)
            torch.cuda.reset_peak_memory_stats()
    except Exception:                                        # noqa: BLE001
        pass
    write_json(out / 'run.json', {'utc': now(), 'model': model, 'seed': seed, 'smoke': smoke, 'settings': MODELS[model],
                                  'seconds': round(time.time() - started, 1), **rec, 'environment': env_record()})
    log(f'{model} seed {seed} done in {time.time() - started:.0f}s')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=['train', 'tables', 'wot', 'chain'])
    ap.add_argument('--model')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--round', type=int, default=1)
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    log(f'{args.stage} start {now()} root {ROOT}')
    if args.stage == 'train':
        stage_train(args.model, args.seed, args.smoke)
    elif args.stage == 'tables':
        tables_stage(args.round, args.seed, args.smoke)
    elif args.stage == 'wot':
        out, info = wot_fates()
        path = ROOT / 'out' / 'wot.npz'
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **out)
        write_json(path.with_suffix('.json'), {'utc': now(), 'sha256': sha(path), 'parameters': WOT, 'info': info,
                                               'environment': env_record()})
        log(f'WOT fates {path}: mean p test {out["p_test"].mean():.3f}')
    else:                                                    # chain: the three rounds of the model for one seed
        for r in (0, 1, 2):
            if r > 0 and not table_path(r, args.seed, args.smoke).exists():
                tables_stage(r, args.seed, args.smoke)
            if not (run_dir(f'chreode-r{r}', args.seed, args.smoke) / 'run.json').exists():
                stage_train(f'chreode-r{r}', args.seed, args.smoke)


if __name__ == '__main__':
    main()
