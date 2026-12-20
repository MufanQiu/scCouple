"""Helpers of the pretrained-dynamics adaptation study on LARRY, reused by the self-coupling core, the fate pipeline and
the CellTag-multi variant of this module.

The study fine-tunes dynamics pretrained on the corpus (encoded by the count-splitting codec) on LARRY in the codec
space adapted without labels to LARRY's non-test cells, and compares it with the same generator trained from scratch.
Arms (labels in ``ARMS``): ``Fa`` fine-tuned in the adapted codec space, ``F0`` fine-tuned in the unadapted codec
space, ``Sa`` from scratch in the adapted codec space.  Each arm's command is the executed command of the energy
recipe's LARRY run of the seed (``finetune_argv``: the from-scratch run for ``Sa``, the pretrained-start run for ``Fa``
and ``F0``) with the dataset, the output directory and the initial checkpoint changed.

Reused helpers: the label-free WOT transport plans of the codec, Noise2Noise and scVI spaces (``ot_arrays``), class fractions
and per-seed calibrated rows of the sampled rows (``row_arrays``, ``seed_rows``), population metrics (``pop_metrics``),
the nearest-cell map of predicted states into another space (``map_to``), the run helpers (``finetune_argv``,
``run_module``, ``evaluator``) and the corpus catalog and vocabulary constants (``CATALOG``, ``VOCAB_SHA``,
``N_VOCAB``).

The study's workspace is $CWM_PA_ROOT (default ``paths.work('fate', 'pretrained_dynamics_adaptation')``): out/, runs/,
exports/, labels/, reps/, pretrain/.  Every other input is read only.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
from pathlib import Path
import platform
import runpy
import shlex
import subprocess
import sys

import numpy as np

from experiments.common import paths
from experiments.common.io import now, read_json, sha

WORK = paths.repo()                                            # this repository (recorded with the outputs)
BASE = paths.work('earlier_runs')                              # outputs of earlier runs (kept as a name)
ROOT = Path(os.environ.get('CWM_PA_ROOT', str(paths.work('fate', 'pretrained_dynamics_adaptation'))))
OUT, RUNS, EXPORTS, LABELS = (ROOT / d for d in ('out', 'runs', 'exports', 'labels'))
PT_DIR = ROOT / 'pretrain' / 'dyn_steps28400'
CODEC = paths.work('encoder/base_codec')        # read only
CODEC_OUT = CODEC / 'out' / 'e1'
CODEC_LAT = CODEC / 'out' / 'latent'
PREV_N2N = paths.work('earlier_runs', 'noise2noise_sinkhorn')      # Sinkhorn reference rows (read only)
PREV_EN2N = paths.work('earlier_runs', 'noise2noise_energy')       # energy-objective reference rows (read only)
DIAG_OUT = paths.work('fate', 'ot_fate_baseline') / 'out'
S0_RUN = paths.work('foundation_corpus')
CATALOG = S0_RUN / 'catalog'
VOCAB_SHA, N_VOCAB = 'a7fef68d0b07030b110e839a8d6b9861e48f5e2eda9b7f3bf9432fb435819d26', 16485   # corpus vocabulary
V2_ROOT = paths.work('earlier_runs', 'perf0924_energy-loss_v2')
V2_PT = V2_ROOT / 'pretrain' / 'structured'                    # the energy recipe's corpus pretraining
V2_PT_MODEL = V2_PT / 'dyn_steps28400' / 'model.pt'
V2_RUNS = {'Sa': V2_ROOT / 'runs' / 'weinreb' / 'E-A0', 'Fa': V2_ROOT / 'runs' / 'weinreb' / 'EP-P',
           'F0': V2_ROOT / 'runs' / 'weinreb' / 'EP-P'}
SPACES = ('s2a', 's2')                                         # codec spaces built and trained here
DATASET = {'s2a': 'paper_native_weinrebs2a', 's2': 'paper_native_weinrebs2'}
ARMS = ('Fa', 'F0', 'Sa')                                      # trained here
SPACE = {'Fa': 's2a', 'F0': 's2', 'Sa': 's2a', 'b': 'n2n', 'e1': 'n2n'}
SEEDS = (0, 1, 2)
K, K_POP, K_BIG, SOURCE_CHUNK = 64, 8, 1024, 8


def digest(a):
    a = np.ascontiguousarray(a)
    return hashlib.sha256(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes()).hexdigest()


def clean(v):
    if isinstance(v, dict):
        return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, np.ndarray):
        return clean(v.tolist())
    if isinstance(v, (np.floating, float)):
        return None if not np.isfinite(v) else float(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, Path):
        return str(v)
    return v


def write_json(path, value, exist_ok=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not exist_ok and path.exists():
        raise SystemExit(f'{path} exists')
    tmp = path.with_suffix(f'.tmp{os.getpid()}')
    tmp.write_text(json.dumps(clean(value), indent=1, ensure_ascii=False) + '\n')
    os.replace(tmp, path)


def git_head(path):
    try:
        return subprocess.run(['git', '-C', str(path), 'rev-parse', 'HEAD'], capture_output=True, text=True,
                              check=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def env():
    out = {'python': sys.version.split()[0], 'host': platform.node(), 'numpy': np.__version__, 'utc': now(),
           'slurm_job': os.environ.get('SLURM_JOB_ID'), 'slurm_job_name': os.environ.get('SLURM_JOB_NAME'),
           'threads': os.environ.get('OMP_NUM_THREADS'), 'runtime': str(WORK), 'runtime_head': git_head(WORK),
           'core_head': git_head(WORK / 'src' / 'cellworldmodel'), 'script_sha256': sha(Path(__file__).resolve())}
    for mod in ('scipy', 'sklearn', 'ot', 'torch', 'pandas'):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:                                    # noqa: BLE001
            out[mod] = None
    try:
        import torch
        if torch.cuda.is_available():
            out['gpu'] = torch.cuda.get_device_name(0)
    except Exception:                                        # noqa: BLE001
        pass
    return out


def evaluator():
    """The unified forecasting evaluator (load_our_model, selected_checkpoint, predict, target_pool, subsample)."""
    return importlib.import_module('experiments.forecasting.unified_evaluator')


def standardization(z, split):
    """The statistics of the unified evaluator and the clone fate metrics: train rows, std floored at 1e-6, float32."""
    train = np.where(split == 'train')[0]
    mu = z[train].mean(axis=0, keepdims=True).astype(np.float32)
    sd = np.maximum(z[train].std(axis=0, keepdims=True), 1e-6).astype(np.float32)
    return mu, sd


def limit_threads(n):
    from threadpoolctl import threadpool_limits
    try:
        import torch
        torch.set_num_threads(max(1, n))
    except Exception:                                        # noqa: BLE001
        pass
    return threadpool_limits(limits=n)


def module_args(cmd, module='cellworldmodel.script.run_intermediate_eval'):
    cmd = shlex.split(cmd) if isinstance(cmd, str) else list(cmd)
    i = cmd.index('-m')
    if cmd[i + 1] != module:
        raise SystemExit(f'unexpected command {cmd[:i + 2]}')
    return cmd[i + 2:]


def v2_args(arm, seed):
    return module_args((V2_RUNS[arm] / f'seed{seed}' / 'command.txt').read_text())


def setv(args, flag, value, expect=None):
    i = args.index(flag)
    if expect is not None and args[i + 1] != str(expect):
        raise SystemExit(f'command has {flag} {args[i + 1]}, expected {expect}')
    args[i + 1] = str(value)


def finetune_argv(arm, seed, out_dir, init=None, smoke=False):
    """Sa: the executed command of the energy recipe's from-scratch LARRY run of the seed (E-A0); Fa / F0: the executed
    command of its pretrained-start LARRY run of the seed (EP-P); the arm's dataset, the output directory and (F arms)
    the initial checkpoint changed."""
    args = v2_args(arm, seed)
    setv(args, '--dataset', DATASET[SPACE[arm]], 'paper_weinreb_scvi128')
    setv(args, '--seed', seed, seed)
    setv(args, '--output-dir', out_dir)
    for flag, value in (('--split-seed', '42'), ('--epochs', '20000'), ('--transport-objective', 'energy'),
                        ('--validation-metric', 'val_energy_standardized_mean'), ('--early-stopping-patience', '2000'),
                        ('--early-stopping-min-delta', '9e-06'),
                        ('--experiment', 'g2a_m10_wdit_time2vecu_lowfreqcurl_uncertainty_adamw')):
        if args[args.index(flag) + 1] != value:
            raise SystemExit(f'energy recipe command: {flag} is not {value}')
    if '--selection-after-warmup' not in args:
        raise SystemExit('energy recipe command without --selection-after-warmup')
    if arm == 'Sa':
        if '--init-checkpoint' in args:
            raise SystemExit('the from-scratch command must not initialize from a checkpoint')
    else:
        setv(args, '--init-checkpoint', init, V2_PT_MODEL)
        if args[args.index('--init-min-match-ratio') + 1] != '1.0':
            raise SystemExit('pretrained-start command: --init-min-match-ratio is not 1.0')
    if smoke:
        setv(args, '--epochs', 2)
        setv(args, '--val-every', 1)
        args.append('--skip-intermediate-eval')
    return args


def run_module(module, argv):
    saved = sys.argv
    sys.argv = [module, *argv]
    try:
        runpy.run_module(module, run_name='__main__')
    finally:
        sys.argv = saved


def pt_completion():
    rec = read_json(OUT / 'pt-completion.json')
    if sha(PT_DIR / 'model.pt') != rec['model_sha256']:
        raise SystemExit('the pretrained model.pt differs from out/pt-completion.json')
    return rec


_D = {}


def D():
    """The OT fate baseline module (its scorer: weinreb_context / weinreb_val / weinreb_calibrated)."""
    if 'm' not in _D:
        _D['m'] = importlib.import_module('experiments.fate.ot_fate_baseline')
    return _D['m']


def M():
    return D().mods()


def ot_arrays(space):
    """Label-free WOT transport plans on LARRY: the two codec spaces from the codec's workspace, the Noise2Noise and scVI
    spaces from the OT fate baseline's workspace (read only)."""
    base = CODEC_OUT if space in SPACES else DIAG_OUT
    path = base / 'ot' / 'W' / f'{space}__wot.npz'
    rec = read_json(path.with_suffix('.json'))
    if sha(path) != rec['npz_sha256']:
        raise SystemExit(f'{path} changed')
    with np.load(path) as z:
        return {k: z[k] for k in z.files}, rec


def within_share(raw, k, mu, sd):
    cloud = ((raw - mu) / sd).astype(np.float64)
    total = float(cloud.var(axis=0).sum())
    within = float(cloud.reshape(-1, k, cloud.shape[1]).var(axis=1).mean(axis=0).sum())
    return {'total_variance': total, 'within_source_variance': within, 'within_fraction': within / total if total else 0.0}


def counts6(labels, k):
    return M()['ef'].counts_of(labels, k)


def labels_npz(path):
    rec = read_json(Path(path).with_suffix('.json'))
    if sha(path) != rec['labels_sha256']:
        raise SystemExit(f'{path}: labels changed')
    with np.load(path) as z:
        return {key: z[key] for key in z.files}


def label_path(name, seed):
    if name in ARMS:
        return LABELS / f'{name}-s{seed}.npz'
    if name == 'b':
        return PREV_N2N / 'labels' / f'b-s{seed}.npz'
    if name == 'e1':
        return PREV_EN2N / 'labels' / f'e1-s{seed}.npz'
    return None


def row_arrays(name, seed, big=False):
    """Class fractions of a sampled row on the 939 test and 342 validation sources (keys test_t4 ... val_t6)."""
    cf, ef = M()['cf'], M()['ef']
    path = label_path(name, seed)
    if path is not None:
        lab = labels_npz(path)
        if big:
            return {'test_t6': counts6(lab['test_t6_1024'], K_BIG) / K_BIG,
                    'val_t6': counts6(lab['val_t6_1024'], K_BIG) / K_BIG}
        return {k: counts6(lab[k], K) / K for k in ('test_t4', 'test_t6', 'val_t4', 'val_t6')}
    test = labels_npz(cf.OUT / 'labels' / 'main' / f'{name}-s{seed}.npz')
    val = labels_npz(ef.OUT / 'labels' / 'val' / f'{name}-s{seed}.npz')
    return {'test_t4': counts6(test['t4_main'], K) / K, 'test_t6': counts6(test['t6_main'], K) / K,
            'val_t4': counts6(val['t4_main'], K) / K, 'val_t6': counts6(val['t6_main'], K) / K}


def has_row(name, seed):
    path = label_path(name, seed)
    return path is None or path.exists()


def seed_rows(name, T, big=False):
    Dm = D()
    per = []
    for seed in SEEDS:
        if not has_row(name, seed):
            continue
        r = Dm.weinreb_calibrated(row_arrays(name, seed, big), name, T, 'first')
        per.append((seed, r))
    return per


def read(t, pos, neg, none):
    lo, hi = t['ci95']
    return pos if lo > 0 else (neg if hi < 0 else none)


def entropy(p):
    p = np.asarray(p, dtype=np.float64)
    with np.errstate(divide='ignore', invalid='ignore'):
        return -np.where(p > 0, p * np.log(p), 0.0).sum(1)


def fmt(t, key='estimate'):
    if t is None:
        return 'n/a'
    lo, hi = t['ci95']
    return f'{t[key]:+.3f} [{lo:+.3f}, {hi:+.3f}]'


def pop_metrics(pred_std, target_std, seed):
    import torch
    from cellworldmodel.benchmark.common_metrics import compute_branchsbm_style_metrics, energy_distance_unbiased
    m = compute_branchsbm_style_metrics(torch.from_numpy(np.ascontiguousarray(pred_std)),
                                        torch.from_numpy(np.ascontiguousarray(target_std)), seed=seed, skip_w1=True)
    return {'n_scored': int(len(pred_std)), 'w2': float(m['branchsbm_w2_full_mean']), 'mmd': float(m['branchsbm_mmd_full_mean']),
            'w2_top2': float(m['branchsbm_w2_top2_mean']),
            'variance_ratio': float(pred_std.var(axis=0).sum() / target_std.var(axis=0).sum()),
            'energy': float(energy_distance_unbiased(pred_std, target_std))}


def map_to(target_space, pred_raw, space, ctx):
    """Each predicted state -> nearest train-split cell (any time) in the arm's own z-scored space -> its z-scores in
    the target space."""
    from sklearn.neighbors import NearestNeighbors
    key = f'nn_{space}'
    if key not in ctx:
        ctx[key] = NearestNeighbors(n_neighbors=1).fit(ctx['zs'][space][ctx['train']])
    mu, sd = ctx['stats'][space]
    q = ((pred_raw - mu) / sd).astype(np.float32)
    idx = ctx['train'][ctx[key].kneighbors(q, return_distance=False)[:, 0]]
    return ctx['zs'][target_space][idx], idx
