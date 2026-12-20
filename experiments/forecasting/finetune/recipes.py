"""Paths and helpers shared by the forecasting fine-tuning modules and their callers: where the outputs of earlier
runs are read (``BASE``), the scVI representations, the per-cell fate evaluation sets (``FATE``), run records
(``environment``, ``write_json``, ``log``) and the environment of the accepted training runs (``child_env``). The accepted
fine-tuning commands themselves are in ``experiments.forecasting.accepted_commands``.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np

from experiments.common import paths
from experiments.common.io import array_sha, read_json  # noqa: F401  (part of this module's interface)

WORK = paths.repo()                               # this checkout: the commands run from here
CORE = WORK / 'src' / 'cellworldmodel'
# Outputs of earlier runs that this repository does not regenerate (accepted commands, representations, scoring
# supports, the per-cell fate evaluation sets).
BASE = paths.work('earlier_runs')

SCVI_REPS = BASE / 'matched_preprocessing_v1/representations'

REPRESENTATIONS = ('weinreb', 'veres', 'zestaspatial', 'cytokine')


# LARRY per-source clone fate: the test and validation source sets, K samples per source, the source time and the two
# end points (days 4 and 6).
FATE = {'evalset': paths.work('fate', 'clone_fate_metrics') / 'evalset.npz',
        'val': paths.work('fate', 'clone_fate_calibration') / 'evalset-val.npz',
        'k': 64, 'source_chunk': 8, 'source_time': 2.0, 'endpoints': (4.0, 6.0)}


def now():
    """UTC time to the second, as an ISO 8601 string with an explicit offset."""
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def sha(path):
    """SHA-256 of a file."""
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 22), b''):
            digest.update(block)
    return digest.hexdigest()


def clean(v):
    """A JSON-ready copy of v: numpy scalars and arrays as Python values, paths as strings, NaN and infinity as None."""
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
    """Write ``clean(value)`` as JSON through a temporary file and a rename."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not exist_ok:
        raise FileExistsError(path)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(clean(value), indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def log(msg):
    """Print a message with a UTC time stamp."""
    print(f'[{now()}] {msg}', flush=True)


def git_head(path):
    """Commit of the git checkout that contains ``path``, or None."""
    try:
        return subprocess.run(['git', '-C', str(path), 'rev-parse', 'HEAD'], capture_output=True, text=True,
                              check=True, timeout=20).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def environment():
    """Interpreter, host, code versions, library versions and GPU of the current process, for run records."""
    out = {'python': sys.version.split()[0], 'executable': sys.executable, 'host': platform.node(), 'utc': now(),
           'slurm_job': os.environ.get('SLURM_JOB_ID'), 'slurm_job_name': os.environ.get('SLURM_JOB_NAME'),
           'runtime': str(WORK), 'outer_head': git_head(WORK), 'core_head': git_head(CORE)}
    for mod in ('numpy', 'scipy', 'sklearn', 'torch', 'pandas'):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:                                        # noqa: BLE001
            out[mod] = None
    try:
        import torch
        if torch.cuda.is_available():
            out['gpu'] = torch.cuda.get_device_name(0)
    except Exception:                                            # noqa: BLE001
        pass
    return out


def child_env(rep_root, cpu=False):
    """The environment of the accepted training runs, with the representation root of the encoder space (cpu: no GPU
    visible)."""
    env = dict(os.environ)
    env.update(PYTHONPATH=f'{WORK / "src"}:{WORK}', PYTHONDONTWRITEBYTECODE='1',
               PYTHONUNBUFFERED='1', CUBLAS_WORKSPACE_CONFIG=':4096:8', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
               CWM_PAPER_BENCH_STANDARDIZE_METRICS='1', CWM_PAPER_BENCH_REPRESENTATION_ROOT=str(rep_root),
               WANDB_MODE='disabled', TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD='1')
    if cpu:
        env['CUDA_VISIBLE_DEVICES'] = ''
    return env
