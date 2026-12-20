"""Small helpers shared by the experiment modules: JSON and array files, hashes, timestamps and the code version.

Each function is the most common of the identical copies the experiment modules had; a module whose copy differed keeps
its own definition, so outputs are unchanged.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np


def read_json(path):
    return json.loads(Path(path).read_text())


def now():
    """UTC time to the second, as an ISO 8601 string ending in Z."""
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def sha(path):
    """SHA-256 of a file (read in 4 MiB blocks; the block size does not change the digest)."""
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            h.update(chunk)
    return h.hexdigest()


def array_sha(a):
    """SHA-256 of an array's bytes (C order); dtype and shape are not part of the digest."""
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def git_head(path):
    """Commit of the git checkout that contains ``path``, or None outside a checkout."""
    r = subprocess.run(['git', '-C', str(path), 'rev-parse', 'HEAD'], capture_output=True, text=True)
    return r.stdout.strip() or None


def npz(path):
    """All arrays of an .npz file, loaded into memory."""
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def ci(boot):
    """2.5 % and 97.5 % quantiles of bootstrap replicates."""
    return [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))]
