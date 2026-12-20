"""Helpers used by every module of the self-coupling rounds (the projection cost studies, the rounds and the ablations)."""
from __future__ import annotations

import hashlib

from experiments.common import paths

FATE = paths.work('fate')                                 # workspace of the per-cell fate pipeline (read only)


def sha(path):
    """SHA-256 of a file, read in 16 MiB blocks."""
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 24), b''):
            h.update(chunk)
    return h.hexdigest()
