#!/usr/bin/env python3
"""Held-out count-split sets of the evaluation studies: the E3 cells outside every encoder's training data.

For each target (W = LARRY, C = CellTag-multi, M = Watermelon) up to 20,000 random non-fit cells of the base codec's
target pack, with a fixed binomial thinning p = 0.5 into parts A and B.  alternative_objectives.encode scores every
encoder on these sets (the held-out count-split NLL, E3).  The rest of the original module (adaptation variants that
keep the shared latent coordinates) is not part of any result and is not included.

Stage (outputs under $ANCHORED_ROOT, default <work>/encoder/heldout_sets; the base codec workspace is read only):
  heldout     CPU: data/heldout/{W,C,M}.npz and heldout.json
"""
from __future__ import annotations

import argparse
import functools
import os
from pathlib import Path
import time

import numpy as np

from experiments.common import paths

ROOT = Path(os.environ.get('ANCHORED_ROOT', str(paths.work('encoder/heldout_sets'))))
CKPT = ROOT / 'ckpt'
OUT = ROOT / 'out'
LAT = OUT / 'latent'
HELD = ROOT / 'data' / 'heldout'
CODEC = paths.work('encoder/base_codec')                      # read only
os.environ['CODEC_ROOT'] = str(CODEC)                         # codec module reads its packed data from here
from experiments.encoder import count_splitting_codec as C1  # noqa: E402  (after CODEC_ROOT is set)
C1.CKPT, C1.OUT = CKPT, OUT                                    # never write into the base codec workspace
now, sha, digest, write_json, read_json, env = C1.now, C1.sha, C1.digest, C1.write_json, C1.read_json, C1.env
TARGETS = C1.TARGETS

HELD_SEED = C1.NLL_SEED + 10                                   # held-out cell draw; thinning uses HELD_SEED + 1


def log(msg):
    print(f'[heldout {time.strftime("%H:%M:%S")}] {msg}', flush=True)


# ----------------------------------------------------------------------------------------------- data (read only)


@functools.lru_cache(maxsize=None)
def target_data(name):
    return C1.load_target(name)


def heldout():
    """Held-out E3 sets: up to 20,000 random non-fit cells of each target, binomial thinning p = 0.5 (fixed seeds)."""
    HELD.mkdir(parents=True, exist_ok=True)
    rec = {'utc': now(), 'environment': env(), 'targets': {}}
    for name in TARGETS:
        target = HELD / f'{name}.npz'
        if target.exists():
            raise SystemExit(f'{target} exists')
        T = target_data(name)
        n = T['counts'].shape[0]
        held = np.setdiff1d(np.arange(n), T['fit'])
        rng = np.random.default_rng(HELD_SEED)
        rows = np.sort(rng.choice(held, size=min(C1.N_TARGET_NLL, len(held)), replace=False))
        A, B = C1.thin_csr(T['counts'][rows], HELD_SEED + 1)
        np.savez(target, rows=rows, mask=T['mask'], A_indptr=A.indptr, A_indices=A.indices, A_data=A.data,
                 B_indptr=B.indptr, B_indices=B.indices, B_data=B.data)
        rec['targets'][name] = {'n_cells': int(n), 'n_fit': int(len(T['fit'])), 'n_heldout': int(len(held)),
                                'e3_cells': int(len(rows)), 'rows_digest': digest(rows), 'npz_sha256': sha(target),
                                'molecules_B': float(B.sum()), 'overlap_with_fit': int(np.intersect1d(rows, T['fit']).size)}
        log(f'held-out {name}: {rec["targets"][name]}')
    write_json(HELD / 'heldout.json', rec)


# ----------------------------------------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('stage', choices=['heldout'])
    args = ap.parse_args()
    if args.stage == 'heldout':
        heldout()


if __name__ == '__main__':
    main()
