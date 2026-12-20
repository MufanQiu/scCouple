#!/usr/bin/env python3
"""Test start cells of the toy double well with their exact fate probabilities.

    python -m experiments.toy.test_start_fates <dir with exact.npz and cells.npz>

The data stage of experiments.toy.double_well writes exact.npz and cells.npz to $CWM_TOY_ROOT/data/ and their sha256 to
its build file (data/build.json); a copy of that build file, data-build.json, is kept with the study's outputs in the
work directory.  This module reads a copy of the two arrays, stops unless both hashes equal data-build.json, and keeps
the 1,000 test start cells (t = 0, split test, in the order of p_test): position, exact probability of fate X (x < 0 at
t = 4) from 4,000 simulated paths per start, and its Monte Carlo standard error.  Outputs: toy-test-starts.csv and
toy-test-starts.json in paths.work('toy_test_start_fates').
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from experiments.common import paths

OUT_DIR = paths.work('toy_test_start_fates')
RECORD = paths.work('toy_double_well', 'record', 'data-build.json')


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    src = Path(sys.argv[1])
    build = json.loads(RECORD.read_text())
    for name in ("exact.npz", "cells.npz"):
        if sha256(src / name) != build["files"][name]:
            raise SystemExit(f"{name}: sha256 differs from data-build.json")
    ex, ce = np.load(src / "exact.npz"), np.load(src / "cells.npz")
    test = (ce["t"] == 0) & (ce["split"] == "test")
    xy, p, se = ce["X"][test], ex["p_test"], ex["se_test"]
    if len(xy) != len(p):
        raise SystemExit("test starts and exact probabilities differ in number")
    ref = build["references"]["fate"]["mean_exact_p_test"]
    if abs(float(p.mean()) - ref) > 1e-9:
        raise SystemExit(f"mean exact p {p.mean()} differs from data-build.json ({ref})")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "toy-test-starts.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["start", "x", "y", "p_exact", "se"])
        for i, ((x, y), pi, si) in enumerate(zip(xy, p, se)):
            w.writerow([i, f"{x:.9g}", f"{y:.9g}", f"{pi:.9g}", f"{si:.9g}"])
    meta = {"source_files": {n: {"sha256": build["files"][n],
                                 "cluster_path": str(paths.work('toy_double_well', 'data', n))}
                             for n in ("exact.npz", "cells.npz")},
            "record": "toy/double_well/record/data-build.json (under the work directory)", "n_starts": int(len(p)),
            "mean_p_exact": float(p.mean()), "fate": build["design"]["fate"], "n_paths": build["design"]["n_paths"],
            "columns": {"start": "index in the order of p_test", "x": "start position", "y": "start position",
                        "p_exact": "probability of fate X from n_paths simulated paths", "se": "Monte Carlo standard error"}}
    (OUT_DIR / "toy-test-starts.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"{len(p)} test starts, mean exact p {p.mean():.6f} (data-build.json {ref}); wrote {OUT_DIR / 'toy-test-starts.csv'}")


if __name__ == "__main__":
    main()
