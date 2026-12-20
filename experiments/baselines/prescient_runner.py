#!/usr/bin/env python
"""Run the PRESCIENT authors' Veres driver (``veres.py`` of prescient-analysis) on any study's split data.

veres.py hard-codes config.train_t = [1..7] (Veres has 8 time points); for a study with another number of snapshots
that index runs off the end of the data. This wrapper leaves the authors' code untouched and sets train_t to every
snapshot after the source, as read off the data.

Usage: PRESCIENT_ANALYSIS_SRC=<third_party>/prescient-analysis/src \
       python prescient_runner.py --task fate --train --data_dir ... (veres.py arguments)

where ``<third_party>`` is ``paths.third_party()``, the checkouts of the baselines' code.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

src = Path(os.environ["PRESCIENT_ANALYSIS_SRC"])
sys.path.insert(0, str(src))
import veres  # noqa: E402

_orig_train_fate = veres.train_fate


def train_fate_generic(args):
    x, y, w, config = _orig_train_fate(args)  # load_data does not index train_t
    n = len(x)
    config.train_t = list(range(1, n))
    config.test_t = []
    print(f"[prescient-generic] {n} snapshots -> start_t={config.start_t}, train_t={config.train_t}",
          flush=True)
    return x, y, w, config


veres.train_fate = train_fate_generic

if __name__ == "__main__":
    veres.main()
