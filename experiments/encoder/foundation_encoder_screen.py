#!/usr/bin/env python3
"""Workspace of the fate-scoring helpers for the shared-encoder corpus checks.

Importing this module points the per-cell fate helpers (experiments.fate.premise_checks) at the workspace $FMENC_WS
(the shared encoder sets it to its own workspace) and the OT fate baseline at $FMENC_WS/p1/bd, then exposes the helpers
as PT and the two scored end points (days 6 and 4) as ENDS.  The corpus stage of train_shared_encoder.py uses them to
check that no fit cell is a test cell and to find technical duplicates of test cells.  The rest of the original module
(a screen of frozen foundation-model encoders) is not part of any result and is not included.
"""
from __future__ import annotations

import os
from pathlib import Path

from experiments.common import paths

WS = Path(os.environ.get('FMENC_WS', str(paths.work('encoder/foundation_encoder_screen'))))
os.environ['PTFATE_WS'] = str(WS)                          # the helpers' P1 = WS/p1, OT fate baseline root WS/p1/bd
os.environ.setdefault('CWM_BOTTLENECK_ROOT', str(WS / 'p1' / 'bd'))
from experiments.fate import premise_checks as PT          # noqa: E402  (after the environment is set)

ENDS = PT.ENDS                                             # (6.0, 4.0)
