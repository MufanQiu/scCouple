#!/usr/bin/env python3
"""The CellTag-multi system of the OT fate baseline, built once per process.

The corpus stage of train_shared_encoder.py reads the CellTag-multi task (splits, clone splits, the day-21 test
sources and the OT sources) through this system to check that no fit cell is a test cell.  The rest of the original
module (a replication of the frozen foundation-model encoder screen on CellTag-multi) is not part of any result and is
not included.
"""
from __future__ import annotations

from experiments.encoder import foundation_encoder_screen as F   # sets the workspace and imports the helpers

PT = F.PT


def BD():
    return PT.D()                                          # the OT fate baseline module (ot_one, cm_*)


_SYS = {}


def system_c():
    """System('C') of the OT fate baseline, built once per process (building the CellTag-multi task takes minutes);
    ot_one's design cache is kept with it (the design does not depend on the coordinates)."""
    if not _SYS:
        _SYS['S'] = BD().System('C', with_expr=False)
        _SYS['cache'] = {}
    return _SYS['S'], _SYS['cache']
