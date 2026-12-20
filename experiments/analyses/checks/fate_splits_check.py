#!/usr/bin/env python3
"""The fate record's test-source tables, distribution exports and per-clone information gain, loaded at import for the
checks that read them (``constant_prediction_floor``).

This is the module-level part of the per-split readings (``experiments.analyses.fate_splits``) in the version that reads
the main chains' record as the dataset repository publishes it (``fate_splits_common.MAIN_RECORD``, which that module
reads by default), without any environment override: the truth and source tables, the scorer's score.json and
population.json, the per-source distribution exports at days 6 and 4, the scored sources and clone units of each day
(CTX) and the per-clone IG of every row by the class of the relatives (BYCLASS, IG). The analysis functions and the
report of that module are not repeated here.
"""
from __future__ import annotations

import json

import numpy as np

from experiments.analyses.fate_splits_common import MAIN_RECORD, num, read_csv, record_file
from experiments.common import paths
from experiments.fate import clone_fate_metrics as CF

# The main chains' record and the dataset repository that holds it (the consumer records the repository's last git
# commit for the record when it is a git checkout).
REC = MAIN_RECORD
FATE = paths.data()
DAYS = (6, 4)
ROWS = ("L-e", "D1-r1", "D1-r2", "OT-CFM", "PRESCIENT", "PI-SDE", "scDiffEq", "WOT", "CoSpar-SPD", "R11", "T-D1-r1",
        "T-D1-r2", "D1-r2-perm", "PT-r0", "PT-r1", "PT-r2")
K = 64


# ------------------------------------------------------------------------------------------------ inputs

TRUTH = read_csv(record_file(REC, "exports/truth-weinreb.csv"))
SOURCES = read_csv(record_file(REC, "exports/weinreb-sources.csv"))
if [r["metadata_row"] for r in TRUTH] != [r["metadata_row"] for r in SOURCES]:
    raise SystemExit("truth and source tables are not in the same order")
TJ = json.loads(record_file(REC, "exports/truth.json").read_text())
CLASSES = TJ["weinreb_prior"]["day6"]["classes"]
if tuple(CLASSES) != tuple(CF.CLASSES):
    raise SystemExit("class order differs from the scorer")
NEU, MO = CLASSES.index("Neutrophil"), CLASSES.index("Monocyte")
SCORE = json.loads(record_file(REC, "out/score.json").read_text())
LAM = json.loads(record_file(REC, "out/population.json").read_text())["lambda"]
STAR = LAM["star_map"]


def P(row):
    """Export and score.json row of a logical row (the validation-chosen lambda where the row has one)."""
    return STAR.get(row, row)
Z = {d: np.load(record_file(REC, f"exports/weinreb-dist-day{d}.npz")) for d in DAYS}
for d in DAYS:
    if [str(c) for c in Z[d]["classes"]] != list(CLASSES):
        raise SystemExit(f"day {d}: class order of the distribution export differs")
CLONE = np.array([int(r["clone"]) for r in TRUTH])
NEU_SHARE = np.array([num(r["clone_neu_fraction"]) for r in TRUTH])
DPT = np.array([num(r["dpt_day2"]) for r in TRUTH])
NM168 = np.array([r["neu_mo_168"] == "True" for r in SOURCES])


def context(day):
    scored = np.array([r[f"scored_day{day}"] == "True" for r in TRUTH])
    q = np.array([[num(r[f"q_day{day}_{c}"]) for c in CLASSES] for r in TRUTH])
    unit = np.array([int(r[f"clone_unit_day{day}"]) for r in TRUTH])
    idx = np.flatnonzero(scored)
    pos = unit[idx]
    n = int(pos.max()) + 1
    if sorted(set(pos.tolist())) != list(range(n)) or not np.isfinite(q[idx]).all():
        raise SystemExit(f"day {day}: clone units or relative counts are incomplete")
    prior = np.array(TJ["weinreb_prior"][f"day{day}"]["prior_hat"], dtype=np.float64)
    return {"day": day, "idx": idx, "q": q[idx], "pos": pos, "n": n, "prior": prior,
            "weights": CF.bootstrap_weights(n)}


CTX = {d: context(d) for d in DAYS}


def seeds(day, row):
    out = sorted({k.split("|")[1] for k in Z[day].files if k.startswith(P(row) + "|") and k.endswith("|calibrated")})
    if not out:
        raise SystemExit(f"day {day}: no export for {row}")
    return out


def calibrated(day, row, seed):
    return np.asarray(Z[day][f"{P(row)}|{seed}|calibrated"], dtype=np.float64)


# ------------------------------------------------------------------------------------------------ per-clone IG

def clone_ig_by_class(c, row):
    """Per-clone IG split by the class of the relatives (seed mean): q (log p - log prior), source mean per clone."""
    out = []
    for s in seeds(c["day"], row):
        p = calibrated(c["day"], row, s)[c["idx"]]
        lg = c["q"] * (np.log(p) - np.log(c["prior"])[None, :])
        out.append(np.stack([CF.per_clone(lg[:, k], c["pos"], c["n"]) for k in range(len(CLASSES))], 1))
    return np.mean(out, 0)


BYCLASS = {d: {row: clone_ig_by_class(CTX[d], row) for row in ROWS} for d in DAYS}
IG = {d: {row: BYCLASS[d][row].sum(1) for row in ROWS} for d in DAYS}
