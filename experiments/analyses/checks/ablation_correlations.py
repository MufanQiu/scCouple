#!/usr/bin/env python3
"""Pearson r on the LARRY protocol's 'all' set (the day-2 test sources with Neu or Mo relatives, 331 cells of 290 clones;
the readout of Fig. 4c and of the fate splits' larry.all) for rows the fate splits do not carry: the deterministic
generator with the population objective and with per-cell targets (the 2 x 2 of Fig. 5a), and the ablation rows of
Fig. 5c with their difference to round 1 (Extended Data Fig. 7d).

    python -m experiments.analyses.checks.ablation_correlations      # writes ablation-r.json into the checks output

Code and inputs: the fate-split code (``experiments.analyses.fate_splits``, larry_protocol: Neu score
(K p_Neu + 1) / (K (p_Neu + p_Mo) + 2) of each seed's day-6 class fractions, Pearson r with the clone's Neu / (Neu + Mo),
r is the seed mean, 2,000 clone resamples with the same weights for every row) on the main chain's stored distribution
exports (the published main chains' record, figure_exports/larry-dist-day6.npz). Rows are addressed by their export
names, so the round 1 of the earlier chain at lambda 1 (D1-r1, projection without cycle regression) is read as itself.
Differences: row minus round 1 (D1-r1-L3), the same clone resamples; p_one_sided in the observed direction (normal
approximation of the bootstrap s.e., as the fate splits).

Gate: round 0 (L-e) and round 1 (D1-r1-L3) reproduce the main chain's results-cpu/fate-splits.json larry.all rows
(estimate and interval) within 1e-9.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np

from experiments.analyses.fate_splits_common import MAIN_RECORD, record_file, where
from experiments.common import paths

# The fate-split module is loaded as a separate instance with its record set through CFMAIN_RS_REC (its inputs are read
# at import), so that other checks can load it again on another record.
FS_CODE = paths.repo("experiments", "analyses", "fate_splits.py")
REC = MAIN_RECORD
OUT = paths.work("checks")
ROUND1 = "D1-r1-L3"
ROWS = {"L-e": "round 0 (population)", "D1-r1-L3": "Self-coupling, round 1", "L-e-det": "deterministic, population objective",
        "D1-r1-det-L3": "deterministic landscape", "D1-r1-perm-L3": "permuted table", "D2-r1-L3": "nearest-cell attachment",
        "D1-r1-nocurl-L3": "potential only (S = 0)", "D1-r1-sink-L3": "Sinkhorn objective", "D1-26": "no day-4 population",
        "D1-r1-s1": "reconstruction encoder", "D1-r1": "projection without cycle regression"}
TOL = 1e-9


def load_fs():
    os.environ["CFMAIN_RS_REC"] = str(REC)
    spec = importlib.util.spec_from_file_location("fate_splits_main_chain", FS_CODE)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def export_seeds(fs, row):
    out = sorted({k.split("|")[1] for k in fs.Z[6].files if k.startswith(row + "|") and k.endswith("|calibrated")})
    if not out:
        raise SystemExit(f"no day-6 distribution export for {row}")
    return out


def raw(fs, row, seed):
    """fate_splits.raw on an export row name (no star map): class fractions before smoothing, counts restored exactly."""
    s = np.asarray(fs.Z[6][f"{row}|{seed}|smoothed"], dtype=np.float64)
    p = np.clip((67.0 * s - 0.5) / 64.0, 0.0, None)
    counts = fs.K * p
    if np.abs(counts - np.round(counts)).max() < 1e-4:
        p = np.round(counts) / fs.K
    return p


def main():
    fs = load_fs()
    meta = [r["metadata_row"] for r in fs.TRUTH]
    fc = {r["row"]: r for r in fs.read_csv(fs.FIGCPU_CELLS)}
    in_all = np.array([fc[m]["in_all"] == "1" for m in meta])
    finite = np.isfinite(fs.NEU_SHARE)
    if not np.array_equal(in_all, finite):
        raise SystemExit("the 'all' set of the Cd34 flag table differs from the finite clone Neu shares")
    cells = np.flatnonzero(finite)
    _, clone_pos = np.unique(fs.CLONE[cells], return_inverse=True)
    n_cl = int(clone_pos.max()) + 1
    sw = fs.CF.bootstrap_weights(n_cl)[:, clone_pos]
    truth = fs.NEU_SHARE[cells]
    est, boot, seeds = {}, {}, {}
    for row in ROWS:
        rs, bs = [], []
        seeds[row] = export_seeds(fs, row)
        for s in seeds[row]:
            sc = fs.neu_score(raw(fs, row, s)[cells])
            rs.append(float(fs.CF.weighted_pearson(sc, truth, np.ones(len(sc)))[0]))
            bs.append(fs.CF.weighted_pearson(sc, truth, sw))
        est[row], boot[row] = float(np.mean(rs)), np.mean(bs, 0)
    rows = {r: {"label": lab, "seeds": seeds[r], **fs.boot_test(est[r], boot[r])} for r, lab in ROWS.items()}
    diffs = {r: {"label": lab, **fs.boot_test(est[r] - est[ROUND1], boot[r] - boot[ROUND1])}
             for r, lab in ROWS.items() if r != ROUND1}
    ref = json.loads(record_file(REC, "results-cpu/fate-splits.json").read_text())["larry"]["all"]
    fail, worst = [], 0.0
    for mine, theirs in (("L-e", "round 0"), (ROUND1, "round 1")):
        a, b = rows[mine], ref["rows"][theirs]
        for x, y in [(a["estimate"], b["estimate"])] + list(zip(a["ci95"], b["ci95"])):
            worst = max(worst, abs(x - y))
            if abs(x - y) > TOL:
                fail.append(f"{mine} vs fate-splits {theirs}: {x} vs {y}")
    if (len(cells), n_cl) != (ref["n_cells"], ref["n_clones"]):
        fail.append(f"the all set has {len(cells)} cells / {n_cl} clones, fate-splits {ref['n_cells']} / {ref['n_clones']}")
    out = {"utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "inputs": {"code": "experiments/analyses/fate_splits.py (larry_protocol)",
                      "exports": where(record_file(REC, "exports/weinreb-dist-day6.npz"))},
           "subset": {"name": "all", "n_cells": int(len(cells)), "n_clones": n_cl,
                      "definition": "day-2 test sources with Neu or Mo relatives (the LARRY protocol's all set)"},
           "gate": {"pass": not fail, "max_abs_diff": worst, "failures": fail,
                    "rule": "round 0 and round 1 reproduce results-cpu/fate-splits.json larry.all"},
           "rows": rows, "minus_round1": diffs}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ablation-r.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    if fail:
        raise SystemExit("gate failed:\n" + "\n".join(fail))
    print(f"gate pass (max diff {worst:.1e}); r on the all set ({len(cells)} cells, {n_cl} clones):")
    for r in ROWS:
        d = diffs.get(r)
        print(f"  {ROWS[r]:38s} {rows[r]['estimate']:.3f} [{rows[r]['ci95'][0]:.3f}, {rows[r]['ci95'][1]:.3f}]"
              + (f"   minus round 1 {d['estimate']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}] p {d['p_one_sided']:.3g}" if d else ""))


if __name__ == "__main__":
    main()
