#!/usr/bin/env python3
"""Pretrained start, round 2 minus round 0 (PT-r2 - PT-r0), in the correlation with clonal fate bias under the three
published readings, with paired intervals: LARRY Cd34+ (204 day-2 sources) and LARRY all (331), Pearson r of the Neu
score with the clone's Neu / (Neu + Mo), 2,000 clone resamples; CoSpar's protocol (252 cells), Pearson R of CoSpar's fate
bias with the protocol truth, 2,000 cell resamples (the protocol's interval and p) and 2,000 clone resamples beside it.
The fate splits hold both rows but no difference between them.

    python -m experiments.analyses.checks.pretrained_start_correlations      # writes ptstart-r.json into the checks output

Code and inputs as ``ablation_correlations``: the fate-split code (larry_protocol, cospar_protocol) on the main chain's
stored day-6 distribution exports, rows by export name; the differences use the same resamples for both rows.

Gate: both rows reproduce the main chain's results-cpu/fate-splits.json under each reading (estimate and intervals)
within 1e-9.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np

from experiments.analyses.checks.ablation_correlations import REC, export_seeds, load_fs, raw
from experiments.analyses.fate_splits_common import record_file, where
from experiments.common import paths

OUT = paths.work("checks")
ROWS = {"PT-r0": "round 0, pretrained start", "PT-r2": "round 2, pretrained start"}
TOL = 1e-9


def larry(fs, mask):
    cells = np.flatnonzero(mask)
    _, clone_pos = np.unique(fs.CLONE[cells], return_inverse=True)
    n_cl = int(clone_pos.max()) + 1
    sw = fs.CF.bootstrap_weights(n_cl)[:, clone_pos]
    truth = fs.NEU_SHARE[cells]
    est, boot = {}, {}
    for row in ROWS:
        rs, bs = [], []
        for s in export_seeds(fs, row):
            sc = fs.neu_score(raw(fs, row, s)[cells])
            rs.append(float(fs.CF.weighted_pearson(sc, truth, np.ones(len(sc)))[0]))
            bs.append(fs.CF.weighted_pearson(sc, truth, sw))
        est[row], boot[row] = float(np.mean(rs)), np.mean(bs, 0)
    return {"n_cells": int(len(cells)), "n_clones": n_cl,
            "rows": {ROWS[r]: fs.boot_test(est[r], boot[r]) for r in ROWS},
            "PT-r2 - PT-r0": fs.boot_test(est["PT-r2"] - est["PT-r0"], boot["PT-r2"] - boot["PT-r0"])}


def cospar(fs):
    tc = fs.read_csv(fs.EXP / "truth-cospar252.csv")
    cidx = np.array([int(r["index"]) for r in tc])
    truth = np.array([float(r["protocol_truth"]) for r in tc])
    groups = fs.CLONE[cidx]
    rng = np.random.default_rng(20261010)
    cell_draws = [rng.integers(0, len(cidx), len(cidx)) for _ in range(2000)]
    u, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == k) for k in range(len(u))]
    rng = np.random.default_rng(20261010)
    clone_draws = [np.concatenate([members[k] for k in rng.integers(0, len(u), len(u))]) for _ in range(2000)]
    est, bc, bl = {}, {}, {}
    for row in ROWS:
        biases = []
        for s in export_seeds(fs, row):
            p = raw(fs, row, s)
            biases.append(fs.CS.cospar_bias(p[:, fs.NEU], p[:, fs.MO], fs.COSPAR_THRESH)[cidx])
        est[row] = float(np.mean([fs.CS.pearson(b, truth) for b in biases]))
        bc[row] = np.array([np.mean([fs.CS.pearson(b[i], truth[i]) for b in biases]) for i in cell_draws])
        bl[row] = np.array([np.mean([fs.CS.pearson(b[i], truth[i]) for b in biases]) for i in clone_draws])

    def test(e, b_cell, b_clone):
        rec = fs.boot_test(e, b_cell)
        rec["ci95_clone"] = [float(x) for x in np.nanquantile(b_clone, [0.025, 0.975])]
        return rec
    return {"n_cells": int(len(cidx)), "n_clones": int(len(u)),
            "rows": {ROWS[r]: test(est[r], bc[r], bl[r]) for r in ROWS},
            "PT-r2 - PT-r0": test(est["PT-r2"] - est["PT-r0"], bc["PT-r2"] - bc["PT-r0"], bl["PT-r2"] - bl["PT-r0"])}


def main():
    fs = load_fs()
    meta = [r["metadata_row"] for r in fs.TRUTH]
    fc = {r["row"]: r for r in fs.read_csv(fs.FIGCPU_CELLS)}
    cd34 = np.array([fc[m]["cd34_detected"] == "1" for m in meta])
    finite = np.isfinite(fs.NEU_SHARE)
    res = {"larry_cd34": larry(fs, finite & cd34), "larry_all": larry(fs, finite), "cospar": cospar(fs)}
    ref = json.loads(record_file(REC, "results-cpu/fate-splits.json").read_text())
    refs = {"larry_cd34": ref["larry"]["Cd34+"], "larry_all": ref["larry"]["all"], "cospar": ref["cospar"]}
    fail, worst = [], 0.0
    for key, mine in res.items():
        theirs = refs[key]
        if (mine["n_cells"], mine["n_clones"]) != (theirs["n_cells"], theirs["n_clones"]):
            fail.append(f"{key}: {mine['n_cells']} cells / {mine['n_clones']} clones vs fate-splits")
        for label in ROWS.values():
            a, b = mine["rows"][label], theirs["rows"][label]
            pairs = [(a["estimate"], b["estimate"])] + list(zip(a["ci95"], b["ci95"]))
            if key == "cospar":
                pairs += list(zip(a["ci95_clone"], b["ci95_clone"]))
            for x, y in pairs:
                worst = max(worst, abs(x - y))
                if abs(x - y) > TOL:
                    fail.append(f"{key} {label}: {x} vs {y}")
    out = {"utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "inputs": {"code": "experiments/analyses/fate_splits.py (larry_protocol, cospar_protocol)",
                      "exports": where(record_file(REC, "exports/weinreb-dist-day6.npz"))},
           "gate": {"pass": not fail, "max_abs_diff": worst, "failures": fail[:20],
                    "rule": "PT-r0 and PT-r2 reproduce results-cpu/fate-splits.json under each reading"},
           **res}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ptstart-r.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    if fail:
        raise SystemExit("gate failed:\n" + "\n".join(fail[:20]))
    print(f"gate pass (max diff {worst:.1e}); round 2 minus round 0, pretrained start:")
    for key, r in res.items():
        d = r["PT-r2 - PT-r0"]
        print(f"  {key:11s} ({r['n_cells']} cells) {r['rows'][ROWS['PT-r2']]['estimate']:.3f} - {r['rows'][ROWS['PT-r0']]['estimate']:.3f}"
              f" = {d['estimate']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}] p {d['p_one_sided']:.2g}"
              + (f", clone interval [{d['ci95_clone'][0]:+.3f}, {d['ci95_clone'][1]:+.3f}]" if "ci95_clone" in d else ""))


if __name__ == "__main__":
    main()
