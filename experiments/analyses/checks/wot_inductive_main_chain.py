#!/usr/bin/env python3
"""Inductive WOT against the main chain on the published fate protocols (Extended Data Fig. 6a; Supplementary Note 3).

    python -m experiments.analyses.checks.wot_inductive_main_chain      # writes e3-newchain.json into the checks output

Inductive WOT is WOT solved on the training day-2 sources only, test sources mapped by their 20 nearest training sources:
the arrays of the reference check (``experiments.fate.reference_checks``, its e3/wot-inductive.npz, published as
references/wot_inductive/wot_inductive.npz). This script computes the rows of round 2 of the main chain, WOT (default)
and inductive WOT, and their contrasts, on the published LARRY protocol (Cd34+ 204 cells, all 331) and on CoSpar's
protocol (252 cells), with the fate-split code (``experiments.analyses.fate_splits``, loaded on the published main
chains' record: same bootstraps, same Neu score and CoSpar bias), and writes them in the reference check's field names.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone

import numpy as np

from experiments.analyses.checks.ablation_correlations import load_fs
from experiments.analyses.fate_splits_common import MAIN_RECORD, where
from experiments.common import paths

WOT_IND = paths.data("results", "per_cell_fate", "larry", "references", "wot_inductive")
WIND = WOT_IND / "wot_inductive.npz"                                     # the reference check's e3/wot-inductive.npz
WIND_SHA = "78a535f0f292b6f458706872500c4e5f19d360bc2c784087251d1ef11f1fb207"   # sha256 of e3/wot-inductive.npz
OUT = paths.work("checks")


def larry(fs, wind):
    """LARRY protocol rows (r, seed mean) and contrasts with clone bootstrap, as fate_splits.larry_protocol computes them."""
    fc = {r["row"]: r for r in fs.read_csv(fs.FIGCPU_CELLS)}
    meta = [r["metadata_row"] for r in fs.TRUTH]
    cd34 = np.array([fc[m]["cd34_detected"] == "1" for m in meta])
    finite = np.isfinite(fs.NEU_SHARE)
    out = {}
    for name, mask in (("cd34", finite & cd34), ("all", finite)):
        cells = np.flatnonzero(mask)
        _, clone_pos = np.unique(fs.CLONE[cells], return_inverse=True)
        n_cl = int(clone_pos.max()) + 1
        sw = fs.CF.bootstrap_weights(n_cl)[:, clone_pos]
        truth = fs.NEU_SHARE[cells]
        per, boot = {}, {}
        for row in ("D1-r2", "WOT"):
            rs, bs = {}, []
            for s in fs.seeds(6, row):
                sc = fs.neu_score(fs.raw(6, row, s)[cells])
                rs[s] = float(fs.CF.weighted_pearson(sc, truth, np.ones(len(sc)))[0])
                bs.append(fs.CF.weighted_pearson(sc, truth, sw))
            per[row], boot[row] = rs, np.mean(bs, 0)
        sc = fs.neu_score(wind[cells])
        per["WOT-ind"] = {"None": float(fs.CF.weighted_pearson(sc, truth, np.ones(len(sc)))[0])}
        boot["WOT-ind"] = fs.CF.weighted_pearson(sc, truth, sw)
        est = {k: float(np.mean(list(v.values()))) for k, v in per.items()}
        name_of = {"D1-r2": "D1-r2-L3", "WOT": "WOT", "WOT-ind": "WOT-ind"}
        rows = {}
        for k in ("D1-r2", "WOT", "WOT-ind"):
            lo, hi = (float(x) for x in np.quantile(boot[k], [0.025, 0.975]))
            rows[name_of[k]] = {"r": est[k], "r_ci95": [lo, hi], "per_seed": per[k]}
        contrasts = {}
        for x, y in (("D1-r2", "WOT-ind"), ("WOT-ind", "WOT")):
            d = boot[x] - boot[y]
            diff = est[x] - est[y]
            se = float(d.std(ddof=1))
            lo, hi = (float(v) for v in np.quantile(d, [0.025, 0.975]))
            seeds_x = list(per[x].values())
            per_seed = [v - per[y]["None"] for v in seeds_x] if len(seeds_x) > 1 else None
            contrasts[f"{name_of[x]} - {name_of[y]}"] = {"difference": diff, "ci95": [lo, hi], "se_bootstrap": se,
                                                         "p_one_sided_greater": fs.CF.normal_sf(diff / se), "per_seed": per_seed}
        out[name] = {"n_cells": int(len(cells)), "n_clones": n_cl, "rows": rows, "contrasts": contrasts}
    return out


def cospar(fs, wind):
    """CoSpar protocol rows (R, seed mean) and contrasts with cell and clone resamples, as fate_splits.cospar_protocol."""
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
    biases = {}
    for row in ("D1-r2", "WOT"):
        biases[row] = []
        for s in fs.seeds(6, row):
            p = fs.raw(6, row, s)
            biases[row].append(fs.CS.cospar_bias(p[:, fs.NEU], p[:, fs.MO], fs.COSPAR_THRESH)[cidx])
    biases["WOT-ind"] = [fs.CS.cospar_bias(wind[:, fs.NEU], wind[:, fs.MO], fs.COSPAR_THRESH)[cidx]]
    per = {k: [float(fs.CS.pearson(b, truth)) for b in v] for k, v in biases.items()}
    est = {k: float(np.mean(v)) for k, v in per.items()}
    bc = {k: np.array([np.mean([fs.CS.pearson(b[i], truth[i]) for b in v]) for i in cell_draws]) for k, v in biases.items()}
    bl = {k: np.array([np.mean([fs.CS.pearson(b[i], truth[i]) for b in v]) for i in clone_draws]) for k, v in biases.items()}
    name_of = {"D1-r2": "round 2", "WOT": "WOT (default)", "WOT-ind": "inductive WOT"}

    def q(a):
        a = a[np.isfinite(a)]
        return [float(x) for x in np.quantile(a, [0.025, 0.975])], float(a.std(ddof=1))
    rows = {}
    for k in ("D1-r2", "WOT", "WOT-ind"):
        (c1, sc1), (c2, sc2) = q(bc[k]), q(bl[k])
        rows[name_of[k]] = {"R": est[k], "ci95_cells": c1, "se_cells": sc1, "ci95_clones": c2, "se_clones": sc2,
                            "per_seed": per[k]}
    contrasts = {}
    for x, y, direction in (("D1-r2", "WOT-ind", "greater"), ("WOT-ind", "WOT", "less")):
        diff = est[x] - est[y]
        (c1, sc1), (c2, sc2) = q(bc[x] - bc[y]), q(bl[x] - bl[y])
        z = diff if direction == "greater" else -diff
        contrasts[f"{name_of[x]} - {name_of[y]}"] = {
            "difference": diff, "ci95_cells": c1, "ci95_clones": c2, "direction": direction,
            "p_one_sided_cells": fs.CF.normal_sf(z / sc1), "p_one_sided_clones": fs.CF.normal_sf(z / sc2),
            "per_seed": [a - per[y][0] for a in per[x]] if len(per[x]) > 1 else None}
    return {"n_cells": int(len(cidx)), "n_clones": int(len(u)), "rows": rows, "contrasts": contrasts}


def main():
    raw = WIND.read_bytes()
    if hashlib.sha256(raw).hexdigest() != WIND_SHA:
        raise SystemExit("e3-wot-inductive.npz differs from the copied file")
    wind = np.load(WIND)["test_t6"].astype(np.float64)
    fs = load_fs()
    if wind.shape != (len(fs.TRUTH), len(fs.CLASSES)):
        raise SystemExit(f"inductive WOT array shape {wind.shape} vs {len(fs.TRUTH)} sources")
    out = {"utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "inputs": {"fate_splits_code": "experiments/analyses/fate_splits.py",
                      "chain_record": where(MAIN_RECORD),
                      "inductive_wot": {"copy": where(WIND), "sha256": WIND_SHA,
                                        "cluster": "reference_checks/e3/wot-inductive.npz (output of the reference check)"}},
           "larry": larry(fs, wind), "protocols": {"CoSpar": cospar(fs, wind)}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "e3-newchain.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    L, C = out["larry"], out["protocols"]["CoSpar"]
    print(f"main chain: LARRY Cd34+ round 2 - inductive WOT {L['cd34']['contrasts']['D1-r2-L3 - WOT-ind']['difference']:+.3f}, "
          f"all {L['all']['contrasts']['D1-r2-L3 - WOT-ind']['difference']:+.3f}; CoSpar "
          f"{C['contrasts']['round 2 - inductive WOT']['difference']:+.3f}")


if __name__ == "__main__":
    main()
