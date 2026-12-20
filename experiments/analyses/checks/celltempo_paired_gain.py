#!/usr/bin/env python3
"""CellTempo (zero-shot) and round 2 of the main chain: calibrated and uncalibrated information gain at days 6 and 4,
recomputed from the published class fractions and stored distributions and checked against their score files (the two
rows of Extended Data Table 2).

    python -m experiments.analyses.checks.celltempo_paired_gain      # writes celltempo-check.json into the checks output

Inputs: CellTempo's class fractions (the published copy of the CellTempo run's out/fate/ct-sample-N-fate.npz,
results/per_cell_fate/larry/references/celltempo/fate/sample_n.npz: the 64 samples of each test source classified by the
fate classifier, counts / 64) and its calibration (temperature a and class bias b per day, 'tb' of its score file);
round 2's stored distributions (larry-dist-day{6,4}.npz of the published main chains' record: smoothed and calibrated
per seed) and the record's score.json. Smoothed = (64 p + 0.5) / 67; calibrated = softmax(a log smoothed + b).
Per-clone IG = mean over the clone's sources of sum_c q_c (log p_c - log prior_c), seed mean; the row's IG is the clone
mean, its interval the 2.5 and 97.5 % quantiles over the scorer's clone bootstrap (bootstrap_weights of
``experiments.fate.clone_fate_metrics``: 2,000 resamples). Truth, clone units and priors from the main record's
fate-split module (``experiments.analyses.fate_splits``).

Gates: (a) round 2's calibrated and uncalibrated IG (estimate and interval) equal the record's score.json; (b)
CellTempo's equal its score file. All within 1e-6 (the stored distributions are float32).
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone

import numpy as np

from experiments.analyses.checks.ablation_correlations import load_fs
from experiments.analyses.fate_splits_common import MAIN_RECORD, record_file, where
from experiments.common import paths

CT_NPZ = paths.data("results", "per_cell_fate", "larry", "references", "celltempo", "fate", "sample_n.npz")
CT_SHA = "2409a8ef37c06377245e3fbfdf49c78f9a420322915962388c3b989cf50d781a"   # sha256 of the CellTempo fate npz
# CellTempo's score file, in the version of research-repository commit CT_COMMIT (written into the output).
CT_COMMIT, CT_SCORE = "c9b1add4", paths.data("readings", "shared", "celltempo", "results", "score_larry.json")
OUT = paths.work("checks")
R2 = "D1-r2-L3"
TOL = 1e-6


def per_clone_ig(fs, ctx, p):
    lg = ctx["q"] * (np.log(p[ctx["idx"]]) - np.log(ctx["prior"])[None, :])
    return np.stack([fs.CF.per_clone(lg[:, k], ctx["pos"], ctx["n"]) for k in range(lg.shape[1])], 1).sum(1)


def row_test(g, w, n):
    boot = w @ g / n
    return {"estimate": float(g.mean()), "ci95": [float(x) for x in np.quantile(boot, [0.025, 0.975])]}


def main():
    raw = CT_NPZ.read_bytes()
    if hashlib.sha256(raw).hexdigest() != CT_SHA:
        raise SystemExit("the CellTempo fate npz differs from the copied file")
    ctz = np.load(CT_NPZ)
    ct_score = json.loads(CT_SCORE.read_text())
    fs = load_fs()
    np.seterr(all="ignore")       # numpy with Apple's Accelerate warns spuriously in matmul (as fate_splits.py); outputs checked finite
    fail, worst, out = [], [0.0], {"CellTempo": {}, "round 2": {}}

    def check(where, a, b):
        d = abs(float(a) - float(b))
        worst[0] = max(worst[0], d)
        if not d <= TOL:
            fail.append(f"{where}: {a} vs {b}")

    def gate(row, d, m, g, ref):
        """The row's IG (estimate and interval) against its score file's entry."""
        t = row_test(g, fs.CTX[d]["weights"], fs.CTX[d]["n"])
        check(f"{row} day{d} {m}", t["estimate"], ref["estimate"])
        for a, b in zip(t["ci95"], ref["ci95"]):
            check(f"{row} day{d} {m} interval", a, b)
        out[row].setdefault(f"day{d}", {})[m] = t

    for d in (6, 4):
        ctx = fs.CTX[d]
        frac = np.asarray(ctz[f"test_t{d}"], dtype=np.float64)
        sm = (64.0 * frac + 0.5) / 67.0
        tb = ct_score["endpoints"][f"day{d}"]["rows"]["CellTempo"]["tb"][0]
        z = tb["a"] * np.log(sm) + np.asarray(tb["b"])[None, :]
        cal = np.exp(z - z.max(1, keepdims=True))
        cal /= cal.sum(1, keepdims=True)
        ref = ct_score["endpoints"][f"day{d}"]["rows"]["CellTempo"]
        for m, p in (("calibrated_ig", cal), ("uncalibrated_ig", sm)):
            gate("CellTempo", d, m, per_clone_ig(fs, ctx, p), ref[m])
    sc = json.loads(record_file(MAIN_RECORD, "out/score.json").read_text())
    for d in (6, 4):
        ctx = fs.CTX[d]
        Z = np.load(record_file(MAIN_RECORD, f"exports/weinreb-dist-day{d}.npz"))
        seeds = sorted({k.split("|")[1] for k in Z.files if k.startswith(R2 + "|") and k.endswith("|calibrated")})
        for m, kind in (("calibrated_ig", "calibrated"), ("uncalibrated_ig", "smoothed")):
            per = [per_clone_ig(fs, ctx, np.asarray(Z[f"{R2}|{s}|{kind}"], dtype=np.float64)) for s in seeds]
            gate("round 2", d, m, np.mean(per, 0), sc["endpoints"][f"day{d}"]["rows"][R2][m])
    vals = [v for row in out.values() for dd in row.values() for x in dd.values() for v in [x["estimate"], *x["ci95"]]]
    if not np.all(np.isfinite(vals)):
        fail.append("an information gain or interval is not finite")
    res = {"utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "inputs": {"celltempo_fate": {"copy": where(CT_NPZ), "sha256": CT_SHA,
                                         "cluster": "celltempo/out/fate/ct-sample-N-fate.npz (output of the CellTempo run)"},
                      "celltempo_score": f"{where(CT_SCORE)} at {CT_COMMIT}",
                      "round2": ", ".join(where(record_file(MAIN_RECORD, f"exports/weinreb-dist-day{d}.npz")) for d in (6, 4)),
                      "round2_score": where(record_file(MAIN_RECORD, "out/score.json"))},
           "gate": {"pass": not fail, "max_abs_diff": worst[0], "failures": fail[:20],
                    "rule": "the calibrated and uncalibrated IG of round 2 and of CellTempo equal their score files"},
           "information_gain": out}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "celltempo-check.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    if fail:
        raise SystemExit("gate failed:\n" + "\n".join(fail[:20]))
    print(f"gate pass (max diff {worst[0]:.1e}):")
    for row, days in out.items():
        for d, ms in days.items():
            for m, t in ms.items():
                print(f"  {row:9s} {d} {m:15s} {t['estimate']:+.3f} [{t['ci95'][0]:+.3f}, {t['ci95'][1]:+.3f}]")


if __name__ == "__main__":
    main()
