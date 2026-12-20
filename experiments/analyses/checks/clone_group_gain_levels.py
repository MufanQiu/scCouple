#!/usr/bin/env python3
"""Fig. 6e: round 0 and round 2 each with its own calibrated information gain at day 6 and 95 % clone-bootstrap interval,
in the four groups of test clones by their day-6 relatives (both Neu and Mo, Neu only, Mo only, neither), beside the
paired gain the main-chain record already holds.

    python -m experiments.analyses.checks.clone_group_gain_levels      # writes clone-group-levels.json into the checks output

The exploratory clone-group analysis (``experiments.analyses.explore.clone_group_information_gain``) writes each group's
two means and the gain's interval, not the two means' intervals. They are computed here with its code on the record's
exports: per scored day-6 source and seed IG = sum_c q_c (log p_c - log prior_c) (q = truth-weinreb.csv q_day6_*,
p = weinreb-dist-day6.npz <row>|<seed>|calibrated, prior = truth.json weinreb_prior.day6.prior_hat; rows L-e = round 0 and
D1-r2-L3 = round 2), seed mean, mean over the clone unit's sources (clone_unit_day6); groups from the clone's day-6
Neutrophil and Monocyte counts; within a group the clones in ascending clone-unit order, bootstrap_weights(n, 2,000
resamples, seed 20260924) as its group statistics, interval = 2.5 % and 97.5 % quantiles of the resampled means
(paired_clone_test on the level values, as its tercile levels).

Gates (all must pass before anything is written as passing):
  (a) each group's clone and source counts, two means, gain, gain interval, s.e. and p equal B_gain_groups.json within
      1e-9 (so the resamples are the record's);
  (b) the per-clone values and groups equal B_per_clone.csv (written with 8 decimals) within 1e-8;
  (c) the clone-unit means over all 230 clones equal values.json table1 round 0 and round 2 within 1e-6;
  (d) each group's round 2 minus round 0 equals its gain within 1e-12.
Beside the gates: the figure export of these levels (e_levels.csv, computed from the 8-decimal table) when that file is
present, maximum difference recorded.
"""
from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from math import erfc, sqrt
from pathlib import Path

import numpy as np

from experiments.analyses.fate_splits_common import MAIN_RECORD, record_file, where
from experiments.common import paths

REC = MAIN_RECORD
TAB = REC / "explore" / "pass4" / "tables"
VALUES = paths.data("figures", "values.json")
FIG_EXPORT = paths.data("figures", "root", "data", "fig5R", "e_levels.csv")   # optional
OUT = paths.work("checks")
FIG_NAMES = {"mono_only": "Mo only", "neither": "neither", "neu_only": "Neu only", "both": "both Neu and Mo"}
ROWS = {"round0": "L-e", "round2": "D1-r2-L3"}
STRATA = ("both Neu and Mo", "Neu only", "Mo only", "neither")
N_BOOT, BOOT_SEED = 2000, 20260924
TOL = 1e-9


def bootstrap_weights(n_clones, n_boot=N_BOOT, seed=BOOT_SEED):
    """bootstrap_weights of the clone-group analysis (a copy of the clone-level scorer's)."""
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_clones, size=(n_boot, n_clones))
    weights = np.zeros((n_boot, n_clones), dtype=np.float64)
    np.add.at(weights, (np.repeat(np.arange(n_boot), n_clones), draws.ravel()), 1.0)
    return weights


def normal_sf(x):
    return 0.5 * erfc(x / sqrt(2.0))


def clone_test(values, weights):
    """paired_clone_test of the clone-group analysis, with its one-sided p."""
    values = np.asarray(values, dtype=np.float64)
    est = float(values.mean())
    boot = weights @ values / values.shape[0]
    se = float(boot.std(ddof=1))
    lo, hi = (float(x) for x in np.quantile(boot, [0.025, 0.975]))
    p = min(1.0, 2.0 * normal_sf(abs(est) / se)) if se > 0 else (1.0 if est == 0 else 0.0)
    p1 = float(normal_sf(est / se)) if se > 0 else (0.0 if est > 0 else 1.0)
    return {"estimate": est, "ci95": [lo, hi], "se": se, "p_two_sided": p, "p_one_sided_greater": p1,
            "n_clones": int(values.shape[0])}


def per_clone(values, pos, n):
    return np.bincount(pos, weights=values, minlength=n) / np.bincount(pos, minlength=n)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    np.seterr(all="ignore")       # numpy with Apple's Accelerate warns spuriously in matmul (as fate_splits.py); outputs checked finite
    fail, worst = [], {"a": 0.0, "b": 0.0, "c": 0.0, "d": 0.0}

    def check(gate, where, a, b, tol):
        d = abs(float(a) - float(b))
        worst[gate] = max(worst[gate], d)
        if not d <= tol:
            fail.append(f"({gate}) {where}: {a} vs {b}")

    with open(record_file(REC, "exports/truth-weinreb.csv")) as f:
        tru = list(csv.DictReader(f))
    classes = [c[len("q_day6_"):] for c in tru[0] if c.startswith("q_day6_")]
    z = np.load(record_file(REC, "exports/weinreb-dist-day6.npz"))
    if [str(c) for c in z["classes"]] != classes:
        raise SystemExit("class order of the distribution export differs from the truth table")
    prior = np.asarray(json.loads(record_file(REC, "exports/truth.json").read_text())["weinreb_prior"]["day6"]
                       ["prior_hat"], dtype=np.float64)
    sc = np.array([r["scored_day6"] in ("1", "True", "true") for r in tru])
    d = [r for r, s in zip(tru, sc) if s]
    q = np.array([[float(r[f"q_day6_{c}"]) for c in classes] for r in d])
    pos = np.array([int(r["clone_unit_day6"]) for r in d])
    n = int(pos.max()) + 1
    if sorted(set(pos.tolist())) != list(range(n)):
        raise SystemExit("clone units are not 0..n-1")
    ig_p = {}                       # per scored source, seed mean (the clone-group analysis's ig)
    for key, row in ROWS.items():
        per = [(q * (np.log(np.asarray(z[f"{row}|{s}|calibrated"], dtype=np.float64)[sc]) - np.log(prior))).sum(1)
               for s in (0, 1, 2)]
        ig_p[key] = np.array(per).mean(0)
    ig = {k: per_clone(v, pos, n) for k, v in ig_p.items()}
    gain = per_clone(ig_p["round2"] - ig_p["round0"], pos, n)
    cnt = {c: np.array([float(r[f"count_day6_{c}"]) for r in d]) for c in ("Neutrophil", "Monocyte")}
    neu, mo = (per_clone(cnt[c], pos, n) for c in ("Neutrophil", "Monocyte"))
    for c, v in (("Neutrophil", neu), ("Monocyte", mo)):
        if np.any(v[pos] != cnt[c]):
            raise SystemExit(f"{c} counts differ within a clone unit")
    stratum = np.where((neu >= 1) & (mo >= 1), STRATA[0], np.where(neu >= 1, STRATA[1],
                                                                  np.where(mo >= 1, STRATA[2], STRATA[3])))
    n_src = np.bincount(pos, minlength=n)

    rec = json.loads((TAB / "B_gain_groups.json").read_text())
    if not rec["gates"]["pass"] or (rec["bootstrap"]["n_boot"], rec["bootstrap"]["seed"]) != (N_BOOT, BOOT_SEED):
        raise SystemExit("B_gain_groups.json: its gates do not pass or its bootstrap differs")
    groups = {}
    for st in STRATA:
        members = np.sort(np.flatnonzero(stratum == st))
        w = bootstrap_weights(len(members))
        lv = {k: clone_test(ig[k][members], w) for k in ROWS}
        g = clone_test(gain[members], w)
        r = rec["B_by_stratum"][st]
        if (len(members), int(n_src[members].sum())) != (r["n_clones"], r["n_progenitors"]):
            fail.append(f"(a) {st}: {len(members)} clones / {int(n_src[members].sum())} sources vs the record")
        check("a", f"{st} round 0 mean", lv["round0"]["estimate"], r["ig_round0"], TOL)
        check("a", f"{st} round 2 mean", lv["round2"]["estimate"], r["ig_round2"], TOL)
        check("a", f"{st} gain", g["estimate"], r["gain"], TOL)
        for a, b in zip(g["ci95"], r["ci95"]):
            check("a", f"{st} gain interval", a, b, TOL)
        check("a", f"{st} gain s.e.", g["se"], r["se"], TOL)
        check("a", f"{st} gain p two-sided", g["p_two_sided"], r["p_two_sided"], TOL)
        check("a", f"{st} gain p one-sided", g["p_one_sided_greater"], r["p_one_sided"], TOL)
        check("d", f"{st} round 2 minus round 0", lv["round2"]["estimate"] - lv["round0"]["estimate"], g["estimate"], 1e-12)
        groups[st] = {"n_clones": int(len(members)), "n_progenitors": int(n_src[members].sum()),
                      "round0": {k: v for k, v in lv["round0"].items() if k in ("estimate", "ci95", "se")},
                      "round2": {k: v for k, v in lv["round2"].items() if k in ("estimate", "ci95", "se")},
                      "gain": g}
    nums = [v for gr in groups.values() for k in ("round0", "round2", "gain")
            for v in (gr[k]["estimate"], gr[k]["se"], *gr[k]["ci95"])]
    if not np.all(np.isfinite(nums)):
        fail.append("a mean, interval or s.e. is not finite")
    with open(TAB / "B_per_clone.csv") as f:
        pc = list(csv.DictReader(f))
    if [int(r["clone_unit_day6"]) for r in pc] != list(range(n)):
        fail.append("(b) B_per_clone.csv rows are not the clone units in order")
    else:
        for i, r in enumerate(pc):
            if r["stratum"] != stratum[i]:
                fail.append(f"(b) clone unit {i}: group {stratum[i]} vs {r['stratum']}")
            for col, mine in (("ig_round0", ig["round0"][i]), ("ig_round2", ig["round2"][i]), ("gain", gain[i])):
                check("b", f"clone unit {i} {col}", mine, float(r[col]), 1e-8)
    vals = json.loads(VALUES.read_text())["table1"]["rows"]
    check("c", "all clones round 0", ig["round0"].mean(), vals["L-e"]["ig"]["value"], 1e-6)
    check("c", "all clones round 2", ig["round2"].mean(), vals["D1-r2"]["ig"]["value"], 1e-6)
    beside = None
    if FIG_EXPORT.exists():
        with open(FIG_EXPORT) as f:
            fe = list(csv.DictReader(f))
        diffs = []
        for r in fe:
            gr = groups[FIG_NAMES[r["stratum"]]]
            for col, mine in (("ig0", gr["round0"]["estimate"]), ("ig0_lo", gr["round0"]["ci95"][0]),
                              ("ig0_hi", gr["round0"]["ci95"][1]), ("ig2", gr["round2"]["estimate"]),
                              ("ig2_lo", gr["round2"]["ci95"][0]), ("ig2_hi", gr["round2"]["ci95"][1]),
                              ("gain", gr["gain"]["estimate"]), ("gain_lo", gr["gain"]["ci95"][0]),
                              ("gain_hi", gr["gain"]["ci95"][1])):
                diffs.append(abs(mine - float(r[col])))
        beside = {"file": "figure export of Fig. 6e levels, e_levels.csv",
                  "sha256": sha(FIG_EXPORT), "rows": len(fe), "max_abs_diff": max(diffs),
                  "note": "its level intervals come from B_per_clone.csv's 8-decimal values"}
    out = {"utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "inputs": {"exports": [where(record_file(REC, f"exports/{n}"))
                                  for n in ("truth-weinreb.csv", "truth.json", "weinreb-dist-day6.npz")],
                      "record_tables": [where(TAB / n) for n in ("B_gain_groups.json", "B_per_clone.csv")],
                      "sha256": {p.name: sha(p) for p in (record_file(REC, "exports/weinreb-dist-day6.npz"),
                                                          record_file(REC, "exports/truth-weinreb.csv"),
                                                          TAB / "B_gain_groups.json", TAB / "B_per_clone.csv")},
                      "code": "experiments/analyses/explore/clone_group_information_gain.py (IG, groups, bootstrap)"},
           "bootstrap": {"n_boot": N_BOOT, "seed": BOOT_SEED, "unit": "clone, resampled within each group"},
           "gate": {"pass": not fail, "max_abs_diff": worst, "failures": fail[:20],
                    "rule": "(a) groups equal B_gain_groups.json; (b) per-clone values equal B_per_clone.csv; "
                            "(c) all clones equal values.json table1; (d) round 2 minus round 0 equals the gain"},
           "figures_export_beside": beside, "n_clone_units": n, "n_progenitors": int(len(d)), "groups": groups}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "clone-group-levels.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    if fail:
        raise SystemExit("gate failed:\n" + "\n".join(fail[:20]))
    print(f"gate pass (max diff {', '.join(f'{k} {v:.1e}' for k, v in worst.items())})"
          + (f"; figure export max diff {beside['max_abs_diff']:.1e}" if beside else "; figure export not present"))
    for st, gr in groups.items():
        r0, r2, g = gr["round0"], gr["round2"], gr["gain"]
        print(f"  {st:16s} {gr['n_clones']:3d} clones  round 0 {r0['estimate']:+.3f} [{r0['ci95'][0]:+.3f}, {r0['ci95'][1]:+.3f}]"
              f"  round 2 {r2['estimate']:+.3f} [{r2['ci95'][0]:+.3f}, {r2['ci95'][1]:+.3f}]"
              f"  gain {g['estimate']:+.3f} [{g['ci95'][0]:+.3f}, {g['ci95'][1]:+.3f}]")


if __name__ == "__main__":
    main()
