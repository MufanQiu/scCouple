"""Extended Data Fig. 5 (toy double well) data. Reads values.json (read only) `toy` and the
local copy of the toy-v1 record (data/toy-v1/per_start.npz, inputs.npz, exact.npz). Writes data/edR/ed5_rows.csv (one row per method:
population energy distance to the ground-truth populations, mean over t = 1, 2, 4, mean and s.d. over seeds; information gain explained,
the calibrated information gain as a percentage of the ground truth's 0.200 nats, seed mean; share of start cells whose 64 samples all
fall in one fate, seed mean, %), data/edR/ed5_scatter.csv (per test start: ground-truth fate probability and seed-0 predicted fate
probability of every method) and data/edR/ed5_inputs.csv (training snapshots and test starts). Gates against the numbers Fig. 3b and
Fig. 4e printed. Asserts every section before writing; never overwrites.

Step of the figure replay (figures/README.md).
Fig. 3: writes the data tables that the panel scripts draw.
Extended Data Fig. 5: writes the data tables that the panel scripts draw.
"""
import csv, json, os
import numpy as np
R = os.environ["CW_FIG_ROOT"]; O = f"{R}/data/edR"; os.makedirs(O, exist_ok=True)
V = json.load(open(os.path.join(os.environ["CW_REPO"], "values.json")))["toy"]
D = np.load(f"{R}/data/toy-v1/per_start.npz"); I = np.load(f"{R}/data/toy-v1/inputs.npz"); E = np.load(f"{R}/data/toy-v1/exact.npz")
ROWS = [("exact", "Ground truth"), ("perm:exact", "Shuffled"), ("otcfm", "OT-CFM"), ("prescient", "PRESCIENT"), ("pisde", "PI-SDE"),
        ("scdiffeq", "scDiffEq"), ("tigon", "TIGON"), ("mioflow", "MIOFlow"),
        ("wot", "WOT"), ("chreode-r0", "Chreode (round 0)"), ("chreode-r1", "Chreode (round 1)"),
        ("chreode-r2", "Chreode (round 2)"), ("prior", "Population composition")]
CH = []
def gate(item, ok): CH.append((item, bool(ok))); print(("ok   " if ok else "FAIL ") + item)
rows = []
for key, name in ROWS:
    r = V["rows"][key]; pop = r.get("population", {}).get("value") if isinstance(r.get("population"), dict) else None
    seeds = sorted({k.split("__")[1] for k in D.files if k.startswith(key + "__")})
    sh64 = [float(np.mean(D[f"{key}__{s}__share64"])) for s in seeds]
    row = {"key": key, "name": name, "n_seeds": len(seeds),
           "ed_mean": pop["mean_over_t"]["mean"] if pop else "", "ed_sd": pop["mean_over_t"]["sd"] if pop else "",
           "ig_expl_pct": 100 * r["ig_cal_share_of_ceiling"]["value"], "share64_pct": 100 * float(np.mean(sh64)),
           "share64_pct_values": 100 * (r["share64_minus_exact"]["value"] + V["exact_share"]["value"]["64"])}
    gate(f"{key}: share of single-fate starts from the per-start file = values.json (0.1 points)", abs(row["share64_pct"] - row["share64_pct_values"]) < 0.1)
    rows.append(row)
by = {r["key"]: r for r in rows}
def pct(k): return round(by[k]["ig_expl_pct"], 1)
gate("Fig. 3b printed: ground truth 99.1 %, shuffled -0.8 %, OT-CFM 69.9 %, PRESCIENT 86.9 %", [pct("exact"), pct("perm:exact"), pct("otcfm"), pct("prescient")] == [99.1, -0.8, 69.9, 86.9])
gate("Fig. 3b printed: energy distance ground truth -0.0006, OT-CFM 0.0068, PRESCIENT 0.1346",
     [round(by[k]["ed_mean"], 4) for k in ("exact", "otcfm", "prescient")] == [-0.0006, 0.0068, 0.1346])
gate("Fig. 4e (moved here) single-fate shares: OT-CFM 100, PI-SDE 84, PRESCIENT 0, Chreode 12/27/43, ground truth 2 %",
     [round(by[k]["share64_pct"]) for k in ("otcfm", "pisde", "prescient", "chreode-r0", "chreode-r1", "chreode-r2", "exact")] == [100, 84, 0, 12, 27, 43, 2])
gate("1,000 test starts, ground-truth probability equal in per_start and exact files", len(D["p_test"]) == 1000 and np.allclose(D["p_test"], E["p_test"]))
gate("WOT and the population composition generate no cells (no energy distance)", by["wot"]["ed_mean"] == "" and by["prior"]["ed_mean"] == "")
assert all(ok for _, ok in CH), "a gate failed; nothing written"
for f in ("ed5_rows.csv", "ed5_scatter.csv", "ed5_inputs.csv"): assert not os.path.exists(f"{O}/{f}"), f"{f} exists; never overwrite"
with open(f"{O}/ed5_rows.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
keys = [k for k, _ in ROWS if k != "prior"]
with open(f"{O}/ed5_scatter.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["start", "p_exact"] + keys)
    for i in range(1000): w.writerow([i, f"{D['p_test'][i]:.6f}"] + [f"{D[k + '__s0__p_hat'][i]:.6f}" for k in keys])
with open(f"{O}/ed5_inputs.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["set", "t", "x", "y", "p_exact"])
    for t in ("t0", "t1", "t2", "t4"):
        for x, y in I[f"train_{t}"]: w.writerow(["train", t[1:], f"{x:.5f}", f"{y:.5f}", ""])
    for (x, y), p in zip(I["test_starts"], E["p_test"]): w.writerow(["test_start", "0", f"{x:.5f}", f"{y:.5f}", f"{p:.6f}"])
with open(f"{O}/ed5_checks.csv", "w", newline="") as f: w = csv.writer(f); w.writerow(["item", "pass"]); w.writerows(CH)
print(f"{len(CH)} gates pass; rows {len(rows)}; times {list(I['times'])}")
