"""Figure 6 e (manuscript layout), data for v2: the information gain of Chreode (round 0) and Chreode (round 2) by clone
type, each with its own 95 % clone-bootstrap interval, and the paired gain (round 2 minus round 0) with its interval.

Step of the figure replay (figures/README.md).
Fig. 6: writes the data tables that the panel scripts draw.
"""
import csv
import json
import os

import numpy as np

R = os.environ["CW_FIG_ROOT"]; OUT = f"{R}/data/fig5R"
V = json.load(open(os.path.join(os.environ["CW_REPO"], "values.json")))
N_BOOT, BOOT_SEED = 2000, 20260924                      # explore/pass4/b4_gain.py
GATES = []


def gate(item, got, want, tol=None):
    ok = (abs(got - want) <= tol) if tol is not None else (got == want)
    GATES.append((item, got, want, ok)); print(("ok   " if ok else "FAIL ") + f"{item}: {got} (want {want})")
    return ok


def bootstrap_weights(n_clones, n_boot=N_BOOT, seed=BOOT_SEED):   # copied from explore/pass4/b4_gain.py
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_clones, size=(n_boot, n_clones))
    weights = np.zeros((n_boot, n_clones), dtype=np.float64)
    np.add.at(weights, (np.repeat(np.arange(n_boot), n_clones), draws.ravel()), 1.0)
    return weights


def interval(values, weights):
    boot = weights @ np.asarray(values, dtype=np.float64) / len(values)
    return [float(x) for x in np.quantile(boot, [0.025, 0.975])]


B = json.load(open(f"{R}/explore/pass4/tables/B_gain_groups.json"))
gate("pass-4 gates", B["gates"]["pass"], True)
gate("bootstrap as recorded", (B["bootstrap"]["n_boot"], B["bootstrap"]["seed"]), (N_BOOT, BOOT_SEED))
with open(f"{R}/explore/pass4/tables/B_per_clone.csv") as f:
    C = list(csv.DictReader(f))
gate("230 clone units", len(C), 230)
ST = [("Mo only", "mono_only"), ("neither", "neither"), ("Neu only", "neu_only"), ("both Neu and Mo", "both")]
rows, tot = [], np.zeros(3)
for k, nm in ST:
    x = B["B_by_stratum"][k]
    m = sorted((c for c in C if c["stratum"] == k), key=lambda c: int(c["clone_unit_day6"]))
    r0 = np.array([float(c["ig_round0"]) for c in m]); r2 = np.array([float(c["ig_round2"]) for c in m]); g = np.array([float(c["gain"]) for c in m])
    w = bootstrap_weights(len(m))
    gate(f"{nm}: clones", len(m), x["n_clones"])
    gate(f"{nm}: mean of round 0 = recorded", float(r0.mean()), x["ig_round0"], tol=1e-6)
    gate(f"{nm}: mean of round 2 = recorded", float(r2.mean()), x["ig_round2"], tol=1e-6)
    gate(f"{nm}: gain = round 2 minus round 0", x["ig_round2"] - x["ig_round0"], x["gain"], tol=1e-9)
    ci = interval(g, w)
    gate(f"{nm}: the gain's interval recomputed = recorded (lower)", ci[0], x["ci95"][0], tol=1e-6)
    gate(f"{nm}: the gain's interval recomputed = recorded (upper)", ci[1], x["ci95"][1], tol=1e-6)
    c0, c2 = interval(r0, w), interval(r2, w)
    rows.append((nm, x["n_clones"], x["ig_round0"], c0[0], c0[1], x["ig_round2"], c2[0], c2[1], x["gain"], x["ci95"][0], x["ci95"][1]))
    tot += x["n_clones"] * np.array([x["ig_round0"], x["ig_round2"], x["gain"]])
tot /= 230
T1 = V["table1"]["rows"]
gate("the four types add up to round 0 of values.json", float(tot[0]), T1["L-e"]["ig"]["value"], tol=1e-6)
gate("the four types add up to round 2 of values.json", float(tot[1]), T1["D1-r2"]["ig"]["value"], tol=1e-6)
gate("the four types add up to the overall gain of values.json", float(tot[2]), V["fate_contrasts"]["calibrated_ig"]["round2_minus_round0"]["value"], tol=1e-6)
gate("gains (3 decimals)", [round(r[8], 3) for r in rows], [0.25, 0.193, 0.069, -0.022])
assert all(g[3] for g in GATES), "gates"
os.makedirs(OUT, exist_ok=True)
p = f"{OUT}/e_levels.csv"; assert not os.path.exists(p), f"{p} exists; never overwrite"
with open(p, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["stratum", "n_clones", "ig0", "ig0_lo", "ig0_hi", "ig2", "ig2_lo", "ig2_hi", "gain", "gain_lo", "gain_hi"]); w.writerows(rows)
with open(f"{OUT}/e_levels_export_gates.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["item", "got", "want", "pass"]); w.writerows(GATES)
print(f"{sum(g[3] for g in GATES)} of {len(GATES)} gates pass")
for r in rows:
    print(f"{r[0]:10s} n {r[1]:3d}  round 0 {r[2]:+.3f} [{r[3]:+.3f}, {r[4]:+.3f}]  round 2 {r[5]:+.3f} [{r[6]:+.3f}, {r[7]:+.3f}]  gain {r[8]:+.3f} [{r[9]:+.3f}, {r[10]:+.3f}]")
