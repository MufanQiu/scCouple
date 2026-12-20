"""Figure 2 data export.

Reads values.json (read only) and the zebrafish section files of order A. Writes data/fig2R/*.csv and
asserts every number the panels print against its source. Never overwrites.

Step of the figure replay (figures/README.md).
Fig. 2: writes the data tables that the panel scripts draw.
Extended Data Fig. 2: writes the data tables that the panel scripts draw.
Extended Data Fig. 3: writes the data tables that the panel scripts draw.
Extended Data Fig. 4: writes the data tables that the panel scripts draw.
"""
import csv
import json
import os

import numpy as np

R = os.environ["CW_FIG_ROOT"]; OUT = f"{R}/data/fig2R"
V = json.load(open(os.path.join(os.environ["CW_REPO"], "values.json")))
SYS = ["weinreb", "veres", "zesta"]; NAME = {"weinreb": "LARRY", "veres": "Veres", "zesta": "ZESTA"}
GATES = []


def gate(item, got, want, tol=None):
    ok = (abs(got - want) <= tol) if tol is not None else (got == want)
    GATES.append((item, got, want, ok)); print(("ok   " if ok else "FAIL ") + f"{item}: {got} (want {want})")
    return ok


def write(name, header, rows):
    p = f"{OUT}/{name}"; assert not os.path.exists(p), f"{p} exists; never overwrite"
    with open(p, "w", newline="") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)


os.makedirs(OUT, exist_ok=True)
LH = V["long_horizon"]; M = LH["methods"]
# ---- a ---------------------------------------------------------------------------------------------------------------------------------
ROWS = ["pretrained", "scratch", "small", "pisde", "prescient", "wfrmfm", "otmfm", "otcfm"]
OWN = ["pisde", "prescient", "wfrmfm", "otmfm", "otcfm"]
a_rows, a_mean = [], {}
for s in SYS:
    for r in ROWS:
        if r == "small":
            rec = V["capacity_control"]["benches"][s]["small"]["energy"]; seeds = rec["per_seed"]; want = rec["value"]
        else:
            seeds = M[r][s]["per_seed"]; want = M[r][s]["value"]
        assert len(seeds) == 3
        gate(f"a {NAME[s]} {r}: mean of seeds = record", round(float(np.mean(seeds)), 12), round(want, 12), tol=1e-9)
        a_mean[(s, r)] = float(np.mean(seeds))
        a_rows += [(NAME[s], r, k, v) for k, v in enumerate(seeds)]
write("a.csv", ["system", "row", "seed", "value"], a_rows)
fold_rows = []
for s, want_best, want_fold in [("weinreb", "pisde", 16.9), ("veres", "prescient", 22.1), ("zesta", "prescient", 16.3)]:
    best = min(OWN, key=lambda r: a_mean[(s, r)])
    gate(f"a {NAME[s]} best own-loss baseline = readings.best_baseline", best, LH["readings"][s]["best_baseline"])
    gate(f"a {NAME[s]} best own-loss baseline", best, want_best)
    fold = a_mean[(s, best)] / a_mean[(s, "pretrained")]
    gate(f"a {NAME[s]} fold = readings.best_over_pretrained", round(fold, 6), round(LH["readings"][s]["best_over_pretrained"]["value"], 6), tol=1e-6)
    gate(f"a {NAME[s]} printed fold", round(fold, 1), want_fold)
    fold_rows.append((NAME[s], best, a_mean[(s, best)], a_mean[(s, "pretrained")], fold))
write("a_fold.csv", ["system", "best", "best_mean", "pretrained_mean", "fold"], fold_rows)
ref_rows = []
for s, cp, nm in [("weinreb", 1.458, 3.481), ("veres", 0.563, 2.547), ("zesta", 5.366, 14.593)]:
    rc = LH["references"][s]
    gate(f"a {NAME[s]} previous / first time point", (round(rc["copy-previous"]["value"], 3), round(rc["no-movement"]["value"], 3)), (cp, nm))
    ref_rows += [(NAME[s], "previous", rc["copy-previous"]["value"]), (NAME[s], "first", rc["no-movement"]["value"])]
write("a_refs.csv", ["system", "ref", "value"], ref_rows)
gate("a every Chreode row below every own-loss baseline on every system",
     all(max(a_mean[(s, r)] for r in ["pretrained", "scratch", "small"]) < min(a_mean[(s, r)] for r in OWN) for s in SYS), True)
gate("a every value positive (log axis)", all(v > 0 for *_, v in a_rows), True)
# ---- c ---------------------------------------------------------------------------------------------------------------------------------
FT = V["finetune"]; BUD = FT["data"]["budgets"]; gate("c budgets", BUD, [250, 500, 1000, 2000])
c_rows, c_pair = [], []
for s in SYS:
    for arm in ["pretrained", "scratch"]:
        for i, b in enumerate(BUD):
            rec = FT["data"]["benches"][s][arm][i]["mean"]; seeds = rec["per_seed"]
            gate(f"c {NAME[s]} {arm} {b}: mean of seeds = record", round(float(np.mean(seeds)), 12), round(rec["value"], 12), tol=1e-9)
            c_rows += [(NAME[s], b, arm, k, v) for k, v in enumerate(seeds)]
    for i, b in enumerate(BUD):
        p = FT["paired"]["s2xe"]["energy_distance"][s][str(b)]
        sc = FT["data"]["benches"][s]["scratch"][i]["mean"]["value"]; pt = FT["data"]["benches"][s]["pretrained"][i]["mean"]["value"]
        gate(f"c {NAME[s]} {b}: paired value = pretrained mean minus scratch mean", round(p["value"], 9), round(pt - sc, 9), tol=1e-9)
        c_pair.append((NAME[s], b, p["value"], p["ci95"][0], p["ci95"][1], sc / pt))
fold250 = [round(r[5], 1) for r in c_pair if r[1] == 250]
gate("c printed folds at 250 steps (from scratch over pretrained)", fold250, [2.6, 2.8, 7.1])
write("c.csv", ["system", "steps", "arm", "seed", "value"], c_rows)
write("c_paired.csv", ["system", "steps", "value", "lo", "hi", "ratio"], c_pair)
# ---- d ---------------------------------------------------------------------------------------------------------------------------------
F = V["frozen"]; FD = V["frozen_detail"]["benches"]
d_rows, d_diff = [], []
for s in SYS:
    best = F[s]["best_baseline"]["value"]
    gate(f"d {NAME[s]} best baseline = a's best own-loss mean", round(best, 9), round(a_mean[(s, F[s]['best_baseline']['arm'])], 9), tol=1e-9)
    for arm, key in [("pretrained", "PT-SL-s2xe+"), ("random", "R")]:
        rec = FD[s]["per_seed"][key]["energy"]; seeds = rec["per_seed"]
        want = F[s]["frozen_pretrained" if arm == "pretrained" else "frozen_random"]["value"]
        gate(f"d {NAME[s]} {arm}: mean of seeds = frozen record", round(float(np.mean(seeds)), 9), round(want, 9), tol=1e-9)
        d_rows += [(NAME[s], arm, k, v, best, v / best) for k, v in enumerate(seeds)]
    for c in ["frozen_minus_best_baseline", "frozen_minus_random"]:
        d_diff.append((NAME[s], c, F[s][c]["value"], F[s][c]["ci95"][0], F[s][c]["ci95"][1]))
rat = {(r[0], r[1]): [] for r in d_rows}
for r in d_rows: rat[(r[0], r[1])].append(r[3])
gate("d ratio of means to best baseline, pretrained (2 decimals)",
     [round(np.mean(rat[(NAME[s], "pretrained")]) / F[s]["best_baseline"]["value"], 2) for s in SYS], [1.13, 0.44, 0.63])
gate("d ratio of means to best baseline, randomly initialized (2 decimals)",
     [round(np.mean(rat[(NAME[s], "random")]) / F[s]["best_baseline"]["value"], 2) for s in SYS], [4.47, 2.1, 3.81])
gate("d random over pretrained (1 decimal)", [round(np.mean(rat[(NAME[s], "random")]) / np.mean(rat[(NAME[s], "pretrained")]), 1) for s in SYS], [4.0, 4.8, 6.0])
write("d.csv", ["system", "arm", "seed", "value", "best", "ratio"], d_rows)
write("d_diff.csv", ["system", "contrast", "value", "lo", "hi"], d_diff)
# ---- b ---------------------------------------------------------------------------------------------------------------------------------
C = np.load(f"{R}/data/fig2A/b_cut24.npz"); G = json.load(open(f"{R}/explore/fig2b/b_cut24.json"))
gate("b the scorer's cut reproduced (job 312777)", G["pass"], True)
XY = C["xy24"]; N = len(XY); gate("b observed 24-hpf bins", N, 5271)
write("b_bg.csv", ["x", "y"], [(float(x), float(y)) for x, y in XY])
MAPS = [("test", None), ("pretrained", "PT-SL-s2xe+"), ("pisde", "pisde"), ("prescient", "prescient")]
pts = []
for m, k in MAPS:
    cnt = np.bincount(C["observed_pos"], minlength=N) if k is None else C[f"count|{k}"]
    hit = np.nonzero(cnt > 0)[0]
    want = G["placement"]["observed"] if k is None else G["placement"][k]
    gate(f"b {m}: predictions, bins reached", (int(cnt.sum()), int(len(hit))), (234, want["distinct_bins"]))
    if k is not None: gate(f"b {m}: most predictions on one bin", int(cnt.max()), want["max_per_bin"])
    pts += [(m, float(XY[i, 0]), float(XY[i, 1]), int(cnt[i])) for i in hit]
write("b_pts.csv", ["map", "x", "y", "count"], pts)
gate("b bins reached: 234, 215, 106, 96", [sum(1 for p in pts if p[0] == m) for m, _ in MAPS], [234, 215, 106, 96])
with open(f"{OUT}/export_gates.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["item", "got", "want", "pass"]); w.writerows(GATES)
print(f"{sum(g[3] for g in GATES)} of {len(GATES)} gates pass")
assert all(g[3] for g in GATES)
