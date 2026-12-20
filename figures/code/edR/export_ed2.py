"""Step of the figure replay (figures/README.md).
Extended Data Fig. 3: writes the data tables that the panel scripts draw.
"""
import csv, json, os
import numpy as np
from scipy import stats

R = os.environ["CW_FIG_ROOT"]; O = f"{R}/data/edR"
V = json.load(open(os.path.join(os.environ["CW_REPO"], "values.json")))
SYS = ["weinreb", "veres", "zesta"]; NAME = {"weinreb": "LARRY", "veres": "Veres", "zesta": "ZESTA"}
CH = []; OUT = {}
def gate(item, ok, note=""):
    CH.append((item, bool(ok), note)); print(("ok   " if ok else "FAIL ") + item + (f"  ({note})" if note else ""))
def close(a, b, tol=1e-9): return bool(np.all(np.abs(np.asarray(a, float) - np.asarray(b, float)) <= tol))

# Fig. 2's own export (the seeds Fig. 2a draws)
A2 = {}
for r in csv.DictReader(open(f"{R}/data/fig2R/a.csv")): A2.setdefault((r["system"], r["row"]), []).append(float(r["value"]))
F2 = {r["system"]: r for r in csv.DictReader(open(f"{R}/data/fig2R/a_fold.csv"))}
LH = V["long_horizon"]
gate("Fig. 2a printed folds 16.9, 22.1, 16.3 (data/fig2R/a_fold.csv)", [f"{float(F2[NAME[s]]['fold']):.1f}" for s in SYS] == ["16.9", "22.1", "16.3"])
for s in SYS:
    for r in ["pretrained", "scratch", "pisde", "prescient", "wfrmfm", "otmfm", "otcfm"]:
        gate(f"Fig. 2a {NAME[s]} {r}: seeds = long_horizon.methods per_seed", close(A2[(NAME[s], r)], LH["methods"][r][s]["per_seed"], 1e-12))
    gate(f"Fig. 2a {NAME[s]} small: seeds = capacity_control small energy per_seed",
         close(A2[(NAME[s], "small")], V["capacity_control"]["benches"][s]["small"]["energy"]["per_seed"], 1e-12))

# ---- a: secondary scores ----------------------------------------------------------------------------------------------------------------
A_ROWS = ["pretrained", "scratch", "small", "pisde", "prescient", "wfrmfm", "otmfm", "otcfm", "real"]
MEAS = [("mmd", "methods_mmd"), ("w2", "methods_w2"), ("variance_ratio", "methods_variance_ratio")]
rows = []
for s in SYS:
    for m, key in MEAS:
        ref = LH[key]["real"][s]
        gate(f"a {NAME[s]} {m} training cells: mean of seeds = record", close(np.mean(ref["per_seed"]), ref["value"]))
        for r in A_ROWS:
            rec = V["capacity_control"]["benches"][s]["small"][m] if r == "small" else LH[key][r][s]
            assert len(rec["per_seed"]) == 3
            gate(f"a {NAME[s]} {m} {r}: mean of three seeds = record", close(np.mean(rec["per_seed"]), rec["value"]))
            rows.append({"system": NAME[s], "row": r, "measure": m, "value": rec["value"], "ratio": rec["value"] / ref["value"]})
OUT["a"] = rows
ga = {(x["system"], x["row"], x["measure"]): x["value"] for x in rows}
# facts_neutral [D5]: W2 and variance ratio, three decimals
gate("a W2 pretrained 5.045 / 7.852 / 8.519 ([D5])", [round(ga[(NAME[s], "pretrained", "w2")], 3) for s in SYS] == [5.045, 7.852, 8.519])
gate("a W2 PI-SDE 4.610 / 6.983 / 7.695 ([D5])", [round(ga[(NAME[s], "pisde", "w2")], 3) for s in SYS] == [4.610, 6.983, 7.695])
gate("a W2 training cells 4.346 / 7.018 / 8.086 ([D5])", [round(ga[(NAME[s], "real", "w2")], 3) for s in SYS] == [4.346, 7.018, 8.086])
gate("a variance ratio PI-SDE 0.893 / 0.671 / 0.447 ([D5])", [round(ga[(NAME[s], "pisde", "variance_ratio")], 3) for s in SYS] == [0.893, 0.671, 0.447])
gate("a variance ratio PRESCIENT 0.890 / 0.697 / 0.475 ([D5])", [round(ga[(NAME[s], "prescient", "variance_ratio")], 3) for s in SYS] == [0.890, 0.697, 0.475])
gate("a W2: PI-SDE and PRESCIENT below Chreode (pretrained) on every system",
     all(ga[(NAME[s], b, "w2")] < ga[(NAME[s], "pretrained", "w2")] for s in SYS for b in ["pisde", "prescient"]))
gate("a MMD²: every Chreode row below every own-loss baseline on every system",
     all(max(ga[(NAME[s], c, "mmd")] for c in ["pretrained", "scratch", "small"]) < min(ga[(NAME[s], b, "mmd")] for b in ["pisde", "prescient", "wfrmfm", "otmfm", "otcfm"]) for s in SYS))
rat = [x["ratio"] for x in rows]
gate("a ratios to the training cells positive (log colour)", min(rat) > 0, f"{min(rat):.3f}-{max(rat):.2f}")

# ---- b: scaling experiment --------------------------------------------------------------------------------------------------------------
C = V["contraction"]["benches"]; KEYS = ["0.5", "0.6", "0.7", "0.8", "0.9", "1.0", "1.1", "1.2", "1.5"]
gate("b scale key is c² (contraction.scale_key)", V["contraction"]["scale_key"].startswith("c^2"))
rows, cnt = [], []
for s in SYS:
    gate(f"b {NAME[s]}: nine scales 0.5-1.5", list(C[s]["scale"].keys()) == KEYS)
    for k in KEYS:
        for m in ["energy", "mmd", "w2"]: rows.append({"system": NAME[s], "scale": float(k), "measure": m, "value": C[s]["scale"][k][m]["value"]})
    vr1 = C[s]["scale"]["1.0"]["variance_ratio"]["value"]
    gate(f"b {NAME[s]}: variance ratio at c² = k is k times its value at 1 (1e-5)", all(abs(C[s]["scale"][k]["variance_ratio"]["value"] - float(k) * vr1) < 1e-5 for k in KEYS))
    n = list(C[s]["counts"].values()); cnt.append({"system": NAME[s], "n_min": min(n), "n_max": max(n)})
OUT["b"] = rows; OUT["b_counts"] = cnt
argmin = {(r_s, m): min(KEYS, key=lambda k: C[r_s]["scale"][k][m]["value"]) for r_s in SYS for m in ["energy", "mmd", "w2"]}
gate("b energy distance lowest at c² = 1 on all three systems ([V1])", all(argmin[(s, "energy")] == "1.0" for s in SYS))
gate("b MMD² lowest at c² = 1 on all three systems ([V1])", all(argmin[(s, "mmd")] == "1.0" for s in SYS))
gate("b 2-Wasserstein lowest at c² = 0.9, 0.6, 0.5 ([V1])", [argmin[(s, "w2")] for s in SYS] == ["0.9", "0.6", "0.5"])
gate("b cells per target time: 5,650; 713-1,238; 113-234", [(c["n_min"], c["n_max"]) for c in cnt] == [(5650, 5650), (713, 1238), (113, 234)])

# ---- c: Chreode (small) minus each row, paired over seeds ------------------------------------------------------------------------------
C_ROWS = ["pretrained", "scratch", "pisde", "prescient", "wfrmfm", "otmfm", "otcfm"]
tq = stats.t.ppf(0.975, 2)
rows = []
for s in SYS:
    sm = np.array(A2[(NAME[s], "small")]); CC = V["capacity_control"]["benches"][s]["readings"]
    rec_rows = {"scratch": CC["minus_control"]["energy"], LH["readings"][s]["best_baseline"]: CC["minus_best_baseline"]["energy"]}
    for r in C_ROWS:
        d = sm - np.array(A2[(NAME[s], r)]); m = d.mean(); h = tq * d.std(ddof=1) / np.sqrt(3)
        if r in rec_rows:
            rc = rec_rows[r]
            gate(f"c {NAME[s]} small − {r} = record (value, interval, seeds)", close([m, m - h, m + h, *d], [rc["value"], *rc["ci95"], *rc["per_seed"]], 1e-9))
        rows.append({"system": NAME[s], "row": r, "value": m, "lo": m - h, "hi": m + h, "s0": d[0], "s1": d[1], "s2": d[2]})
OUT["c"] = rows
gc = {(x["system"], x["row"]): x for x in rows}
BASE = ["pisde", "prescient", "wfrmfm", "otmfm", "otcfm"]
gate("c small's mean below every own-loss baseline on every system", all(gc[(NAME[s], r)]["value"] < 0 for s in SYS for r in BASE))
gate("c interval below 0 for 14 of these 15; ZESTA OT-CFM's interval includes 0 (its seeds spread)",
     [(NAME[s], r) for s in SYS for r in BASE if gc[(NAME[s], r)]["hi"] >= 0] == [("ZESTA", "otcfm")])
gate("c small − Chreode (pretrained), (from scratch): every interval includes 0 except Veres from scratch (+0.013, [0.005, 0.022])",
     [(NAME[s], r) for s in SYS for r in ["pretrained", "scratch"] if not (gc[(NAME[s], r)]["lo"] < 0 < gc[(NAME[s], r)]["hi"])] == [("Veres", "scratch")])
gate("c [T11] small − best baseline −0.044, −0.372, −0.613", [round(gc[(NAME[s], LH["readings"][s]["best_baseline"])]["value"], 3) for s in SYS] == [-0.044, -0.372, -0.613])

# ---- d: held-out time points ------------------------------------------------------------------------------------------------------------
H = V["heldout"]["folds"]
ROWMAP = {"PT-SL-s2xe+": "pretrained", "E-S-s2xe": "scratch", "pisde": "pisde", "prescient": "prescient", "prescient-lr0.0025": "prescient",
          "prescient-lr0.0025-rescue": "prescient", "wfrmfm": "wfrmfm", "otmfm": "otmfm", "otcfm": "otcfm",
          "replay_prev": "previous", "replay_next": "next", "ot_midpoint": "midpoint"}
gate("d 14 folds", len(H) == 14)
gate("d arm names: PT-SL-s2xe+ pretrained, E-S-s2xe from scratch", V["heldout"]["arm_names"] == {"PT-SL-s2xe+": "Chreode, pretrained", "E-S-s2xe": "Chreode, from scratch"})
last = {s: max(float(f["holdout_time"]) for f in H.values() if f["bench"] == s) for s in SYS}
rows, firsts = [], {}
for fk, f in H.items():
    s = f["bench"]; t = float(f["holdout_time"]); kind = "extrapolation" if t == last[s] else "interpolation"
    meth = {k: v for k, v in f["methods"].items() if k != "real_cells"}
    gate(f"d {fk}: every arm maps to one row", all(k in ROWMAP for k in meth) and len({ROWMAP[k] for k in meth}) == len(meth))
    for k, v in meth.items():
        gate(f"d {fk} {k}: mean of three seeds = record", len(v["energy"]["per_seed"]) == 3 and close(np.mean(v["energy"]["per_seed"]), v["energy"]["value"]))
    order = sorted(meth, key=lambda k: meth[k]["energy"]["value"])
    gate(f"d {fk}: ranks from the means = record's energy ranks", {k: i + 1 for i, k in enumerate(order)} == f["ranks"]["energy"])
    firsts[ROWMAP[order[0]]] = firsts.get(ROWMAP[order[0]], 0) + 1
    for k, v in meth.items():
        rows.append({"fold": fk, "system": NAME[s], "time": t, "source": float(f["source_time"]), "kind": kind, "row": ROWMAP[k],
                     "value": v["energy"]["value"], "rank": f["ranks"]["energy"][k]})
OUT["d"] = rows
gate("d 11 interpolation, 3 extrapolation folds ([D7])", sum(1 for r in rows if r["row"] == "pretrained" and r["kind"] == "interpolation") == 11)
gate("d rank 1: from scratch 6, pretrained 1, OT-MFM 2, WFR-MFM 1, PRESCIENT 1, references 3 ([D7])",
     firsts == {"scratch": 6, "pretrained": 1, "otmfm": 2, "wfrmfm": 1, "prescient": 1, "next": 1, "midpoint": 1, "previous": 1}, str(firsts))
gate("d values positive", min(r["value"] for r in rows) > 0)

# ---- write -----------------------------------------------------------------------------------------------------------------------------
assert all(c[1] for c in CH), "a gate failed; nothing written"
os.makedirs(O, exist_ok=True)
for k, rr in OUT.items():
    p = f"{O}/ed2_{k}.csv"; assert not os.path.exists(p), f"{p} exists; never overwrite"
    with open(p, "w", newline="") as f: w = csv.DictWriter(f, fieldnames=list(rr[0].keys())); w.writeheader(); w.writerows(rr)
p = f"{O}/ed2_checks.csv"; assert not os.path.exists(p), f"{p} exists; never overwrite"
with open(p, "w", newline="") as f: w = csv.writer(f); w.writerow(["item", "pass", "note"]); w.writerows(CH)
print(f"{sum(c[1] for c in CH)} of {len(CH)} gates pass; wrote {', '.join('ed2_' + k for k in OUT)}")
