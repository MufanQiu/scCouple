"""Step of the figure replay (figures/README.md).
Fig. 5: writes the data tables that the panel scripts draw.
Extended Data Fig. 8: writes the data tables that the panel scripts draw.
"""
import csv
import json
import os

import numpy as np
import pandas as pd

ROOT = os.environ["CW_FIG_ROOT"]; OUT = f"{ROOT}/data/fig5N_newchain"; D4 = f"{OUT}/fig4A"
V = json.load(open(os.path.join(os.environ["CW_REPO"], "values.json")))
S = json.load(open(f"{D4}/cfmain_score.json"))
os.makedirs(OUT, exist_ok=True)
GATES = []


def gate(item, got, want, tol=5e-4):
    ok = (abs(got - want) <= tol) if isinstance(want, (int, float)) and isinstance(got, (int, float)) else (got == want)
    GATES.append((item, got, want, ok)); assert ok, (item, got, want)


def write(name, rows, cols):
    p = f"{OUT}/{name}"
    assert not os.path.exists(p), f"{p} exists; never overwrite"
    with open(p, "w", newline="") as f:
        w = csv.writer(f); w.writerow(cols); w.writerows(rows)
    print("wrote", p, len(rows))


# ---- a ---------------------------------------------------------------------------------------------------------------------------------
T = V["two_by_two"]
A = [("Stochastic", "Population", T["branching|population"]["value"]), ("Stochastic", "Per-cell", T["branching|per-cell"]["value"]),
     ("Deterministic", "Population", T["deterministic|population"]["value"]), ("Deterministic", "Per-cell", T["deterministic|per-cell"]["value"])]
gate("a: round 0 = table1 L-e", A[0][2], V["table1"]["rows"]["L-e"]["ig"]["value"], 1e-9)
gate("a: round 1 = table1 D1-r1", A[1][2], V["table1"]["rows"]["D1-r1"]["ig"]["value"], 1e-9)
write("a.csv", [(g, o, f"{v:.6f}") for g, o, v in A], ["generator", "objective", "ig"])

# ---- b ---------------------------------------------------------------------------------------------------------------------------------
P = V["pretrained_start"]; rows = []
for day, tab in (("6", "table1"), ("4", "table1_day4")):
    for rnd, sk, pk in ((0, "L-e", "PT-r0"), (1, "D1-r1", "PT-r1"), (2, "D1-r2", "PT-r2")):
        s = V[tab]["rows"][sk]["ig"]; p = P[f"day{day}"]["rows"][pk]
        for chain, r in (("From scratch", s), ("Pretrained", p)):
            seeds = r.get("per_seed") or []
            lo, hi = (r["ci95"] if "ci95" in r else (r["lo"], r["hi"]))       # Table 1 rows carry lo/hi, pretrained rows ci95
            rows.append((day, chain, rnd, f"{r['value']:.6f}", f"{lo:.6f}", f"{hi:.6f}", ";".join(f"{x:.6f}" for x in seeds)))
write("b.csv", rows, ["day", "chain", "round", "ig", "lo", "hi", "seeds"])
dr = []
for day in ("6", "4"):
    for k, v in P[f"day{day}"]["differences"].items():
        c = v["calibrated_ig"]; dr.append((day, k, f"{c['value']:.6f}", f"{c['ci95'][0]:.6f}", f"{c['ci95'][1]:.6f}"))
d6 = {k: v["calibrated_ig"] for k, v in P["day6"]["differences"].items()}
gate("b: day 6 PT-r0 - L-e (+0.062)", round(d6["PT-r0 - L-e"]["value"], 3), 0.062)
gate("b: day 6 PT-r1 - D1-r1 (+0.005)", round(d6["PT-r1 - D1-r1-L3"]["value"], 3), 0.005)
gate("b: day 6 PT-r2 - D1-r2 (-0.002)", round(d6["PT-r2 - D1-r2-L3"]["value"], 3), -0.002)
gate("b: day 6 PT-r2 - PT-r0 (+0.080)", round(d6["PT-r2 - PT-r0"]["value"], 3), 0.080)
write("b_diffs.csv", dr, ["day", "contrast", "value", "lo", "hi"])

# ---- c ---------------------------------------------------------------------------------------------------------------------------------
NAMES = {"round 0 (population)": "Population objective", "permuted table": "Shuffled targets", "nearest-cell attachment": "Nearest-neighbour targets",
         "deterministic landscape": "Deterministic", "potential only (S = 0)": "No rotation term", "Sinkhorn objective": "Sinkhorn divergence",
         "no day-4 population": "No day 4", "reconstruction encoder": "Reconstruction encoder",
         "projection without cycle regression": "No cell-cycle regression"}
AB = V["ablation"]; R1 = AB[0]
gate("c: first ablation row is round 1 (table1 D1-r1)", (R1["name"], R1["ig"]["value"]),
     ("Self-coupling, round 1", V["table1"]["rows"]["D1-r1"]["ig"]["value"]))
gate("c: round 1's population energy distance = table1 D1-r1", R1["pop_ed"]["value"], V["table1"]["rows"]["D1-r1"]["pop_ed"]["value"], 1e-9)
f6 = lambda x: "" if x is None else f"{x:.6f}"
crow = [("Round 1", f6(R1["ig"]["value"]), "", "", "", f6(R1["pop_ed"]["value"]), "", "", "", f6(R1["ig_day4"]["value"]), "", "", "")]
for r in AB[1:]:
    d = r["delta"]; e = r.get("pop_ed_minus_round1"); d4 = r["delta_day4"]; ed = (r.get("pop_ed") or {}).get("value")
    gate(f"c: {r['name']}: ig - round 1 = paired difference", r["ig"]["value"] - R1["ig"]["value"], d["value"], 1e-6)
    gate(f"c: {r['name']}: day-4 ig - round 1 = paired difference", r["ig_day4"]["value"] - R1["ig_day4"]["value"], d4["value"], 1e-6)
    if e is not None:
        gate(f"c: {r['name']}: energy distance - round 1 = paired difference", ed - R1["pop_ed"]["value"], e["value"], 1e-6)
    crow.append((NAMES[r["name"]], f6(r["ig"]["value"]), f"{d['value']:.6f}", f"{d['ci95'][0]:.6f}", f"{d['ci95'][1]:.6f}",
                 f6(ed), *(("", "", "") if e is None else (f"{e['value']:.6f}", f"{e['ci95'][0]:.6f}", f"{e['ci95'][1]:.6f}")),
                 f6(r["ig_day4"]["value"]), f"{d4['value']:.6f}", f"{d4['ci95'][0]:.6f}", f"{d4['ci95'][1]:.6f}"))
gate("c: round 1 and nine changes", len(crow), 10)
gate("c: shuffled targets -0.160", round(float(crow[2][2]), 3), -0.160)
gate("c: no cell-cycle regression -0.061", round(float(crow[-1][2]), 3), -0.061)
write("c.csv", crow, ["row", "ig", "d_ig", "d_ig_lo", "d_ig_hi", "ed", "d_ed", "d_ed_lo", "d_ed_hi", "ig4", "d_ig4", "d_ig4_lo", "d_ig4_hi"])

# ---- d ---------------------------------------------------------------------------------------------------------------------------------
E = np.load(f"{D4}/c_v2_export.npz"); M = np.load(f"{D4}/maps_day6.npz")
OWN = f"{D4}/owner_exports"
PTS = pd.read_csv(f"{OWN}/fig4e-s2xe_fig4e-points.csv"); PTS = PTS[PTS["example"] == "bipotent-rank1"]
ALL = pd.read_csv(f"{OWN}/fig3c-s2xe_fig3c-points-all.csv.gz"); ALL = ALL[ALL["example"] == "source-89"]
CLASSES = [str(c) for c in E["classes"]]; CELLTYPES = [str(c) for c in E["celltypes"]]
COLLAPSE = {"Undifferentiated": 0, "Neutrophil": 1, "Monocyte": 2, "Baso": 3, "Mast": 3, "Eos": 3, "Meg": 4, "Erythroid": 4, "Lymphoid": 5,
            "Ccr7_DC": 5, "pDC": 5}
grp = lambda c: {"Undifferentiated": "Undifferentiated", "Neutrophil": "Neutrophil", "Monocyte": "Monocyte"}.get(c, "Other")
GEN = ["round 0", "round 1", "deterministic landscape", "OT-CFM"]
reached = {g: int((M[f"count|{g}"] > 0).sum()) for g in GEN}
gate("d: cells reached", [reached[g] for g in GEN], [10588, 16878, 8816, 894])
write("d_bg.csv", [(f"{x:.3f}", f"{y:.3f}", *[int(M[f'count|{g}'][i]) for g in GEN]) for i, (x, y) in enumerate(M["spring"])],
      ["x", "y", "n_round0", "n_round1", "n_det", "n_otcfm"])
SP6, ROWS6 = E["day6_spring"], E["day6_rows"]; pos6 = {int(r): i for i, r in enumerate(ROWS6)}
top = []
rel = PTS[(PTS["layer"] == "relative") & (PTS["day"] == 6)]
for r, c in zip(rel["row"].astype(int), rel["coarse"]):
    x, y = SP6[pos6[r]]; top.append(("relatives", f"{x:.3f}", f"{y:.3f}", grp(c)))
for g in ("round 0", "round 1", "deterministic landscape"):
    for r, f in zip(E[f"rows|{g}"].astype(int), E[f"fine|{g}"]):
        x, y = SP6[pos6[r]]; top.append((g, f"{x:.3f}", f"{y:.3f}", grp(CLASSES[COLLAPSE[CELLTYPES[int(f)]]])))
ot = ALL[(ALL["method"] == "OT-CFM") & (ALL["day"] == 6)].sort_values("sample")
for r, c in zip(E["rows|OT-CFM"].astype(int), ot["coarse"]):
    x, y = SP6[pos6[r]]; top.append(("OT-CFM", f"{x:.3f}", f"{y:.3f}", grp(c)))
top.append(("progenitor", f"{E['source_spring'][0]:.3f}", f"{E['source_spring'][1]:.3f}", ""))
gate("d: 26 day-6 relatives", sum(1 for t in top if t[0] == "relatives"), 26)
gate("d: 64 samples per generator", [sum(1 for t in top if t[0] == g) for g in GEN], [64, 64, 64, 64])
EX = V["examples"]["fig4e_bipotent_rank1_day6"]["value"] if isinstance(V["examples"]["fig4e_bipotent_rank1_day6"], dict) and "value" in V["examples"]["fig4e_bipotent_rank1_day6"] else V["examples"]["fig4e_bipotent_rank1_day6"]
write("d_top.csv", top, ["set", "x", "y", "group"])
write("d_cls.csv", [(f"{x:.3f}", f"{y:.3f}", grp(CLASSES[int(c)])) for (x, y), c in zip(SP6, E["day6_coarse"])], ["x", "y", "group"])

# ---- e ---------------------------------------------------------------------------------------------------------------------------------
B = V["branching"]; erows = []
LAB = {"OT-CFM": "OT-CFM", "PI-SDE": "PI-SDE", "PRESCIENT": "PRESCIENT", "D1-r1-det": "Deterministic",
       "WOT": "WOT (default)", "L-e": "Chreode (round 0)", "D1-r1": "Chreode (round 1)", "D1-r2": "Chreode (round 2)"}
for k, lab in LAB.items():
    r = B["rows"][k]; d = r["d_single"]
    erows.append(("LARRY", lab, f"{r['single_fate_share_matched']['value']:.6f}", f"{d['value']:.6f}", f"{d['ci95'][0]:.6f}", f"{d['ci95'][1]:.6f}"))
erows.append(("LARRY", "Clones", f"{B['clones']['single_fate_share']['value']:.6f}", "", "", ""))
TY = V["toy"]; ex64 = TY["exact_share"]["value"]["64"]
TLAB = {"otcfm": "OT-CFM", "pisde": "PI-SDE", "prescient": "PRESCIENT", "chreode-r0": "Chreode (round 0)", "chreode-r1": "Chreode (round 1)",
        "chreode-r2": "Chreode (round 2)"}
for k, lab in TLAB.items():
    dlt = TY["rows"][k]["share64_minus_exact"]
    erows.append(("Toy", lab, f"{ex64 + dlt['value']:.6f}", f"{dlt['value']:.6f}", f"{dlt['ci95'][0]:.6f}" if dlt.get("ci95") else "",
                  f"{dlt['ci95'][1]:.6f}" if dlt.get("ci95") else ""))
erows.append(("Toy", "Ground truth", f"{ex64:.6f}", "", "", ""))
gate("e: LARRY clones 0.496", round(B["clones"]["single_fate_share"]["value"], 3), 0.496)
gate("e: toy OT-CFM share 1.000", round(ex64 + TY["rows"]["otcfm"]["share64_minus_exact"]["value"], 3), 1.000)
write("e.csv", erows, ["system", "row", "share", "d_ref", "d_lo", "d_hi"])

# ---- f ---------------------------------------------------------------------------------------------------------------------------------
EP = S["endpoints"]; frows = []
for day, tab in (("6", "table1"), ("4", "table1_day4")):
    for rnd, mk, tk, ck in ((1, "D1-r1", "T-D1-r1", "D1-r1-L3 - T-D1-r1"), (2, "D1-r2", "T-D1-r2-L3", "D1-r2-L3 - T-D1-r2-L3")):
        m = V[tab]["rows"][mk]["ig"]["value"]; t = EP[f"day{day}"]["rows"][tk]["calibrated_ig"]; c = EP[f"day{day}"]["comparisons"][ck]["calibrated_ig"]
        gate(f"f: day {day} round {rnd} model - targets = paired difference", m - t["estimate"], c["difference"], 2e-3)
        wot = V[tab]["rows"]["WOT"]["ig"]["value"]
        frows.append(("LARRY", day, rnd, f"{t['estimate']:.6f}", f"{m:.6f}", f"{c['difference']:.6f}", f"{c['ci95'][0]:.6f}", f"{c['ci95'][1]:.6f}", f"{wot:.6f}"))
C = V["celltag"]
for rnd, mk, ck in ((1, "D1-C", "D1-C - T-D1-C"), (2, "D1-C-r2", "D1-C-r2 - T-D1-C-r2")):
    m = C["rows"][mk]["ig"]["value"]; c = C["contrasts"][ck]; t = m - c["value"]
    frows.append(("CellTag-multi", "21", rnd, f"{t:.6f}", f"{m:.6f}", f"{c['value']:.6f}", f"{c['ci95'][0]:.6f}", f"{c['ci95'][1]:.6f}",
                  f"{C['rows']['WOT']['ig']['value']:.6f}"))
gate("f: CellTag-multi round-1 targets - WOT = +0.003", round(float(frows[4][3]) - C["rows"]["WOT"]["ig"]["value"], 3),
     round(C["contrasts"]["T-D1-C - WOT"]["value"], 3))
gate("f: LARRY day 6 round 1 model - targets -0.020", round(float(frows[0][5]), 3), -0.020)
gate("f: LARRY day 6 round 2 model - targets -0.007", round(float(frows[1][5]), 3), -0.007)
gate("f: LARRY day 4 round 1 model - targets -0.003", round(float(frows[2][5]), 3), -0.003)
gate("f: LARRY day 4 round 2 model - targets -0.017", round(float(frows[3][5]), 3), -0.017)
gate("f: CellTag-multi model - targets -0.033, -0.029 (lambda = 0.3)", [round(float(frows[4][5]), 3), round(float(frows[5][5]), 3)], [-0.033, -0.029])
write("f.csv", frows, ["system", "day", "round", "targets", "model", "diff", "lo", "hi", "wot"])
import hashlib  # noqa: E402
KIT = os.path.join(os.environ["CW_REPO"], "root/data/fig4A")
for f in ("c_v2_export.npz", "maps_day6.npz", "cfmain_score.json", "owner_exports/fig3c-s2xe_fig3c-points-all.csv.gz", "owner_exports/fig4e-s2xe_fig4e-points.csv"):
    m, k = (hashlib.md5(open(p, "rb").read()).hexdigest() for p in (f"{D4}/{f}", f"{KIT}/{f}"))
    gate(f"input copy md5 = kit root data/fig4A/{f} ({m})", m, k)
assert not os.path.exists(f"{OUT}/export_checks.csv"), "export_checks.csv exists; never overwrite"
with open(f"{OUT}/export_checks.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["item", "got", "want", "pass"]); w.writerows(GATES)
print(len(GATES), "gates pass")
