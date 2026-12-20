"""Reads values.json (read only), data/fig5A/A_landscape.npz (deep-look pass 3: the learned potential U of the drawn cells) with its summary
explore/pass3/tables/A_landscape_summary.json, and explore/pass4/tables/B_gain_groups.json (deep-look pass 4: gain by clone type; its
gates reproduce the overall gain to 1e-9). Writes data/fig5R/*.csv and asserts every number the panels print. Never overwrites.

  a.csv      x, y, day, U, cls         SPRING position, day, U(round 2, eps 0, 4 days) minus its median over the drawn cells (a potential is
                                        defined up to a constant; the pass-3 summary reports U so centred), coarse class name
  b.csv      gene, rho, rho_truth, rank_truth   the 8 neutrophil-side genes most correlated with round 2's predicted fate bias; the clonal
                                        truth's rho and the gene's rank among the 6,452 by |rho| in the truth
  b_mono.csv  the same for the 8 monocyte-side genes (Extended Data)
  b_rank.csv row, value, lo, hi        rank correlation of all genes' rho with the clonal truth's
  c.csv      metric, row, value, lo, hi    paired differences against the seven-gene marker score
  d.csv      stratum, n_clones, gain, lo, hi, s0, s1, s2   round 2 minus round 0, day 6, by clone type; overall in d_all.csv

Step of the figure replay (figures/README.md).
Fig. 6: writes the data tables that the panel scripts draw.
Extended Data Fig. 6: writes the data tables that the panel scripts draw.
"""
import csv
import json
import os

import numpy as np

R = os.environ["CW_FIG_ROOT"]; OUT = f"{R}/data/fig6N_newchain"
V = json.load(open(os.path.join(os.environ["CW_REPO"], "values.json")))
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
# ---- a ---------------------------------------------------------------------------------------------------------------------------------
A = np.load(f"{OUT}/A_landscape.npz"); S = json.load(open(f"{OUT}/A_landscape_summary.json"))["U_round2_eps0"]
U = A["U_round2_eps0"].astype(float); U = U - np.median(U); day = A["day"].astype(float); xy = A["spring"].astype(float); co = A["coarse"]
gate("a drawn cells", len(U), 46178)
for d in (2, 4, 6):
    gate(f"a median U, day {d}", round(float(np.median(U[day == d])), 6), round(S["median_by_day"][f"day{d}"], 6), tol=1e-6)
# class codes -> names by the day-6 counts and medians of the summary
names = {}
for c in np.unique(co):
    m6 = (day == 6) & (co == c); n6 = int(m6.sum())
    hit = [k for k, v in S["median_by_class_day6"].items() if v["n"] == n6 and abs(v["median"] - float(np.median(U[m6]))) < 1e-6] if n6 else []
    names[int(c)] = hit[0] if len(hit) == 1 else f"code{int(c)}"
gate("a every day-6 class matched by count and median", sorted(v for v in names.values() if not v.startswith("code")), sorted(S["median_by_class_day6"].keys()))
from scipy.stats import spearmanr
gate("a U falls with day (Spearman with day)", round(float(spearmanr(U, day)[0]), 4), round(S["spearman_with_day"], 4), tol=1e-4)
assert all(g[3] for g in GATES), "section a gates"
write("a.csv", ["x", "y", "day", "U", "cls"], [(float(x), float(y), int(d), float(u), names[int(c)]) for (x, y), d, u, c in zip(xy, day, U, co)])
# ---- b ---------------------------------------------------------------------------------------------------------------------------------
GR = V["genes"]["rows"]; top = GR["D1-r2"]["top50"]["value"]; truth = GR["clonal truth"]["all_genes"]["value"]
gate("b genes in the truth", len(truth), V["genes"]["n_genes"])
trho = {g: float(r) for g, r in truth}
order = sorted(trho, key=lambda g: -abs(trho[g])); rank = {g: i + 1 for i, g in enumerate(order)}
pos = [(g, float(r)) for g, r in top if r > 0][:8]; neg = [(g, float(r)) for g, r in top if r < 0][:8]
gate("b neutrophil-side genes", [g for g, _ in pos], ["Gfi1", "Mpo", "Cebpe", "Prss57", "Igfbp4", "Elane", "Cd63", "Muc13"])
gate("b their ranks in the truth (by |rho|)", [rank[g] for g, _ in pos], [1, 4, 10, 59, 117, 12, 16, 6])
gate("b printed rho (3 decimals)", [round(r, 3) for _, r in pos[:4]], [0.401, 0.373, 0.338, 0.337])
assert all(g[3] for g in GATES), "section b gates"
write("b.csv", ["gene", "rho", "rho_truth", "rank_truth"], [(g, r, trho[g], rank[g]) for g, r in pos])
write("b_mono.csv", ["gene", "rho", "rho_truth", "rank_truth"], [(g, r, trho[g], rank[g]) for g, r in neg])
rk = []
for key, row in [("D1-r2", "round2"), ("L-e", "round0"), ("WOT", "wot")]:
    rc = GR[key]["ranking_corr_with_truth"]; rk.append((row, rc["value"], rc["ci95"][0], rc["ci95"][1]))
gate("b rank correlations (2 decimals)", [round(r[1], 2) for r in rk], [0.72, 0.46, 0.47])
assert all(g[3] for g in GATES), "section b gates"
write("b_rank.csv", ["row", "value", "lo", "hi"], rk)
# ---- c ---------------------------------------------------------------------------------------------------------------------------------
MB = V["marker_baseline"]; D = MB["differences"]
gate("c marker genes", (MB["genes"]["neutrophil"], MB["genes"]["monocyte"]), (["Gfi1", "Mpo", "Elane", "Ctsg"], ["Irf8", "Csf1r", "Ly86"]))
c_rows = []
for m, key in [("ig", "calibrated_ig_day6"), ("auc", "auroc"), ("r", "r")]:
    for row in ["round2", "round0"]:
        x = D[f"{row}_minus_marker"][key]; c_rows.append((m, row, x["value"], x["ci95"][0], x["ci95"][1]))
gate("c round 2 minus marker score (3 decimals)", [round(r[2], 3) for r in c_rows if r[1] == "round2"], [0.142, 0.105, 0.202])
gate("c round 2 intervals above zero", all(r[3] > 0 for r in c_rows if r[1] == "round2"), True)
gate("c round 0 minus marker score (3 decimals)", [round(r[2], 3) for r in c_rows if r[1] == "round0"], [-0.002, -0.035, -0.071])
gate("c round 0 intervals include zero", all(r[3] < 0 < r[4] for r in c_rows if r[1] == "round0"), True)
assert all(g[3] for g in GATES), "section c gates"
write("c.csv", ["metric", "row", "value", "lo", "hi"], c_rows)
# ---- d ---------------------------------------------------------------------------------------------------------------------------------
B = json.load(open(f"{OUT}/B_gain_groups.json"))
gate("d pass-4 gates", B["gates"]["pass"], True)
ST = [("Mo only", "mono_only"), ("neither", "neither"), ("Neu only", "neu_only"), ("both Neu and Mo", "both")]
d_rows = []
for k, nm in ST:
    x = B["B_by_stratum"][k]; d_rows.append((nm, x["n_clones"], x["gain"], x["ci95"][0], x["ci95"][1], *x["per_seed"]))
gate("d clones per type sum to 230", sum(r[1] for r in d_rows), 230)
gate("d gains (3 decimals)", [round(r[2], 3) for r in d_rows], [0.25, 0.193, 0.069, -0.022])
gate("d clones per type", [r[1] for r in d_rows], [54, 80, 70, 26])
ov = B["gates"]["round 2 - round 0"]["mine"]
gate("d overall gain = values.json", round(ov["estimate"], 6), round(B["gates"]["round 2 - round 0"]["values_json"]["value"], 6), tol=1e-6)
assert all(g[3] for g in GATES), "section d gates"
write("d.csv", ["stratum", "n_clones", "gain", "lo", "hi", "s0", "s1", "s2"], d_rows)
write("d_all.csv", ["gain", "lo", "hi", "n_clones"], [(ov["estimate"], ov["ci95"][0], ov["ci95"][1], ov["n_clones"])])
with open(f"{OUT}/export_gates.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["item", "got", "want", "pass"]); w.writerows(GATES)
print(f"{sum(g[3] for g in GATES)} of {len(GATES)} gates pass")
assert all(g[3] for g in GATES)
