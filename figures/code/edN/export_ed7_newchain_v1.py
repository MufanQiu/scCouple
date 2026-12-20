"""Step of the figure replay (figures/README.md).
Extended Data Fig. 8: writes the data tables that the panel scripts draw.
"""
import csv, os
import numpy as np, pandas as pd
R = os.environ["CW_FIG_ROOT"]; O = f"{R}/data/edN_newchain"; CH = []
def gate(item, ok): CH.append((item, bool(ok))); print(("ok   " if ok else "FAIL ") + item)
P = pd.read_csv(f"{R}/data/edN_newchain/fig3c-points-all.csv.gz")
C = np.load(f"{R}/data/edN_newchain/cells.npz"); SP = C["spring"].astype(float)
EX = [("source-89", 4141), ("source-906", 2224), ("source-254", 1219)]
METH = [("clone", "Clonal relatives"), ("D1-r2", "Chreode (round 2)"), ("OT-CFM", "OT-CFM"), ("PRESCIENT", "PRESCIENT"), ("PI-SDE", "PI-SDE"),
        ("scDiffEq", "scDiffEq"), ("WOT", "WOT (default)")]
GRP = {"Neutrophil": "Neutrophil", "Monocyte": "Monocyte", "Undifferentiated": "Undifferentiated"}
src = pd.read_csv(f"{R}/data/edN_newchain/weinreb-sources.csv")
rows = []
for ex, clone in EX:
    pos = int(ex.split("-")[1]); gate(f"a {ex}: clone {clone} at position {pos}", int(src.loc[pos, "clone"]) == clone)
    q = P[P.example == ex]
    pr = q[q.layer == "source"]; gate(f"a {ex}: one day-2 progenitor", len(pr) == 1 and int(pr.day.iloc[0]) == 2)
    x, y = SP[int(pr.row.iloc[0])]; rows.append({"clone": clone, "set": "Progenitor", "x": x, "y": y, "group": ""})
    for m, nm in METH:
        s = q[(q.method == m) & (q.day == 6) & (q.layer == ("relative" if m == "clone" else "predicted"))]
        if m != "clone": gate(f"a {ex} {m}: 64 day-6 samples", len(s) == 64)
        for r, c in zip(s.row.values, s.coarse.values):
            rows.append({"clone": clone, "set": nm, "x": SP[int(r)][0], "y": SP[int(r)][1], "group": GRP.get(c, "Other")})
A = pd.DataFrame(rows)
c41 = A[(A.clone == 4141) & (A.set == "Clonal relatives")].group.value_counts()
gate("a clone 4141 relatives 18/5/3/0 (Fig. 4d)", [c41.get(k, 0) for k in ["Neutrophil", "Monocyte", "Undifferentiated", "Other"]] == [18, 5, 3, 0])
o41 = A[(A.clone == 4141) & (A.set == "OT-CFM")]
gate("a clone 4141 OT-CFM: 64 samples on one cell, all undifferentiated (Fig. 4d)", len(o41[["x", "y"]].drop_duplicates()) == 1 and (o41.group == "Undifferentiated").all())
p41 = A[(A.clone == 4141) & (A.set == "Progenitor")][["x", "y"]].values[0]
gate("a clone 4141 progenitor at Fig. 4d's position", np.allclose(p41, [412.605, 228.438], atol=1e-3))
T4 = pd.read_csv(f"{R}/data/fig5N_newchain/d_top.csv"); rel = T4[T4.set == "relatives"][["x", "y"]].values
mine = A[(A.clone == 4141) & (A.set == "Clonal relatives")][["x", "y"]].values
gate("a clone 4141 relatives at Fig. 4d's positions (within 0.001)", np.sqrt(((mine[:, None] - rel[None]) ** 2).sum(-1)).min(1).max() < 1e-3)
# b
T = pd.read_csv(f"{R}/data/edN_newchain/A_tv_per_progenitor.csv")
gate("b 250 progenitors, 230 clones; strata 29/78/58/85", len(T) == 250 and T.clone_unit_day6.nunique() == 230 and
     T.stratum.value_counts().to_dict() == {"neither": 85, "Neu only": 78, "Mo only": 58, "both Neu and Mo": 29})
CLS = ["Undifferentiated", "Neutrophil", "Monocyte", "Baso/Mast/Eos", "Meg/Erythroid", "Lymphoid/DC"]
def frac(s): v = s.value_counts(); return np.array([v.get(c, 0) for c in CLS], float) / len(s)
worst = 0.0; n = 0
for _, r in T.iterrows():
    q = P[(P.example == f"source-{int(r['index'])}") & (P.day == 6)]
    f_rel = frac(q[(q.layer == "relative")].coarse)
    for m, col in [("D1-r2", "round 2"), ("OT-CFM", "OT-CFM"), ("PRESCIENT", "PRESCIENT"), ("PI-SDE", "PI-SDE"), ("scDiffEq", "scDiffEq"), ("WOT", "WOT")]:
        tvm = 0.5 * np.abs(frac(q[(q.layer == "predicted") & (q.method == m)].coarse) - f_rel).sum()
        worst = max(worst, abs(tvm - r[f"tv_s0|{col}"])); n += 1          # the table prints 4 decimals: |exact - printed| <= 0.00005
gate(f"b total variation recomputed from the record export equals pass 1 for {n} progenitor-method pairs (max diff {worst:.6f}; printing allows 0.00005)", worst <= 5.0001e-5)
ST = [("All", None), ("Both", "both Neu and Mo"), ("Neutrophil only", "Neu only"), ("Monocyte only", "Mo only"), ("Neither", "neither")]
MB = [("round 2", "Chreode (round 2)"), ("round 0", "Chreode (round 0)"), ("OT-CFM", "OT-CFM"), ("PRESCIENT", "PRESCIENT"), ("PI-SDE", "PI-SDE"),
      ("scDiffEq", "scDiffEq"), ("WOT", "WOT (default)")]
rng = np.random.default_rng(20261027); B = []
for st, key in ST:
    S = T if key is None else T[T.stratum == key]
    units = S.clone_unit_day6.unique(); idx = {u: np.where(S.clone_unit_day6.values == u)[0] for u in units}
    draws = [np.concatenate([idx[u] for u in rng.choice(units, len(units), replace=True)]) for _ in range(2000)]
    for col, nm in MB:
        v = S[f"tv_s0|{col}"].values; bs = np.array([v[d].mean() for d in draws])
        B.append({"stratum": st, "n_progenitors": len(S), "n_clones": len(units), "name": nm, "mean": v.mean(),
                  "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5)})
Bd = pd.DataFrame(B)
gate("b means equal pass 1's A_tv_by_stratum (3 decimals)", all(abs(round(Bd[(Bd.stratum == "All") & (Bd.name == nm)]["mean"].iloc[0], 3) - v) < 1e-9
     for nm, v in [("Chreode (round 2)", 0.555), ("Chreode (round 0)", 0.604), ("OT-CFM", 0.643), ("PI-SDE", 0.556), ("WOT (default)", 0.564)]))
assert all(ok for _, ok in CH), "a gate failed; nothing written"
for k in ["a", "b"]: assert not os.path.exists(f"{O}/ed7_{k}.csv")
A.to_csv(f"{O}/ed7_a.csv", index=False, float_format="%.3f"); Bd.to_csv(f"{O}/ed7_b.csv", index=False, float_format="%.4f")
with open(f"{O}/ed7_checks.csv", "w", newline="") as f: w = csv.writer(f); w.writerow(["item", "pass"]); w.writerows(CH)
print(len(CH), "gates pass;", len(A), "points;", len(Bd), "summary rows")
print(Bd.pivot_table(index="name", columns="stratum", values="mean").round(3).to_string())
