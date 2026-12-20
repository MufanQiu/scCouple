"""Step of the figure replay (figures/README.md).
Fig. 5: writes the data tables that the panel scripts draw.
"""
import csv
import json
import os

import numpy as np
import pandas as pd

ROOT = os.environ["CW_FIG_ROOT"]; OUT = f"{ROOT}/data/fig5N_newchain"; D4 = f"{OUT}/fig4A"
V = json.load(open(os.path.join(os.environ["CW_REPO"], "values.json")))
GATES = []


def gate(item, got, want, tol=1e-3):
    if isinstance(want, (int, float)) and isinstance(got, (int, float)) and not isinstance(want, bool):
        ok = abs(got - want) <= tol
    else:
        ok = got == want
    GATES.append((item, got, want, ok)); assert ok, (item, got, want)


grp = lambda c: {"Undifferentiated": "Undifferentiated", "Neutrophil": "Neutrophil", "Monocyte": "Monocyte"}.get(c, "Other")
GRP = ["Neutrophil", "Monocyte", "Undifferentiated", "Other"]

T = pd.read_csv(f"{OUT}/d_top.csv", dtype=str, keep_default_na=False)        # strings as written
E = np.load(f"{D4}/c_v2_export.npz")
SP6, ROWS6 = E["day6_spring"], E["day6_rows"]; pos6 = {int(r): i for i, r in enumerate(ROWS6)}
ALL = pd.read_csv(f"{D4}/owner_exports/fig3c-s2xe_fig3c-points-all.csv.gz"); ALL = ALL[ALL["example"] == "source-89"]

# ---- the example is the same progenitor ------------------------------------------------------------------------------------------------
EX = V["examples"]["fig4e_bipotent_rank1_day6"]
src = ALL[ALL["layer"] == "source"]
gate("one source cell in the example", len(src), 1)
gate("source cell = values.json examples metadata row (clone 4141)", int(src["row"].iloc[0]), int(EX["metadata_row"]))
gate("clone of the example = 4141", int(EX["clone"]), 4141)
prog = T[T["set"] == "progenitor"]
gate("source position = d_top.csv progenitor", [round(float(src["x"].iloc[0]), 3), round(float(src["y"].iloc[0]), 3)],
     [round(float(prog["x"].iloc[0]), 3), round(float(prog["y"].iloc[0]), 3)])
rel = ALL[(ALL["layer"] == "relative") & (ALL["day"] == 6)]
relxy = sorted((f"{SP6[pos6[int(r)]][0]:.3f}", f"{SP6[pos6[int(r)]][1]:.3f}") for r in rel["row"])
dxy = sorted(zip(T[T["set"] == "relatives"]["x"], T[T["set"] == "relatives"]["y"]))
gate("same 26 day-6 relatives as d_top.csv", [len(relxy), relxy == dxy], [26, True])
ot = ALL[(ALL["method"] == "OT-CFM") & (ALL["day"] == 6)].sort_values("sample")
gate("OT-CFM rows of the file = rows of d_top.csv's OT-CFM (c_v2_export)", list(ot["row"].astype(int)), [int(r) for r in E["rows|OT-CFM"]])

# ---- PRESCIENT and PI-SDE --------------------------------------------------------------------------------------------------------------
new = []
COUNTS = {}
for m in ("PRESCIENT", "PI-SDE"):
    d = ALL[(ALL["method"] == m) & (ALL["day"] == 6)].sort_values("sample")
    gate(f"{m}: 64 day-6 samples, sample ids 0-63", [len(d), list(d["sample"].astype(int))], [64, list(range(64))])
    gate(f"{m}: every sample on a day-6 reference cell", all(int(r) in pos6 for r in d["row"]), True)
    xy = np.array([SP6[pos6[int(r)]] for r in d["row"]])
    gate(f"{m}: positions from the rows = the file's x, y", float(np.abs(xy - d[["x", "y"]].to_numpy()).max()) < 1e-3, True)
    g = [grp(c) for c in d["coarse"]]
    COUNTS[m] = ([g.count(k) for k in GRP], int(d["row"].nunique()))
    for (x, y), gg in zip(xy, g):
        new.append((m, f"{x:.3f}", f"{y:.3f}", gg))

rows = [tuple(r) for r in T[T["set"] != "progenitor"][["set", "x", "y", "group"]].itertuples(index=False)]
rows = rows + new
rows.append(("progenitor", f"{float(prog['x'].iloc[0]):.3f}", f"{float(prog['y'].iloc[0]):.3f}", ""))
SETS = ["relatives", "round 0", "round 1", "deterministic landscape", "PRESCIENT", "PI-SDE", "OT-CFM"]
n = {s: sum(1 for r in rows if r[0] == s) for s in SETS}
gate("26 relatives, 64 samples per model", [n[s] for s in SETS], [26, 64, 64, 64, 64, 64, 64])
cnt = {s: [sum(1 for r in rows if r[0] == s and r[3] == k) for k in GRP] for s in SETS}
uniq = {s: len({(r[1], r[2]) for r in rows if r[0] == s}) for s in SETS}
for m in ("PRESCIENT", "PI-SDE"):
    gate(f"{m}: fate groups (written) = source file", cnt[m], COUNTS[m][0])
    gate(f"{m}: different cells reached (written) = source file", uniq[m], COUNTS[m][1])
gate("PRESCIENT: all 64 undifferentiated, 8 different cells", [cnt["PRESCIENT"], uniq["PRESCIENT"]], [[0, 0, 64, 0], 8])
gate("PI-SDE: all 64 undifferentiated, 6 different cells", [cnt["PI-SDE"], uniq["PI-SDE"]], [[0, 0, 64, 0], 6])
gate("the five copied sets keep d_top.csv's counts (relatives 26; 21, 64, 36, 1 cells)",
     [uniq[s] for s in ("relatives", "round 0", "round 1", "deterministic landscape", "OT-CFM")], [26, 21, 64, 36, 1])

p = f"{OUT}/m5d_top.csv"
assert not os.path.exists(p), f"{p} exists; never overwrite"
with open(p, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["set", "x", "y", "group"]); w.writerows(rows)
print("wrote", p, len(rows))
p = f"{OUT}/m5d_export_checks.csv"
assert not os.path.exists(p), f"{p} exists; never overwrite"
with open(p, "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["item", "got", "want", "pass"]); w.writerows(GATES)
print(len(GATES), "gates pass")
for s in SETS:
    print(f"{s:24s} groups {dict(zip(GRP, cnt[s]))} cells {uniq[s]}")
