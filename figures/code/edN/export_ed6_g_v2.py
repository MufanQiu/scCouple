"""Step of the figure replay (figures/README.md) (test-isolated CellTag-multi lambda=0.3).
Extended Data Fig. 6: writes data/edN_newchain/ed6_g_v2.csv from values.json (clean CellTag-multi lambda=0.3).
"""
import csv
import io
import json
import os
from pathlib import Path

R = Path(os.environ["CW_FIG_ROOT"])
OUT = R / "data/edN_newchain/ed6_g_v2.csv"
assert not OUT.exists(), f"{OUT} exists; never overwrite"

V0 = json.loads((Path(os.environ["CW_REPO"]) / "values.json").read_text())["celltag"]["rows"]
ROWS = [
    ("Chreode (round 2)", "D1-C-r2"),
    ("Chreode (round 1)", "D1-C"),
    ("Chreode (round 0)", "L-e-C"),
    ("WOT (default)", "WOT"),
]
# Test-isolated CellTag-multi lambda=0.3 gates (supplementary_checks/celltag_lambda03_results.json)
WANT_IG = {
    "Chreode (round 2)": 0.169,
    "Chreode (round 1)": 0.196,
    "Chreode (round 0)": 0.136,
    "WOT (default)": 0.225,
}
WANT_SEED = {
    "Chreode (round 2)": [0.542, 0.680, 0.584],
    "Chreode (round 1)": [0.617, 0.637, 0.589],
    "Chreode (round 0)": [0.521, 0.513, 0.530],
    "WOT (default)": [0.632],
}
WANT_MEAN = {
    "Chreode (round 2)": 0.602,
    "Chreode (round 1)": 0.614,
    "Chreode (round 0)": 0.522,
    "WOT (default)": 0.632,
}

buf = io.StringIO()
w = csv.writer(buf, lineterminator="\n")
w.writerow(["name", "measure", "seed", "value", "lo", "hi"])

for nm, ck in ROWS:
    ig = V0[ck]["ig"]
    assert round(ig["value"], 3) == WANT_IG[nm], f"{nm} ig {ig['value']} != {WANT_IG[nm]}"
    ps_ig = list(ig["per_seed"])
    for i, v in enumerate(ps_ig):
        w.writerow([nm, "ig_seed", i if len(ps_ig) > 1 else "", repr(v), "", ""])
    w.writerow([nm, "ig_mean", "", repr(ig["value"]), repr(ig["ci95"][0]), repr(ig["ci95"][1])])

for nm, ck in ROWS:
    sp = V0[ck]["spearman"]
    ps, mn = list(sp["per_seed"]), float(sp["value"])
    assert [round(v, 3) for v in ps] == WANT_SEED[nm], f"{nm} spearman per seed {ps}"
    assert round(mn, 3) == WANT_MEAN[nm], f"{nm} spearman mean {mn}"
    assert abs(sum(ps) / len(ps) - mn) < 1e-12, f"{nm}: mean_of_per_seed != mean(per_seed)"
    for i, v in enumerate(ps):
        w.writerow([nm, "spearman_seed", i if len(ps) > 1 else "", repr(v), "", ""])
for nm, ck in ROWS:
    w.writerow([nm, "spearman_mean", "", repr(float(V0[ck]["spearman"]["value"])), "", ""])

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(buf.getvalue())
print(f"gates pass: clean CellTag-multi lambda=0.3 (4 ig_mean, 10 ig_seed, 4 spearman_mean, 10 spearman_seed) -> {OUT}")
