"""Step of the figure replay (figures/README.md).
Fig. 6: writes the data tables that the panel scripts draw.
"""
import csv, json, os
R = os.environ["CW_FIG_ROOT"]; OUT = f"{R}/data/fig6N_newchain/c_levels.csv"; assert not os.path.exists(OUT)
V = json.load(open(os.path.join(os.environ["CW_REPO"], "values.json")))
MB = V["marker_baseline"]["marker"]; T1 = V["table1"]["rows"]; BI = V["bias"]
rows = []
for m, mk in [("ig", "calibrated_ig_day6"), ("auc", "auroc"), ("r", "r")]:
    rows.append((m, "marker", MB[mk]["value"], MB[mk]["ci95"][0], MB[mk]["ci95"][1]))
    for row, key in [("round0", "L-e"), ("round2", "D1-r2")]:
        if m == "r":
            b = BI[key]["r"]; rows.append((m, row, b["value"], b["ci95"][0], b["ci95"][1]))
        else:
            t = T1[key]["ig" if m == "ig" else "auroc"]; rows.append((m, row, t["value"], t["lo"], t["hi"]))
D = {(r["metric"], r["row"]): float(r["value"]) for r in csv.DictReader(open(f"{R}/data/fig6N_newchain/c.csv"))}
lev = {(m, row): v for m, row, v, _, _ in rows}
ok = True
for m in ["ig", "auc", "r"]:
    for row in ["round0", "round2"]:
        got = lev[(m, row)] - lev[(m, "marker")]; want = D[(m, row)]
        good = abs(got - want) < 0.002; ok &= good
        print(("ok   " if good else "FAIL ") + f"{m} {row} minus marker: levels {got:.4f}, paired record {want:.4f}")
assert ok
with open(OUT, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["metric", "row", "value", "lo", "hi"]); w.writerows(rows)
print("wrote", OUT)
for r in rows: print(r[0], r[1], round(r[2], 3), round(r[3], 3), round(r[4], 3))
