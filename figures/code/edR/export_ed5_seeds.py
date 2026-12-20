"""Extended Data Fig. 5 c per-seed values: for every toy row, the three seeds' energy distance (population per_seed
mean_over_t), information gain explained (ig_cal_share_of_ceiling per_seed, %) and share of start cells whose 64 samples all fall in one
fate (share64_minus_exact per_seed + the ground truth's share, %), from values.json (read only). Rows with one run keep one value.
Gates: seed means equal ed5_rows.csv. Writes data/edR/ed5_seeds.csv (long form). Never overwrites.

Step of the figure replay (figures/README.md).
Extended Data Fig. 5: writes the data tables that the panel scripts draw.
"""
import csv, json, os
R = os.environ["CW_FIG_ROOT"]; O = f"{R}/data/edR/ed5_seeds.csv"
T = json.load(open(os.path.join(os.environ["CW_REPO"], "values.json")))["toy"]
rows = list(csv.DictReader(open(f"{R}/data/edR/ed5_rows.csv"))); ex = T["exact_share"]["value"]["64"]
out = []; ok = True
for r in rows:
    t = T["rows"][r["key"]]
    ig = t["ig_cal_share_of_ceiling"].get("per_seed") or [t["ig_cal_share_of_ceiling"]["value"]]
    sh = t["share64_minus_exact"].get("per_seed") or [t["share64_minus_exact"]["value"]]
    pop = t.get("population", {}).get("value") if isinstance(t.get("population"), dict) else None
    ed = [s["mean_over_t"] for s in pop["per_seed"]] if pop and "per_seed" in pop else ([pop["mean_over_t"]["mean"]] if pop else [])
    for i, v in enumerate(ig): out.append((r["key"], "ig_expl_pct", i, 100 * v))
    for i, v in enumerate(sh): out.append((r["key"], "share64_pct", i, 100 * (v + ex)))
    for i, v in enumerate(ed): out.append((r["key"], "ed", i, v))
    m_ig = sum(ig) / len(ig) * 100; m_sh = sum(sh) / len(sh) * 100 + 100 * ex
    good = abs(m_ig - float(r["ig_expl_pct"])) < 0.05 and abs(m_sh - float(r["share64_pct"])) < 0.15 and (not ed or abs(sum(ed) / len(ed) - float(r["ed_mean"])) < 1e-9)
    print(("ok   " if good else "FAIL ") + f"{r['key']}: seed means equal the row ({len(ig)} seeds)"); ok &= good
assert ok and not os.path.exists(O)
with open(O, "w", newline="") as f: w = csv.writer(f); w.writerow(["key", "measure", "seed", "value"]); w.writerows(out)
print(len(out), "values ->", O)
