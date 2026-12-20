"""Step of the figure replay (figures/README.md).
Extended Data Fig. 6: writes the data tables that the panel scripts draw.
Extended Data Fig. 7: writes the data tables that the panel scripts draw.
Extended Data Fig. 8: writes the data tables that the panel scripts draw.
"""
import csv, hashlib, os, shutil
REPO = os.environ["CW_REPO"]
ROOT = os.path.join(REPO, "root", "explore")
REC = f"{REPO}/results/readings/fig5/per_cell_fate/record/exports/fig3c/fig3c_points_all.csv.gz"
OUT = os.path.join(os.environ["CW_FIG_ROOT"], "data/edN_newchain")
FILES = ["pass1/inputs/fig3c-points-all.csv.gz", "pass1/inputs/weinreb-sources.csv", "pass1/out/cells.npz",
         "pass1/tables/A_tv_per_progenitor.csv", "pass1/tables/A_tv_by_stratum.csv",
         "pass4/tables/A_auroc.csv", "pass4/tables/A_checks4.json"]
md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()
os.makedirs(OUT, exist_ok=True)
assert not os.path.exists(f"{OUT}/copy_checks.csv"), "copy_checks.csv exists; never overwrite"
rows = []
for f in FILES:
    src = f"{ROOT}/{f}"; dst = f"{OUT}/{os.path.basename(f)}"
    assert not os.path.exists(dst), f"{dst} exists; never overwrite"
    shutil.copy2(src, dst); a, b = md5(src), md5(dst)
    rows.append((f"root explore/{f}", os.path.relpath(dst, os.environ["CW_FIG_ROOT"]), a, b, a == b)); print(rows[-1])
a, b = md5(REC), md5(f"{OUT}/fig3c-points-all.csv.gz")
rows.append(("record exports/fig3c-s2xe/fig3c-points-all.csv.gz (= the pass-1 copy)", "data/edN_newchain/fig3c-points-all.csv.gz", a, b, a == b)); print(rows[-1])
with open(f"{OUT}/copy_checks.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["source", "copy", "md5_source", "md5_copy", "pass"]); w.writerows(rows)
assert all(r[4] for r in rows)
