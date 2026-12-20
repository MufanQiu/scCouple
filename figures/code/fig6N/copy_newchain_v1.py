"""Step of the figure replay (figures/README.md).
Fig. 6: writes the data tables that the panel scripts draw.
Extended Data Fig. 6: writes the data tables that the panel scripts draw.
"""
import csv, hashlib, os, shutil
ROOT = os.path.join(os.environ["CW_REPO"], "root/explore")
OUT = os.path.join(os.environ["CW_FIG_ROOT"], "data/fig6N_newchain")
FILES = ["pass3/out/A_landscape.npz", "pass3/tables/A_landscape_summary.json", "pass3/tables/B_class_means.csv", "pass3/tables/B_summary.json",
         "pass3/tables/B_genes.csv", "pass4/tables/B_gain_groups.json", "pass4/tables/B_per_clone.csv"]
md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()
rows = []
for f in FILES:
    src = f"{ROOT}/{f}"; dst = f"{OUT}/{os.path.basename(f)}"
    assert not os.path.exists(dst), f"{dst} exists; never overwrite"
    shutil.copy2(src, dst); a, b = md5(src), md5(dst)
    rows.append((f"root explore/{f}", os.path.relpath(dst, os.environ["CW_FIG_ROOT"]), a, b, a == b)); print(rows[-1])
assert not os.path.exists(f"{OUT}/copy_checks.csv")
with open(f"{OUT}/copy_checks.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["source", "copy", "md5_source", "md5_copy", "pass"]); w.writerows(rows)
assert all(r[4] for r in rows)
