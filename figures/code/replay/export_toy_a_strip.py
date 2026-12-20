"""Figure 3 a data: the toy double well's endpoints at t = 4 from one start cell, for fig3N/panel_a_page1.R (and fig3R/panel_a_v*.R).

Also writes data/fig3R/toy_a_strip_checks.csv: the start index, and for each method the share of fate X and the number of
unique endpoints (rounded to 6 decimals, as the panel counts them), compared with per_start.npz. Stops when a check fails.
Never overwrites a file.

    python replay/export_toy_a_strip.py

Step of the figure replay (figures/README.md).
Fig. 3: writes the data tables that the panel scripts draw.
"""
import csv
import os
import sys

import numpy as np

TOY = "data/toy-v1"
OUT = "data/fig3R/toy_a_strip.csv"
CHECKS = "data/fig3R/toy_a_strip_checks.csv"
SEED = 0


def f32(v) -> str:
    return np.format_float_positional(np.float32(v), unique=True, trim="-")


for p in (OUT, CHECKS):
    if os.path.exists(p):
        sys.exit(f"{p} exists; never overwrite")
os.makedirs(os.path.dirname(OUT), exist_ok=True)

ex = np.load(os.path.join(TOY, "exact.npz"))
inp = np.load(os.path.join(TOY, "inputs.npz"))
per = np.load(os.path.join(TOY, "per_start.npz"))
starts = inp["test_starts"]
n = len(starts)
I = int(np.argmin(np.abs(ex["p_test"] - 0.5)))
sets = {"exact": ex["ends_test"][I]}
for m in ("otcfm", "prescient"):
    t = np.load(os.path.join(TOY, f"samples_{m}_seed{SEED}.npz"))["test_T"]
    assert t.shape[0] % n == 0, (m, t.shape)
    sets[m] = t.reshape(n, t.shape[0] // n, 2)[I]
sets["background"] = inp["train_t4"]
sets["start"] = starts[I][None, :]

rows = [("start index (exact P(fate X) closest to 0.5)", I, 567, I == 567)]
for m in ("exact", "otcfm", "prescient"):
    pts = sets[m]
    share = float((pts[:, 0] < 0).mean())
    want = float(per[f"{m}__s{SEED}__p_hat"][I])
    rows.append((f"{m}: share of fate X equals per_start.npz {m}__s{SEED}__p_hat", round(share, 6), round(want, 6), share == want))
    uniq = len(np.unique(np.round(pts.astype(np.float64), 6), axis=0))
    rows.append((f"{m}: unique endpoints", uniq, len(pts) if m != "otcfm" else 1, uniq == (len(pts) if m != "otcfm" else 1)))
rows.append(("background: training cells at t = 4", len(sets["background"]), 3000, len(sets["background"]) == 3000))

with open(OUT, "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["set", "x", "y"])
    for name, pts in sets.items():
        for x, y in pts:
            w.writerow([name, f32(x), f32(y)])
with open(CHECKS, "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["check", "got", "wanted", "pass"])
    for r in rows:
        w.writerow([r[0], r[1], r[2], "TRUE" if r[3] else "FALSE"])
for r in rows:
    print(("ok   " if r[3] else "FAIL ") + f"{r[0]}: {r[1]} (wanted {r[2]})")
print(OUT, sum(len(p) for p in sets.values()), "rows")
if not all(r[3] for r in rows):
    sys.exit("a check failed")
