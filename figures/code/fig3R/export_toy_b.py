"""Figure 3 b data: per start cell of the toy's 1,000 test starts, the exact P(fate X) and the predicted P(fate X)
(share of the 256 samples from that start ending in fate X, x < 0 at t = 4) of the exact process, the exact process with start cells
shuffled, OT-CFM and PRESCIENT, all seed 0 (the samples of panel a are seed 0). Source: data/toy-v1/per_start.npz (copied read only from
the toy-v1 record). Writes data/fig3R/toy_b_scatter.csv.

Step of the figure replay (figures/README.md).
Fig. 3: writes the data tables that the panel scripts draw.
"""
import os

import numpy as np

ROOT = os.environ["CW_FIG_ROOT"]
D = np.load(os.path.join(ROOT, "data/toy-v1/per_start.npz"))
cols = {"exact": "exact__s0", "shuffled": "perm:exact__s0", "otcfm": "otcfm__s0", "prescient": "prescient__s0"}
out = os.path.join(ROOT, "data/fig3R/toy_b_scatter.csv")
assert not os.path.exists(out), "exists; never overwrite"
with open(out, "w") as f:
    f.write("start,p_exact," + ",".join(cols) + "\n")
    for i in range(len(D["p_test"])):
        f.write(f"{i},{D['p_test'][i]:.6f}," + ",".join(f"{D[k + '__p_hat'][i]:.6f}" for k in cols.values()) + "\n")
print(out, len(D["p_test"]))
