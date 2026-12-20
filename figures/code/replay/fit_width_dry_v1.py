"""Solve one parameter of a panel script so that the panel is a given width, with the panel script's own dry mode.

Some panels were fitted to their page by hand: a parameter (a bar width, for instance) was tried in the script's dry mode until
the width the script prints was the width the page leaves for the panel, and the value was then typed into the step. The width
depends on the labels the panel draws (tilted category names, for instance), so the value holds for those labels only. This
step finds it again: it runs the panel script in its dry mode (which draws nothing and writes no file) for values of the
parameter on a grid, reads the width the script prints, and takes the largest value on the grid whose panel is not wider
than the target. The script is run as the replay runs every R step (CW_RSCRIPT, the run's root as the working folder, the
step's environment, so also CW_MODEL_NAME). The result goes to a JSON file that the panel script reads when the parameter is
not set in its environment: {"var", "value", "width_mm", "width_next_mm", "target_mm", "step", "runs"}. Never overwrites.

    python replay/fit_width_dry_v1.py <panel script> <VAR> <target width in mm> <out.json>
        --dry <DRY VAR> --width <regular expression whose group 1 is the printed width in mm>
        [--step 0.0001] [--range <low> <high>]

The width must grow with the parameter between low and high (the script stops otherwise), and be at most the target at low
and above it at high.

Step of the figure replay (figures/README.md).
Fig. 4: writes the data tables that the panel scripts draw.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys

ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
ap.add_argument("script", help="the panel script, relative to the code folder (scripts/ under the run's root)")
ap.add_argument("var", help="the environment variable that holds the parameter")
ap.add_argument("target", type=float, help="the width the panel must not exceed, in mm")
ap.add_argument("out", help="the JSON file to write, under the run's root")
ap.add_argument("--dry", required=True, help="the environment variable that puts the script in its dry mode (set to 1)")
ap.add_argument("--width", required=True, help="regular expression; group 1 of its last match in the output is the width in mm")
ap.add_argument("--step", default="0.0001", help="the grid of the parameter (default 0.0001)")
ap.add_argument("--range", nargs=2, type=float, default=(0.5, 5.0), metavar=("LOW", "HIGH"))
a = ap.parse_args()

root = os.path.realpath(os.getcwd())
out = os.path.realpath(os.path.join(root, a.out))
if os.path.commonpath([root, out]) != root:
    sys.exit(f"{a.out}: not a path under the working folder")
if os.path.exists(out):
    sys.exit(f"{a.out} exists; never overwrite")
decimals = len(a.step.split(".")[1]) if "." in a.step else 0
unit = 10 ** decimals
step_k = round(float(a.step) * unit)                       # the grid in units of the last decimal
rscript = os.environ.get("CW_RSCRIPT", "Rscript")
pattern = re.compile(a.width)
runs: dict[int, float] = {}


def text(k: int) -> str:
    return f"{k // unit}.{k % unit:0{decimals}d}" if decimals else str(k)


def width(k: int) -> float:
    if k not in runs:
        env = {**os.environ, a.var: text(k), a.dry: "1"}
        r = subprocess.run([rscript, os.path.join("scripts", a.script)], cwd=root, env=env, capture_output=True, text=True)
        found = pattern.findall(r.stdout)
        if r.returncode or not found:
            sys.exit(f"{a.script} with {a.var}={text(k)} {a.dry}=1: exit {r.returncode}, no width printed\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
        runs[k] = float(found[-1] if isinstance(found[-1], str) else found[-1][0])
        print(f"{a.var}={text(k)}: width {runs[k]:.4f} mm", flush=True)
    return runs[k]


lo, hi = (round(v * unit / step_k) * step_k for v in a.range)
if not width(lo) <= a.target < width(hi):
    sys.exit(f"the target {a.target} mm is not between the widths at {text(lo)} ({runs[lo]}) and {text(hi)} ({runs[hi]})")
while hi - lo > step_k:                                     # largest grid value with width <= target: interpolate in the bracket
    k = lo + (a.target - runs[lo]) / (runs[hi] - runs[lo]) * (hi - lo)
    k = min(max(int(k // step_k) * step_k, lo + step_k), hi - step_k)   # a grid value strictly inside the bracket
    if width(k) <= a.target:
        lo = k
    else:
        hi = k
ks = sorted(runs)
if any(runs[x] > runs[y] for x, y in zip(ks, ks[1:])):
    sys.exit(f"the width does not grow with {a.var}: {[(text(x), runs[x]) for x in ks]}")
res = {"script": a.script, "var": a.var, "value": text(lo), "width_mm": runs[lo], "width_next_mm": runs[hi], "target_mm": a.target,
       "step": a.step, "runs": [[text(x), runs[x]] for x in ks]}
os.makedirs(os.path.dirname(out), exist_ok=True)
with open(out, "x") as fh:
    json.dump(res, fh, indent=1)
print(f"{a.var} = {text(lo)}: width {runs[lo]:.4f} mm (target {a.target} mm; {text(hi)} gives {runs[hi]:.4f}) -> {a.out}")
