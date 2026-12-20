"""Write data/fig3R/fig3a-background-day2.csv, the day-2 cells drawn in grey behind the fate-bias maps (Fig. 4b, Fig. 3 maps).

    python replay/background_day2_v1.py          (run in the figure root; writes data/fig3R/fig3a-background-day2.csv)

Step of the figure replay (figures/README.md).
Fig. 4: writes the data tables that the panel scripts draw.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

OUT = Path("data/fig3R/fig3a-background-day2.csv")


def main() -> None:
    if OUT.exists():
        sys.exit(f"{OUT} exists; this script does not overwrite")
    repo = Path(os.environ["CW_REPO"])
    src = json.loads((repo / "values.json").read_text())["bias_map"]["background"]["src"]
    z = np.load(repo / "results" / src)
    rows, xy = z["day2_rows"], z["day2_spring"]
    lines = [f"{int(r)},{x:.3f},{y:.3f}" for r, (x, y) in zip(rows, xy)]
    back = np.array([[float(v) for v in ln.split(",")[1:]] for ln in lines], dtype=np.float64)
    checks = {
        "rows = positions": len(rows) == len(xy) and xy.shape[1] == 2,
        "rows unique": len(set(rows.tolist())) == len(rows),
        "coordinates finite": bool(np.isfinite(xy).all()),
        "printed coordinates read back as the stored float32 values": bool((back.astype(np.float32) == xy).all()),
    }
    for k, ok in checks.items():
        print(("ok   " if ok else "FAIL ") + k)
    if not all(checks.values()):
        sys.exit("a check failed; nothing written")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("row,spring_x,spring_y\n" + "\n".join(lines) + "\n")
    print(f"{OUT}: {len(lines)} day-2 cells from results/{src}")


if __name__ == "__main__":
    main()
