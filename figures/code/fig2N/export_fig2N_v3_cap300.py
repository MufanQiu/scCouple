"""Figure 2 page v3, rasters capped at 300 dpi.

Step of the figure replay (figures/README.md).
Fig. 2: exports the page as an aligned PDF.
"""
import csv
import os
import subprocess
import sys

import fitz

H = os.environ["CW_FIG_ROOT"]
sys.path.insert(0, f"{H}/scripts/common")
import export_aligned_20261112_v2 as ex      # noqa: E402
import outline_gate_v2                       # noqa: E402

SRC = f"{H}/out/fig2N/page/fig2N_page_v3_aligned_v2.pdf"
OUT = f"{H}/out/fig2N/page/fig2N_page_v3_aligned_v2_300dpi.pdf"
PNG = f"{H}/out/fig2N/page/fig2N_page_v3_aligned_v2_300dpi.png"
CSV = f"{H}/out/fig2N/page/check_v3/gates_cap300.csv"
for p in (OUT, PNG, CSV):
    ex.new(p)
subprocess.run([sys.executable, f"{H}/scripts/common/pdf_cap_dpi_v2.py", SRC, OUT, "300"], check=True)
rows = []


def log(gate, ok, note):
    rows.append(["fig2", gate, bool(ok), note]); print(("ok   " if ok else "FAIL ") + f"{gate}: {note}", flush=True)


a, b = fitz.open(SRC)[0], fitz.open(OUT)[0]
g = outline_gate_v2.check(OUT)
log("a_outline", g["failed"] == 0, f"labels {g['labels']}, failed {g['failed']}, worst {g['worst']:.3f} pt")
log("b_text as the aligned PDF", *ex.text_cmp(a, b))
da, db = a.get_drawings(), b.get_drawings()
log("drawings as the aligned PDF", len(da) == len(db) and all(x["type"] == y["type"] and max(abs(x["rect"][j] - y["rect"][j]) for j in range(4))
    <= ex.TOL for x, y in zip(da, db)), f"{len(da)} vs {len(db)}")
pa = [tuple(round(v, 3) for v in i["bbox"]) for i in a.get_image_info()]; pb = [tuple(round(v, 3) for v in i["bbox"]) for i in b.get_image_info()]
log("image placement as the aligned PDF", pa == pb, str(pb))
log("d_fonts", *ex.fonts_ok(b))
dpis = [round(max(i["width"] / ((i["bbox"][2] - i["bbox"][0]) / 72), i["height"] / ((i["bbox"][3] - i["bbox"][1]) / 72)), 1) for i in b.get_image_info()]
log("rasters at most 300 dpi", all(d <= 300.5 for d in dpis), f"effective dpi {dpis}; {os.path.getsize(OUT) / 1024:.0f} kB")
b.get_pixmap(dpi=300, alpha=False).save(PNG)
with open(CSV, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["page", "gate", "pass", "measured"]); w.writerows(rows)
print(f"{sum(r[2] for r in rows)} of {len(rows)} gates pass")
