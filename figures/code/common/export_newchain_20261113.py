"""Step of the figure replay (figures/README.md).
Fig. 3: exports the page as an aligned PDF.
Fig. 4: exports the page as an aligned PDF.
Fig. 5: exports the page as an aligned PDF.
Fig. 6: exports the page as an aligned PDF.
Extended Data Fig. 2: exports the page as an aligned PDF.
Extended Data Fig. 3: exports the page as an aligned PDF.
Extended Data Fig. 4: exports the page as an aligned PDF.
Extended Data Fig. 5: exports the page as an aligned PDF.
Extended Data Fig. 6: exports the page as an aligned PDF.
Extended Data Fig. 7: exports the page as an aligned PDF.
Extended Data Fig. 8: exports the page as an aligned PDF.
Extended Data Table 1: exports the page as an aligned PDF.
Extended Data Table 2: exports the page as an aligned PDF.
"""
import csv
import os
import subprocess
import sys

import fitz

H = os.environ["CW_FIG_ROOT"]
sys.path.insert(0, f"{H}/scripts/common")
import outline_gate_v2  # noqa: E402
import svg2pdf_aligned_v2  # noqa: E402

PY = os.environ["CW_PYTHON"]
CAP = f"{H}/scripts/common/pdf_cap_dpi_v2.py"


def new(path):
    assert not os.path.exists(path), f"{path} exists; never overwrite"
    return path


stem = f"{H}/{sys.argv[1]}"
svg, unc, out, chk = f"{stem}.svg", new(f"{stem}_aligned_v2_uncapped.pdf"), new(f"{stem}_aligned_v2.pdf"), new(f"{stem}_export_checks.csv")
rows = []
st = svg2pdf_aligned_v2.convert(svg, unc)
rows.append(["convert (svg2pdf_aligned_v2)", "pass", f"labels {st['labels']}, letters {st['letters']}, moved {st['moved']}"])
subprocess.run([PY, CAP, unc, out, "300"], check=True)
for name, p in (("uncapped", unc), ("capped 300 dpi", out)):
    g = outline_gate_v2.check(p)
    rows.append([f"outline gate ({name}): failed = 0", "pass" if g["failed"] == 0 else "FAIL",
                 f"labels {g['labels']}, failed {g['failed']}, worst {g['worst']:.3f} pt ({g['worst_text']}), skipped {g['skipped']}, unpaired {g['unpaired']}"])
pg = fitz.open(out)[0]
dpi = []
for im in pg.get_images(full=True):
    for r in pg.get_image_rects(im[0]):
        if r.width > 10:                                       # the 6 x 256 key ramps are not photographs
            dpi.append(im[2] / (r.width / 72))
rows.append(["rasters at most 300 dpi after the cap", "pass" if all(d <= 300.5 for d in dpi) else "FAIL", ", ".join(f"{d:.0f}" for d in dpi) + " dpi"])
a, b = fitz.open(unc)[0], pg
ta = [s["text"] for bl in a.get_text("dict")["blocks"] for l in bl.get("lines", []) for s in l["spans"]]
tb = [s["text"] for bl in b.get_text("dict")["blocks"] for l in bl.get("lines", []) for s in l["spans"]]
rows.append(["text identical before and after the cap", "pass" if ta == tb else "FAIL", f"{len(ta)} spans"])
rows.append(["page size (mm)", "info", f"{pg.rect.width * 25.4 / 72:.2f} x {pg.rect.height * 25.4 / 72:.2f}"])
with open(chk, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["item", "result", "note"]); w.writerows(rows)
for r in rows:
    print(" | ".join(r))
