"""Aligned export of Figure 2 page v3.

Step of the figure replay (figures/README.md).
Fig. 2: exports the page as an aligned PDF.
"""
import csv
import os
import sys

import fitz

H = os.environ["CW_FIG_ROOT"]
sys.path.insert(0, f"{H}/scripts/common")
import export_aligned_20261112_v2 as ex      # noqa: E402
import outline_gate_v2                       # noqa: E402
import svg2pdf_aligned_v2                    # noqa: E402

SVG = f"{H}/out/fig2N/page/fig2N_page_v3.svg"
CUR = f"{H}/out/fig2N/page/fig2N_page_v3.pdf"
OUT = f"{H}/out/fig2N/page/fig2N_page_v3_aligned_v2.pdf"
CHK = f"{H}/out/fig2N/page/check_v3"
os.makedirs(CHK, exist_ok=True)
rows = []


def log(gate, ok, note, cur=""):
    rows.append(["fig2", gate, bool(ok), note, cur]); print(("ok   " if ok else "FAIL ") + f"{gate}: {note}", flush=True)


plain = ex.new(f"{CHK}/fig2_plain.pdf")
ex.plain_pdf(SVG, plain)
pc, pp = fitz.open(CUR)[0], fitz.open(plain)[0]
ok_t, nt = ex.text_cmp(pc, pp)
same = max(abs(pc.rect[k] - pp.rect[k]) for k in range(4)) <= ex.TOL
nd = (len(pc.get_drawings()), len(pp.get_drawings())); ni = (len(pc.get_images(full=True)), len(pp.get_images(full=True)))
log("source", ok_t and same and nd[0] == nd[1] and ni[0] == ni[1], f"{nt}; size same {same}; drawings {nd}; images {ni}")
st = svg2pdf_aligned_v2.convert(SVG, ex.new(OUT))
log("convert", True, f"labels {st['labels']}, letters {st['letters']}, moved {st['moved']}")
pn = fitz.open(OUT)[0]
ga = outline_gate_v2.check(OUT)
log("a_outline", ga["failed"] == 0, f"labels {ga['labels']}, failed {ga['failed']}, worst {ga['worst']:.3f} pt")
log("b_text", *ex.text_cmp(pc, pn))
log("c_other", *ex.other_cmp(pc, pn))
log("d_fonts", *ex.fonts_ok(pn))
log("e_render", *ex.render_cmp(pc, pn, ex.new(f"{CHK}/fig2_diff_v2.png")))
dpis = []
for im in pn.get_image_info(xrefs=True):
    w_in, h_in = (im["bbox"][2] - im["bbox"][0]) / 72, (im["bbox"][3] - im["bbox"][1]) / 72
    dpis.append(round(max(im["width"] / w_in, im["height"] / h_in), 1))
log("rasters at most 300 dpi", all(d <= 300.5 for d in dpis), f"effective dpi {dpis}")
with open(ex.new(f"{CHK}/gates_v2.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["page", "gate", "pass", "measured_new", "measured_current"]); w.writerows(rows)
print(f"{sum(r[2] for r in rows)} of {len(rows)} gates pass")
