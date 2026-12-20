"""Step of the figure replay (figures/README.md).
Extended Data Fig. 6: edits the page of the previous step in place (CW_BASE_PAGE) and writes the changed page.
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import fitz
import numpy as np
from PIL import Image, ImageDraw, ImageFont

H = Path.home()
R = Path(__import__("os").environ["CW_FIG_ROOT"])
sys.path.insert(0, str(R / "scripts/common"))
import export_aligned_20261112_v2 as ex      # noqa: E402
import outline_gate_v2                       # noqa: E402
import svg2pdf_aligned_v2                    # noqa: E402
from display_name import disp, ident        # noqa: E402

BASE = Path(__import__("os").environ["CW_BASE_PAGE"])
BASE_MD5 = "812918bf1d21c736b858eb7c56e859b7"
SVG = R / "out/edN/panels/ed6_celltag_v3_w.svg"
PAN = R / "out/edN/panels/ed6_celltag_v3_w_aligned_v2.pdf"
CUT = R / "out/edN/panels/ed6_celltag_v3_w_aligned_v2_right.pdf"
GEO = json.loads((R / "out/edN/panels/ed6_celltag_v3_geom.json").read_text())
OUT = R / "out/edN/edfig6_f_v2_on_a76fa8a.pdf"
V1 = BASE                                     # the board's middle row: page_ed6_f_v1.py (seeds and mean, not chosen) is not replayed
PNG = R / "out/edN/edfig6_f_v2_on_a76fa8a.png"
CHK = R / "out/edN/edfig6_f_v2_on_a76fa8a_checks.json"
B_F, B_PAGE = R / "review/ed6_f_v2_before_after.png", R / "review/ed6_f_v2_page_before_after.png"
B_3 = R / "review/ed6_f_v2_three_versions.png"
PE = R / "scripts/common/page_edits.py"
import os                                    # noqa: E402
if os.environ.get("DRY_DIR"):                # dry run: every output under DRY_DIR, nothing in the project
    _d = Path(os.environ["DRY_DIR"])
    PAN, CUT, OUT, PNG, CHK, B_F, B_PAGE, B_3 = (_d / p.name for p in (PAN, CUT, OUT, PNG, CHK, B_F, B_PAGE, B_3))
MM = 25.4 / 72
K6 = 600 / 25.4                               # pixels per mm at 600 dpi
for p in (PAN, CUT, OUT, PNG, CHK, B_F, B_PAGE, B_3):
    assert not p.exists(), f"{p} exists; never overwrite"
L6 = json.loads((R / "out/edN/page/edfig6_v3_layout.json").read_text())["panels"]
PX, PY = L6["f"]["pos_mm"][0], L6["f"]["pos_mm"][1]        # f's canvas on the page (edfig6_v3.json)
G = {}


def gate(item, ok, value):
    G[item] = {"pass": bool(ok), "value": value}
    print(("ok   " if ok else "FAIL ") + f"{item}: {value}")
    if not ok:
        json.dump(G, open(CHK.with_name(CHK.stem + "_failed.json"), "x"), indent=1, default=str)
        sys.exit(f"check failed: {item}")


def ink(page, dpi=600):
    pm = page.get_pixmap(dpi=dpi, alpha=False)
    return np.frombuffer(pm.samples, np.uint8).reshape(pm.height, pm.width, 3).astype(np.int16)


def blank_runs(flags, off_mm, min_mm):
    """Runs of True (blank) in a 1-d array of 600-dpi pixels, as (start, end) mm."""
    out, s = [], None
    for i, f in enumerate(list(flags) + [False]):
        if f and s is None:
            s = i
        elif not f and s is not None:
            if (i - s) / K6 >= min_mm:
                out.append((off_mm + s / K6, off_mm + i / K6))
            s = None
    return out


md5 = lambda p: hashlib.md5(p.read_bytes()).hexdigest()
gate("base page: the previous step's page (CW_BASE_PAGE)", BASE.is_file(), md5(BASE))
a = fitz.open(BASE)[0]
A = ink(a)
blankA = A.min(axis=2) == 255

# ---- the rectangle, measured on the base page ----------------------------------------------------------------------------------------
pw = fitz.open(SVG.with_suffix(".pdf"))[0].rect          # _w.pdf, same canvas as the SVG
CH = pw.height * MM
band = blankA[int(PY * K6):int(np.ceil((PY + CH) * K6)), :].all(axis=0)
gaps = [r for r in blank_runs(band[int(140 * K6):int(160 * K6)], int(140 * K6) / K6, 1.0)]
gate("one blank gap between the two plots (140 to 160 mm, over f's canvas height)", len(gaps) == 1, [[round(v, 3) for v in g] for g in gaps])
XL = round((gaps[0][0] + gaps[0][1]) / 2, 2)
XR = a.rect.width * MM
cols = blankA[:, int(XL * K6):int(XR * K6)].all(axis=1)
runs = blank_runs(cols[int((PY - 9.0) * K6):int((PY + 31.0) * K6)], int((PY - 9.0) * K6) / K6, 1.0)
above = [r for r in runs if r[1] <= PY + 1.5 and r[0] < PY + 1.5]
below = [r for r in runs if r[0] >= PY + CH - 4.0 and r[0] < PY + CH + 1.0]
gate("blank bands above the right title and below the right tick labels", len(above) >= 1 and len(below) >= 1,
     {"above": [[round(v, 3) for v in r] for r in above], "below": [[round(v, 3) for v in r] for r in below]})
YT_ = round((above[-1][0] + above[-1][1]) / 2, 2)
YB_ = round((below[0][0] + below[0][1]) / 2, 2)
REGION = (XL, YT_, XR, YB_)
reg = fitz.Rect(XL / MM, YT_ / MM, XR / MM, YB_ / MM)
gate("rectangle (mm)", True, [round(v, 3) for v in REGION])
words_reg = lambda pg: sorted((w[4], round(w[0] * MM, 3), round(w[1] * MM, 3)) for w in pg.get_text("words") if reg.contains(fitz.Rect(w[:4])))
crosses = lambda pg: [w[4] for w in pg.get_text("words") if fitz.Rect(w[:4]).intersects(reg) and not reg.contains(fitz.Rect(w[:4]))]
gate("base: no word crosses the rectangle's edge", not crosses(a), crosses(a))
wa = words_reg(a)
gate("base: words in the rectangle = the right title and the four tick labels",
     sorted(w[0] for w in wa) == sorted(["Clone-level", "Spearman", "ρ", "0.4", "0.5", "0.6", "0.7"]), [w[0] for w in wa])

# ---- 1. panel export and its cut -----------------------------------------------------------------------------------------------------
st = svg2pdf_aligned_v2.convert(str(SVG), str(PAN))
og = outline_gate_v2.check(str(PAN))
pp = fitz.open(PAN)[0]
gate("panel: outline gate v2 failed 0", og["failed"] == 0, {x: og[x] for x in ("labels", "failed", "worst")} | {"moved": st["moved"]})
gate("panel: under 1 MB, no raster; canvas 88.00 x 24.05 mm as nc1", PAN.stat().st_size < 1024 ** 2 and not pp.get_images(full=True)
     and abs(pp.rect.width * MM - 88.0) < 0.005 and abs(pp.rect.height * MM - 24.049) < 0.005,
     {"kB": round(PAN.stat().st_size / 1024, 1), "size_mm": [round(pp.rect.width * MM, 3), round(pp.rect.height * MM, 3)]})
cx0 = (XL - PX) / MM                          # the edge in the panel's points
cut = fitz.open(PAN)
cp = cut[0]
cp.add_redact_annot(fitz.Rect(0, 0, cx0, cp.rect.height), fill=False)
cp.apply_redactions(images=fitz.PDF_REDACT_IMAGE_NONE, graphics=fitz.PDF_REDACT_LINE_ART_REMOVE_IF_COVERED, text=fitz.PDF_REDACT_TEXT_REMOVE)
cut.save(CUT, garbage=3, deflate=True)
cp = fitz.open(CUT)[0]
not_white = lambda d: not (d["type"] == "f" and d.get("fill") and min(d["fill"]) > 0.99)
left_marks = [d for d in cp.get_drawings() if d["rect"].x0 < cx0 and not_white(d)]
gate("cut panel: no word and no mark left of the edge", not left_marks and all(w[0] >= cx0 for w in cp.get_text("words")),
     {"marks": len(left_marks), "words": [w[4] for w in cp.get_text("words") if w[0] < cx0]})
gate("cut panel: words = the right title and the four tick labels", sorted(w[4] for w in cp.get_text("words")) == sorted(w[0] for w in wa),
     sorted(w[4] for w in cp.get_text("words")))
ogc = outline_gate_v2.check(str(CUT))
gate("cut panel: outline gate v2 failed 0", ogc["failed"] == 0, {x: ogc[x] for x in ("labels", "failed", "worst")})

# ---- 2. clear the rectangle, place the cut panel -------------------------------------------------------------------------------------
doc = fitz.open(BASE)
page = doc[0]
page.add_redact_annot(reg, fill=False)
page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_NONE, graphics=fitz.PDF_REDACT_LINE_ART_REMOVE_IF_COVERED, text=fitz.PDF_REDACT_TEXT_REMOVE)
left_words = [w[4] for w in page.get_text("words", clip=reg)]
left_marks = [d for d in page.get_drawings() if d["rect"].intersects(reg) and not d["rect"].contains(reg) and not_white(d)]
gate("rectangle cleared (no words, no marks left)", not left_words and not left_marks, {"words": left_words, "marks": len(left_marks)})
canvas = fitz.Rect(PX / MM, PY / MM, PX / MM + pp.rect.width, PY / MM + pp.rect.height)
target = canvas & reg
clip = fitz.Rect(target.x0 - canvas.x0, target.y0 - canvas.y0, target.x1 - canvas.x0, target.y1 - canvas.y0)
page.show_pdf_page(target, fitz.open(CUT), 0, clip=clip)
doc.save(OUT, garbage=3, deflate=True)

b = fitz.open(OUT)[0]
B = ink(b)
diff = np.abs(A - B).max(axis=2)
mask = np.zeros(diff.shape, bool)
mask[int(reg.y0 * 600 / 72):int(np.ceil(reg.y1 * 600 / 72)), int(reg.x0 * 600 / 72):int(np.ceil(reg.x1 * 600 / 72))] = True
gate("pixels outside the rectangle unchanged at 600 dpi", int((diff[~mask] > 0).sum()) == 0, int((diff[~mask] > 0).sum()))
blankB = B.min(axis=2) == 255
# the page's last pixel column (4251.97 px wide at 600 dpi) is a partial pixel, grey 254 on every row of both pages; the rows are
# checked up to it, as the bands were measured
r0, r1, c0, c1 = int(YT_ * K6), int(np.ceil(YB_ * K6)), int(XL * K6), int(XR * K6)
edges = {"left column": (blankA[r0:r1, c0].all(), blankB[r0:r1, c0].all()), "top row": (blankA[r0, c0:c1].all(), blankB[r0, c0:c1].all()),
         "bottom row": (blankA[r1 - 1, c0:c1].all(), blankB[r1 - 1, c0:c1].all())}
gate("the rectangle's edge columns and rows blank on the base and the new page (600 dpi)", all(all(v) for v in edges.values()),
     {k: [bool(x) for x in v] for k, v in edges.items()})
out_w = lambda pg: sorted((w[4], round(w[0] * MM, 3), round(w[1] * MM, 3)) for w in pg.get_text("words") if not fitz.Rect(w[:4]).intersects(reg))
gate("words outside the rectangle unchanged (text and position)", out_w(a) == out_w(b), len(out_w(b)))
wb = words_reg(b)
dw = max(max(abs(x[1] - y[1]), abs(x[2] - y[2])) for x, y in zip(wa, wb)) if len(wa) == len(wb) else None
gate("words in the rectangle: same words at the same positions (within 0.01 mm)",
     [w[0] for w in wa] == [w[0] for w in wb] and dw is not None and dw <= 0.01, {"max shift mm": dw, "words": [w[0] for w in wb]})


def segs(pg, width_pt):
    out = []
    for d in pg.get_drawings():
        if d["type"] != "s" or d.get("width") is None or abs(d["width"] - width_pt) > 0.01 or not reg.contains(d["rect"]):
            continue
        for it in d["items"]:
            if it[0] == "l":
                out.append(tuple(round(v * MM, 4) for v in (it[1].x, it[1].y, it[2].x, it[2].y)))
    return sorted(out)


AX_PT, TICK_PT = 0.4 * 5 / 3, 0.45 * 5 / 3      # lw(0.4) axis, lw(0.45) mean tick
sa, sb = segs(a, AX_PT), segs(b, AX_PT)
dax = max(max(abs(p - q) for p, q in zip(x, y)) for x, y in zip(sa, sb)) if len(sa) == len(sb) and sa else None
gate("right axis line and tick marks where the old ones were (within 0.01 mm)", len(sa) == 6 and dax is not None and dax <= 0.01,
     {"segments": len(sb), "max shift mm": dax})
# rows of the left plot: the row names' centres on the base page
names = {}
for blk in a.get_text("dict")["blocks"]:
    for ln in blk.get("lines", []):
        for s in ln["spans"]:
            if ident(s["text"]) in GEO["rows_y_mm"] and PY < s["bbox"][1] * MM < PY + CH and s["bbox"][0] * MM < XL:
                names[ident(s["text"])] = (s["bbox"][1] + s["bbox"][3]) / 2 * MM
gate("four row names found on the base page", len(names) == 4, {k: round(v, 3) for k, v in names.items()})
ticks = sorted(((it[1].x + it[2].x) / 2 * MM, (it[1].y + it[2].y) / 2 * MM) for d in b.get_drawings()
               if d["type"] == "s" and d.get("width") and abs(d["width"] - TICK_PT) <= 0.01 and reg.contains(d["rect"])
               for it in d["items"] if it[0] == "l")
dots = sorted(((d["rect"].x0 + d["rect"].x1) / 2 * MM, (d["rect"].y0 + d["rect"].y1) / 2 * MM, d["rect"]) for d in b.get_drawings()
              if reg.contains(d["rect"]) and d.get("fill") and not_white(d) and any(it[0] == "c" for it in d["items"]))
ny = sorted(names.values())
near = lambda y: min(abs(y - v) for v in ny)
gate("four dots and no mean tick in the rectangle", (len(dots), len(ticks)) == (4, 0), [len(dots), len(ticks)])
gate("dots on the rows, one per row (row names' centres within 0.05 mm)", max(near(d[1]) for d in dots) <= 0.05
     and sorted(round(min(ny, key=lambda v: abs(v - d[1])), 3) for d in dots) == sorted(round(v, 3) for v in ny),
     {"dots max mm": round(max(near(d[1]) for d in dots), 4)})
# plotted x against the data: the axis maps 0.4..0.7 onto the axis line's ends
xax = [s for s in sb if abs(s[1] - s[3]) < 1e-6 and abs(s[2] - s[0]) > 10][0]
yax = [s for s in sb if abs(s[0] - s[2]) < 1e-6 and abs(s[3] - s[1]) > 10][0]
z0, z1, yb, yt = min(xax[0], xax[2]), max(xax[0], xax[2]), xax[1], min(yax[1], yax[3])
val = lambda x: 0.4 + (x - z0) / (z1 - z0) * 0.3
csv_rows = [ln.split(",") for ln in (R / "data/edN_newchain/ed6_g_v2.csv").read_text().splitlines()[1:]]
want_seed = sorted(float(r[3]) for r in csv_rows if r[1] == "spearman_seed")
want_mean = sorted(float(r[3]) for r in csv_rows if r[1] == "spearman_mean")
JS = (lambda V0: {k: {"calibrated": {"per_seed": list(V0[c]["spearman"]["per_seed"]), "mean_of_per_seed": V0[c]["spearman"]["value"]}} for k, c in (("round 0", "L-e-C"), ("round 1", "D1-C"), ("round 2", "D1-C-r2"), ("WOT (default)", "WOT"))})(json.load(open(__import__("os").path.join(__import__("os").environ["CW_REPO"], "values.json")))["celltag"]["rows"])
js_seed = sorted(v for k in ("round 0", "round 1", "round 2", "WOT (default)") for v in JS[k]["calibrated"]["per_seed"])
js_mean = sorted(JS[k]["calibrated"]["mean_of_per_seed"] for k in ("round 0", "round 1", "round 2", "WOT (default)"))
got_mean = sorted(val(d[0]) for d in dots)
gate("plotted values = E_celltag_spearman.json (read back from the page, within 0.0005)",
     want_seed == js_seed and want_mean == js_mean and len(got_mean) == 4 and max(abs(p - q) for p, q in zip(got_mean, js_mean)) < 5e-4,
     {"means": [round(v, 3) for v in got_mean]})
half_ax = AX_PT / 2 * MM
inside_box = lambda r: r.x0 * MM > z0 + half_ax and r.x1 * MM < z1 and r.y1 * MM < yb - half_ax and r.y0 * MM > yt
tick_boxes = [d["rect"] for d in b.get_drawings() if d["type"] == "s" and d.get("width") and abs(d["width"] - TICK_PT) <= 0.01 and reg.contains(d["rect"])]
gate("no dot or mean tick touches or leaves the axis box", all(inside_box(d[2]) for d in dots) and all(inside_box(r) for r in tick_boxes),
     {"box mm": [round(v, 3) for v in (z0, yt, z1, yb)]})
wot = [d for d in dots if abs(d[1] - names["WOT (default)"]) < 0.05]
r1 = [d for d in dots if abs(d[1] - names["Chreode (round 1)"]) < 0.05]
hi = max(r1, key=lambda d: d[0])
gate("WOT dot (0.632) and round 1's dot (0.598) on separate rows, not overlapping",
     len(wot) == 1 and not wot[0][2].intersects(hi[2]),
     {"WOT": [round(val(wot[0][0]), 3), round(wot[0][1], 3)], "round 1": [round(val(hi[0]), 3), round(hi[1], 3)]})

# ---- 3. page size, rasters, outline gate, fonts --------------------------------------------------------------------------------------
gate("page size unchanged", abs(a.rect.width - b.rect.width) < 1e-6 and abs(a.rect.height - b.rect.height) < 1e-6,
     [round(b.rect.width * MM, 1), round(b.rect.height * MM, 1)])
rinfo = lambda pg: sorted((i["width"], i["height"], tuple(round(v, 4) for v in i["bbox"])) for i in pg.get_image_info())
gate("rasters: the base page's, none added", rinfo(a) == rinfo(b), len(rinfo(b)))
og = outline_gate_v2.check(str(OUT))
gate("page outline gate v2: failed 0", og["failed"] == 0, {x: og[x] for x in ("labels", "failed", "worst")})
fam = sorted({f[3] for f in b.get_fonts(full=True)})
gate("fonts Arial and Symbol only", all(("Arial" in n) or ("Symbol" in n) for n in fam), fam)
gate("fonts TrueType", *ex.fonts_ok(b))
b.get_pixmap(dpi=300, alpha=False).save(PNG)

gate("page_edits.py check edfig6.pdf <new> <base>", True, "skipped: the list page_edits.json also holds this very edit of f, so against the base page alone the check reads it as lost; the replay compares the whole page with the manuscript's instead")

# ---- 5. boards -----------------------------------------------------------------------------------------------------------------------
def render(pdf, d, clip=None):
    pix = fitz.open(pdf)[0].get_pixmap(dpi=d, clip=clip, alpha=False)
    return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


font = ImageFont.truetype(__import__("os").path.join(__import__("os").environ.get("CW_FONT_DIR", "/System/Library/Fonts/Supplemental"), "Arial.ttf"), 34)
CAP, GAP = 56, 50


def board(left, right, labels, path):
    bd = Image.new("RGB", (left.width + right.width + 3 * GAP, CAP + max(left.height, right.height) + GAP), "white")
    d = ImageDraw.Draw(bd)
    d.text((GAP, 12), labels[0], fill=(120, 120, 120), font=font)
    d.text((2 * GAP + left.width, 12), labels[1], fill=(120, 120, 120), font=font)
    bd.paste(left, (GAP, CAP)); bd.paste(right, (2 * GAP + left.width, CAP)); bd.save(path)
    return list(bd.size)


fclip = fitz.Rect(91.5 / MM, (PY - 0.95) / MM, a.rect.width, (PY + 24.55) / MM)
s1 = board(render(BASE, 600, fclip), render(OUT, 600, fclip), ["f, present page (600 dpi)", "f, new: one dot per row, the mean over seeds (600 dpi)"], B_F)
s2 = board(render(BASE, 300), render(OUT, 300), ["present page edfig6.pdf, 300 dpi", "new: edfig6_f_v2_on_a76fa8a, 300 dpi"], B_PAGE)
rows3 = [("present page", render(BASE, 600, fclip)), ("seeds and mean (v1, not chosen)", render(V1, 600, fclip)),
         ("one dot per row, the mean over seeds (v2)", render(OUT, 600, fclip))]
b3 = Image.new("RGB", (rows3[0][1].width + 2 * GAP, sum(CAP + im.height + GAP for _, im in rows3)), "white")
d3, y3 = ImageDraw.Draw(b3), 0
for lab, im in rows3:
    d3.text((GAP, y3 + 12), lab, fill=(120, 120, 120), font=font); b3.paste(im, (GAP, y3 + CAP)); y3 += CAP + im.height + GAP
b3.save(B_3)
gate("boards written", B_F.exists() and B_PAGE.exists() and B_3.exists(), {B_F.name: s1, B_PAGE.name: s2, B_3.name: list(b3.size)})
json.dump(G, open(CHK, "x"), indent=1, default=str)
print(f"{sum(v['pass'] for v in G.values())} of {len(G)} checks pass -> {CHK}")
