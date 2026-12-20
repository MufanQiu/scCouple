"""Step of the figure replay (figures/README.md).
Fig. 6: edits the page of the previous step in place (CW_BASE_PAGE) and writes the changed page.
"""
import json
import subprocess
import sys
from pathlib import Path

import fitz
import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw

H = Path.home()
R = Path(__import__("os").environ["CW_FIG_ROOT"])
sys.path.insert(0, str(R / "scripts/common"))
sys.path.insert(0, str(R / "scripts/tools"))
import outline_gate_v2                       # noqa: E402
import replace_panel_copy_v4 as tool         # noqa: E402
import svg2pdf_aligned_v2                    # noqa: E402
from display_name import disp               # noqa: E402

OVL = None
WORK = R / "out/fig6N/work/v15"; WORK.mkdir(parents=True, exist_ok=True)
BASE = Path(__import__("os").environ["CW_BASE_PAGE"])
SVG = {"c": R / "out/fig6N/panels/fig6N_c_v11_w.svg", "d": R / "out/fig6N/panels/fig6N_d_v1i_w.svg",
       "f": R / "out/fig6N/panels/fig6N_f_v3_w.svg"}
PAN = {"c": R / "out/fig6N/panels/fig6N_c_v11_w_aligned_v2.pdf", "d": R / "out/fig6N/panels/fig6N_d_v1i_w_aligned_v2.pdf",
       "e": R / "out/fig6N/panels/fig6N_e_from_ef460f1.pdf", "f": R / "out/fig6N/panels/fig6N_f_v3_w_aligned_v2.pdf"}
FLAB = R / "out/fig6N/panels/fig6N_f_v3_dirlabels_aligned_v2.pdf"    # v14: f v3's four direction labels only
FGEOM = json.load(open(R / "out/fig6N/fig6N_f_v3_geom.json"))
TRIAL = WORK / "fig6N_v15_trial_dy0.pdf"
MID = WORK / "fig6N_v15_row_only.pdf"                                 # v14: row c-d-e replaced, before the f labels
OUT = R / "out/fig6N/fig6N_v15_on_ef460f1.pdf"
CHK = R / "out/fig6N/fig6N_v15_on_ef460f1_checks.json"
V7 = R / "out/fig6N/fig6N_v14_on_ef460f1.pdf"                   # v15: the before/after board and the pixel check compare with v14
BOARD_PAGE, BOARD_BA, BOARD_ROW = (R / f"review/fig6_v15_{n}.png" for n in ("page", "before_after", "row_cde"))
MM = 25.4 / 72
for p in (TRIAL, MID, OUT, CHK, BOARD_PAGE, BOARD_BA, BOARD_ROW, PAN["d"]):
    assert not p.exists(), f"{p} exists; never overwrite"
for p in (PAN["f"], FLAB, V7):                                       # v15: reused as v14 wrote them
    assert p.exists(), f"{p} missing"
WORK.mkdir(parents=True, exist_ok=True)
BAND_TOP, BAND_AXIS = 85.861, 113.413        # e's plot top and x-axis line on the base page (its y-axis line, measured)
GAP = 3.0                                    # mm between canvases
G = {}


def gate(item, ok, value):
    G[item] = {"pass": bool(ok), "value": value}
    print(("ok   " if ok else "FAIL ") + f"{item}: {value}")


def git(*a):
    return subprocess.run(["git", "-C", str(OVL), *a], capture_output=True, text=True, check=True).stdout.strip()


def ink_rows(pdf, y0, y1, x0=0.0, x1=180.0, dpi=600):
    """mm of every pixel row holding ink (grey < 245) in a strip of the page."""
    pg = fitz.open(pdf)[0]
    pix = pg.get_pixmap(dpi=dpi, clip=fitz.Rect(x0 / MM, y0 / MM, x1 / MM, y1 / MM), colorspace=fitz.csGRAY, alpha=False)
    A = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width)
    return [y0 + (r + 0.5) * 25.4 / dpi for r in np.where((A < 245).any(axis=1))[0]]


gate("base page: the previous step's page (CW_BASE_PAGE)", BASE.is_file(), BASE.name)

# ---- 1. panel exports ----------------------------------------------------------------------------------------------------------------
for k in "cdf":
    cnt = svg2pdf_aligned_v2.convert(str(SVG[k]), str(PAN[k])) if k == "d" else "reused (page v13 / v14)"   # v15: d v1i exported; f v3 as v14 exported it
    og = outline_gate_v2.check(str(PAN[k]))
    gate(f"panel {k}: outline gate v2 failed 0", og["failed"] == 0, {x: og[x] for x in ("labels", "failed", "worst", "skipped", "unpaired")} | {"export": cnt})
    pp = fitz.open(PAN[k])[0]
    gate(f"panel {k}: under 1 MB, no raster", PAN[k].stat().st_size < 1024 ** 2 and not pp.get_images(full=True),
         {"kB": round(PAN[k].stat().st_size / 1024, 1), "size_mm": [round(pp.rect.width * MM, 3), round(pp.rect.height * MM, 3)]})

# ---- 2. e, unchanged, as its own PDF --------------------------------------------------------------------------------------------------
a = fitz.open(BASE)[0]
boxes0 = tool.letter_boxes(a)
row_top = boxes0["c"].y0 * MM
eb = boxes0["e"]
KEEP_E = (eb.x0 * MM, eb.y0 * MM, 179.5, 121.0)          # e's ink ends at 178.9 mm (plot) and 118.4 mm (category lines)
if not PAN["e"].exists():                                # v9: v8's crop is reused
    tool.crop_panel(BASE, "e", KEEP_E, PAN["e"])
pe = fitz.open(PAN["e"])[0]
ew_crop = sorted(w[4] for w in pe.get_text("words"))
ew_base = sorted(w[4] for w in a.get_text("words") if fitz.Rect(*[v / MM for v in KEEP_E]).contains(fitz.Point((w[0] + w[2]) / 2, (w[1] + w[3]) / 2))
                 and not (w[4] == "e" and abs(w[0] - eb.x0) < 0.5))
gate("e cropped: its words equal the base page's words in the rectangle, without the letter", ew_crop == ew_base, {"words": len(ew_crop), "keep_mm": KEEP_E})
gate("e cropped: no raster", not pe.get_images(full=True), len(pe.get_images(full=True)))

# ---- 3. trial at DY = 0 and the row's shift ------------------------------------------------------------------------------------------
pc, pd = fitz.open(PAN["c"])[0], fitz.open(PAN["d"])[0]
X_MID = round(pc.rect.width * MM + GAP, 3)                  # v12: the clone groups (content e, letter d) in the middle
E_W = KEEP_E[2] - KEEP_E[0]
X_RIGHT = round(X_MID + E_W + GAP, 3)                       # v12: the marker genes (content d, letter e) at the right
x_d = X_MID                                                 # where c's box ends (names check)
gate("v12 positions: c | clone groups (letter d) | marker genes (letter e); canvases 3.0 mm apart; right edge 179.5 mm",
     abs(X_RIGHT + pd.rect.width * MM - 179.5) < 0.01,
     {"c_w": round(pc.rect.width * MM, 3), "x_mid": X_MID, "clone_groups_w": round(E_W, 3), "x_right": X_RIGHT, "marker_w": round(pd.rect.width * MM, 3)})


def items(dy):
    return [("c", PAN["c"], 0.0, row_top + dy), ("d", PAN["e"], X_MID, KEEP_E[1] + dy), ("e", PAN["d"], X_RIGHT, row_top + dy)]


tool.replace_row(BASE, items(0.0), TRIAL)
b_bottom = max(ink_rows(BASE, 60.0, 77.9))
f_top = min(ink_rows(BASE, 124.5, 140.0))
r_top0 = min(ink_rows(TRIAL, 77.0, 90.0))
r_bot0 = max(ink_rows(TRIAL, 100.0, 124.5))
above0, below0 = r_top0 - b_bottom, f_top - r_bot0
DY = round((below0 - above0) / 2 / 0.05) * 0.05
gate("row shift DY (mm): half the difference of the gaps at DY = 0", 0 <= DY <= 3.5,
     {"row_b_bottom": round(b_bottom, 2), "row_top_dy0": round(r_top0, 2), "row_bottom_dy0": round(r_bot0, 2), "row_f_top": round(f_top, 2),
      "gap_above_dy0": round(above0, 2), "gap_below_dy0": round(below0, 2), "DY": DY})

# ---- 4. the page ---------------------------------------------------------------------------------------------------------------------
rec = tool.replace_row(BASE, items(DY), MID, letter_dy_mm=DY)          # v14: to MID; the f labels follow in 4b
chk = tool.check_row(BASE, MID, rec)
gate("check_row(): pixels outside the row unchanged at 600 dpi", chk["pixels_changed_outside_region"] == 0, chk["pixels_changed_outside_region"])
gate("check_row(): words outside the row unchanged", chk["words_outside_same"], chk["words_outside_same"])
gate("check_row(): words in the row = the new panels' words + letters c, d, e", chk["words_in_region_are_new_panels_and_letters"], True)
gate("region and placements (mm)", True, {"region": [round(v * MM, 3) for v in rec["region_pt"]],
     "placed": {k: [round(v * MM, 3) for v in r] for k, r in rec["placed_pt"].items()},
     "letters": {k: [round(v * MM, 3) for v in o] for k, o in rec["letter_origin_pt"].items()}})
# ---- 4b. f (v14): f v3's four direction labels onto the page's own f -----------------------------------------------------------------
mid = fitz.open(MID)[0]
fp = fitz.open(PAN["f"])[0]
FX, FY = 0.0, mid.rect.height * MM - FGEOM["H"]                 # f's canvas: x 0, ending at the page's bottom (as placed on page v4)
gate("f v3 export: canvas = f v3 geometry (mm)", abs(fp.rect.width * MM - FGEOM["W"]) < 0.01 and abs(fp.rect.height * MM - FGEOM["H"]) < 0.01,
     {"export": [round(fp.rect.width * MM, 3), round(fp.rect.height * MM, 3)], "geom": [FGEOM["W"], FGEOM["H"]], "canvas_origin_on_page": [FX, round(FY, 3)]})
CLIP_F = fitz.Rect(0, (FY - 0.5) / MM, mid.rect.width, mid.rect.height)


def f_titles(pg, dy, clip):
    """'Gene raised', 'Gene lowered': x of the first glyph's origin, right end of the last glyph's box, baseline (mm, canvas frame)."""
    out = {}
    for t in pg.get_texttrace():
        s = "".join(chr(c[0]) for c in t["chars"])
        if s in ("Generaised", "Genelowered") and clip.contains(fitz.Point(*t["chars"][0][2])):
            out[s] = [round(t["chars"][0][2][0] * MM - FX, 3), round(t["chars"][-1][3][2] * MM - FX, 3), round(t["chars"][0][2][1] * MM - dy, 3)]
    return out


def f_axes(pg, dy, clip):
    """black horizontal lines longer than 30 mm (the two x-axis lines): left end, right end, y (mm, canvas frame)."""
    out = []
    for dr in pg.get_drawings():
        if dr.get("color") is None or max(dr["color"]) > 0.01 or not dr.get("width"):
            continue
        for it in dr["items"]:
            if it[0] == "l" and clip.contains(it[1]) and clip.contains(it[2]) and abs(it[1].y - it[2].y) < 1e-3 and abs(it[1].x - it[2].x) * MM > 30:
                out.append([round(min(it[1].x, it[2].x) * MM - FX, 3), round(max(it[1].x, it[2].x) * MM - FX, 3), round(it[1].y * MM - dy, 3)])
    return sorted(out)


geo_page = {"titles": f_titles(mid, FY, CLIP_F), "axes": f_axes(mid, FY, CLIP_F)}
geo_v3 = {"titles": f_titles(fp, 0.0, fp.rect), "axes": f_axes(fp, 0.0, fp.rect)}
offs = {"titles": {k: [round(a - b, 3) for a, b in zip(geo_page["titles"].get(k, [99] * 3), v)] for k, v in geo_v3["titles"].items()},
        "axes": [[round(a - b, 3) for a, b in zip(p, q)] for p, q in zip(geo_page["axes"], geo_v3["axes"])]}
geo_ok = (sorted(geo_page["titles"]) == sorted(geo_v3["titles"]) == ["Genelowered", "Generaised"] and len(geo_page["axes"]) == len(geo_v3["axes"]) == 2
          and max(abs(v) for vs in list(offs["titles"].values()) + offs["axes"] for v in vs) <= 0.1)
gate("f on the page has f v3's geometry: titles (x0, x1, baseline) and x-axis ends within 0.1 mm (offsets page - v3, mm)", geo_ok,
     {"page": geo_page, "v3": geo_v3, "offsets": offs})
if not geo_ok:
    sys.exit(f"STOP: the page's f does not have f v3's geometry; offsets (mm) {offs}")

# the four labels of f v3, from its export: their glyph boxes (font metrics) and arrows, in the canvas frame
GBOX = {}


def char_ink(t):
    base = t["font"].split("+")[-1]
    path = {"ArialMT": "Arial.ttf"}[base]
    if base not in GBOX:
        tt = TTFont(__import__("os").path.join(__import__("os").environ.get("CW_FONT_DIR", "/System/Library/Fonts/Supplemental"), path))
        upm, glyf, cmap = tt["head"].unitsPerEm, tt["glyf"], tt.getBestCmap()
        GBOX[base] = {c: (glyf[g].xMin / upm, glyf[g].yMin / upm, glyf[g].xMax / upm, glyf[g].yMax / upm) for c, g in cmap.items() if glyf[g].numberOfContours != 0}
    xs, ys = [], []
    for code, _g, (ox, oy), _bb in t["chars"]:
        if code in GBOX[base]:
            x0, y0, x1, y1 = GBOX[base][code]
            xs += [ox + t["size"] * x0, ox + t["size"] * x1]; ys += [oy - t["size"] * y1, oy - t["size"] * y0]
    return fitz.Rect(min(xs), min(ys), max(xs), max(ys))


XLF = {"up1": FGEOM["X0"], "down1": FGEOM["X0"] + FGEOM["PW"] + 4.0}           # f v3: plots' left edges (GP 4.0 mm)
words_v3 = {}
for t in fp.get_texttrace():
    s = "".join(chr(c[0]) for c in t["chars"])
    if s in ("monocyte", "neutrophil"):
        words_v3.setdefault(s, []).append(char_ink(t))
for s in words_v3:
    words_v3[s].sort(key=lambda r: r.x0)
gate("f v3: two 'monocyte' and two 'neutrophil' on the title baseline", {k: len(v) for k, v in words_v3.items()} == {"monocyte": 2, "neutrophil": 2}, {k: len(v) for k, v in words_v3.items()})
KEEP = []                                                                        # label boxes in the canvas frame (pt): arrow + word
for i, r in enumerate(("up1", "down1")):
    xl, xr = XLF[r] / MM, (XLF[r] + FGEOM["PW"]) / MM
    KEEP.append(fitz.Rect(xl - 0.6 / MM, 0, words_v3["monocyte"][i].x1 + 0.3 / MM, 2.65 / MM))
    KEEP.append(fitz.Rect(words_v3["neutrophil"][i].x0 - 0.3 / MM, 0, xr + 0.6 / MM, 2.65 / MM))
gate("label boxes inside the canvas and above the plots' first row (2.8 mm)", all(fp.rect.contains(k) for k in KEEP), [[round(v * MM, 2) for v in k] for k in KEEP])
# v15: the labels-only export is v14's file (FLAB), reused unchanged; the gates below are run on it again
fl = fitz.open(FLAB)[0]
fl_draw = fl.get_drawings()
union_keep = lambda r: any(k.contains(r) for k in KEEP)
gate("labels-only export: words are the four labels, every mark inside a label box, four arrow heads, no raster",
     sorted(w[4] for w in fl.get_text("words")) == ["monocyte", "monocyte", "neutrophil", "neutrophil"]
     and all(union_keep(d["rect"]) for d in fl_draw) and sum(1 for d in fl_draw if d.get("fill") and d["items"] and d["items"][0][0] == "l"
                                                                and len(d["items"]) >= 2 and d["rect"].width * MM < 1.0) >= 4
     and not fl.get_images(full=True),
     {"words": sorted(w[4] for w in fl.get_text("words")), "marks": len(fl_draw), "kB": round(FLAB.stat().st_size / 1024, 1)})
og = outline_gate_v2.check(str(FLAB))
gate("labels-only export: outline gate v2 failed 0", og["failed"] == 0, {x: og[x] for x in ("labels", "failed", "worst", "skipped", "unpaired")})
# new elements (e export and the labels): strokes >= 0.5 pt but the 0.2-pt text outlines; text >= 5 pt, Arial
for nm, pdf in (("e export (d v1i)", PAN["d"]), ("f labels", FLAB)):
    pg_ = fitz.open(pdf)[0]
    ogn = outline_gate_v2.check(str(pdf))
    wd = [round(d["width"], 3) for d in pg_.get_drawings() if d["type"] in ("s", "fs") and d.get("width") is not None]
    thin = [w for w in wd if w < 0.5 - 1e-6]
    gate(f"{nm}: strokes >= 0.5 pt, besides the 0.2-pt text outlines (one per label of the outline gate)",
         set(thin) <= {0.2} and len(thin) == ogn["labels"], {"min_other": min([w for w in wd if w >= 0.5 - 1e-6] or [None]), "outlines_0.2": len(thin), "labels": ogn["labels"]})
    tx = [(t["font"].split("+")[-1], round(t["size"], 2)) for t in pg_.get_texttrace()]
    gate(f"{nm}: text >= 5 pt, Arial", all(sz >= 5.0 and f.startswith("Arial") for f, sz in tx), sorted(set(tx)))

# lay the labels over f's canvas; the page changes only inside the label boxes
doc = fitz.open(MID); pgo = doc[0]
pgo.show_pdf_page(fitz.Rect(FX / MM, FY / MM, FX / MM + fl.rect.width, FY / MM + fl.rect.height), fitz.open(FLAB), 0)
doc.save(OUT, garbage=3, deflate=True)
KEEP_PG = [fitz.Rect(k.x0 + FX / MM, k.y0 + FY / MM, k.x1 + FX / MM, k.y1 + FY / MM) for k in KEEP]
pa_, pb_ = (fitz.open(p)[0].get_pixmap(dpi=600, alpha=False) for p in (MID, OUT))
DA = np.abs(np.frombuffer(pa_.samples, np.uint8).reshape(pa_.height, pa_.width, 3).astype(np.int16)
            - np.frombuffer(pb_.samples, np.uint8).reshape(pb_.height, pb_.width, 3).astype(np.int16)).max(axis=2)
mask = np.zeros(DA.shape, bool)
for k in KEEP_PG:
    mask[int(k.y0 * 600 / 72) - 2:int(np.ceil(k.y1 * 600 / 72)) + 2, int(k.x0 * 600 / 72) - 2:int(np.ceil(k.x1 * 600 / 72)) + 2] = True
gate("labels: pixels changed only inside the four label boxes at 600 dpi (outside, inside)", int((DA[~mask] > 0).sum()) == 0 and int((DA[mask] > 0).sum()) > 0,
     [int((DA[~mask] > 0).sum()), int((DA[mask] > 0).sum())])
o_pg = fitz.open(OUT)[0]
gate("labels: words of the page = the row page's + the four labels", sorted(w[4] for w in o_pg.get_text("words"))
     == sorted([w[4] for w in mid.get_text("words")] + ["monocyte", "monocyte", "neutrophil", "neutrophil"]), True)
lab_marks = []                                                                   # every label element on the page (pt)
for t in o_pg.get_texttrace():
    s = "".join(chr(c[0]) for c in t["chars"])
    if s in ("monocyte", "neutrophil") and t["type"] == 0:
        lab_marks.append(("text " + s, char_ink(t), round(t["chars"][0][2][1] * MM - FY, 3)))
for d in fl_draw:
    r = d["rect"]
    lab_marks.append(("arrow", fitz.Rect(r.x0 + FX / MM, r.y0 + FY / MM, r.x1 + FX / MM, r.y1 + FY / MM), None))
gate("labels on the page: baselines = the titles' baseline (mm, canvas frame)", all(abs(m[2] - geo_page["titles"]["Generaised"][2]) < 0.01 for m in lab_marks if m[2] is not None)
     and sum(1 for m in lab_marks if m[2] is not None) == 4, sorted({m[2] for m in lab_marks if m[2] is not None}))
heads = sorted((round((d["rect"].x0 + FX / MM) * MM, 3), round((d["rect"].x1 + FX / MM) * MM, 3)) for d in fl_draw
               if d.get("fill") and d["rect"].width * MM < 1.0 and d["rect"].height * MM > 0.2)
ends = sorted(v for a in geo_page["axes"] for v in a[:2])
gate("labels: arrow tips at the plots' left and right ends (x-axis line ends, within 0.1 mm)",
     len(heads) == 4 and all(abs(t - e) <= 0.1 for t, e in zip([heads[0][0], heads[1][1], heads[2][0], heads[3][1]], ends)), {"heads": heads, "axis_ends": ends})


def rect_gap(a, b):
    dx = max(0.0, max(a.x0, b.x0) - min(a.x1, b.x1)); dy = max(0.0, max(a.y0, b.y0) - min(a.y1, b.y1))
    return (dx * dx + dy * dy) ** 0.5 * MM


others = []                                                                      # everything already on the page near f's title line
win = fitz.Rect(0, (FY - 3) / MM, mid.rect.width, (FY + 8) / MM)
for d in mid.get_drawings():
    if d["rect"].intersects(win) and not (d.get("fill") and min(d["fill"]) > 0.99 and not d.get("color")):
        others.append(("mark", d["rect"]))
for t in mid.get_texttrace():
    for c in t["chars"]:
        if fitz.Rect(c[3]).intersects(win) and chr(c[0]).strip():
            others.append(("text " + chr(c[0]), fitz.Rect(c[3])))
near = min(((rect_gap(m[1], o[1]), m[0], o[0], [round(v * MM, 2) for v in o[1]]) for m in lab_marks for o in others), key=lambda z: z[0])
gate("labels clear everything already on the page by at least 1.0 mm (nearest: gap mm, label, element, its box mm)", near[0] >= 1.0,
     [round(near[0], 2), near[1], near[2], near[3]])
f_top_out = min(ink_rows(OUT, 124.5, 140.0))
gate("f's ink top unchanged by the labels (mm)", abs(f_top_out - f_top) <= 0.05, {"base": round(f_top, 3), "v15": round(f_top_out, 3)})

above, below = min(ink_rows(OUT, 77.0, 92.0)) - b_bottom, f_top - max(ink_rows(OUT, 100.0, 124.5))
gate("gaps above and under the row equal within 0.1 mm (mm)", abs(above - below) <= 0.1, {"above": round(above, 2), "below": round(below, 2)})

# ---- 5. page size, rasters, outline gate ---------------------------------------------------------------------------------------------
b = fitz.open(OUT)[0]
size = [round(b.rect.width * MM, 1), round(b.rect.height * MM, 1)]
gate("page size unchanged, 180.0 x 182.3 mm", size == [180.0, 182.3], size)


def rasters(pg):
    return sorted([{"px": [img[2], img[3]], "rect_mm": [round(v * MM, 2) for v in r]} for img in pg.get_images(full=True)
                   for r in pg.get_image_rects(img[0])], key=lambda d: d["rect_mm"])


gate("rasters: the base page's, none added", rasters(a) == rasters(b), len(rasters(b)))
og = outline_gate_v2.check(str(OUT))
gate("page outline gate v2: failed 0", og["failed"] == 0, {x: og[x] for x in ("labels", "failed", "worst", "skipped", "unpaired")})

# ---- 6. band table -------------------------------------------------------------------------------------------------------------------
row = fitz.Rect(0, (row_top - 1) / MM, 180 / MM, 124.5 / MM)
hl, vl = [], []
for dr in b.get_drawings():
    if dr.get("color") is None or max(dr["color"]) > 0.01 or not dr.get("width"):
        continue
    for it in dr["items"]:
        if it[0] != "l" or not (row.contains(it[1]) and row.contains(it[2])):
            continue
        p, q = it[1], it[2]
        if abs(p.y - q.y) < 1e-3 and abs(p.x - q.x) * MM > 10:
            hl.append((min(p.x, q.x) * MM, max(p.x, q.x) * MM, p.y * MM))
        if abs(p.x - q.x) < 1e-3 and abs(p.y - q.y) * MM > 10:
            vl.append((p.x * MM, min(p.y, q.y) * MM, max(p.y, q.y) * MM))
plots = []
for x, ytop, ybot in sorted(vl):
    axis = [h for h in hl if abs(h[0] - x) < 0.6 and abs(h[2] - ybot) < 0.6]
    if axis:
        plots.append({"x0": round(x, 2), "x1": round(axis[0][1], 2), "top": round(ytop, 3), "axis": round(axis[0][2], 3)})
panel_of = lambda x: "c" if x < X_MID else ("e" if x < X_RIGHT else "d")   # content names: e = clone groups, d = marker genes
for pl in plots:
    pl["panel"] = panel_of(pl["x0"])
tops, axes = [p["top"] for p in plots], [p["axis"] for p in plots]
gate("band: five plots (c, the clone groups, the marker panel's three)", [p["panel"] for p in plots] == ["c", "e", "d", "d", "d"], plots)
gate("band: every plot top = e's plot top + DY within 0.05 mm", max(abs(t - (BAND_TOP + DY)) for t in tops) <= 0.05,
     {"want": round(BAND_TOP + DY, 3), "tops": tops})
gate("band: every x-axis line = e's + DY within 0.05 mm", max(abs(t - (BAND_AXIS + DY)) for t in axes) <= 0.05,
     {"want": round(BAND_AXIS + DY, 3), "axes": axes})
spans = []
for blk in b.get_text("dict")["blocks"]:
    for ln in blk.get("lines", []):
        for s in ln["spans"]:
            o = s["origin"]
            if s["text"].strip() and row.contains(fitz.Point(*o)):
                spans.append((panel_of(o[0] * MM), s["text"].strip(), round(o[0] * MM, 2), round(o[1] * MM, 3), round(s["size"], 2)))
base_of = lambda pnl, texts: sorted({s[3] for s in spans if s[0] == pnl and s[1] in texts})
hdr = {"d titles (bottom lines)": base_of("d", ("Information gain", "AUC", "clonal fate bias")),
       "e numbers row": base_of("e", ("+0.250*", "+0.193*", "+0.069", "−0.022")),
       "letters": sorted({s[3] for s in spans if s[4] == 8.0})}
F1 = {"c x tick labels": sorted({s[3] for s in spans if s[0] == "c" and s[3] > BAND_AXIS + DY and s[1] in ("−0.4", "−0.2", "0", "0.2", "0.4")}),
      "e first category line": base_of("e", ("Monocyte,", "Neither", "Neutrophil,", "Both"))}
ftr = {"d key": base_of("d", disp(("Marker genes", "Chreode (round 0)", "Chreode (round 2)"))),
       "c x title": base_of("c", ("with predicted fate bias",)), "e second category line": base_of("e", ("no neutrophil", "no monocyte"))}
gate("footer line 1: c's x tick labels on e's first category line (within 0.05 mm)", max(sum(F1.values(), [])) - min(sum(F1.values(), [])) <= 0.05, F1)
hdr["c line 2"] = base_of("c", disp(("Chreode (round 0): 0.46; WOT (default): 0.47",)))
hdr["c line 1"] = base_of("c", ("Rank correlation, 6,452 genes: 0.72",))
hdr["e 'Round 2 - round 0'"] = sorted({s[3] for s in spans if s[0] == "e" and s[1].startswith("Round 2")})
row2 = hdr["d titles (bottom lines)"] + hdr["e numbers row"] + hdr["c line 2"]
row2 = hdr["d titles (bottom lines)"] + hdr["e numbers row"]
gate("header: d's titles on e's numbers row (one baseline within 0.05 mm)", max(row2) - min(row2) <= 0.05, hdr)
gate("header: c's first line on the letters' baseline, its second 2.09 mm under it (within 0.05 mm)", len(hdr["c line 1"]) == 1
     and len(hdr["c line 2"]) == 1 and abs(hdr["c line 1"][0] - hdr["letters"][0]) <= 0.05
     and abs(hdr["c line 2"][0] - hdr["c line 1"][0] - 2.09) <= 0.05, [hdr["letters"], hdr["c line 1"], hdr["c line 2"]])
gate("footer line 2: d's key and c's x title on e's second category line (within 0.05 mm)",
     max(sum(ftr.values(), [])) - min(sum(ftr.values(), [])) <= 0.05, ftr)
gate("letters c, d, e on one baseline", len(hdr["letters"]) == 1, hdr["letters"])
canv = {"c": [0.0, round(pc.rect.width * MM, 3)], "m": [X_MID, round(X_MID + E_W, 3)], "r": [X_RIGHT, round(X_RIGHT + pd.rect.width * MM, 3)]}
gate("canvas gaps c-d and d-e (mm)", abs(canv["m"][0] - canv["c"][1] - GAP) < 0.01 and abs(canv["r"][0] - canv["m"][1] - GAP) < 0.01,
     {"canvases": canv, "gaps": [round(canv["m"][0] - canv["c"][1], 3), round(canv["r"][0] - canv["m"][1], 3)]})

# ---- 7. names of c clear (page vector data) -------------------------------------------------------------------------------------------
box_c = fitz.Rect(0, (row_top + DY) / MM, x_d / MM, 124.5 / MM)
FONT = {}


def glyph_boxes(fontname):
    base = fontname.split("+")[-1]
    path = {"ArialMT": "Arial.ttf", "Arial-ItalicMT": "Arial Italic.ttf"}[base]
    if base not in FONT:
        tt = TTFont(__import__("os").path.join(__import__("os").environ.get("CW_FONT_DIR", "/System/Library/Fonts/Supplemental"), path))
        upm, glyf, cmap = tt["head"].unitsPerEm, tt["glyf"], tt.getBestCmap()
        FONT[base] = {c: (glyf[g].xMin / upm, glyf[g].yMin / upm, glyf[g].xMax / upm, glyf[g].yMax / upm)
                      for c, g in cmap.items() if glyf[g].numberOfContours != 0}
    return FONT[base]


def ink(span):
    gb = glyph_boxes(span["font"])
    xs, ys = [], []
    for code, _g, (ox, oy), _bb in span["chars"]:
        if code in gb:
            x0, y0, x1, y1 = gb[code]
            xs += [ox + span["size"] * x0, ox + span["size"] * x1]
            ys += [oy - span["size"] * y1, oy - span["size"] * y0]
    return fitz.Rect(min(xs), min(ys), max(xs), max(ys))


names, block = {}, []
BLOCK = disp(("Rankcorrelation,6,452genes:0.72", "Chreode(round0):0.46;WOT(default):0.47"))   # v10: two header lines
for s in b.get_texttrace():
    if not s["chars"] or not box_c.contains(fitz.Point(*s["chars"][0][2])):
        continue
    t = "".join(chr(c[0]) for c in s["chars"])
    if s["font"].endswith("Arial-ItalicMT"):
        names.setdefault(t, []).append(ink(s))
    elif t in BLOCK:
        block.append(ink(s))
names = {k: v[0] for k, v in names.items()}
circles = []
for dr in b.get_drawings():
    r = dr["rect"]
    if not box_c.contains(r) or len(dr["items"]) not in (2, 4) or any(it[0] != "c" for it in dr["items"]) or r.width > 6:
        continue
    st = [it[1] for it in dr["items"]]
    cx, cy = sum(q.x for q in st) / len(st), sum(q.y for q in st) / len(st)
    rr = [((q.x - cx) ** 2 + (q.y - cy) ** 2) ** 0.5 for q in st]
    if max(rr) - min(rr) > 0.01 or abs(dr["items"][-1][4].x - st[0].x) + abs(dr["items"][-1][4].y - st[0].y) > 0.01:
        continue
    circles.append((cx, cy, sum(rr) / len(rr) + (dr["width"] / 2 if dr["type"] == "s" and dr.get("width") else 0), dr["type"]))
hits = lambda rect, cx, cy, rad: (min(max(cx, rect.x0), rect.x1) - cx) ** 2 + (min(max(cy, rect.y0), rect.y1) - cy) ** 2 < rad ** 2
EXPECT = sorted(["Gfi1", "Mpo", "Elane", "Ctsg", "Cebpe", "Dach1", "Irf8", "Csf1r", "Ly86", "Cd74", "Ccr2"])
nf, ns = sum(1 for c in circles if c[3] == "f"), sum(1 for c in circles if c[3] == "s")
gate("c: 6,452 grey + 100 coloured dots and 11 rings", (nf, ns) == (6552, 11), {"dots": nf, "rings": ns})
gate("c: the eleven names in italic; the text block's two lines", sorted(names) == EXPECT and len(block) == 2, [sorted(names), len(block)])
clear = {n: {"dots_rings_hit": sum(hits(r, *c[:3]) for c in circles), "names_hit": [m for m, q in names.items() if m != n and r.intersects(q)],
             "block_hit": any(r.intersects(q) for q in block)} for n, r in names.items()}
gate("c: no name on a dot or ring, another name or the text block",
     all(v["dots_rings_hit"] == 0 and not v["names_hit"] and not v["block_hit"] for v in clear.values()), clear)
gate("c: text block clear of every dot and ring", not any(hits(q, *c[:3]) for q in block for c in circles), True)

# ---- 7b. v15 against v14: pixels change only inside the box of e's third plot -------------------------------------------------------
d_plots = sorted((p for p in plots if p["panel"] == "d"), key=lambda p: p["x0"])
p3 = d_plots[2]


def spans_in(pg, xa, xb, ya, yb):
    out = []
    for blk in pg.get_text("dict")["blocks"]:
        for ln in blk.get("lines", []):
            for s_ in ln["spans"]:
                o = s_["origin"]
                if s_["text"].strip() and xa <= o[0] * MM <= xb and ya <= o[1] * MM <= yb:
                    out.append((s_["text"].strip(), fitz.Rect(s_["bbox"])))
    return out


old_pg = fitz.open(V7)[0]
ticks3 = [r for t, r in spans_in(b, d_plots[1]["x1"] + 0.1, p3["x0"], p3["top"] - 1.0, p3["axis"] + 1.0) if t in ("0", "0.2", "0.4", "0.6")]
lab_new = [r for t, r in spans_in(b, p3["x0"], p3["x1"], p3["top"] - 0.5, p3["axis"]) if t == "+0.132*"]
lab_old = [r for t, r in spans_in(old_pg, p3["x0"], p3["x1"], p3["top"] - 0.5, p3["axis"]) if t == "+0.202*"]
box3_ok = len(ticks3) == 4 and len(lab_new) == 1 and len(lab_old) == 1
BOX3 = fitz.Rect(min(r.x0 for r in ticks3), min(lab_new[0].y0, lab_old[0].y0), p3["x1"] / MM, p3["axis"] / MM) if box3_ok else fitz.Rect()
pv14, pv15 = (fitz.open(p)[0].get_pixmap(dpi=600, alpha=False) for p in (V7, OUT))
same_size = (pv14.width, pv14.height) == (pv15.width, pv15.height)
D3 = np.abs(np.frombuffer(pv14.samples, np.uint8).reshape(pv14.height, pv14.width, 3).astype(np.int16)
            - np.frombuffer(pv15.samples, np.uint8).reshape(pv15.height, pv15.width, 3).astype(np.int16)).max(axis=2) if same_size else None
m3 = np.zeros(D3.shape, bool) if same_size else None
if same_size and box3_ok:
    m3[int(BOX3.y0 * 600 / 72) - 2:int(np.ceil(BOX3.y1 * 600 / 72)) + 2, int(BOX3.x0 * 600 / 72) - 2:int(np.ceil(BOX3.x1 * 600 / 72)) + 2] = True
ch = np.argwhere(D3 > 0) if same_size else np.zeros((0, 2))
gate("v15 vs v14 at 600 dpi: pixels changed only inside e's third plot (tick labels to right edge, bracket label to x-axis line); "
     "outside, inside, box mm, changed pixels' extent mm", same_size and box3_ok and int((D3[~m3] > 0).sum()) == 0 and int((D3[m3] > 0).sum()) > 0,
     {"outside": int((D3[~m3] > 0).sum()) if same_size else None, "inside": int((D3[m3] > 0).sum()) if same_size else None,
      "box_mm": [round(v * MM, 3) for v in BOX3], "changed_mm": [round(float(ch[:, 1].min()) * 25.4 / 600, 3), round(float(ch[:, 0].min()) * 25.4 / 600, 3),
                                                              round(float(ch[:, 1].max() + 1) * 25.4 / 600, 3), round(float(ch[:, 0].max() + 1) * 25.4 / 600, 3)] if len(ch) else None})
gate("v15 vs v14: words of the page differ only by the bracket label (+0.202* -> +0.132*)",
     sorted(w[4] for w in b.get_text("words")) == sorted([w[4] for w in old_pg.get_text("words") if w[4] != "+0.202*"] + ["+0.132*"])
     and sum(1 for w in old_pg.get_text("words") if w[4] == "+0.202*") == 1, True)

# ---- 8. boards -----------------------------------------------------------------------------------------------------------------------
def render(pdf, dpi, clip=None):
    pix = fitz.open(pdf)[0].get_pixmap(dpi=dpi, clip=clip, alpha=False)
    return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


render(OUT, 300).save(BOARD_PAGE)
old, new = render(V7, 300), render(OUT, 300)
# v15: e of v14 | e of v15 at 600 dpi, headed; under them pages v14 | v15 at 300 dpi
from PIL import ImageFont                                                           # noqa: E402
pe_ = fitz.Rect(*rec["placed_pt"]["e"]); clip_e = fitz.Rect(pe_.x0 - 2 / MM, pe_.y0 - 0.5 / MM, min(pe_.x1 + 0.5 / MM, b.rect.width), pe_.y1 + 0.5 / MM)
e_old, e_new = render(V7, 600, clip_e), render(OUT, 600, clip_e)
HF = ImageFont.truetype(__import__("os").path.join(__import__("os").environ.get("CW_FONT_DIR", "/System/Library/Fonts/Supplemental"), "Arial.ttf"), 64); HH = 110
BW = max(old.width + new.width + 60, e_old.width + e_new.width + 60)
ba = Image.new("RGB", (BW, HH + e_old.height + 80 + old.height), "white")
dr_ = ImageDraw.Draw(ba)
dr_.text((10, 20), "Before: 168 progenitors", font=HF, fill="black")
dr_.text((e_old.width + 60 + 10, 20), "After: 331 day-2 progenitors", font=HF, fill="black")
ba.paste(e_old, (0, HH)); ba.paste(e_new, (e_old.width + 60, HH))
y_ = HH + e_old.height + 80
dr_.line([(0, y_ - 40), (BW, y_ - 40)], fill=(0, 190, 230), width=3)
ba.paste(old, (0, y_)); ba.paste(new, (old.width + 60, y_))
ba.save(BOARD_BA)
dpi = 260
clip = fitz.Rect(0, (row_top - 1.5) / MM, 180 / MM, 124.0 / MM)
im = render(OUT, dpi, clip)
d = ImageDraw.Draw(im)
for y in (BAND_TOP + DY, BAND_AXIS + DY):
    yy = round((y / MM - clip.y0) * dpi / 72)
    d.line([(0, yy), (im.width, yy)], fill=(0, 190, 230), width=1)
im.save(BOARD_ROW)
gate("boards written", all(p.exists() for p in (BOARD_PAGE, BOARD_BA, BOARD_ROW)), [p.name for p in (BOARD_PAGE, BOARD_BA, BOARD_ROW)])

json.dump(G, open(CHK, "w"), indent=1, default=str)
print(f"{sum(v['pass'] for v in G.values())} of {len(G)} checks pass -> {CHK}")
assert all(v["pass"] for v in G.values())
