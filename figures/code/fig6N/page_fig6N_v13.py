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
WORK = R / "out/fig6N/work/v13"; WORK.mkdir(parents=True, exist_ok=True)
BASE = Path(__import__("os").environ["CW_BASE_PAGE"])
SVG = {"c": R / "out/fig6N/panels/fig6N_c_v11_w.svg", "d": R / "out/fig6N/panels/fig6N_d_v1g_w.svg"}
PAN = {"c": R / "out/fig6N/panels/fig6N_c_v11_w_aligned_v2.pdf", "d": R / "out/fig6N/panels/fig6N_d_v1g_w_aligned_v2.pdf",
       "e": R / "out/fig6N/panels/fig6N_e_from_ef460f1.pdf"}
TRIAL = WORK / "fig6N_v13_trial_dy0.pdf"
OUT = R / "out/fig6N/fig6N_v13_on_ef460f1.pdf"
CHK = R / "out/fig6N/fig6N_v13_on_ef460f1_checks.json"
V7 = R / "out/fig6N/fig6N_v12_on_ef460f1.pdf"
V7 = V7 if V7.exists() else BASE
BOARD_PAGE, BOARD_BA, BOARD_ROW = (R / f"review/fig6_v13_{n}.png" for n in ("page", "before_after", "row_cde"))
MM = 25.4 / 72
for p in (TRIAL, OUT, CHK, BOARD_PAGE, BOARD_BA, BOARD_ROW, PAN["c"]):
    assert not p.exists(), f"{p} exists; never overwrite"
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
for k in "cd":
    cnt = svg2pdf_aligned_v2.convert(str(SVG[k]), str(PAN[k])) if k == "c" or not PAN[k].exists() else "reused (page v9)"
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
rec = tool.replace_row(BASE, items(DY), OUT, letter_dy_mm=DY)
chk = tool.check_row(BASE, OUT, rec)
gate("check_row(): pixels outside the row unchanged at 600 dpi", chk["pixels_changed_outside_region"] == 0, chk["pixels_changed_outside_region"])
gate("check_row(): words outside the row unchanged", chk["words_outside_same"], chk["words_outside_same"])
gate("check_row(): words in the row = the new panels' words + letters c, d, e", chk["words_in_region_are_new_panels_and_letters"], True)
gate("region and placements (mm)", True, {"region": [round(v * MM, 3) for v in rec["region_pt"]],
     "placed": {k: [round(v * MM, 3) for v in r] for k, r in rec["placed_pt"].items()},
     "letters": {k: [round(v * MM, 3) for v in o] for k, o in rec["letter_origin_pt"].items()}})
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

# ---- 8. boards -----------------------------------------------------------------------------------------------------------------------
def render(pdf, dpi, clip=None):
    pix = fitz.open(pdf)[0].get_pixmap(dpi=dpi, clip=clip, alpha=False)
    return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


render(OUT, 300).save(BOARD_PAGE)
old, new = render(V7, 300), render(OUT, 300)
ba = Image.new("RGB", (old.width + new.width + 60, old.height), "white")
ba.paste(old, (0, 0)); ba.paste(new, (old.width + 60, 0)); ba.save(BOARD_BA)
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
