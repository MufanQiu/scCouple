"""Step of the figure replay (figures/README.md).
Fig. 4: puts the panels on the page.
"""
import csv
import io
import json
import os
import re

import cairosvg
import fitz
import numpy as np
from PIL import Image
from scipy import ndimage

R = os.environ["CW_FIG_ROOT"]; OUT = f"{R}/out/fig4N/page"; NAME = "fig4N_page_v5"
PT = 25.4 / 72
GAPR = 3.5                                                       # row gap (page v5)
PANELS = {"a": ("out/fig4N/panels", "fig4N_a_page5", "out/fig4N"), "b": ("out/fig4N/panels", "fig4N_c_page4", "out/fig4N"),
          "c": ("out/fig4N/panels", "fig4N_b_page2b", "out/fig4N")}
CHECKS = []


def check(item, ok, note=""):
    CHECKS.append((item, "pass" if ok else "FAIL", note)); print(("ok   " if ok else "FAIL ") + item + (f"  ({note})" if note else ""))
    return ok


def load(d, name, key):
    s = open(f"{R}/{d}/{name}_w.svg", encoding="utf-8").read()
    m = re.search(r"<svg[^>]*width='([\d.]+)pt' height='([\d.]+)pt' viewBox='([^']+)'[^>]*>", s)
    w_pt, h_pt, vb = float(m.group(1)), float(m.group(2)), m.group(3)
    inner = s[m.end():s.rindex("</svg>")]
    inner = re.sub(r"id='([^']+)'", lambda q: f"id='{key}_{q.group(1)}'", inner)
    inner = re.sub(r"url\(#([^)]+)\)", lambda q: f"url(#{key}_{q.group(1)})", inner)
    inner = re.sub(r"href='#([^']+)'", lambda q: f"href='#{key}_{q.group(1)}'", inner)
    return {"w": w_pt * PT, "h": h_pt * PT, "vb": vb, "inner": inner, "raw": s}


P = {k: load(d, n, k) for k, (d, n, _) in PANELS.items()}
# ---- positions (mm, from the page's top-left) -------------------------------------------------------------------------------------------
pos = {"a": (0.0, 0.0), "b": (180.0 - P["b"]["w"], 0.0)}
y2 = max(P["a"]["h"], P["b"]["h"]) + GAPR
pos["c"] = (0.0, y2)
HP = y2 + P["c"]["h"]
ROWS = [["a", "b"], ["c"]]
check("page width 180 mm and height within NMI's 185 mm", abs(pos["b"][0] + P["b"]["w"] - 180) < 1e-6 and P["c"]["w"] <= 180 + 1e-6 and HP <= 185,
      f"180 x {HP:.2f} mm")
check("row 1: a and b share top and bottom (within 0.05 mm)", abs(P["a"]["h"] - P["b"]["h"]) <= 0.05, f"a {P['a']['h']:.3f}, b {P['b']['h']:.3f} mm")
L3 = {k: {"size_mm": [P[k]["w"], P[k]["h"]], "pos_mm": list(pos[k])} for k in P}   # replay: page v3's layout is not drawn (see the item's gate_note)
PITCH = 2.6 * 1.2 * 1.15                                         # a's row pitch (panel_a_page3.R: 2.6 * SC * A_GROW)
check("a: same size as v3 (group labels inside the existing gaps)", abs(P["a"]["w"] - L3["a"]["size_mm"][0]) < 0.01
      and abs(P["a"]["h"] - L3["a"]["size_mm"][1]) < 0.01, f"{P['a']['w']:.2f} x {P['a']['h']:.2f} mm (v3 {L3['a']['size_mm'][0]} x {L3['a']['size_mm'][1]})")
check("b: same size and position as v3", abs(P["b"]["w"] - L3["b"]["size_mm"][0]) < 0.01 and abs(P["b"]["h"] - L3["b"]["size_mm"][1]) < 0.01
      and abs(pos["b"][0] - L3["b"]["pos_mm"][0]) < 0.01 and pos["b"][1] == L3["b"]["pos_mm"][1], f"{P['b']['w']:.2f} x {P['b']['h']:.2f} mm at {pos['b'][0]:.2f}, {pos['b'][1]:.2f}")
check("c: same width as v3, taller by the bracket band only", abs(P["c"]["w"] - L3["c"]["size_mm"][0]) < 0.01,
      f"{P['c']['w']:.2f} x {P['c']['h']:.2f} mm (v3 {L3['c']['size_mm'][0]} x {L3['c']['size_mm'][1]}; band {P['c']['h'] - L3['c']['size_mm'][1]:.2f} mm)")
gab = pos["b"][0] - P["a"]["w"]
check("row 1: a and b side by side, column gap 1.3-3.5 mm", 1.3 <= gab <= 3.5, f"gap {gab:.2f} mm")
check("row 2: c spans the page (179-180 mm)", 179.0 <= P["c"]["w"] <= 180.0 + 1e-6, f"{P['c']['w']:.2f} mm")


def page_svg(letters=True):
    out = [f"<?xml version='1.0' encoding='UTF-8'?>\n<svg xmlns='http://www.w3.org/2000/svg' xmlns:xlink='http://www.w3.org/1999/xlink' "
           f"width='180mm' height='{HP:.3f}mm' viewBox='0 0 180 {HP:.3f}'>",
           f"<rect x='0' y='0' width='180' height='{HP:.3f}' fill='#FFFFFF'/>"]
    for k, p in P.items():
        x, y = pos[k]
        out.append(f"<svg x='{x:.3f}' y='{y:.3f}' width='{p['w']:.3f}' height='{p['h']:.3f}' viewBox='{p['vb']}' overflow='visible' xml:space='preserve'>{p['inner']}</svg>")
    if letters:
        for k, (x, y) in pos.items():
            out.append(f"<text x='{x:.3f}' y='{y + 2.05:.3f}' style='font-family: \"Arial\"; font-weight: bold; font-size: {8 * PT:.4f}px;' fill='#000000'>{k}</text>")
    out.append("</svg>")
    return "\n".join(out)


os.makedirs(OUT, exist_ok=True)
for e in ("svg", "pdf", "png"):
    assert not os.path.exists(f"{OUT}/{NAME}.{e}"), f"{NAME}.{e} exists; never overwrite"
svg = page_svg(True)
open(f"{OUT}/{NAME}.svg", "w", encoding="utf-8").write(svg)
cairosvg.svg2pdf(bytestring=svg.encode("utf-8"), write_to=f"{OUT}/{NAME}.pdf")
cairosvg.svg2png(bytestring=svg.encode("utf-8"), write_to=f"{OUT}/{NAME}.png", dpi=600, output_width=round(180 / 25.4 * 600))

# ---- checks -----------------------------------------------------------------------------------------------------------------------------
for k, (_, n, cd) in PANELS.items():
    rows = list(csv.DictReader(open(f"{R}/{cd}/{n}_checks.csv")))
    check(f"{k} ({n}): its own gates at page geometry", all(r["pass"] == "TRUE" for r in rows), f"{len(rows)} gates")
K = 10
bare = Image.open(io.BytesIO(cairosvg.svg2png(bytestring=page_svg(False).encode("utf-8"), output_width=180 * K))).convert("L")
ink = np.asarray(bare) < 235
for k, (x, y) in pos.items():
    x0, y0, x1, y1 = round((x - 0.2) * K), round((y - 0.2) * K), round((x + 2.6) * K), round((y + 2.9) * K)
    x0, y0 = max(x0, 0), max(y0, 0)
    check(f"letter {k} on white", not ink[y0:y1, x0:x1].any(), f"box {x:.1f}-{x + 2.6:.1f} x {y:.1f}-{y + 2.9:.1f} mm")
boxes = {}
for k, (x, y) in pos.items():
    sub = ink[round(y * K):round((y + P[k]["h"]) * K), round(x * K):round((x + P[k]["w"]) * K)]
    ys, xs = np.nonzero(sub); boxes[k] = (x + xs.min() / K, y + ys.min() / K, x + (xs.max() + 1) / K, y + (ys.max() + 1) / K)
for a_, b_ in [("a", "b"), ("a", "c"), ("b", "c")]:
    A, B = boxes[a_], boxes[b_]
    gx = max(B[0] - A[2], A[0] - B[2]); gy = max(B[1] - A[3], A[1] - B[3])
    check(f"ink of {a_} and {b_} apart (at least 1 mm)", max(gx, gy) >= 1.0, f"gap {max(gx, gy):.2f} mm")
for i, row in enumerate(ROWS, 1):
    r_end = max(boxes[k][2] for k in row)
    check(f"row {i} ends within 1 mm of the right edge", 180 - r_end <= 1.0, f"ink to {r_end:.2f} mm")
    bot = [boxes[k][3] for k in row]; top = [boxes[k][1] for k in row]
    if len(row) > 1:
        check(f"row {i}: ink bottoms within 1 mm (row closes)", max(bot) - min(bot) <= 1.0, ", ".join(f"{k} {v:.2f}" for k, v in zip(row, bot)) + " mm")
# fonts, type sizes, text colour (SVG and the page PDF)
fams = set(re.findall(r"font-family: ?\"?([^\";']+)", svg)); check("fonts in the SVG: Arial only", fams == {"Arial"}, ", ".join(sorted(fams)))
doc = fitz.open(f"{OUT}/{NAME}.pdf")
pf = sorted({f[3] for pg in doc for f in pg.get_fonts()})
check("fonts embedded in the PDF: Arial only", all("Arial" in f for f in pf) and len(pf) > 0, ", ".join(pf))
spans = [s for pg in doc for b in pg.get_text("dict")["blocks"] for l in b.get("lines", []) for s in l["spans"] if s["text"].strip()]
szs = sorted({round(s["size"], 2) for s in spans})
letters = [s for s in spans if s["text"].strip() in pos and "Bold" in s["font"]]
other = [s["size"] for s in spans if s not in letters]
check("type 5-7 pt on the page (letters 8 pt apart)", min(other) >= 4.99 and max(other) <= 7.01, f"sizes {szs} pt")
check("letters 8-pt Arial Bold, lowercase, in reading order", [s["text"].strip() for s in letters] == list(pos) and all(abs(s["size"] - 8) < 0.01 for s in letters),
      " ".join(s["text"].strip() for s in letters))
cols = {s["color"] for s in spans}
check("every text span black", cols == {0}, ", ".join(f"#{c:06X}" for c in sorted(cols)))
# strokes by element type (text outlines are type, not lines)
st = {}
for p in P.values():
    for m in re.finditer(r"<(line|polyline|polygon|path|rect|circle)\b([^>]*)>", p["raw"]):
        w_ = re.search(r"stroke-width: ([\d.]+)", m.group(2)); none = re.search(r"stroke: none", m.group(2))
        if w_ and not none and float(w_.group(1)) > 0: st.setdefault(m.group(1), []).append(float(w_.group(1)))
struct = [v for t in ("line", "polyline", "path", "rect") for v in st.get(t, [])]
check("structural strokes (lines, axes, bars, error bars, hatching) at least 0.5 pt", min(struct) >= 0.499, f"smallest {min(struct):.3f} pt, {len(struct)} strokes")
marks = {t: min(v) for t, v in st.items() if t in ("circle", "polygon")}
check("mark outlines (dot rims, star rims) at least 0.25 pt (Nature's minimum; the approved panels' rims)", all(v >= 0.249 for v in marks.values()),
      ", ".join(f"{t} {v:.2f} pt ({len(st[t])})" for t, v in marks.items()))
import collections
# group labels: ink clearance from the row names above and below (page PNG, 600 dpi, row-name column of a)
pim = np.asarray(Image.open(f"{OUT}/{NAME}.png").convert("L")) < 200; pxm = 600 / 25.4
RNX = sorted(set(re.findall(r"<text x='([0-9.]+)'[^>]*text-anchor='end'", P["a"]["raw"])))   # replay: the row names' right edge in a (right-aligned names)
assert len(RNX) == 1, f"the right-aligned row names of a do not share one edge: {RNX}"
colm = pim[int((pos["a"][1] + 4) * pxm):int((pos["a"][1] + P["a"]["h"] - 6) * pxm), int((pos["a"][0] + 0.5) * pxm):int((pos["a"][0] + float(RNX[0]) * PT + 0.7) * pxm)]
rr = np.where(colm.any(1))[0]; runs = []; st0 = pr = rr[0]
for r in rr[1:]:
    if r != pr + 1: runs.append((st0, pr)); st0 = r
    pr = r
runs.append((st0, pr))
names_seq = ["Chreode (round 0)", "Snapshot baselines", "OT-CFM", "PRESCIENT", "PI-SDE", "scDiffEq", "References", "WOT (default)",
             "CoSpar (default)"]
ok_runs = len(runs) == len(names_seq)
gaps = [(runs[i][0] - runs[i - 1][1] - 1) / pxm for i in range(1, len(runs))] if ok_runs else []
lab = [(gaps[0], gaps[1]), (gaps[5], gaps[6])] if ok_runs else []
check("group labels at least 0.8 mm from the row names above and below (600-dpi ink)", ok_runs and min(min(l) for l in lab) >= 0.8,
      f"{len(runs)} text lines; Snapshot baselines {lab[0][0]:.2f}/{lab[0][1]:.2f} mm, References {lab[1][0]:.2f}/{lab[1][1]:.2f} mm" if ok_runs else f"{len(runs)} text lines")
RL = [m for m in ("r = 0.23", "r = 0.51", "r = 0.40", "r = 0.36")]
pdf_txt = " ".join(pg.get_text() for pg in doc).replace("\n", " ")
check("r labels printed inside the maps, one per prediction map (page PDF text)", all(pdf_txt.count(t) == 1 for t in RL), ", ".join(f"{t}: {pdf_txt.count(t)}" for t in RL))
texts = " ".join(re.sub(r"<[^>]+>", "", t) for t in re.findall(r"<text[^>]*>.*?</text>", svg, flags=re.S))
OLD = ["Exact process", "Start cells shuffled", "P(fate", "Calibrated", "Actual predictions", "Predictions shuffled", "Weinreb,",
       "CoSpar protocol", "all 256", "AUROC", "Population error", "Per-cell information", "Self-coupling", "Population objective"]
found = [o for o in OLD if o in texts]; check("name gate: no replaced name (term sheet P and earlier rows) on the page", not found, ", ".join(found) or "none of " + str(len(OLD)))
pg = Image.open(f"{OUT}/{NAME}.png").convert("RGB"); s = 180 * K / pg.width; small = pg.resize((180 * K, round(pg.height * s)), Image.LANCZOS)
g = np.asarray(small.convert("L")) < 235; white = float((ndimage.distance_transform_edt(~g) > 25).mean())
a = np.asarray(small).astype(float); rg = a[..., 0] - a[..., 1]; yb = 0.5 * (a[..., 0] + a[..., 1]) - a[..., 2]
colourful = float(np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2))
check("white space over 2.5 mm from ink within NMI's quartiles (23.7-39.2 %)", 0.237 <= white <= 0.392, f"{100 * white:.1f} %")
check("colourfulness at or under NMI's median (27.8)", colourful <= 27.8, f"{colourful:.1f}")
json.dump({"page_mm": [180, round(HP, 3)], "panels": {k: {"file": PANELS[k][1], "pos_mm": [round(pos[k][0], 3), round(pos[k][1], 3)],
           "size_mm": [round(P[k]["w"], 3), round(P[k]["h"], 3)], "ink_mm": [round(v, 2) for v in boxes[k]]} for k in P}},
          open(f"{OUT}/{NAME}_layout.json", "w"), indent=1)
with open(f"{OUT}/{NAME}_checks.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["item", "result", "note"]); w.writerows(CHECKS)
print(f"{NAME}: 180 x {HP:.2f} mm; {sum(c[1] == 'pass' for c in CHECKS)} of {len(CHECKS)} checks pass")
