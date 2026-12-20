"""Step of the figure replay (figures/README.md).
Fig. 3: puts the panels on the page.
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

R = os.environ["CW_FIG_ROOT"]; OUT = f"{R}/out/fig3N/page"; NAME = "fig3N_page_v4b"; PREV = "fig3N_page_v3"
PT = 25.4 / 72
GAPR = 3.5                                                       # row gap (page v5)
PANELS = {"a": ("out/fig3N/panels", "fig3N_a_page1", "out/fig3N"), "b": ("out/fig3N/panels", "fig3N_b_page1", "out/fig3N"),
          "c": ("out/fig3N/panels", "fig3N_c_v5", "out/fig3N")}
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
HEADERS = {"a": ("Toy double well", 3.3), "b": ("Toy double well", 3.3), "c": ("LARRY, day 6", 9.5 + 1.18 - pos["c"][0])}  # text, x from the letter (mm)
HSTY = f'stroke: #000000; stroke-width: {0.20 * PT:.4f}px; stroke-linejoin: round; font-size: {6 * PT:.4f}px; font-family: "Arial";'


def header_text(k):
    t, dx = HEADERS[k]; x, y = pos[k]
    return f"<text x='{x + dx:.3f}' y='{y + 2.05:.3f}' style='{HSTY}' fill='#000000'>{t}</text>"
check("page width 180 mm and height within NMI's 185 mm", abs(pos["b"][0] + P["b"]["w"] - 180) < 1e-6 and P["c"]["w"] <= 180 + 1e-6 and HP <= 185,
      f"180 x {HP:.2f} mm")
check("row 1: a and b share top and bottom (within 0.05 mm)", abs(P["a"]["h"] - P["b"]["h"]) <= 0.05, f"a {P['a']['h']:.3f}, b {P['b']['h']:.3f} mm")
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
        for k in HEADERS:                                       # v4b: headers before the letters (see the docstring)
            out.append(header_text(k))
        for k, (x, y) in pos.items():
            out.append(f"<text x='{x:.3f}' y='{y + 2.05:.3f}' style='font-family: \"Arial\"; font-weight: bold; font-size: {8 * PT:.4f}px;' fill='#000000'>{k}</text>")
    out.append("</svg>")
    return "\n".join(out)


os.makedirs(OUT, exist_ok=True)
for e in ("svg", "pdf", "png", "_300dpi.png", "_diff.json", "_checks.csv", "_layout.json"):
    assert not os.path.exists(f"{OUT}/{NAME}{'' if e.startswith('_') else '.'}{e}"), f"{NAME} {e} exists; never overwrite"
svg = page_svg(True)
open(f"{OUT}/{NAME}.svg", "w", encoding="utf-8").write(svg)
cairosvg.svg2pdf(bytestring=svg.encode("utf-8"), write_to=f"{OUT}/{NAME}.pdf")
cairosvg.svg2png(bytestring=svg.encode("utf-8"), write_to=f"{OUT}/{NAME}.png", dpi=600, output_width=round(180 / 25.4 * 600))

# ---- checks -----------------------------------------------------------------------------------------------------------------------------
for k, (_, n, cd) in PANELS.items():
    rows = list(csv.DictReader(open(f"{R}/{cd}/{n}_checks.csv")))
    check(f"{k} ({n}): its own gates at page geometry", all(r["pass"] == "TRUE" for r in rows), f"{len(rows)} gates")
HBOX = {}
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
for k, (t, dx) in HEADERS.items():
    hs = [s for s in spans if s["text"].strip() == t and abs(s["origin"][0] * PT - (pos[k][0] + dx)) < 0.05]
    ok = len(hs) == 1 and abs(hs[0]["origin"][1] * PT - (pos[k][1] + 2.05)) < 0.03 and abs(hs[0]["size"] - 6) < 0.01 and "Bold" not in hs[0]["font"]
    check(f"header {k} '{t}': 6 pt Arial regular on the letter's baseline", ok,
          f"x {hs[0]['origin'][0] * PT:.2f}, baseline {hs[0]['origin'][1] * PT:.2f} mm, {hs[0]['font']} {hs[0]['size']:.2f} pt" if hs else "not found")
    if hs:
        HBOX[k] = [v * PT for v in hs[0]["bbox"]]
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
KC = 40
def rnd(s): return np.asarray(Image.open(io.BytesIO(cairosvg.svg2png(bytestring=s.encode("utf-8"), output_width=180 * KC))).convert("L")) < 235
base_svg = page_svg(True)
for k in HEADERS:
    base_svg = base_svg.replace(header_text(k) + "\n", "").replace(header_text(k), "")
inkc = rnd(base_svg)
head_svg = base_svg[:base_svg.index("<rect")] + f"<rect x='0' y='0' width='180' height='{HP:.3f}' fill='#FFFFFF'/>" + "".join(header_text(k) for k in HEADERS) + "</svg>"
hinkc = rnd(head_svg)
for k in HEADERS:
    x, y = pos[k]; e = inkc.copy(); e[round(y * KC):round((y + 3) * KC), round(x * KC):round((x + 2.6) * KC)] = False
    m = np.zeros_like(hinkc); m[round(y * KC):round((y + 3.5) * KC), round((x + 2.8) * KC):round((x + 40) * KC)] = True; m &= hinkc
    cl = float((ndimage.distance_transform_edt(~e) / KC)[m].min())
    check(f"header {k} clear of existing ink by at least 1 mm (letter {k} aside)", cl >= 1.0, f"{cl:.2f} mm")
new = doc[0]; prev = fitz.open(f"{OUT}/{PREV}.pdf")[0] if os.path.exists(f"{OUT}/{PREV}.pdf") else new
check("page size unchanged from v3", abs(prev.rect.width - new.rect.width) < 1e-3 and abs(prev.rect.height - new.rect.height) < 1e-3,
      f"{new.rect.width * PT:.2f} x {new.rect.height * PT:.2f} mm")
pa = new.get_pixmap(dpi=300); pb = prev.get_pixmap(dpi=300)
pa.save(f"{OUT}/{NAME}_300dpi.png")
A = np.frombuffer(pa.samples, np.uint8).reshape(pa.height, pa.width, pa.n); B = np.frombuffer(pb.samples, np.uint8).reshape(pb.height, pb.width, pb.n)
diff = (A != B).any(-1); mask = np.zeros_like(diff); px = 300 / 25.4; PAD = 0.2
CB = (pos["c"][0], pos["c"][1], pos["c"][0] + P["c"]["w"], pos["c"][1] + P["c"]["h"])   # v4: panel c's box (its header inside)
mask[max(0, int((CB[1] - PAD) * px)):int(np.ceil((CB[3] + PAD) * px)), max(0, int((CB[0] - PAD) * px)):int(np.ceil((CB[2] + PAD) * px))] = True
out_n, in_n = int((diff & ~mask).sum()), int((diff & mask).sum())
check("300-dpi pixel comparison with v3: no differing pixel outside panel c's box (0.2 mm pad)", out_n == 0,
      f"{out_n} outside, {in_n} inside of {diff.size} pixels")
json.dump({"prev": PREV if prev is not new else None, "dpi": 300, "header_boxes_mm": {k: [round(v, 3) for v in bb] for k, bb in HBOX.items()}, "masked_box_mm": [round(v, 3) for v in CB], "pad_mm": PAD,
           "differing_outside": out_n, "differing_inside": in_n, "pixels": int(diff.size)}, open(f"{OUT}/{NAME}_diff.json", "w"), indent=1)
if prev is new:
    CHECKS[-2:] = [(c[0], "skipped", "no fig3N_page_v3.pdf: a replay does not draw page v3, whose panel c (fig3N/panel_c_page2.R) gates the values of an earlier set of results") for c in CHECKS[-2:]]
json.dump({"page_mm": [180, round(HP, 3)], "panels": {k: {"file": PANELS[k][1], "pos_mm": [round(pos[k][0], 3), round(pos[k][1], 3)],
           "size_mm": [round(P[k]["w"], 3), round(P[k]["h"], 3)], "ink_mm": [round(v, 2) for v in boxes[k]]} for k in P}},
          open(f"{OUT}/{NAME}_layout.json", "w"), indent=1)
with open(f"{OUT}/{NAME}_checks.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["item", "result", "note"]); w.writerows(CHECKS)
print(f"{NAME}: 180 x {HP:.2f} mm; {sum(c[1] == 'pass' for c in CHECKS)} of {len(CHECKS)} checks pass")
