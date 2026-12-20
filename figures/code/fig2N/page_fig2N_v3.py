"""Step of the figure replay (figures/README.md).
Fig. 2: puts the panels on the page.
"""
import csv
import io
import json
import os
import re
from collections import defaultdict

import cairosvg
import numpy as np
from PIL import Image
from scipy import ndimage

R = os.environ["CW_FIG_ROOT"]; OUT = f"{R}/out/fig2N/page"; NAME = "fig2N_page_v3"
PT = 25.4 / 72
GAPR = 3.5; GAPC = 2.5; INKGAP = 4.4; ROWS = ["a", "b", "cd", "ef"]
PANELS = {"a": ("fig2N", "fig2N_a_v1"), "b": ("fig2N", "fig2N_b_v3"), "c": ("fig2N", "fig2N_c_v2b"), "d": ("fig2N", "fig2N_d_v2b"),
          "e": ("fig2N", "fig2N_e_v2"), "f": ("fig2N", "fig2N_f_v2")}
CHECKS = []


def check(item, ok, note=""):
    CHECKS.append((item, "pass" if ok else "FAIL", note)); print(("ok   " if ok else "FAIL ") + item + (f"  ({note})" if note else ""))
    return ok


def load(fig, name, key):
    s = open(f"{R}/out/{fig}/panels/{name}_w.svg", encoding="utf-8").read()
    m = re.search(r"<svg[^>]*width='([\d.]+)pt' height='([\d.]+)pt' viewBox='([^']+)'[^>]*>", s)
    w_pt, h_pt, vb = float(m.group(1)), float(m.group(2)), m.group(3)
    inner = s[m.end():s.rindex("</svg>")]
    inner = re.sub(r"id='([^']+)'", lambda q: f"id='{key}_{q.group(1)}'", inner)
    inner = re.sub(r"url\(#([^)]+)\)", lambda q: f"url(#{key}_{q.group(1)})", inner)
    inner = re.sub(r"href='#([^']+)'", lambda q: f"href='#{key}_{q.group(1)}'", inner)
    return {"w": w_pt * PT, "h": h_pt * PT, "vb": vb, "inner": inner, "raw": s}


P = {k: load(f, n, k) for k, (f, n) in PANELS.items()}
# ---- positions (mm, from the page's top-left) --------------------------------------------------------------------------------------------
def place(gaps):
    pos, y = {}, 0.0
    for i, r in enumerate(ROWS):
        pos[r[0]] = (0.0, y)
        if len(r) == 2: pos[r[1]] = (180.0 - P[r[1]]["w"], y)
        y += max(P[k]["h"] for k in r) + (gaps[i] if i < len(gaps) else 0.0)
    return pos, y


pos, HP = place([GAPR] * 3)
check("rows 1, 2 full width (180 mm)", all(abs(P[k]["w"] - 180) < 0.01 for k in "ab"), f"{P['a']['w']:.2f}, {P['b']['w']:.2f}")
for r_, (l, rr) in {"3": ("c", "d"), "4": ("e", "f")}.items():
    check(f"row {r_}: {l}, {rr} equal heights (shared top and bottom)", abs(P[l]["h"] - P[rr]["h"]) < 0.01, f"{P[l]['h']:.2f}, {P[rr]['h']:.2f} mm")
    gc = pos[rr][0] - P[l]["w"]
    check(f"row {r_}: column gap {GAPC} mm (row filled to 180 mm)", abs(gc - GAPC) < 0.02, f"{P[l]['w']:.2f} + {gc:.2f} + {P[rr]['w']:.2f} mm")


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


K = 20
def ink_boxes(pos, HP):
    im = np.asarray(Image.open(io.BytesIO(cairosvg.svg2png(bytestring=page_svg(False).encode("utf-8"), output_width=180 * K))).convert("L")) < 235
    bx = {}
    for k, (x, y) in pos.items():
        sub = im[round(y * K):round((y + P[k]["h"]) * K), round(x * K):round((x + P[k]["w"]) * K)]
        ys, xs = np.nonzero(sub); bx[k] = (x + xs.min() / K, y + ys.min() / K, x + (xs.max() + 1) / K, y + (ys.max() + 1) / K)
    return im, bx


# first pass at equal canvas gaps: each row's white above and below its ink, then the canvas gaps that give INKGAP between all rows
_, bx0 = ink_boxes(pos, HP)
rh = [max(P[k]["h"] for k in r) for r in ROWS]
top_w = [min(bx0[k][1] - pos[k][1] for k in r) for r in ROWS]
bot_w = [rh[i] - max(bx0[k][3] - pos[k][1] for k in r) for i, r in enumerate(ROWS)]
GAPS = [INKGAP - bot_w[i] - top_w[i + 1] for i in range(3)]
pos, HP = place(GAPS)
check("page height within NMI's 185 mm", HP <= 185, " + ".join(f"{h:.2f}" for h in rh) + " + gaps " + " + ".join(f"{g:.2f}" for g in GAPS) + f" = {HP:.2f} mm")

os.makedirs(OUT, exist_ok=True)
for e in ("svg", "pdf", "png", "_checks.csv", "_layout.json"):
    e = e if e.startswith("_") else "." + e
    assert not os.path.exists(f"{OUT}/{NAME}{e}"), f"{NAME}{e} exists; never overwrite"
svg = page_svg(True)
open(f"{OUT}/{NAME}.svg", "w", encoding="utf-8").write(svg)
cairosvg.svg2pdf(bytestring=svg.encode("utf-8"), write_to=f"{OUT}/{NAME}.pdf")
cairosvg.svg2png(bytestring=svg.encode("utf-8"), write_to=f"{OUT}/{NAME}.png", dpi=600, output_width=round(180 / 25.4 * 600))

# ---- checks -----------------------------------------------------------------------------------------------------------------------------
for k, (f, n) in PANELS.items():
    rows = list(csv.DictReader(open(f"{R}/out/{f}/{n}_checks.csv")))
    check(f"{k} ({n}): its own gates", all(r["pass"] == "TRUE" for r in rows), f"{len(rows)} gates")
ink, boxes = ink_boxes(pos, HP)
bare = Image.fromarray(np.asarray(Image.open(io.BytesIO(cairosvg.svg2png(bytestring=page_svg(False).encode("utf-8"), output_width=180 * K))).convert("L")))
for k, (x, y) in pos.items():
    x0, y0, x1, y1 = round((x - 0.2) * K), round((y - 0.2) * K), round((x + 2.6) * K), round((y + 2.9) * K)
    x0, y0 = max(x0, 0), max(y0, 0)
    check(f"letter {k} on white", not ink[y0:y1, x0:x1].any(), f"box {x:.1f}-{x + 2.6:.1f} x {y:.1f}-{y + 2.9:.1f} mm")
for a_, b_ in [("a", "b"), ("b", "c"), ("b", "d"), ("c", "d"), ("c", "e"), ("d", "f"), ("d", "e"), ("e", "f")]:
    A, B = boxes[a_], boxes[b_]
    gx = max(B[0] - A[2], A[0] - B[2]); gy = max(B[1] - A[3], A[1] - B[3])
    check(f"ink of {a_} and {b_} apart (at least 1 mm)", max(gx, gy) >= 1.0, f"gap {max(gx, gy):.2f} mm")
dark = np.asarray(bare) < 60
def axis_y(k):
    x, y = pos[k]; sub = dark[round(y * K):round((y + P[k]["h"]) * K), round(x * K):round((x + P[k]["w"]) * K)]
    for r in range(sub.shape[0] - 1, -1, -1):
        row = np.concatenate(([0], sub[r].astype(int), [0])); d = np.diff(row); st, en = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
        if len(st) and (en - st).max() >= 15 * K: return y + r / K
    return None
ya, yb_ = axis_y("e"), axis_y("f")
check("x axes of e and f on one line", ya is not None and yb_ is not None and abs(ya - yb_) <= 0.15, f"{ya}, {yb_} mm")
g12 = boxes["b"][1] - boxes["a"][3]; g23 = min(boxes[k][1] for k in "cd") - boxes["b"][3]
g34 = min(boxes[k][1] for k in "ef") - max(boxes[k][3] for k in "cd")
check(f"ink gaps between rows equal ({INKGAP} mm, within 0.1 mm)", max(abs(g - INKGAP) for g in (g12, g23, g34)) <= 0.1, f"{g12:.2f}, {g23:.2f}, {g34:.2f} mm")
for row in ("a", "b", "d", "f"):
    check(f"row of {row}: ink within 1 mm of the right edge", 180 - boxes[row][2] <= 1.0, f"{180 - boxes[row][2]:.2f} mm")
fams = set(re.findall(r"font-family: ?\"?([^\";']+)", svg)); check("fonts in the SVG: Arial only", fams == {"Arial"}, ", ".join(sorted(fams)))
try:
    import fitz
    pf = sorted({f_[3] for f_ in fitz.open(f"{OUT}/{NAME}.pdf")[0].get_fonts()})
    check("fonts embedded in the PDF: Arial only", all("Arial" in f_ for f_ in pf), ", ".join(pf))
except ImportError:
    check("fonts embedded in the PDF: Arial only (PyMuPDF missing)", False, "not measured")
sizes = [float(v) for v in re.findall(r"font-size: ([\d.]+)px", "".join(p["raw"] for p in P.values()))]
check("type at least 5 pt", min(sizes) >= 4.99, f"smallest {min(sizes):.2f} pt")
check("type at most 7 pt (panel letters 8 pt apart)", max(sizes) <= 7.01, f"largest {max(sizes):.2f} pt")
tfill = set()
for p in P.values():
    for m in re.finditer(r"<text\b([^>]*)>", p["raw"]):
        fm = re.search(r"fill: ?(#[0-9A-Fa-f]{6})", m.group(1)) or re.search(r"fill='(#[0-9A-Fa-f]{6})'", m.group(1))
        tfill.add(fm.group(1).upper() if fm else "default")
check("text black", tfill <= {"#000000", "default"}, ", ".join(sorted(tfill)))
strokes = defaultdict(list)
for k, p in P.items():
    for m in re.finditer(r"<(line|polyline|polygon|path|rect|circle)\b([^>]*)>", p["raw"]):
        st = re.search(r"stroke-width: ([\d.]+)", m.group(2)); none = re.search(r"stroke: none", m.group(2))
        if st and not none and float(st.group(1)) > 0: strokes[(k, m.group(1))].append(float(st.group(1)))
allst = [v for l in strokes.values() for v in l]
detail = "; ".join(f"{k}/{t} min {min(v):.2f} pt (n {len(v)}, below 0.5: {sum(x < 0.499 for x in v)})" for (k, t), v in sorted(strokes.items()))
check("stroke gate: drawn strokes at least 0.5 pt (text outlines excluded)", min(allst) >= 0.499, detail)
check("drawn strokes at least NMI's 0.25 pt", min(allst) >= 0.249, f"smallest {min(allst):.3f} pt, {len(allst)} strokes")
texts = " ".join(re.sub(r"<[^>]+>", "", t) for t in re.findall(r"<text[^>]*>.*?</text>", svg, flags=re.S))
OLD = ["Long-horizon forecasts", "Copy previous", "No movement", "Forecasts per bin", "Snapshot baselines",
       "Fine-tuning updates", "Full schedule", "Chreode, pretrained", "LARRY in vitro", "Veres islets", "ZESTA zebrafish", "Best own-loss baseline",
       "Frozen backbone with an adapter", "Small", "Forecasts on the ZESTA", "Full fine-tuning", "Population error", "observed cells"]
found = [o for o in OLD if o in texts]; check("name gate: no replaced name on the page (term sheet M rows replaced by R)", not found, ", ".join(found) or "none of " + str(len(OLD)))
KS = 10; pg = Image.open(f"{OUT}/{NAME}.png").convert("RGB"); s = 180 * KS / pg.width; small = pg.resize((180 * KS, round(pg.height * s)), Image.LANCZOS)
g = np.asarray(small.convert("L")) < 235; white = float((ndimage.distance_transform_edt(~g) > 25).mean())
a = np.asarray(small).astype(float); rg = a[..., 0] - a[..., 1]; yb = 0.5 * (a[..., 0] + a[..., 1]) - a[..., 2]
colourful = float(np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2))
check("white space over 5 mm within NMI's quartiles (23.7-39.2 %)", 0.237 <= white <= 0.392, f"{100 * white:.1f} %")
check("colourfulness at or under NMI's median (27.8)", colourful <= 27.8, f"{colourful:.1f}")
json.dump({"page_mm": [180, round(HP, 3)], "panels": {k: {"file": PANELS[k][1], "pos_mm": [round(pos[k][0], 3), round(pos[k][1], 3)],
           "size_mm": [round(P[k]["w"], 3), round(P[k]["h"], 3)], "ink_mm": [round(v, 2) for v in boxes[k]]} for k in P}},
          open(f"{OUT}/{NAME}_layout.json", "w"), indent=1)
with open(f"{OUT}/{NAME}_checks.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["item", "result", "note"]); w.writerows(CHECKS)
print(f"{NAME}: 180 x {HP:.2f} mm; {sum(c[1] == 'pass' for c in CHECKS)} of {len(CHECKS)} checks pass")
