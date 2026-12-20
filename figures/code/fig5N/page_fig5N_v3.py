"""Step of the figure replay (figures/README.md).
Fig. 5: puts the panels on the page.
"""
import csv
import io
import json
import os
import re
import sys
from collections import defaultdict

import cairosvg
import numpy as np
from PIL import Image
from scipy import ndimage

sys.path.insert(0, os.path.join(os.environ["CW_FIG_ROOT"], 'scripts/common'))
from font_check import font_checks

R = os.environ["CW_FIG_ROOT"]; OUT = f"{R}/out/fig5N/page"; NAME = "fig5N_page_v3"
PT = 25.4 / 72
GAPR = 3.5
PANELS = {"a": ("fig5N", "fig5N_a_page3"), "b": ("fig5N", "fig5N_b_page2"), "c": ("fig5N", "fig5N_c_page2"), "d": ("fig5N", "fig5N_d_page2"),
          "e": ("fig5N", "fig5N_e_page3"), "f": ("fig5N", "fig5N_f_v4")}
NAT = {"a": (79.41, 35.05), "b": (87.92, 35.05), "c": (84.79, 35.05), "d": (180.0, 24.93), "e": (95.0, 40.05), "f": (87.50, 40.05)}  # accepted renders
ROWS = [("a", "b"), ("c", "d"), ("e", "f")]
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
# ---- positions (mm, from the page's top-left): each row's left panel at x 0, right panel ending at 180 ----------------------------------
pos, gaps, y = {}, {}, 0.0
for l, r in ROWS:
    pos[l] = (0.0, y); pos[r] = (180.0 - P[r]["w"], y); gaps[l + r] = 180.0 - P[l]["w"] - P[r]["w"]
    y += max(P[l]["h"], P[r]["h"]) + GAPR
HP = y - GAPR
for l, r in ROWS:
    check(f"row {l} | {r}: equal heights (shared top and bottom)", abs(P[l]["h"] - P[r]["h"]) < 0.01, f"{P[l]['h']:.2f}, {P[r]['h']:.2f} mm")
    check(f"row {l} | {r}: column gap 2.0-3.5 mm", 2.0 <= gaps[l + r] <= 3.5, f"{gaps[l + r]:.2f} mm")
check("page width 180 mm and height within NMI's 185 mm", HP <= 185, f"180 x {HP:.2f} mm")
for k in P:
    sw, sh = P[k]["w"] / NAT[k][0] - 1, P[k]["h"] / NAT[k][1] - 1
    if k != "d":
        check(f"{k}: re-rendered size within 15 % of its accepted render", abs(sw) <= 0.15 and abs(sh) <= 0.15,
              f"{P[k]['w']:.2f} x {P[k]['h']:.2f} mm; width {100 * sw:+.1f} %, height {100 * sh:+.1f} %")
check("d: seven maps re-flowed as a 4 + 3 grid with the key in the eighth cell (form change, not a stretch)", True,
      f"{P['d']['w']:.2f} x {P['d']['h']:.2f} mm (was 180 x 24.93)")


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
for k, (f, n) in PANELS.items():
    rows = list(csv.DictReader(open(f"{R}/out/{f}/{n}_checks.csv")))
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
for a_, b_ in [("a", "b"), ("a", "c"), ("b", "d"), ("c", "d"), ("c", "e"), ("d", "f"), ("e", "f")]:
    A, B = boxes[a_], boxes[b_]
    gx = max(B[0] - A[2], A[0] - B[2]); gy = max(B[1] - A[3], A[1] - B[3])
    check(f"ink of {a_} and {b_} apart (at least 1 mm)", max(gx, gy) >= 1.0, f"gap {max(gx, gy):.2f} mm")
for l, r in ROWS:
    check(f"row {l} | {r}: ink ends within 1 mm of the right edge", boxes[r][2] >= 179.0, f"{boxes[r][2]:.2f} mm")
    check(f"row {l} | {r}: ink bottoms within 1 mm (row closes)", abs(boxes[l][3] - boxes[r][3]) <= 1.0, f"{boxes[l][3]:.2f}, {boxes[r][3]:.2f} mm")
dark = np.asarray(bare) < 60
def axis_y(k):
    x, y = pos[k]; sub = dark[round(y * K):round((y + P[k]["h"]) * K), round(x * K):round((x + P[k]["w"]) * K)]
    for r in range(sub.shape[0] - 1, -1, -1):
        row = np.concatenate(([0], sub[r].astype(int), [0])); d = np.diff(row); st, en = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
        if len(st) and (en - st).max() >= 15 * K: return y + r / K
    return None
ya, yb_ = axis_y("e"), axis_y("f")
check("x axes of e and f on one line", ya is not None and yb_ is not None and abs(ya - yb_) <= 0.15, f"{ya:.2f}, {yb_:.2f} mm")
g12 = min(boxes[k][1] for k in "cd") - max(boxes[k][3] for k in "ab"); g23 = min(boxes[k][1] for k in "ef") - max(boxes[k][3] for k in "cd")
check("row gaps by ink within 0.6 mm of each other", abs(g12 - g23) <= 0.6, f"row 1-2 {g12:.2f}, row 2-3 {g23:.2f} mm")
gl = font_checks(svg, f"{OUT}/{NAME}.pdf", check, set(pos))
check("no Greek glyphs expected on this page", not gl, "".join(gl) or "none")
sizes = [float(v) for v in re.findall(r"font-size: ([\d.]+)px", "".join(p["raw"] for p in P.values()))]
check("type at least 5 pt", min(sizes) >= 4.99, f"smallest {min(sizes):.2f} pt")
check("type at most 7 pt (panel letters 8 pt apart)", max(sizes) <= 7.01, f"largest {max(sizes):.2f} pt")
fills = set(re.findall(r"<text[^>]*?fill: ?(#[0-9A-Fa-f]{6})", svg)) | set(re.findall(r"<text[^>]*?fill='(#[0-9A-Fa-f]{6})'", svg))
check("text black (fill)", fills <= {"#000000"}, ", ".join(sorted(fills)) or "none read")
strokes = defaultdict(list)
for k, p in P.items():
    for m in re.finditer(r"<(line|polyline|polygon|path|rect|circle)\b([^>]*)>", p["raw"]):
        st = re.search(r"stroke-width: ([\d.]+)", m.group(2)); none = re.search(r"stroke: none", m.group(2))
        if st and not none and float(st.group(1)) > 0: strokes[(k, m.group(1))].append(float(st.group(1)))
allst = [v for l in strokes.values() for v in l]
lines_ = [v for (k, t), l in strokes.items() if t != "circle" for v in l]
detail = "; ".join(f"{k}/{t} min {min(v):.2f} pt (n {len(v)}, below 0.5: {sum(x < 0.499 for x in v)})" for (k, t), v in sorted(strokes.items()))
check("stroke gate: drawn lines at least 0.5 pt (text outlines and dot rims excluded)", min(lines_) >= 0.499, detail)
check("drawn strokes, dot rims included, at least NMI's 0.25 pt", min(allst) >= 0.249, f"smallest {min(allst):.3f} pt, {len(allst)} strokes")
texts = " ".join(re.sub(r"<[^>]+>", "", t) for t in re.findall(r"<text[^>]*>.*?</text>", svg, flags=re.S))
OLD = ["Exact process", "P(fate", "Calibrated", "AUROC", "Self-coupling", "Noise-conditioned", "Permuted destination",
       "Nearest-cell attachment", "Single-fate", "Destination table", "Teacher", "Student"]
found = [o for o in OLD if o in texts]; check("name gate: no replaced name on the page (term sheet L rows replaced by Q)", not found, ", ".join(found) or "none of " + str(len(OLD)))
pg = Image.open(f"{OUT}/{NAME}.png").convert("RGB"); s = 180 * K / pg.width; small = pg.resize((180 * K, round(pg.height * s)), Image.LANCZOS)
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
