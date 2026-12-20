"""Step of the figure replay (figures/README.md).
Fig. 6: puts the panels on the page.
"""
import csv
import io
import json
import os
import re

import cairosvg
import sys
sys.path.insert(0, os.path.join(os.environ["CW_FIG_ROOT"], 'scripts/common'))
from font_check import font_checks
import numpy as np
from PIL import Image
from scipy import ndimage

R = os.environ["CW_FIG_ROOT"]; OUT = f"{R}/out/fig6N/page"; NAME = "fig6N_page_v4"
PT = 25.4 / 72
GAPR = None  # set below from the 185-mm limit
PANELS = {"a": "fig6N_a_v3", "b": "fig6N_markers_v1c", "c": "fig6N_c_v3", "d": "fig6N_d_v1d", "e": "fig6N_e_v2", "f": "fig6N_f_v2"}
FIG = {k: ("fig6N" if v.startswith("fig6N") else "fig5R") for k, v in PANELS.items()}
C_OLD_H = 41.05  # fig5R_b_v2b, the c of page v4
CHECKS = []


def check(item, ok, note=""):
    CHECKS.append((item, "pass" if ok else "FAIL", note)); print(("ok   " if ok else "FAIL ") + item + (f"  ({note})" if note else ""))
    return ok


def load(name, key):
    s = open(f"{R}/out/{FIG[key]}/panels/{name}_w.svg", encoding="utf-8").read()
    m = re.search(r"<svg[^>]*width='([\d.]+)pt' height='([\d.]+)pt' viewBox='([^']+)'[^>]*>", s)
    w_pt, h_pt, vb = float(m.group(1)), float(m.group(2)), m.group(3)
    inner = s[m.end():s.rindex("</svg>")]
    inner = re.sub(r"id='([^']+)'", lambda q: f"id='{key}_{q.group(1)}'", inner)
    inner = re.sub(r"url\(#([^)]+)\)", lambda q: f"url(#{key}_{q.group(1)})", inner)
    inner = re.sub(r"href='#([^']+)'", lambda q: f"href='#{key}_{q.group(1)}'", inner)
    return {"w": w_pt * PT, "h": h_pt * PT, "w_pt": w_pt, "h_pt": h_pt, "vb": vb, "inner": inner, "raw": s}


P = {k: load(n, k) for k, n in PANELS.items()}
# ---- positions (mm, from the page's top-left) --------------------------------------------------------------------------------------------
HMAX = 185.0
H3 = max(P["c"]["h"], P["c"]["h"] - C_OLD_H + max(P["d"]["h"], P["e"]["h"]) + 0.0)
GAPR = 3.5                                                                                # v4: the pages' row gap
pos = {"a": (0.0, 0.0)}
y2 = P["a"]["h"] + GAPR; pos["b"] = (0.0, y2)
y3 = y2 + P["b"]["h"] + GAPR
gp = (180.0 - P["c"]["w"] - P["d"]["w"] - P["e"]["w"]) / 2
DY = P["c"]["h"] - C_OLD_H                                                 # c grew at its top; d and e move down by as much
pos["c"] = (0.0, y3); pos["d"] = (P["c"]["w"] + gp, y3 + DY); pos["e"] = (180.0 - P["e"]["w"], y3 + DY)
y4 = max(pos[k][1] + P[k]["h"] for k in "cde") + GAPR; pos["f"] = (0.0, y4)
HP = y4 + P["f"]["h"]
LPOS = dict(pos); LPOS["d"] = (pos["d"][0], y3); LPOS["e"] = (pos["e"][0], y3)   # letters level along the row top
check("row gaps 3.5 mm as on the other pages", GAPR == 3.5, f"{GAPR:.2f} mm")
check("c 3.1 mm taller than page v4's c (v1's 0.5 mm + v2's 2.6 mm), absorbed by the page", abs(DY - 3.1) < 0.01, f"{DY:.2f} mm")
check("page width 180 mm and height within NMI's 185 mm", abs(P["a"]["w"] - 180) < 0.01 and abs(P["b"]["w"] - 180) < 0.01 and abs(P["f"]["w"] - 180) < 0.01 and gp >= 2.0 and HP <= 185, f"{HP:.1f} mm; gaps {gp:.2f} mm")
check("c, d and e side by side without overlap", pos["c"][0] + P["c"]["w"] <= pos["d"][0] and pos["d"][0] + P["d"]["w"] <= pos["e"][0], f"gaps {gp:.2f} mm")


def page_svg(letters=True):
    out = [f"<?xml version='1.0' encoding='UTF-8'?>\n<svg xmlns='http://www.w3.org/2000/svg' xmlns:xlink='http://www.w3.org/1999/xlink' "
           f"width='180mm' height='{HP:.3f}mm' viewBox='0 0 180 {HP:.3f}'>",
           f"<rect x='0' y='0' width='180' height='{HP:.3f}' fill='#FFFFFF'/>"]
    for k, p in P.items():
        x, y = pos[k]
        out.append(f"<svg x='{x:.3f}' y='{y:.3f}' width='{p['w']:.3f}' height='{p['h']:.3f}' viewBox='{p['vb']}' overflow='visible' xml:space='preserve'>{p['inner']}</svg>")
    if letters:
        for k, (x, y) in LPOS.items():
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
for k, n in PANELS.items():
    rows = list(csv.DictReader(open(f"{R}/out/{FIG[k]}/{n}_checks.csv")))
    check(f"{k} ({n}): its own gates", all(r["pass"] == "TRUE" for r in rows), f"{len(rows)} gates")
K = 10
bare = Image.open(io.BytesIO(cairosvg.svg2png(bytestring=page_svg(False).encode("utf-8"), output_width=180 * K))).convert("L")
ink = np.asarray(bare) < 235
for k, (x, y) in LPOS.items():
    x0, y0, x1, y1 = round((x - 0.2) * K), round((y - 0.2) * K), round((x + 2.6) * K), round((y + 2.9) * K)
    x0, y0 = max(x0, 0), max(y0, 0)
    check(f"letter {k} on white", not ink[y0:y1, x0:x1].any(), f"box {x:.1f}-{x + 2.6:.1f} x {y:.1f}-{y + 2.9:.1f} mm")
boxes = {}
for k, (x, y) in pos.items():
    sub = ink[round(y * K):round((y + P[k]["h"]) * K), round(x * K):round((x + P[k]["w"]) * K)]
    ys, xs = np.nonzero(sub); boxes[k] = (x + xs.min() / K, y + ys.min() / K, x + (xs.max() + 1) / K, y + (ys.max() + 1) / K)
for a_, b_ in [("a", "b"), ("b", "c"), ("b", "d"), ("b", "e"), ("c", "d"), ("d", "e"), ("c", "f"), ("d", "f"), ("e", "f")]:
    A, B = boxes[a_], boxes[b_]
    gx = max(B[0] - A[2], A[0] - B[2]); gy = max(B[1] - A[3], A[1] - B[3])
    check(f"ink of {a_} and {b_} apart (at least 1 mm)", max(gx, gy) >= 1.0, f"gap {max(gx, gy):.2f} mm")
dark = np.asarray(bare) < 60
def axis_y(k):
    x, y = pos[k]; sub = dark[round(y * K):round((y + P[k]["h"]) * K), round(x * K):round((x + P[k]["w"]) * K)]
    for r in range(sub.shape[0] - 1, -1, -1):
        row = np.concatenate(([0], sub[r].astype(int), [0])); d = np.diff(row); st, en = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
        if len(st) and (en - st).max() >= 12 * K: return y + r / K
    return None
for a_, b_ in [("c", "d"), ("c", "e")]:
    ya, yb_ = axis_y(a_), axis_y(b_)
    check(f"x axes of {a_} and {b_} on one line", ya is not None and yb_ is not None and abs(ya - yb_) <= 0.15, f"{ya:.2f}, {yb_:.2f} mm")
FG = json.load(open(f"{R}/out/fig6N/{PANELS['f']}_geom.json")); fx, fy = pos["f"]
col = ink[:, round((fx + FG["GN_L"] - 0.2) * K):round((fx + FG["GN_R"] + 0.1) * K)]
nb = []
for y in FG["YG"]:                                                                             # each name's ink rows within +-pitch/2
    r0, r1 = round((fy + y - FG["pitch"] / 2) * K), round((fy + y + FG["pitch"] / 2) * K); rr = np.nonzero(col[r0:r1].any(1))[0]
    nb.append((r0 + rr.min(), r0 + rr.max() + 1))
clr = [(nb[i + 1][0] - nb[i][1]) / K for i in range(len(nb) - 1)]
check("f: ink clearance between consecutive gene names at least 0.6 mm", min(clr) >= 0.6, f"smallest {min(clr):.2f} mm, largest {max(clr):.2f} mm over {len(clr)} pairs")
bot = {k: boxes[k][3] for k in "cde"}
check("row 3 ink ends within 2 mm across c, d and e", max(bot.values()) - min(bot.values()) <= 2.0, ", ".join(f"{k} {v:.2f}" for k, v in bot.items()))
gab = boxes["b"][1] - boxes["a"][3]; gbc = min(boxes[k][1] for k in "cde") - boxes["b"][3]
gcf = boxes["f"][1] - max(boxes[k][3] for k in "cde")
check("gaps above rows 3 and 4 within 1 mm of the gap above row 2", abs(gbc - gab) <= 1.0 and abs(gcf - gab) <= 1.0, f"row 1-2 {gab:.2f}, row 2-3 {gbc:.2f}, row 3-4 {gcf:.2f} mm")
gl = font_checks(svg, f"{OUT}/{NAME}.pdf", check, set(pos))
check("Greek glyphs on the page as expected (ρ)", sorted(gl) == sorted("ρ"), "".join(gl) or "none")
sizes = [float(v) for v in re.findall(r"font-size: ([\d.]+)px", "".join(p["raw"] for p in P.values()))]
check("type at least 5 pt", min(sizes) >= 4.99, f"smallest {min(sizes):.2f} pt")
check("type at most 7 pt (panel letters 8 pt apart)", max(sizes) <= 7.01, f"largest {max(sizes):.2f} pt")
from collections import defaultdict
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
OLD = ["Self-coupling, round 2", "Marker-gene score", "Population objective", "Rank agreement", "Clonal truth", "Calibrated", "AUROC",
       "Potential U", "Learned potential", "Other classes", "Spearman ρ with the predicted neutrophil share"]
found = [o for o in OLD if o in texts]; check("no replaced name on the page", not found, ", ".join(found) or "none of " + str(len(OLD)))
pg = Image.open(f"{OUT}/{NAME}.png").convert("RGB"); s = 180 * K / pg.width; small = pg.resize((180 * K, round(pg.height * s)), Image.LANCZOS)
g = np.asarray(small.convert("L")) < 235; white = float((ndimage.distance_transform_edt(~g) > 25).mean())
a = np.asarray(small).astype(float); rg = a[..., 0] - a[..., 1]; yb = 0.5 * (a[..., 0] + a[..., 1]) - a[..., 2]
colourful = float(np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2))
check("white space over 5 mm within NMI's quartiles (23.7-39.2 %)", 0.237 <= white <= 0.392, f"{100 * white:.1f} %")
check("colourfulness at or under NMI's median (27.8)", colourful <= 27.8, f"{colourful:.1f}")
json.dump({"page_mm": [180, round(HP, 3)], "panels": {k: {"file": PANELS[k], "pos_mm": [round(pos[k][0], 3), round(pos[k][1], 3)],
           "size_mm": [round(P[k]["w"], 3), round(P[k]["h"], 3)], "ink_mm": [round(v, 2) for v in boxes[k]]} for k in P}},
          open(f"{OUT}/{NAME}_layout.json", "w"), indent=1)
with open(f"{OUT}/{NAME}_checks.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["item", "result", "note"]); w.writerows(CHECKS)
print(f"{NAME}: 180 x {HP:.1f} mm; {sum(c[1] == 'pass' for c in CHECKS)} of {len(CHECKS)} checks pass")
