"""Step of the figure replay (figures/README.md).
Extended Data Fig. 3: puts the panels on the page.
Extended Data Fig. 5: puts the panels on the page.
Extended Data Fig. 6: puts the panels on the page.
Extended Data Fig. 7: puts the panels on the page.
Extended Data Fig. 8: puts the panels on the page.
"""
import csv, io, json, os, re, sys
import cairosvg
import sys
sys.path.insert(0, os.path.join(os.environ["CW_FIG_ROOT"], 'scripts/common'))
from font_check import font_checks
import numpy as np
from PIL import Image
from scipy import ndimage
R = os.environ["CW_FIG_ROOT"]; PANS = [f"{R}/out/edN/panels", f"{R}/out/edR/panels", f"{R}/out/fig2R/panels"]; OUT = f"{R}/out/edN/page"; PT = 25.4 / 72
SPEC = json.load(open(sys.argv[1])); NAME = SPEC["name"]; GAP = SPEC.get("gap", 3.5); MAXH = SPEC.get("max_h", 230)
CHECKS = []
def check(item, ok, note=""):
    CHECKS.append((item, "pass" if ok else "FAIL", note)); print(("ok   " if ok else "FAIL ") + item + (f"  ({note})" if note else "")); return ok
def load(name, key):
    PAN = next(d for d in PANS if os.path.exists(f"{d}/{name}_w.svg")); s = open(f"{PAN}/{name}_w.svg", encoding="utf-8").read()
    m = re.search(r"<svg[^>]*width='([\d.]+)pt' height='([\d.]+)pt' viewBox='([^']+)'[^>]*>", s)
    inner = s[m.end():s.rindex("</svg>")]
    inner = re.sub(r"id='([^']+)'", lambda q: f"id='{key}_{q.group(1)}'", inner)
    inner = re.sub(r"url\(#([^)]+)\)", lambda q: f"url(#{key}_{q.group(1)})", inner)
    inner = re.sub(r"href='#([^']+)'", lambda q: f"href='#{key}_{q.group(1)}'", inner)
    return {"w": float(m.group(1)) * PT, "h": float(m.group(2)) * PT, "vb": m.group(3), "inner": inner, "raw": s, "name": name}
P, pos, letters = {}, {}, "abcdefghijklmnop"; y = 0.0; li = 0
for row in SPEC["rows"]:
    hmax = 0
    for cell in row:
        k = letters[li]; li += 1; P[k] = load(cell["panel"], k); pos[k] = (cell.get("x", 0.0), y + cell.get("dy", 0.0)); hmax = max(hmax, cell.get("dy", 0.0) + P[k]["h"])
    y += hmax + GAP
HP = y - GAP
check("page 180 mm wide and at most %d mm tall" % MAXH, all(pos[k][0] + P[k]["w"] <= 180.01 for k in P) and HP <= MAXH, f"{HP:.1f} mm")
def page_svg(lett=True):
    o = [f"<?xml version='1.0' encoding='UTF-8'?>\n<svg xmlns='http://www.w3.org/2000/svg' xmlns:xlink='http://www.w3.org/1999/xlink' width='180mm' height='{HP:.3f}mm' viewBox='0 0 180 {HP:.3f}'>",
         f"<rect x='0' y='0' width='180' height='{HP:.3f}' fill='#FFFFFF'/>"]
    for k, p in P.items():
        x, yy = pos[k]
        o.append(f"<svg x='{x:.3f}' y='{yy:.3f}' width='{p['w']:.3f}' height='{p['h']:.3f}' viewBox='{p['vb']}' overflow='visible' xml:space='preserve'>{p['inner']}</svg>")
    if lett:
        for k, (x, yy) in pos.items():
            o.append(f"<text x='{x:.3f}' y='{yy + 2.05:.3f}' style='font-family: \"Arial\"; font-weight: bold; font-size: {8 * PT:.4f}px;' fill='#000000'>{k}</text>")
    o.append("</svg>"); return "\n".join(o)
os.makedirs(OUT, exist_ok=True)
for e in ("svg", "pdf", "png"): assert not os.path.exists(f"{OUT}/{NAME}.{e}"), f"{NAME}.{e} exists; never overwrite"
svg = page_svg(True); open(f"{OUT}/{NAME}.svg", "w", encoding="utf-8").write(svg)
cairosvg.svg2pdf(bytestring=svg.encode(), write_to=f"{OUT}/{NAME}.pdf")
cairosvg.svg2png(bytestring=svg.encode(), write_to=f"{OUT}/{NAME}.png", dpi=600, output_width=round(180 / 25.4 * 600))
for k, p in P.items():
    f = next((q for q in (f"{R}/out/edN/{p['name']}_checks.csv", f"{R}/out/edR/{p['name']}_checks.csv", f"{R}/out/fig2R/{p['name']}_checks.csv") if os.path.exists(q)), "")
    rows = list(csv.DictReader(open(f))) if os.path.exists(f) else []
    check(f"{k} ({p['name']}): its own gates", bool(rows) and all(r["pass"] == "TRUE" for r in rows), f"{len(rows)} gates")
K = 10
bare = np.asarray(Image.open(io.BytesIO(cairosvg.svg2png(bytestring=page_svg(False).encode(), output_width=180 * K))).convert("L")) < 235
for k, (x, yy) in pos.items():
    x0, y0, x1, y1 = max(round((x - 0.2) * K), 0), max(round((yy - 0.2) * K), 0), round((x + 2.6) * K), round((yy + 2.9) * K)
    check(f"letter {k} on white", not bare[y0:y1, x0:x1].any())
boxes = {}
for k, (x, yy) in pos.items():
    sub = bare[round(yy * K):round((yy + P[k]["h"]) * K), round(x * K):round((x + P[k]["w"]) * K)]
    ys, xs = np.nonzero(sub); boxes[k] = (x + xs.min() / K, yy + ys.min() / K, x + (xs.max() + 1) / K, yy + (ys.max() + 1) / K)
ks = list(P)
for i in range(len(ks)):
    for j in range(i + 1, len(ks)):
        A, B = boxes[ks[i]], boxes[ks[j]]
        if A[2] < B[0] - 5 or B[2] < A[0] - 5 or A[3] < B[1] - 5 or B[3] < A[1] - 5: continue
        gx = max(B[0] - A[2], A[0] - B[2]); gy = max(B[1] - A[3], A[1] - B[3])
        check(f"ink of {ks[i]} and {ks[j]} apart (at least 1 mm)", max(gx, gy) >= 1.0, f"gap {max(gx, gy):.2f} mm")
gl = font_checks(svg, f"{OUT}/{NAME}.pdf", check, set(pos))
check("Greek glyphs on the page as expected (" + SPEC.get("greek", "none") + ")", sorted(gl) == sorted(SPEC.get("greek", "")), "".join(gl) or "none")
sizes = [float(v) for v in re.findall(r"font-size: ([\d.]+)px", "".join(p["raw"] for p in P.values()))]
check("type 5-7 pt (panel letters 8 pt apart)", min(sizes) >= 4.99 and max(sizes) <= 7.01, f"{min(sizes):.2f}-{max(sizes):.2f} pt")
strokes = []
for p in P.values():
    for m in re.finditer(r"<(line|polyline|polygon|path|rect|circle)\b([^>]*)>", p["raw"]):
        st = re.search(r"stroke-width: ([\d.]+)", m.group(2)); none = re.search(r"stroke: none", m.group(2))
        if st and not none and float(st.group(1)) > 0: strokes.append(float(st.group(1)))
check("drawn strokes at least 0.25 pt", (min(strokes) if strokes else 1) >= 0.249, f"smallest {min(strokes) if strokes else 0:.3f} pt")
col = [f"{k}:{t}" for k, p in P.items() for m in re.finditer(r"<text\b([^>]*)>([^<]*)", p["raw"]) for t in [m.group(2)]
       if any(c.upper() not in ("#000000", "#FFFFFF") for c in re.findall(r"(?:fill|stroke): ?(#[0-9A-Fa-f]{6})", m.group(1)))]
check("no coloured text", not col, ", ".join(col[:5]) or "all black")
pg = Image.open(f"{OUT}/{NAME}.png").convert("RGB"); small = pg.resize((180 * K, round(pg.height * 180 * K / pg.width)), Image.LANCZOS)
gg = np.asarray(small.convert("L")) < 235; white = float((ndimage.distance_transform_edt(~gg) > 25).mean())
a = np.asarray(small).astype(float); rg = a[..., 0] - a[..., 1]; yb = 0.5 * (a[..., 0] + a[..., 1]) - a[..., 2]
colourful = float(np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2))
check("white space over 5 mm within NMI's quartiles (23.7-39.2 %)", 0.237 <= white <= 0.392, f"{100 * white:.1f} %")
check("colourfulness at or under NMI's median (27.8)", colourful <= 27.8, f"{colourful:.1f}")
json.dump({"page_mm": [180, round(HP, 3)], "panels": {k: {"file": P[k]["name"], "pos_mm": [round(pos[k][0], 3), round(pos[k][1], 3)],
           "size_mm": [round(P[k]["w"], 3), round(P[k]["h"], 3)], "ink_mm": [round(v, 2) for v in boxes[k]]} for k in P}}, open(f"{OUT}/{NAME}_layout.json", "w"), indent=1)
with open(f"{OUT}/{NAME}_checks.csv", "w", newline="") as f: w = csv.writer(f); w.writerow(["item", "result", "note"]); w.writerows(CHECKS)
print(f"{NAME}: 180 x {HP:.1f} mm; {sum(c[1] == 'pass' for c in CHECKS)} of {len(CHECKS)} checks pass")
