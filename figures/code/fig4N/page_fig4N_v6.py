"""Step of the figure replay (figures/README.md).
Fig. 4: edits the page of the previous step in place (CW_BASE_PAGE) and writes the changed page.
"""
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import fitz
import numpy as np
from PIL import Image, ImageDraw, ImageFont

H = Path.home()
R = Path(__import__("os").environ["CW_FIG_ROOT"])
sys.path.insert(0, str(R / "scripts/common"))
sys.path.insert(0, str(R / "scripts/tools"))
import export_aligned_20261112_v2 as ex      # noqa: E402
import outline_gate_v2                       # noqa: E402
import replace_panel_copy_v4 as tool         # noqa: E402
import svg2pdf_aligned_v2                    # noqa: E402

OVL = None                                                       # the manuscript checkout; not read in a replay
BASE = Path(__import__("os").environ["CW_BASE_PAGE"])
PD = R / "out/fig4N/panels"
NEW = {"b": "fig4N_c_page5", "c": "fig4N_b_page3"}
OLD = {"b": "fig4N_c_page4", "c": "fig4N_b_page2b"}
SVG = {k: PD / f"{n}_w.svg" for k, n in NEW.items()}
ALN = {k: PD / f"{n}_w_aligned_v2.pdf" for k, n in NEW.items()}
PAN = {"b": PD / "fig4N_c_page5_w_aligned_v2_300dpi.pdf", "c": ALN["c"]}
OUT = R / "out/fig4N/page/fig4N_page_v6.pdf"
PNG = R / "out/fig4N/page/fig4N_page_v6.png"
CHK = R / "out/fig4N/page/fig4N_page_v6_checks.json"
BOARD = R / "review/fig4_v6_before_after.png"
MM = 25.4 / 72
for p in (*ALN.values(), PAN["b"], OUT, PNG, CHK, BOARD):
    assert not p.exists(), f"{p} exists; never overwrite"
L5 = json.load(open(R / "out/fig4N/page/fig4N_page_v5_layout.json"))["panels"]
POS = {k: tuple(L5[k]["pos_mm"]) for k in ("b", "c")}               # (109.363, 0.0) and (0.0, 48.821): page v5's canvases
SIZE_OLD = {k: tuple(L5[k]["size_mm"]) for k in ("b", "c")}
REGION = {"b": (108.5, -0.6, 180.0, 46.5),                           # mm: b's canvas (109.363-180 x 0-45.321) and the letter b
          "c": (-0.1, 47.5, 180.0, L5["c"]["pos_mm"][1] + L5["c"]["size_mm"][1] + 0.605)}   # mm: c's canvas (0-179.998 x 48.821-101.395 for the identifier) and the letter c; replay: the bottom 0.605 mm below c's canvas, which grows with the longest tilted name
G = {}


def gate(item, ok, value):
    G[item] = {"pass": bool(ok), "value": value}
    print(("ok   " if ok else "FAIL ") + f"{item}: {value}")


md5 = lambda b: hashlib.md5(b).hexdigest()
gate("base page = CW_BASE_PAGE, the previous step's output (not read from the manuscript's history)", BASE.is_file(), md5(BASE.read_bytes()))

# ---- 1. panel exports ----------------------------------------------------------------------------------------------------------------
for k in NEW:
    st = svg2pdf_aligned_v2.convert(str(SVG[k]), str(ALN[k]))
    gate(f"panel {k}: aligned export", ALN[k].exists(), {"moved": st["moved"]})
subprocess.run([sys.executable, "-I", str(R / "scripts/common/pdf_cap_dpi_v2.py"), str(ALN["b"]), str(PAN["b"]), "300"], check=True)
for k in NEW:
    og = outline_gate_v2.check(str(PAN[k]))
    pp = fitz.open(PAN[k])[0]
    gate(f"panel {k}: outline gate v2 failed 0", og["failed"] == 0, {x: og[x] for x in ("labels", "failed", "worst")})
    sz = (pp.rect.width * MM, pp.rect.height * MM)
    gate(f"panel {k}: canvas = page v5's {k} (within 0.01 mm); under 1 MB", max(abs(sz[j] - SIZE_OLD[k][j]) for j in range(2)) <= 0.01
         and PAN[k].stat().st_size < 1024 ** 2, {"size_mm": [round(v, 3) for v in sz], "old": SIZE_OLD[k], "kB": round(PAN[k].stat().st_size / 1024, 1)})
    dpis = [round(i["width"] / ((i["bbox"][2] - i["bbox"][0]) / 72), 1) for i in pp.get_image_info()]
    gate(f"panel {k}: rasters at most 300 dpi", all(d <= 300.5 for d in dpis), dpis)
    gate(f"panel {k}: fonts TrueType", *ex.fonts_ok(pp))
    fams = sorted({f[3] for f in pp.get_fonts()})
    gate(f"panel {k}: fonts Arial only", fams and all("Arial" in f for f in fams), fams)
    sizes = sorted({round(s["size"], 2) for b in pp.get_text("dict")["blocks"] for l in b.get("lines", []) for s in l["spans"] if s["text"].strip()})
    gate(f"panel {k}: type at least 5 pt", min(sizes) >= 4.99, sizes)
    raw = SVG[k].read_text(encoding="utf-8"); stw = {}
    for m in re.finditer(r"<(line|polyline|polygon|path|rect|circle)\b([^>]*)>", raw):
        w_ = re.search(r"stroke-width: ([\d.]+)", m.group(2)); none = re.search(r"stroke: none", m.group(2))
        if w_ and not none and float(w_.group(1)) > 0: stw.setdefault(m.group(1), []).append(float(w_.group(1)))
    struct = [v for t in ("line", "polyline", "path", "rect") for v in stw.get(t, [])]
    marks = [v for t in ("circle", "polygon") for v in stw.get(t, [])]
    gate(f"panel {k}: structural strokes at least 0.5 pt; dot rims at least 0.25 pt (as page v5)", (not struct or min(struct) >= 0.499)
         and (not marks or min(marks) >= 0.249), {"structural_min": min(struct) if struct else None, "rims_min": min(marks) if marks else None,
                                                  "n": [len(struct), len(marks)]})

# ---- 2. clear, place, letters --------------------------------------------------------------------------------------------------------
doc = fitz.open(BASE)
page = doc[0]
a = fitz.open(BASE)[0]
L = tool.letters(a)
gate("base letters a, b, c", sorted(L) == ["a", "b", "c"], sorted(L))
reg = {k: fitz.Rect(*[v / MM for v in REGION[k]]) for k in REGION}
for k in reg:
    gate(f"the letter {k} lies inside its region; no other letter touches it", reg[k].contains(L[k]["bbox"])
         and not any(L[o]["bbox"].intersects(reg[k]) for o in L if o != k), [round(v * MM, 2) for v in L[k]["bbox"]])
inside = lambda w, k: reg[k].contains(fitz.Point((w[0] + w[2]) / 2, (w[1] + w[3]) / 2))
inany = lambda w: any(inside(w, k) for k in reg)
for k in reg:
    old = sorted(w[4] for w in fitz.open(PD / f"{OLD[k]}_w.pdf")[0].get_text("words"))
    gate(f"base region {k}: words = page v5's {OLD[k]} + {k} (nothing of a or the other panel inside)",
         sorted(w[4] for w in a.get_text("words") if inside(w, k)) == sorted(old + [k]), len(old) + 1)
for k in reg:
    page.add_redact_annot(reg[k], fill=False)
page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_REMOVE, graphics=fitz.PDF_REDACT_LINE_ART_REMOVE_IF_COVERED, text=fitz.PDF_REDACT_TEXT_REMOVE)
for k in reg:
    lw_ = [w[4] for w in page.get_text("words", clip=reg[k])]
    lm = [d for d in page.get_drawings() if fitz.Rect(d["rect"]).intersects(reg[k]) and not fitz.Rect(d["rect"]).contains(reg[k])
          and not (d["type"] == "f" and d.get("fill") and min(d["fill"]) > 0.99)]
    li = [i["bbox"] for i in page.get_image_info() if fitz.Rect(i["bbox"]).intersects(reg[k])]
    gate(f"region {k} cleared (no words, marks or rasters left)", not lw_ and not lm and not li, {"words": lw_, "marks": len(lm), "rasters": len(li)})
place = {}
for k in NEW:
    pr = fitz.open(PAN[k])[0].rect
    x, y = POS[k][0] / MM, POS[k][1] / MM
    place[k] = fitz.Rect(x, y, x + pr.width, y + pr.height)
    gate(f"panel {k} at page v5's position, inside its region", reg[k].contains(place[k]), [round(v * MM, 3) for v in place[k]])
    page.show_pdf_page(place[k], fitz.open(PAN[k]), 0)
for k in NEW:
    tool._set_letter(page, k, L[k]["origin"])
doc.save(OUT, garbage=3, deflate=True)

# ---- 3. checks -----------------------------------------------------------------------------------------------------------------------
b = fitz.open(OUT)[0]


def px(pg, dpi, clip=None):
    pm = pg.get_pixmap(dpi=dpi, alpha=False, clip=clip)
    return np.frombuffer(pm.samples, np.uint8).reshape(pm.height, pm.width, 3).astype(np.int16)


dpi = 600
A, B = px(a, dpi), px(b, dpi)
diff = np.abs(A - B).max(axis=2)
k_ = dpi / 72
mask = np.zeros(diff.shape, bool)
for r in reg.values():
    mask[max(0, int(r.y0 * k_)):int(np.ceil(r.y1 * k_)), max(0, int(r.x0 * k_)):int(np.ceil(r.x1 * k_))] = True
gate("pixels outside the two regions unchanged at 600 dpi", int((diff[~mask] > 0).sum()) == 0, int((diff[~mask] > 0).sum()))
abox = fitz.Rect(0, 0, reg["b"].x0, reg["c"].y0)                      # panel a's area: left of b's region, above c's
gate("panel a's area (0-108.5 x 0-47.5 mm) identical at 1200 dpi", int((np.abs(px(a, 1200, abox) - px(b, 1200, abox)).max(axis=2) > 0).sum()) == 0,
     [round(v * MM, 2) for v in abox])
gate("words outside the two regions unchanged (panel a's words included)",
     sorted(w[4] for w in a.get_text("words") if not inany(w)) == sorted(w[4] for w in b.get_text("words") if not inany(w)),
     len([w for w in b.get_text("words") if not inany(w)]))
for k in NEW:
    want = sorted([w[4] for w in fitz.open(PAN[k])[0].get_text("words")] + [k])
    gate(f"words in region {k} = {NEW[k]}'s words + {k}", sorted(w[4] for w in b.get_text("words") if inside(w, k)) == want, len(want))
lb = tool.letters(b)
gate("letters a, b, c at their old origins (8-pt Arial Bold)", sorted(lb) == ["a", "b", "c"]
     and all(max(abs(lb[k]["origin"][j] - L[k]["origin"][j]) for j in range(2)) < 0.01 for k in L),
     {k: [round(v * MM, 3) for v in lb[k]["origin"]] for k in lb})
gate("page size unchanged", abs(a.rect.width - b.rect.width) < 1e-6 and abs(a.rect.height - b.rect.height) < 1e-6,
     [round(b.rect.width * MM, 3), round(b.rect.height * MM, 3)])
ri = lambda pg: sorted((round(i["bbox"][0] * MM, 2), round(i["bbox"][1] * MM, 2), round(i["bbox"][2] * MM, 2), round(i["bbox"][3] * MM, 2)) for i in pg.get_image_info())
gate("rasters: the base page's two (b's map background and key) replaced by the new b's two, within 0.01 mm",
     len(ri(a)) == len(ri(b)) == 2 and all(max(abs(p - q) for p, q in zip(x, y)) <= 0.011 for x, y in zip(ri(a), ri(b))), {"base": ri(a), "new": ri(b)})
dpis = [round(i["width"] / ((i["bbox"][2] - i["bbox"][0]) / 72), 1) for i in b.get_image_info()]
gate("page rasters at most 300 dpi", all(d <= 300.5 for d in dpis), dpis)
og = outline_gate_v2.check(str(OUT))
gate("page outline gate v2: failed 0", og["failed"] == 0, {x: og[x] for x in ("labels", "failed", "worst")})
gate("page fonts TrueType", *ex.fonts_ok(b))
txt = b.get_text().replace("\n", " ")
for t in ("r = 0.29", "r = 0.55", "r = 0.34", "r = 0.33", "neutrophil", "monocyte", "CoSpar’s cells"):
    gate(f"page text: \"{t}\" once", txt.count(t) == 1, txt.count(t))
for t in ("r = 0.23", "r = 0.51", "r = 0.40", "r = 0.36"):
    gate(f"page text: page v5's \"{t}\" gone", txt.count(t) == 0, txt.count(t))
b.get_pixmap(dpi=300, alpha=False).save(PNG)


# ---- 4. board ------------------------------------------------------------------------------------------------------------------------
def render(pdf, d, clip=None):
    pm = fitz.open(pdf)[0].get_pixmap(dpi=d, clip=clip, alpha=False)
    return Image.frombytes("RGB", (pm.width, pm.height), pm.samples)


font = ImageFont.truetype(__import__("os").path.join(__import__("os").environ.get("CW_FONT_DIR", "/System/Library/Fonts/Supplemental"), "Arial.ttf"), 40)
CAP, GAP = 64, 50
po, pn = render(BASE, 300), render(OUT, 300)
cb = fitz.Rect(reg["b"].x0, 0, b.rect.width, reg["b"].y1); cc = fitz.Rect(0, reg["c"].y0, b.rect.width, b.rect.height)
bo, bn = render(BASE, 600, cb), render(OUT, 600, cb)
co, cn = render(BASE, 450, cc), render(OUT, 450, cc)
rows = [[("base page, 300 dpi", po), ("new: fig4N_page_v6, 300 dpi", pn)],
        [("b, base page (600 dpi)", bo), ("b, new (600 dpi)", bn)],
        [("c, base page (450 dpi)", co)], [("c, new (450 dpi)", cn)]]
W = max(sum(im.width for _, im in r) + GAP * (len(r) + 1) for r in rows)
Ht = sum(CAP + max(im.height for _, im in r) + GAP for r in rows) + GAP
bd = Image.new("RGB", (W, Ht), "white"); d = ImageDraw.Draw(bd)
y = GAP
for r in rows:
    x = GAP
    for cap, im in r:
        d.text((x, y + 10), cap, fill=(110, 110, 110), font=font)
        bd.paste(im, (x, y + CAP)); d.rectangle([x - 2, y + CAP - 2, x + im.width + 1, y + CAP + im.height + 1], outline=(200, 200, 200), width=2)
        x += im.width + GAP
    y += CAP + max(im.height for _, im in r) + GAP
bd.save(BOARD)
gate("board written", BOARD.exists(), [BOARD.name, list(bd.size)])
json.dump(G, open(CHK, "w"), indent=1, default=str)
print(f"{sum(v['pass'] for v in G.values())} of {len(G)} checks pass -> {CHK}")
assert all(v["pass"] for v in G.values())
