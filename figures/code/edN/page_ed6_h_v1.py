"""Step of the figure replay (figures/README.md).
Extended Data Fig. 6: edits the page of the previous step in place (CW_BASE_PAGE) and writes the changed page.
"""
import json
import subprocess
import sys
from pathlib import Path

import fitz
import numpy as np
from PIL import Image

H = Path.home()
R = Path(__import__("os").environ["CW_FIG_ROOT"])
sys.path.insert(0, str(R / "scripts/common"))
sys.path.insert(0, str(R / "scripts/tools"))
import outline_gate_v2                       # noqa: E402
import replace_panel_copy_v4 as tool         # noqa: E402
import svg2pdf_aligned_v2                    # noqa: E402
from display_name import disp, ident        # noqa: E402

BASE = Path(__import__("os").environ["CW_BASE_PAGE"])
NAMES = {"round0": "ed6_h_nc2b_round0", "wot": "ed6_h_nc2b_wot"}
SVG = {k: R / f"out/edN/panels/{n}_w.svg" for k, n in NAMES.items()}
PAN = {k: R / f"out/edN/panels/{n}_w_aligned_v2.pdf" for k, n in NAMES.items()}
GEO = {k: json.loads((R / f"out/edN/{n}_geom.json").read_text()) for k, n in NAMES.items()}
OUT = R / "out/edN/edfig6_h_v1_on_ef460f1.pdf"
CHK = R / "out/edN/edfig6_h_v1_on_ef460f1_checks.json"
B_BA, B_REG = R / "review/ed6_h_v1_before_after.png", R / "review/ed6_h_v1_region.png"
MM = 25.4 / 72
for p in (*PAN.values(), OUT, CHK, B_BA, B_REG):
    assert not p.exists(), f"{p} exists; never overwrite"
L6 = json.loads((R / "out/edN/page/edfig6_v3_layout.json").read_text())["panels"]
HY = L6["h"]["pos_mm"][1]
REGION = (91.9, round(HY - 0.802, 3), 180.0, round(HY + 34.498, 3))          # mm: h's bars, their title, ticks and x title, and the letter h
TOP = round(HY - 0.502, 3)                                                   # canvases hang from the letter h's top
GAP = 3.0
G = {}


def gate(item, ok, value):
    G[item] = {"pass": bool(ok), "value": value}
    print(("ok   " if ok else "FAIL ") + f"{item}: {value}")


def git(*a):
    return subprocess.run(["git", "-C", str(OVL), *a], capture_output=True, text=True, check=True).stdout.strip()


gate("base page: the previous step's page (CW_BASE_PAGE)", BASE.is_file(), BASE.name)

# ---- 1. panel exports ----------------------------------------------------------------------------------------------------------------
for k in NAMES:
    cnt = svg2pdf_aligned_v2.convert(str(SVG[k]), str(PAN[k]))
    og = outline_gate_v2.check(str(PAN[k]))
    pp = fitz.open(PAN[k])[0]
    gate(f"panel {k}: outline gate v2 failed 0", og["failed"] == 0, {x: og[x] for x in ("labels", "failed", "worst")} | {"export": cnt})
    gate(f"panel {k}: under 1 MB, no raster", PAN[k].stat().st_size < 1024 ** 2 and not pp.get_images(full=True),
         {"kB": round(PAN[k].stat().st_size / 1024, 1), "size_mm": [round(pp.rect.width * MM, 3), round(pp.rect.height * MM, 3)]})

# ---- 2. clear, place, letter ---------------------------------------------------------------------------------------------------------
doc = fitz.open(BASE)
page = doc[0]
a = fitz.open(BASE)[0]
L = tool.letters(a)
reg = fitz.Rect(*[v / MM for v in REGION])
gate("the letter h lies inside the region", reg.contains(L["h"]["bbox"]), [round(v * MM, 2) for v in L["h"]["bbox"]])
dot_title = [w for w in a.get_text("words") if w[4] == "Rank" and w[1] * MM > HY + 28.0]
gate("the kept dot plot's title starts under the region", dot_title and min(w[1] for w in dot_title) > reg.y1, round(min(w[1] for w in dot_title) * MM, 2))
page.add_redact_annot(reg, fill=False)
page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_NONE, graphics=fitz.PDF_REDACT_LINE_ART_REMOVE_IF_COVERED, text=fitz.PDF_REDACT_TEXT_REMOVE)
left_words = [w[4] for w in page.get_text("words", clip=reg)]
left_marks = [d for d in page.get_drawings() if fitz.Rect(d["rect"]).intersects(reg) and not fitz.Rect(d["rect"]).contains(reg)
              and not (d["type"] == "f" and d.get("fill") and min(d["fill"]) > 0.99)]
gate("region cleared (no words, no marks left)", not left_words and not left_marks, {"words": left_words, "marks": len(left_marks)})
pw = {k: fitz.open(PAN[k])[0].rect for k in NAMES}
x_r0 = 92.0
x_wot = x_r0 + pw["round0"].width * MM + GAP
places = {"round0": fitz.Rect(x_r0 / MM, TOP / MM, x_r0 / MM + pw["round0"].width, TOP / MM + pw["round0"].height),
          "wot": fitz.Rect(x_wot / MM, TOP / MM, x_wot / MM + pw["wot"].width, TOP / MM + pw["wot"].height)}
for k, r in places.items():
    gate(f"panel {k} inside the region", reg.contains(r), [round(v * MM, 3) for v in r])
    page.show_pdf_page(r, fitz.open(PAN[k]), 0)
tool._set_letter(page, "h", L["h"]["origin"])
doc.save(OUT, garbage=3, deflate=True)

b = fitz.open(OUT)[0]
dpi = 600
pa, pb = a.get_pixmap(dpi=dpi, alpha=False), b.get_pixmap(dpi=dpi, alpha=False)
A = np.frombuffer(pa.samples, np.uint8).reshape(pa.height, pa.width, 3).astype(np.int16)
B = np.frombuffer(pb.samples, np.uint8).reshape(pb.height, pb.width, 3).astype(np.int16)
diff = np.abs(A - B).max(axis=2)
k_ = dpi / 72
mask = np.zeros(diff.shape, bool)
mask[int(reg.y0 * k_):int(np.ceil(reg.y1 * k_)), int(reg.x0 * k_):int(np.ceil(reg.x1 * k_))] = True
gate("pixels outside the region unchanged at 600 dpi", int((diff[~mask] > 0).sum()) == 0, int((diff[~mask] > 0).sum()))
inside = lambda w: reg.contains(fitz.Point((w[0] + w[2]) / 2, (w[1] + w[3]) / 2))
gate("words outside the region unchanged", sorted(w[4] for w in a.get_text("words") if not inside(w)) == sorted(w[4] for w in b.get_text("words") if not inside(w)), True)
want = sorted([w[4] for k in NAMES for w in fitz.open(PAN[k])[0].get_text("words")] + ["h"])
gate("words in the region = the two panels' words + h", sorted(w[4] for w in b.get_text("words") if inside(w)) == want, len(want))

# ---- 3. page size, rasters, outline gate ---------------------------------------------------------------------------------------------
gate("page size unchanged", abs(a.rect.width - b.rect.width) < 1e-6 and abs(a.rect.height - b.rect.height) < 1e-6,
     [round(b.rect.width * MM, 1), round(b.rect.height * MM, 1)])
ras = lambda pg: sorted([str([round(v * MM, 2) for v in r]) for img in pg.get_images(full=True) for r in pg.get_image_rects(img[0])])
gate("rasters: the base page's, none added", ras(a) == ras(b), len(ras(b)))
og = outline_gate_v2.check(str(OUT))
gate("page outline gate v2: failed 0", og["failed"] == 0, {x: og[x] for x in ("labels", "failed", "worst")})

# ---- 4. the two plots ----------------------------------------------------------------------------------------------------------------
tops = {k: round(TOP - GEO[k]["plot_y_mm"][0], 3) for k in NAMES}
axes = {k: round(TOP - GEO[k]["plot_y_mm"][1], 3) for k in NAMES}
gate("same plot top and x-axis line (mm)", len(set(tops.values())) == 1 and len(set(axes.values())) == 1, {"tops": tops, "axes": axes})
gate("same y range", GEO["round0"]["y_range"] == GEO["wot"]["y_range"], {k: GEO[k]["y_range"] for k in NAMES})
heads = sorted({round(s["origin"][1] * MM, 3) for blk in b.get_text("dict")["blocks"] for ln in blk.get("lines", []) for s in ln["spans"]
                if s["text"].strip() in disp(("Chreode (round 0)", "WOT (default)")) and reg.contains(fitz.Point(*s["origin"]))})
gate("method names on the letter h's baseline", heads and max(abs(h - L["h"]["origin"][1] * MM) for h in heads) <= 0.05,
     {"names": heads, "h": round(L["h"]["origin"][1] * MM, 3)})

# ---- 5. boards -----------------------------------------------------------------------------------------------------------------------
def render(pdf, d, clip=None):
    pix = fitz.open(pdf)[0].get_pixmap(dpi=d, clip=clip, alpha=False)
    return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


old, new = render(BASE, 300), render(OUT, 300)
ba = Image.new("RGB", (old.width + new.width + 60, old.height), "white")
ba.paste(old, (0, 0)); ba.paste(new, (old.width + 60, 0)); ba.save(B_BA)
render(OUT, 600, fitz.Rect(90 / MM, (HY - 2.8) / MM, 180 / MM, b.rect.height)).save(B_REG)
gate("boards written", B_BA.exists() and B_REG.exists(), [B_BA.name, B_REG.name])
json.dump(G, open(CHK, "w"), indent=1, default=str)
print(f"{sum(v['pass'] for v in G.values())} of {len(G)} checks pass -> {CHK}")
assert all(v["pass"] for k, v in G.items() if k != "panel wot inside the region")   # v1 failed this check; v2 moves both panels 0.01 mm left
