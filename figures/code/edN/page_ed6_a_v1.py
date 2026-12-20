"""Step of the figure replay (figures/README.md).
Extended Data Fig. 6: edits the page of the previous step in place (CW_BASE_PAGE) and writes the changed page.
"""
import hashlib
import json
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

BASE = Path(__import__("os").environ["CW_BASE_PAGE"])
OVL_COPY = BASE                              # the board's "before"
SVG = R / "out/edN/panels/ed6_a_nc2_w.svg"
PAN = R / "out/edN/panels/ed6_a_nc2_w_aligned_v2.pdf"
OUT = R / "out/edN/edfig6_a_v1_on_7f0ea9d.pdf"
PNG = R / "out/edN/edfig6_a_v1_on_7f0ea9d.png"
CHK = R / "out/edN/edfig6_a_v1_on_7f0ea9d_checks.json"
BOARD = R / "review/ed6_a_v1_before_after.png"
MM = 25.4 / 72
for p in (PAN, OUT, PNG, CHK, BOARD):
    assert not p.exists(), f"{p} exists; never overwrite"
L6 = json.loads((R / "out/edN/page/edfig6_v3_layout.json").read_text())["panels"]
AH = L6["a"]["size_mm"][1]
REGION = (0.0, -0.6, 88.05, round(AH + 0.06, 3))           # mm: a's canvas and the letter a (its box starts 0.5 mm above the page)
G = {}


def gate(item, ok, value):
    G[item] = {"pass": bool(ok), "value": value}
    print(("ok   " if ok else "FAIL ") + f"{item}: {value}")


md5 = lambda p: hashlib.md5(p.read_bytes()).hexdigest()
gate("base page: the previous step's page (CW_BASE_PAGE)", BASE.is_file(), md5(BASE))

# ---- 1. panel export -----------------------------------------------------------------------------------------------------------------
st = svg2pdf_aligned_v2.convert(str(SVG), str(PAN))
og = outline_gate_v2.check(str(PAN))
pp = fitz.open(PAN)[0]
gate("panel: outline gate v2 failed 0", og["failed"] == 0, {x: og[x] for x in ("labels", "failed", "worst")} | {"moved": st["moved"]})
gate("panel: under 1 MB; canvas 88.00 x nc1 height as nc1", PAN.stat().st_size < 1024 ** 2 and abs(pp.rect.width * MM - 88.0) < 0.005
     and abs(pp.rect.height * MM - AH) < 0.005, {"kB": round(PAN.stat().st_size / 1024, 1),
                                                   "size_mm": [round(pp.rect.width * MM, 3), round(pp.rect.height * MM, 3)]})

# ---- 2. clear, place, letter ---------------------------------------------------------------------------------------------------------
doc = fitz.open(BASE)
page = doc[0]
a = fitz.open(BASE)[0]
L = tool.letters(a)
reg = fitz.Rect(*[v / MM for v in REGION])
gate("the letter a lies inside the region", reg.contains(L["a"]["bbox"]), [round(v * MM, 2) for v in L["a"]["bbox"]])
others = {k: [round(v * MM, 2) for v in L[k]["bbox"]] for k in L if k != "a" and L[k]["bbox"].intersects(reg)}
gate("no other panel letter touches the region", not others, others)
nc1 = sorted(w[4] for w in fitz.open(R / "out/edN/panels/ed6_a_nc1_w.pdf")[0].get_text("words"))
inside = lambda w: reg.contains(fitz.Point((w[0] + w[2]) / 2, (w[1] + w[3]) / 2))
gate("words in the base region = nc1's words + a (nothing of a neighbour inside)", sorted(w[4] for w in a.get_text("words") if inside(w)) == sorted(nc1 + ["a"]), len(nc1) + 1)
page.add_redact_annot(reg, fill=False)
page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_REMOVE, graphics=fitz.PDF_REDACT_LINE_ART_REMOVE_IF_COVERED, text=fitz.PDF_REDACT_TEXT_REMOVE)
left_words = [w[4] for w in page.get_text("words", clip=reg)]
left_marks = [d for d in page.get_drawings() if fitz.Rect(d["rect"]).intersects(reg) and not fitz.Rect(d["rect"]).contains(reg)
              and not (d["type"] == "f" and d.get("fill") and min(d["fill"]) > 0.99)]
left_imgs = [i["bbox"] for i in page.get_image_info() if fitz.Rect(i["bbox"]).intersects(reg)]
gate("region cleared (no words, marks or rasters left)", not left_words and not left_marks and not left_imgs,
     {"words": left_words, "marks": len(left_marks), "rasters": len(left_imgs)})
place = fitz.Rect(0, 0, pp.rect.width, pp.rect.height)
gate("panel inside the region", reg.contains(place), [round(v * MM, 3) for v in place])
page.show_pdf_page(place, fitz.open(PAN), 0)
tool._set_letter(page, "a", L["a"]["origin"])
doc.save(OUT, garbage=3, deflate=True)

b = fitz.open(OUT)[0]
dpi = 600
pa, pb = a.get_pixmap(dpi=dpi, alpha=False), b.get_pixmap(dpi=dpi, alpha=False)
A = np.frombuffer(pa.samples, np.uint8).reshape(pa.height, pa.width, 3).astype(np.int16)
B = np.frombuffer(pb.samples, np.uint8).reshape(pb.height, pb.width, 3).astype(np.int16)
diff = np.abs(A - B).max(axis=2)
k_ = dpi / 72
mask = np.zeros(diff.shape, bool)
mask[max(0, int(reg.y0 * k_)):int(np.ceil(reg.y1 * k_)), max(0, int(reg.x0 * k_)):int(np.ceil(reg.x1 * k_))] = True
gate("pixels outside the region unchanged at 600 dpi", int((diff[~mask] > 0).sum()) == 0, int((diff[~mask] > 0).sum()))
gate("words outside the region unchanged", sorted(w[4] for w in a.get_text("words") if not inside(w)) == sorted(w[4] for w in b.get_text("words") if not inside(w)), True)
want = sorted([w[4] for w in pp.get_text("words")] + ["a"])
gate("words in the region = the panel's words + a", sorted(w[4] for w in b.get_text("words") if inside(w)) == want, len(want))
la = tool.letters(b)
gate("letter a at its old origin", "a" in la and max(abs(la["a"]["origin"][j] - L["a"]["origin"][j]) for j in range(2)) < 0.01,
     [round(v * MM, 3) for v in la["a"]["origin"]] if "a" in la else None)

# ---- 3. page size, rasters, outline gate, fonts --------------------------------------------------------------------------------------
gate("page size unchanged", abs(a.rect.width - b.rect.width) < 1e-6 and abs(a.rect.height - b.rect.height) < 1e-6,
     [round(b.rect.width * MM, 1), round(b.rect.height * MM, 1)])
rinfo = lambda pg: sorted((i["width"], i["height"], tuple(i["bbox"])) for i in pg.get_image_info())
ra, rb = rinfo(a), rinfo(b)
gate("rasters: a's two key rasters replaced by the panel's two at the same places (within 0.005 mm) and pixel sizes",
     len(ra) == len(rb) and all(x[:2] == y[:2] and max(abs(p - q) for p, q in zip(x[2], y[2])) * MM <= 0.005 for x, y in zip(ra, rb)),
     [(y[0], y[1], [round(v * MM, 4) for v in y[2]]) for y in rb])
dpis = [(round(i["width"] / ((i["bbox"][2] - i["bbox"][0]) / 72)), round(i["height"] / ((i["bbox"][3] - i["bbox"][1]) / 72))) for i in b.get_image_info()]
gate("rasters at most 300 dpi across (pdf_cap_dpi_v2's measure, the image width)", all(d[0] <= 300 for d in dpis), {"dpi (across, along)": dpis})
og = outline_gate_v2.check(str(OUT))
gate("page outline gate v2: failed 0", og["failed"] == 0, {x: og[x] for x in ("labels", "failed", "worst")})
gate("fonts TrueType", *ex.fonts_ok(b))
b.get_pixmap(dpi=300, alpha=False).save(PNG)

# ---- 4. board ------------------------------------------------------------------------------------------------------------------------
def render(pdf, d, clip=None):
    pix = fitz.open(pdf)[0].get_pixmap(dpi=d, clip=clip, alpha=False)
    return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


font = ImageFont.truetype(__import__("os").path.join(__import__("os").environ.get("CW_FONT_DIR", "/System/Library/Fonts/Supplemental"), "Arial.ttf"), 34)
po, pn = render(OVL_COPY, 300), render(OUT, 300)
clip = fitz.Rect(0, 0, 89.5 / MM, (AH + 1.6) / MM)
ao, an = render(OVL_COPY, 600, clip), render(OUT, 600, clip)
CAP, GAP = 56, 50
W = max(po.width + pn.width + GAP, ao.width + an.width + GAP) + 2 * GAP
bd = Image.new("RGB", (W, CAP + po.height + GAP + CAP + ao.height + GAP), "white")
d = ImageDraw.Draw(bd)
d.text((GAP, 12), "base page, 300 dpi", fill=(120, 120, 120), font=font)
d.text((GAP + po.width + GAP, 12), "new: edfig6_a_v1_on_7f0ea9d, 300 dpi", fill=(120, 120, 120), font=font)
bd.paste(po, (GAP, CAP)); bd.paste(pn, (GAP + po.width + GAP, CAP))
y0 = CAP + po.height + GAP
d.text((GAP, y0 + 12), "a, base page (600 dpi)", fill=(120, 120, 120), font=font)
d.text((GAP + ao.width + GAP, y0 + 12), "a, new (600 dpi)", fill=(120, 120, 120), font=font)
bd.paste(ao, (GAP, y0 + CAP)); bd.paste(an, (GAP + ao.width + GAP, y0 + CAP))
bd.save(BOARD)
gate("board written", BOARD.exists(), [BOARD.name, list(bd.size)])
json.dump(G, open(CHK, "w"), indent=1, default=str)
print(f"{sum(v['pass'] for v in G.values())} of {len(G)} checks pass -> {CHK}")
assert all(v["pass"] for v in G.values())
