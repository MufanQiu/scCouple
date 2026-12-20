"""Step of the figure replay (figures/README.md).
Fig. 6: edits the page of the previous step in place (CW_BASE_PAGE) and writes the changed page.
"""
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import fitz
import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont

H = Path.home()
R = Path(__import__("os").environ["CW_FIG_ROOT"])
sys.path.insert(0, str(R / "scripts/common"))
import outline_gate_v2                       # noqa: E402
import svg2pdf_aligned_v2                    # noqa: E402

RUN = sys.argv[1]
WORK = R / "out/fig6N/work/v16" / RUN
SRC = Path(__import__("os").environ["CW_BASE_PAGE"])
COPY = WORK / "fig6N_v15_copy.pdf"
GEOM = WORK / "fig6N_v16_labels_geom.json"
NAME = "fig6N_v16_labels_db"
LAB_W = WORK / "panels" / f"{NAME}_w.svg"
LAB_AL = WORK / f"{NAME}_w_aligned_v2.pdf"
LAB_ONLY = WORK / f"{NAME}_only_aligned_v2.pdf"
PAGE_W = WORK / "fig6N_v16_on_ef460f1.pdf"
OUT = R / "out/fig6N/fig6N_v16_on_ef460f1.pdf"
CHK = R / "out/fig6N/fig6N_v16_on_ef460f1_checks.json"
LAB_OUT = R / "out/fig6N/panels/fig6N_v16_labels_db_only_aligned_v2.pdf"
BOARD_BA, BOARD_PAGE = R / "review/fig6_v16_before_after.png", R / "review/fig6_v16_page.png"
VALUES = Path(__import__("os").environ["CW_REPO"]) / "values.json"
FG = json.load(open(R / "out/fig6N/fig6N_f_v3_geom.json"))
RSCRIPT = __import__("os").environ.get("CW_RSCRIPT") or shutil.which("Rscript")
for p in (WORK, OUT, CHK, LAB_OUT, BOARD_BA, BOARD_PAGE):
    assert not p.exists(), f"{p} exists; never overwrite"
WORK.mkdir(parents=True)
MM = 25.4 / 72
G = {}


def gate(item, ok, value):
    G[item] = {"pass": bool(ok), "value": value}
    print(("ok   " if ok else "FAIL ") + f"{item}: {value}")


def rgb(h):
    return tuple(int(h[i:i + 2], 16) / 255 for i in (1, 3, 5))


def hexc(c):
    return "#" + "".join(f"{round(v * 255):02X}" for v in c)


rim = lambda c: tuple(0.62 * x for x in c)
close = lambda a, b, tol=0.02: a is not None and len(a) == len(b) and all(abs(x - y) < tol for x, y in zip(a, b))
NEU, MO, OR = rgb("#DF3D23"), rgb("#3F69AD"), rgb("#E97717")
FONTS = {"ArialMT": "Arial.ttf", "Arial-ItalicMT": "Arial Italic.ttf"}
TT = {k: TTFont(__import__("os").path.join(__import__("os").environ.get("CW_FONT_DIR", "/System/Library/Fonts/Supplemental"), v)) for k, v in FONTS.items()}


def adv(s, face, size):
    """advance width of s in Arial (face ArialMT / Arial-ItalicMT) at size pt, in mm"""
    t = TT[face]; cm = t.getBestCmap(); hm = t["hmtx"]; upm = t["head"].unitsPerEm
    return sum(hm[cm[ord(ch)]][0] for ch in s) / upm * size * MM


def glyph_boxes(t):
    """ink box of every glyph of a texttrace span (font outline boxes), pt"""
    base = t["font"].split("+")[-1]
    if base not in TT:                                                   # other faces of the page (bold letters, Symbol): font boxes
        return [(chr(c[0]), fitz.Rect(c[3])) for c in t["chars"] if chr(c[0]).strip()]
    tt = TT[base]; upm, glyf, cm = tt["head"].unitsPerEm, tt["glyf"], tt.getBestCmap()
    out = []
    for code, _g, (ox, oy), _bb in t["chars"]:
        g = glyf[cm[code]]
        if g.numberOfContours:
            out.append((chr(code), fitz.Rect(ox + t["size"] * g.xMin / upm, oy - t["size"] * g.yMax / upm,
                                             ox + t["size"] * g.xMax / upm, oy - t["size"] * g.yMin / upm)))
    return out


def rect_gap(a, b):
    dx = max(0.0, max(a.x0, b.x0) - min(a.x1, b.x1)); dy = max(0.0, max(a.y0, b.y0) - min(a.y1, b.y1))
    return (dx * dx + dy * dy) ** 0.5 * MM


def grow(r, mm):
    return fitz.Rect(r.x0 - mm / MM, r.y0 - mm / MM, r.x1 + mm / MM, r.y1 + mm / MM)


def mark_rect(d):
    w = (d.get("width") or 0) / 2 if d["type"] in ("s", "fs") else 0.0
    return fitz.Rect(d["rect"].x0 - w, d["rect"].y0 - w, d["rect"].x1 + w, d["rect"].y1 + w)


# ---- 0. base copy and values ----------------------------------------------------------------------------------------------------------
shutil.copyfile(SRC, COPY)
md5 = hashlib.md5(COPY.read_bytes()).hexdigest()
gate("base: copy of page v15, the previous step's page (CW_BASE_PAGE)", COPY.is_file(), md5)
V = json.load(open(VALUES))
GENES = ["Gfi1", "Cebpe", "Klf4", "Spi1", "Irf8", "Mafb", "Egr2", "Lmo4", "Dach1", "Mxd1", "Mpo", "Elane", "Ctsg", "Csf1r", "Ly86"]
P2 = V["perturbation"]["protocols"]["p2"]["genes"]
SIGN = {g: P2[g]["up1"]["round2"]["expected_sign"] for g in GENES}
gate("values: expected_sign +1 Gfi1 Cebpe Lmo4 Dach1 Mxd1 Mpo Elane Ctsg; -1 Klf4 Spi1 Irf8 Mafb Egr2 Csf1r Ly86",
     [SIGN[g] for g in GENES] == [1, 1, -1, -1, -1, -1, -1, 1, 1, 1, 1, 1, 1, -1, -1], SIGN)
COL = {g: (NEU if SIGN[g] > 0 else MO) for g in GENES}
BY = V["clone_group_gain"]["by_relatives"]
NCL = [BY[k]["n_clones"] for k in ("Mo only", "neither", "Neu only", "both Neu and Mo")]
gate("values: clones per group (Mo only, neither, Neu only, both) = 54, 80, 70, 26", NCL == [54, 80, 70, 26], NCL)
RV = V["landscape_markers"]["decoded_markers_round2"]["pearson_all_gene_class_pairs"]["value"]
gate("values: Pearson r (decoded markers, round 2) rounds to 0.98", f"{RV:.2f}" == "0.98", RV)
EFF = {k: {g: P2[g][k]["round2"]["effect"]["value"] for g in GENES} for k in ("up1", "down1")}

# ---- 1. measure the page (v15) --------------------------------------------------------------------------------------------------------
v15 = fitz.open(COPY)[0]
PW_, PH_ = v15.rect.width, v15.rect.height
FY = PH_ - FG["H"] / MM                                    # f's canvas top (pt), canvas at x 0 ending at the page's bottom
YG = [FY + y / MM for y in FG["YG"]]
D15 = v15.get_drawings()
T15 = v15.get_texttrace()
# d: the plot's eight dots, x-axis line, numbers row
LIGHT = rgb("#FCE491")
dbox = fitz.Rect(55.0 / MM, 87.0 / MM, 104.0 / MM, 116.0 / MM)
ddots = sorted((((d["rect"].x0 + d["rect"].x1) / 2, (d["rect"].y0 + d["rect"].y1) / 2) for d in D15 if d["type"] == "fs" and dbox.contains(d["rect"])
                and (close(d.get("fill"), OR) or close(d.get("fill"), LIGHT)) and d["rect"].width * MM < 2))
dax = [d for d in D15 if d["type"] == "s" and close(d.get("color"), (0, 0, 0)) and d["rect"].height < 0.01 and d["rect"].width * MM > 40
       and dbox.contains(d["rect"])]
gate("d: eight dots in the plot and one x-axis line", len(ddots) == 8 and len(dax) == 1,
     {"dots_mm": [[round(x * MM, 3), round(y * MM, 3)] for x, y in ddots], "axes": len(dax)})
CENT = [(ddots[2 * i][0] + ddots[2 * i + 1][0]) / 2 for i in range(4)]
YAX = dax[0]["rect"].y0
numrow = [t for t in T15 if t["type"] == 0 and "+0.250*" in "".join(chr(c[0]) for c in t["chars"])]
N_SIZE, N_COL = round(numrow[0]["size"], 3), hexc(numrow[0]["color"])
gate("d: numbers row read from the page: 5 pt, #555459", (N_SIZE, N_COL) == (5.0, "#555459"), [N_SIZE, N_COL])
# b: the key line (baseline, size, colour) and its last mark
mex = [t for t in T15 if t["type"] == 0 and "".join(chr(c[0]) for c in t["chars"]) == "Meanexpression,scaledpergene"]
KB = mex[0]["chars"][0][2][1]
key_spans = [t for t in T15 if t["type"] == 0 and abs(t["chars"][0][2][1] - KB) < 0.01]
K_SIZE, K_COL = round(mex[0]["size"], 2), hexc(mex[0]["color"])
gate("b: key line read from the page: 6.2 pt, black, every span on one baseline (mm)",
     (K_SIZE, K_COL) == (6.2, "#000000") and len(mex) == 1 and len(key_spans) == 6
     and all((round(t["size"], 2), hexc(t["color"])) == (6.2, "#000000") for t in key_spans),
     {"baseline_mm": round(KB * MM, 3), "spans": ["".join(chr(c[0]) for c in t["chars"]) for t in key_spans]})

# ---- 2. the labels: geometry -> R -> export -> labels only -------------------------------------------------------------------------
labels = []
for cx, n in zip(CENT, NCL):
    parts = [("n", "Arial-ItalicMT"), (f"= {n}", "ArialMT")]
    tot = adv("n", "Arial-ItalicMT", N_SIZE) + adv(" ", "ArialMT", N_SIZE) + adv(parts[1][0], "ArialMT", N_SIZE)
    x0 = cx * MM - tot / 2
    labels.append({"kind": "n", "text": f"n = {n}", "y": round(YAX * MM - 0.75, 4), "size": N_SIZE, "colour": N_COL, "x0": x0, "x1": x0 + tot,
                   "parts": [{"text": "n", "face": "italic", "x": round(x0, 4)},
                             {"text": parts[1][0], "face": "plain", "x": round(x0 + adv("n ", "Arial-ItalicMT", N_SIZE) - adv(" ", "Arial-ItalicMT", N_SIZE)
                                                                         + adv(" ", "ArialMT", N_SIZE), 4)}]})
XR = 179.4
rt = f"= {RV:.2f}"
tot = adv("Pearson ", "ArialMT", K_SIZE) + adv("r", "Arial-ItalicMT", K_SIZE) + adv(" ", "ArialMT", K_SIZE) + adv(rt, "ArialMT", K_SIZE)
x0 = XR - tot
labels.append({"kind": "r", "text": f"Pearson r {rt}", "y": round(KB * MM, 4), "size": K_SIZE, "colour": K_COL, "x0": x0, "x1": XR,
               "parts": [{"text": "Pearson", "face": "plain", "x": round(x0, 4)},
                         {"text": "r", "face": "italic", "x": round(x0 + adv("Pearson ", "ArialMT", K_SIZE), 4)},
                         {"text": rt, "face": "plain", "x": round(x0 + adv("Pearson ", "ArialMT", K_SIZE) + adv("r ", "Arial-ItalicMT", K_SIZE)
                                                                - adv(" ", "Arial-ItalicMT", K_SIZE) + adv(" ", "ArialMT", K_SIZE), 4)}]})
json.dump({"W": round(PW_ * MM, 4), "H": round(PH_ * MM, 4), "labels": labels}, open(GEOM, "w"), indent=1)
env = {"LC_ALL": "en_US.UTF-8", "LANG": "en_US.UTF-8", "FIG_FT": "6", "HOME": str(H), "PATH": "/usr/bin:/bin:/usr/sbin:/sbin", **{k: __import__("os").environ[k] for k in ("CW_FIG_ROOT", "CW_REPO", "CW_PYTHON", "TMPDIR", "CW_MODEL_NAME") if k in __import__("os").environ}}
rr = subprocess.run([str(RSCRIPT), str(R / "scripts/fig6N/labels_v16_db_v1.R"), str(GEOM), str(WORK / "panels"), NAME], capture_output=True,
                    text=True, env=env)
print(rr.stdout[-1500:], rr.stderr[-1500:])
gate("R labels panel: ran, its gates pass", rr.returncode == 0 and LAB_W.exists(), rr.stdout.strip().splitlines()[-3:] if rr.stdout else rr.stderr[-300:])
if rr.returncode:
    sys.exit("STOP: R failed")
cnt = svg2pdf_aligned_v2.convert(str(LAB_W), str(LAB_AL))
la = fitz.open(LAB_AL)[0]
gate("labels export: canvas = the page (mm)", abs(la.rect.width - PW_) * MM < 0.01 and abs(la.rect.height - PH_) * MM < 0.01,
     [round(la.rect.width * MM, 3), round(la.rect.height * MM, 3), "export", cnt])
# label boxes: glyph ink of each label's spans in the export, grown 0.3 mm
boxes = [fitz.Rect() for _ in labels]
cboxes = [fitz.Rect() for _ in labels]                                  # the characters' font boxes (what redaction tests)
for t in la.get_texttrace():
    if t["type"] != 0:
        continue
    o = t["chars"][0][2]
    k = min(range(len(labels)), key=lambda i: abs(labels[i]["y"] / MM - o[1]) + abs((labels[i]["x0"] + labels[i]["x1"]) / 2 / MM - o[0]) * 0.01)
    for _c, gb in glyph_boxes(t):
        boxes[k] |= gb
    for ch in t["chars"]:
        cboxes[k] |= fitz.Rect(ch[3])
KEEP = [grow(b, 0.3) for b in boxes]
RKEEP = [k | grow(c, 0.05) for k, c in zip(KEEP, cboxes)]              # kept from redaction: label box and its characters' font boxes
gate("label boxes (glyph ink + 0.3 mm), mm", all(not b.is_empty for b in boxes), [[round(v * MM, 3) for v in b] for b in KEEP])
ld = fitz.open(LAB_AL); lp = ld[0]
xs = sorted({0.0, lp.rect.width} | {v for k in RKEEP for v in (k.x0, k.x1)}); ys = sorted({0.0, lp.rect.height} | {v for k in RKEEP for v in (k.y0, k.y1)})
for i in range(len(xs) - 1):
    for j in range(len(ys) - 1):
        cell = fitz.Rect(xs[i], ys[j], xs[i + 1], ys[j + 1])
        if cell.width > 1e-6 and cell.height > 1e-6 and not any(k.contains(cell) for k in RKEEP):
            lp.add_redact_annot(cell, fill=False)
lp.apply_redactions(images=fitz.PDF_REDACT_IMAGE_REMOVE, graphics=fitz.PDF_REDACT_LINE_ART_REMOVE_IF_TOUCHED, text=fitz.PDF_REDACT_TEXT_REMOVE)
ld.save(LAB_ONLY, garbage=3, deflate=True)
fl = fitz.open(LAB_ONLY)[0]
FLD = fl.get_drawings()
LWORDS = sorted(w[4] for w in fl.get_text("words"))
want_text = sorted(["n=54", "n=80", "n=70", "n=26", "Pearsonr=0.98"])
got_text = sorted("".join("".join(chr(c[0]) for c in t["chars"]) for t in fl.get_texttrace() if t["type"] == 0 and k.contains(fitz.Point(*t["chars"][0][2])))
                  for k in KEEP)
gate("labels-only export: the five labels' text, every mark inside a label box, no raster",
     got_text == want_text and all(any(k.contains(d["rect"]) for k in KEEP) for d in FLD) and not fl.get_images(full=True),
     {"text": got_text, "words": LWORDS, "marks": len(FLD), "kB": round(LAB_ONLY.stat().st_size / 1024, 1)})
og = outline_gate_v2.check(str(LAB_ONLY))
gate("labels-only export: outline gate v2 failed 0", og["failed"] == 0 and og["labels"] > 0, {x: og[x] for x in ("labels", "failed", "worst", "skipped", "unpaired")})
wd = [round(d["width"], 3) for d in FLD if d["type"] in ("s", "fs") and d.get("width") is not None]
thin = [w for w in wd if w < 0.5 - 1e-6]
gate("labels (new marks): strokes >= 0.5 pt besides the 0.2-pt text outlines (one per label of the outline gate)",
     set(thin) <= {0.2} and len(thin) == og["labels"] and len(wd) == len(thin), {"strokes": len(wd), "outlines_0.2": len(thin), "labels": og["labels"]})
LTX = [(t["font"].split("+")[-1], round(t["size"], 2)) for t in fl.get_texttrace()]
gate("labels (new marks): text >= 5 pt, Arial", all(sz >= 5.0 and f.startswith("Arial") for f, sz in LTX), sorted(set(LTX)))

# ---- 3. f recoloured in place in the content stream -------------------------------------------------------------------------------------
doc = fitz.open(COPY); page = doc[0]
gate("content stream xref 32 is the page's", 32 in page.get_contents(), page.get_contents())
S0 = doc.xref_stream(32)
DOT_PRE = b"q .913725 .466667 .0901961 rg .564706 .286275 .054902 RG "
GRP = re.compile(rb"(q [^qQ]*? Q)")
NUMS = re.compile(rb"(-?[\d.]+) (-?[\d.]+) (?=[ml] )")
f6 = lambda c: " ".join(f"{v:.6f}" for v in c).encode()
pieces = GRP.split(S0)
new_pieces, changed = list(pieces), []
XA0, XA1 = (FG["GN_R"] + 0.8 - 0.4) / MM, (FG["GN_R"] + 0.8 + 2.2 + 0.4) / MM
for i in range(1, len(pieces), 2):
    g = pieces[i]
    pts = [(float(a), float(b)) for a, b in NUMS.findall(g)]
    if not pts:
        continue
    x_lo, x_hi = min(p[0] for p in pts), max(p[0] for p in pts); y_lo, y_hi = min(p[1] for p in pts), max(p[1] for p in pts)
    if y_lo < FY:
        continue
    cy = (y_lo + y_hi) / 2
    row = min(range(15), key=lambda k: abs(YG[k] - cy))
    if g.startswith(DOT_PRE):
        assert abs(YG[row] - cy) < 0.3 / MM, (g[:80], cy)
        c = COL[GENES[row]]
        new_pieces[i] = b"q " + f6(c) + b" rg " + f6(rim(c)) + b" RG " + g[len(DOT_PRE):]
        changed.append(("dot", i, GENES[row]))
    elif g.startswith(b"q .669999 w 10 M ") and x_lo > XA0 and x_hi < XA1 and abs(YG[row] - cy) < 0.6 / MM:
        c = COL[GENES[row]]
        new_pieces[i] = b"q " + f6(c) + b" rg " + f6(c) + b" RG " + g[2:]
        changed.append(("shaft" if g.endswith(b" l S Q") else "head", i, GENES[row]))
kinds = {k: sum(1 for c in changed if c[0] == k) for k in ("dot", "shaft", "head")}
per_gene = {g: sorted(c[0] for c in changed if c[2] == g) for g in GENES}
gate("stream: 30 dot groups and 30 arrow groups (15 shafts, 15 heads) changed, two dots and one arrow per gene",
     kinds == {"dot": 30, "shaft": 15, "head": 15} and all(v == ["dot", "dot", "head", "shaft"] for v in per_gene.values()), kinds)
S1 = b"".join(new_pieces)
strip = lambda g: re.sub(rb"^q (?:[\d.]+ [\d.]+ [\d.]+ rg [\d.]+ [\d.]+ [\d.]+ RG )?", b"q ", g)
p1 = GRP.split(S1)
diff = [i for i in range(len(pieces)) if pieces[i] != p1[i]] if len(p1) == len(pieces) else None
gate("stream: every other byte identical (the changed groups equal with their colour operators masked; nothing else differs)",
     diff is not None and sorted(diff) == sorted(c[1] for c in changed) and all(strip(pieces[i]) == strip(p1[i]) for i in diff)
     and len(S1) - len(S0) == sum(len(p1[i]) - len(pieces[i]) for i in diff),
     {"groups_changed": len(diff or []), "bytes_old": len(S0), "bytes_new": len(S1)})
doc.update_stream(32, S1)
# labels over the page at its top-left corner
page.show_pdf_page(fitz.Rect(0, 0, fl.rect.width, fl.rect.height), fitz.open(LAB_ONLY), 0)
doc.save(PAGE_W, garbage=3, deflate=True)

# ---- 4. checks on the page ------------------------------------------------------------------------------------------------------------
v16 = fitz.open(PAGE_W)[0]
D16 = v16.get_drawings()
# check 1
size = [round(v16.rect.width * MM, 1), round(v16.rect.height * MM, 1)]
ras = lambda pg: sorted([[img[2], img[3], [round(v * MM, 2) for v in r]] for img in pg.get_images(full=True) for r in pg.get_image_rects(img[0])])
kb = round(PAGE_W.stat().st_size / 1024, 1)
gate("1. page size 180.0 x 182.3 mm; rasters = v15's (none added); file under 1.5 MB",
     size == [180.0, 182.3] and ras(v15) == ras(v16) and PAGE_W.stat().st_size < 1.5 * 1024 ** 2,
     {"size_mm": size, "rasters": len(ras(v16)), "kB": kb, "v15_kB": round(SRC.stat().st_size / 1024, 1)})
# check 2
og = outline_gate_v2.check(str(PAGE_W))
gate("2a. page outline gate v2: failed 0", og["failed"] == 0, {x: og[x] for x in ("labels", "failed", "worst", "skipped", "unpaired")})
from collections import Counter                                                     # noqa: E402
tx15 = Counter((t["font"].split("+")[-1], round(t["size"], 2), t["type"]) for t in T15)
tx16 = Counter((t["font"].split("+")[-1], round(t["size"], 2), t["type"]) for t in v16.get_texttrace())
txl = Counter((t["font"].split("+")[-1], round(t["size"], 2), t["type"]) for t in fl.get_texttrace())
gate("2b. text: the page's = v15's + the labels' (labels Arial, >= 5 pt; v15's own faces unchanged)", tx16 == tx15 + txl,
     {"labels": sorted(f"{k[0]} {k[1]}" for k in txl), "v15_non_arial_kept": sorted({f"{k[0]} {k[1]}" for k in tx15 if not k[0].startswith("Arial")})})
w15 = Counter(round(d["width"], 3) for d in D15 if d["type"] in ("s", "fs") and d.get("width") is not None)
w16 = Counter(round(d["width"], 3) for d in D16 if d["type"] in ("s", "fs") and d.get("width") is not None)
added = w16 - w15
gate("2c. strokes: the page's = v15's (redrawn paths keep their widths) + the labels' 0.2-pt outlines only",
     set(added) <= {0.2} and sum(added.values()) == len(thin) and not (w15 - w16), {"added": dict(added), "v15_below_0.5_kept": {k: v for k, v in w15.items() if k < 0.5}})
# check 3
n15 = len(D15)


def geom(d):
    out = []
    for it in d["items"]:
        for v in it[1:]:
            if isinstance(v, fitz.Point):
                out += [v.x, v.y]
            elif isinstance(v, (fitz.Rect, fitz.Quad)):
                out += list(fitz.Rect(v) if isinstance(v, fitz.Rect) else v.rect)
    return out


same_geom = len(D16) >= n15 and all(D15[i]["type"] == D16[i]["type"] and len(D15[i]["items"]) == len(D16[i]["items"])
                                     and [it[0] for it in D15[i]["items"]] == [it[0] for it in D16[i]["items"]]
                                     and max([abs(a - b) for a, b in zip(geom(D15[i]), geom(D16[i]))] + [0]) <= 0.01
                                     and max(abs(a - b) for a, b in zip(D15[i]["rect"], D16[i]["rect"])) <= 0.01
                                     and (D15[i].get("width") or 0) == (D16[i].get("width") or 0) for i in range(n15))
cdiff = [i for i in range(min(n15, len(D16))) if D15[i].get("fill") != D16[i].get("fill") or D15[i].get("color") != D16[i].get("color")]
extra = D16[n15:]


def gene_of(d):
    cy = (d["rect"].y0 + d["rect"].y1) / 2
    return GENES[min(range(15), key=lambda k: abs(YG[k] - cy))]


col_ok = []
for i in cdiff:
    a, b = D15[i], D16[i]; c = COL[gene_of(b)]
    if a["type"] == "fs" and close(a.get("fill"), OR):
        col_ok.append(("dot", close(b["fill"], c, 1e-5) and close(b["color"], rim(c), 1e-5)))
    elif a["type"] == "fs" and close(a.get("fill"), (0, 0, 0), 1e-6):
        col_ok.append(("head", close(b["fill"], c, 1e-5) and close(b["color"], c, 1e-5)))
    elif a["type"] == "s" and close(a.get("color"), (0, 0, 0), 1e-6):
        col_ok.append(("shaft", close(b["color"], c, 1e-5)))
    else:
        col_ok.append(("other", False))
gate("3. drawings: v15's in number, order, geometry (0.01 pt) and stroke width; colours differ for exactly the 30 dots + 15 shafts + 15 heads, "
     "each in its gene's colour; the only new drawings are the labels' marks, inside the label boxes",
     same_geom and Counter(k for k, _ in col_ok) == Counter({"dot": 30, "shaft": 15, "head": 15}) and all(ok for _, ok in col_ok)
     and len(extra) == len(FLD) and all(any(k.contains(d["rect"]) for k in KEEP) for d in extra),
     {"v15": n15, "v16": len(D16), "colour_changed": len(cdiff), "kinds": dict(Counter(k for k, _ in col_ok)), "new_marks": len(extra)})
RECOL = [D16[i] for i in cdiff]
DOTS16 = [D16[i] for i, (k, _) in zip(cdiff, col_ok) if k == "dot"]
# check 4
MASK = [grow(mark_rect(d), 0.3) for d in RECOL] + KEEP                    # KEEP = label glyph boxes grown 0.3 mm
pa, pb = (fitz.open(p)[0].get_pixmap(dpi=600, alpha=False) for p in (SRC, PAGE_W))
DA = np.abs(np.frombuffer(pa.samples, np.uint8).reshape(pa.height, pa.width, 3).astype(np.int16)
            - np.frombuffer(pb.samples, np.uint8).reshape(pb.height, pb.width, 3).astype(np.int16)).max(axis=2)
mask = np.zeros(DA.shape, bool); s6 = 600 / 72
for k in MASK:
    mask[int(np.floor(k.y0 * s6)):int(np.ceil(k.y1 * s6)), int(np.floor(k.x0 * s6)):int(np.ceil(k.x1 * s6))] = True
PX_OUT, PX_IN = int((DA[~mask] > 0).sum()), int((DA[mask] > 0).sum())
gate("4. pixels at 600 dpi: v16 differs from v15 only inside the boxes of the 30 dots, 15 arrows (shaft + head), 4 n labels and the r label "
     "(grown 0.3 mm); changed pixels outside, inside", PX_OUT == 0 and PX_IN > 0, {"outside": PX_OUT, "inside": PX_IN, "boxes": len(MASK)})
# check 5a
orange_f = [d for d in D16 if d.get("fill") and close(d["fill"], OR) and d["rect"].y0 > FY]
orange_15, orange_16 = (sum(1 for d in D if d.get("fill") and close(d["fill"], OR)) for D in (D15, D16))
s1 = fitz.open(PAGE_W).xref_stream(32)
b_groups = len(re.findall(re.escape(DOT_PRE), s1))
gate("5a. vector: no path with fill #E97717 in f's canvas; the content stream's other orange dot groups (b's 95 + its key dot) remain",
     not orange_f and b_groups == 96 and orange_16 == orange_15 - 30, {"orange_in_f": len(orange_f), "orange_groups_xref32": b_groups,
                                                                       "orange_paths_page_v15": orange_15, "orange_paths_page_v16": orange_16})
# check 5b
band = {tuple(d["fill"]) for d in D16 if d["type"] == "f" and d["rect"].y0 > FY and d["rect"].width * MM > 30}
gate("f's grey band: one colour", len(band) == 1, [hexc(b) for b in band])
BAND = band.pop()
S12 = 1200 / 72
t = np.arange(0, 1.0001, 0.02)
lit = bl = ring_px = 0
for d in DOTS16:
    c = COL[gene_of(d)]
    st = [it[1] for it in d["items"]]
    cx, cy = sum(q.x for q in st) / len(st), sum(q.y for q in st) / len(st)
    ro = sum(((q.x - cx) ** 2 + (q.y - cy) ** 2) ** 0.5 for q in st) / len(st) + d["width"] / 2
    cl = fitz.Rect(cx - ro - 1, cy - ro - 1, cx + ro + 1, cy + ro + 1)
    pix = v16.get_pixmap(dpi=1200, clip=cl, alpha=False)
    A = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3) / 255
    yy, xx = np.mgrid[0:pix.height, 0:pix.width]
    Dp = np.hypot((np.floor(cl.x0 * S12) + xx + 0.5) / S12 - cx, (np.floor(cl.y0 * S12) + yy + 0.5) / S12 - cy) * S12
    ring = (Dp > ro * S12) & (Dp <= ro * S12 + 2)
    old = np.array([OR, rim(OR)])
    base = [c, rim(c), (1, 1, 1), BAND, (0, 0, 0)]
    mixes = np.array([ti * np.array(x) + (1 - ti) * np.array(y) for x in base for y in base for ti in t])
    d_old = ((A[..., None, :] - old) ** 2).sum(-1).min(-1)
    bl += int((ring & (d_old < ((A[..., None, :] - mixes) ** 2).sum(-1).min(-1))).sum())
    lit += int((ring & (d_old < ((A[..., None, :] - np.array(base)) ** 2).sum(-1).min(-1))).sum())
    ring_px += int(ring.sum())
gate("5b. pixels at 1200 dpi: in the 2-px ring around each of the 30 recoloured dots, pixels closer to #E97717 or its rim than to any mix of "
     "the new colour, its rim, white, the grey band and black", bl == 0 and ring_px > 0,
     {"orange_px": bl, "ring_px": ring_px, "info_pure_colours_only": lit})
# check 6
w16 = sorted(w[4] for w in v16.get_text("words"))
gate("6. words: the page's = v15's + the labels' words", w16 == sorted([w[4] for w in v15.get_text("words")] + LWORDS),
     {"added": LWORDS, "v15": len(v15.get_text("words")), "v16": len(w16)})
# check 7
XMID = (FG["X0"] + FG["PW"] + 2.0) / MM
pos = {}
for d in DOTS16:
    side = "up1" if (d["rect"].x0 + d["rect"].x1) / 2 < XMID else "down1"
    pos.setdefault(side, {})[gene_of(d)] = (d["rect"].x0 + d["rect"].x1) / 2
ordx = {k: sorted(GENES, key=lambda g: pos[k][g]) for k in ("up1", "down1")}
orde = {k: sorted(GENES, key=lambda g: EFF[k][g]) for k in ("up1", "down1")}
gate("7. each plot's dot order along x = the order of values.json round-2 effects (Gene raised = up1, Gene lowered = down1)",
     all(len(pos[k]) == 15 for k in pos) and ordx == orde, ordx)
# check 8
L16 = []
for tt_ in v16.get_texttrace():
    if tt_["type"] != 0 or not any(k.contains(fitz.Point(*tt_["chars"][0][2])) for k in KEEP):
        continue
    L16.append(tt_)
lab_glyphs = {i: [] for i in range(5)}
lab_span = {i: [] for i in range(5)}
for tt_ in L16:
    i = next(j for j, k in enumerate(KEEP) if k.contains(fitz.Point(*tt_["chars"][0][2])))
    lab_glyphs[i] += [gb for _c, gb in glyph_boxes(tt_)]
    lab_span[i].append(tt_)
res8 = {}
for i, L in enumerate(labels):
    sp = sorted(lab_span[i], key=lambda s: s["chars"][0][2][0])
    xa, xb = sp[0]["chars"][0][2][0] * MM, sp[-1]["chars"][-1][3][2] * MM
    res8[L["text"]] = {"x0": round(xa, 3), "x1": round(xb, 3), "baselines": sorted({round(s["chars"][0][2][1] * MM, 3) for s in sp}),
                       "faces": [s["font"].split("+")[-1] for s in sp], "colour": sorted({hexc(s["color"]) for s in sp}), "size": sorted({round(s["size"], 2) for s in sp})}
# other marks: v15's drawings (no white-only fills) and v15's glyphs
others = [("mark " + ("line" if d["type"] == "s" else d["type"]) + f" {hexc(d.get('color') or d.get('fill'))}", mark_rect(d)) for d in D16[:n15]
          if not (d["type"] == "f" and d.get("fill") and min(d["fill"]) > 0.99)]
for tt_ in v16.get_texttrace():
    if tt_["type"] == 0 and tt_ not in L16:
        o = tt_["chars"][0][2]
        if any(abs(o[1] - k.y0) < 20 / MM for k in KEEP):
            others += [("text " + ch, gb) for ch, gb in glyph_boxes(tt_)]
near = {}
for i, L in enumerate(labels):
    win = grow(KEEP[i], 3.0)
    cand = [(rect_gap(g, o[1]), o[0], [round(v * MM, 2) for v in o[1]]) for g in lab_glyphs[i] for o in others if o[1].intersects(win)]
    near[L["text"]] = min(cand, key=lambda z: z[0]) if cand else (99.0, "none", [])
nl = [labels[i]["text"] for i in range(4)]
cent_err = [round((res8[nl[i]]["x0"] + res8[nl[i]]["x1"]) / 2 - CENT[i] * MM, 4) for i in range(4)]
bls = sorted({b for i in range(4) for b in res8[nl[i]]["baselines"]})
n_ok = (max(abs(e) for e in cent_err) <= 0.05 and len(bls) == 1 and abs(bls[0] - (YAX * MM - 0.75)) <= 0.05
        and all(near[n][0] >= 0.5 for n in nl) and all(res8[n]["faces"] == ["Arial-ItalicMT", "ArialMT"] and res8[n]["colour"] == [N_COL]
                                                         and res8[n]["size"] == [N_SIZE] for n in nl))
gate("8a. n labels: centred on their groups within 0.05 mm; one baseline, 0.75 mm above the x-axis line; n italic, 5 pt #555459; "
     "every glyph at least 0.5 mm from every other mark (smallest gap per label: mm, to what, its box mm)", n_ok,
     {"centre_minus_group_mm": cent_err, "groups_mm": [round(c * MM, 3) for c in CENT], "baseline_mm": bls, "axis_mm": round(YAX * MM, 3),
      "nearest": {n: [round(near[n][0], 3), near[n][1], near[n][2]] for n in nl}})
rl = labels[4]["text"]
key_last = max([mark_rect(d).x1 for d in D15 if abs(mark_rect(d).y1 - KB) < 2.5 / MM and mark_rect(d).y0 > KB - 3.0 / MM and mark_rect(d).x1 < KEEP[4].x0]
               + [gb.x1 for s in key_spans for _c, gb in glyph_boxes(s)])
r_ink_x0 = min(g.x0 for g in lab_glyphs[4])
gate("8b. r label: on the key line's baseline within 0.05 mm; right edge (advance) at 179.4 mm within 0.05 mm; at least 3 mm right of the "
     "key's last mark; r italic, 6.2 pt black",
     len(res8[rl]["baselines"]) == 1 and abs(res8[rl]["baselines"][0] - KB * MM) <= 0.05 and abs(res8[rl]["x1"] - XR) <= 0.05
     and (r_ink_x0 - key_last) * MM >= 3.0 and res8[rl]["faces"] == ["ArialMT", "Arial-ItalicMT", "ArialMT"] and res8[rl]["colour"] == [K_COL]
     and res8[rl]["size"] == [K_SIZE],
     {"baseline_mm": res8[rl]["baselines"], "key_baseline_mm": round(KB * MM, 3), "x0_x1_mm": [res8[rl]["x0"], res8[rl]["x1"]],
      "key_last_mark_x1_mm": round(key_last * MM, 3), "gap_mm": round((r_ink_x0 - key_last) * MM, 3),
      "nearest_other_mark": [round(near[rl][0], 3), near[rl][1], near[rl][2]]})

n_pass = sum(v["pass"] for v in G.values())
print(f"{n_pass} of {len(G)} checks pass")
json.dump(G, open(WORK / "checks.json", "w"), indent=1, default=str)
if n_pass != len(G):
    sys.exit("STOP: a check failed; nothing copied to out/ or review/")

# ---- 5. outputs and boards ------------------------------------------------------------------------------------------------------------
shutil.copyfile(PAGE_W, OUT)
shutil.copyfile(LAB_ONLY, LAB_OUT)
gate("outputs: the page in out/ = the checked page (md5)", hashlib.md5(OUT.read_bytes()).hexdigest() == hashlib.md5(PAGE_W.read_bytes()).hexdigest(),
     hashlib.md5(OUT.read_bytes()).hexdigest())


def render(pdf, dpi, clip=None):
    pg = fitz.open(pdf)[0]
    pm = pg.get_pixmap(dpi=dpi, clip=clip, alpha=False)
    return Image.frombytes("RGB", (pm.width, pm.height), pm.samples)


render(OUT, 300).save(BOARD_PAGE)
FONT = __import__("os").path.join(__import__("os").environ.get("CW_FONT_DIR", "/System/Library/Fonts/Supplemental"), "Arial.ttf")
f_lab, f_ttl = ImageFont.truetype(FONT, 34), ImageFont.truetype(FONT, 40)
BW, PAD = 2200, 30
GREY, GREEN = (90, 90, 90), (0, 120, 60)
PDF = {"before": SRC, "after": OUT}


def frac(tag, clip, dpi):
    W_, H_ = PW_, PH_
    return render(PDF[tag], dpi, fitz.Rect(clip[0] * W_, clip[1] * H_, clip[2] * W_, clip[3] * H_) if clip else None)


def label(im, text, colour):
    o = Image.new("RGB", (im.width, im.height + 52), "white")
    ImageDraw.Draw(o).text((6, 6), text, font=f_lab, fill=colour); o.paste(im, (0, 52))
    return o


def pair(ims, w):
    row = Image.new("RGB", (BW, max(i.height for i in ims)), "white")
    row.paste(ims[0], (0, 0)); row.paste(ims[1], (w + PAD, 0))
    return row


rows = []
pw = (BW - PAD) // 2
pages = []
for tag, text, col in (("before", "Before: Fig. 6 v15 (base page)", GREY), ("after", "After: Fig. 6 v16 (b, d and f changed)", GREEN)):
    im = frac(tag, None, 220); im = im.resize((pw, round(im.height * pw / im.width)), Image.LANCZOS)
    pages.append(label(im, text, col))
rows.append(pair(pages, pw))
fy = FY / PH_
for tag, text, col in (("before", "f before", GREY), ("after", "f after: points and arrows coloured by the fate each gene is expected to favour (red: neutrophil, blue: monocyte), paths recoloured in place", GREEN)):
    im = frac(tag, (0, fy, 1, 1), 300); im = im.resize((BW, round(im.height * BW / im.width)), Image.LANCZOS)
    rows.append(label(im, text, col))
ds = []
for tag, text, col in (("before", "d before", GREY), ("after", "d after: clone count of each group above the x axis (5 pt, colour of the number row)", GREEN)):
    im = frac(tag, (0.26, 0.43, 0.59, 0.67), 450); im = im.resize((pw, round(im.height * pw / im.width)), Image.LANCZOS)
    ds.append(label(im, text, col))
rows.append(pair(ds, pw))
for tag, text, col in (("before", "b before (lower half)", GREY), ("after", "b after: Pearson r = 0.98 at the right end of the key line", GREEN)):
    im = frac(tag, (0, 0.335, 1, 0.42), 300); im = im.resize((BW, round(im.height * BW / im.width)), Image.LANCZOS)
    rows.append(label(im, text, col))
Ht = 70 + sum(r.height for r in rows) + PAD * (len(rows) + 1)
board = Image.new("RGB", (BW + 2 * PAD, Ht), "white")
ImageDraw.Draw(board).text((PAD, 14), "Fig. 6 v16: before and after the three changes", font=f_ttl, fill=(0, 0, 0))
y = 70 + PAD
for r_ in rows:
    board.paste(r_, (PAD, y)); y += r_.height + PAD
board.save(BOARD_BA)
gate("boards written", BOARD_BA.exists() and BOARD_PAGE.exists(), [BOARD_BA.name, BOARD_PAGE.name])
json.dump(G, open(CHK, "w"), indent=1, default=str)
print(f"{sum(v['pass'] for v in G.values())} of {len(G)} checks pass -> {CHK}")
assert all(v["pass"] for v in G.values())
