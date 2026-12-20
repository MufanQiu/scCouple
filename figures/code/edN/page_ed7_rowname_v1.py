"""Extended Data Fig. 7, panel d: one row name. The row "Reconstruction encoder" becomes "Count VAE encoder", the encoder's name in Extended
Data Fig. 1; nothing else on the page changes.

Step of the figure replay (figures/README.md).
Extended Data Fig. 7: edits the page of the previous step in place (CW_BASE_PAGE) and writes the changed page.
"""
import hashlib
import json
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
import font_check                            # noqa: E402
import outline_gate_v2                       # noqa: E402
import svg2pdf_aligned_v2                    # noqa: E402

RUN = sys.argv[1]
WORK = R / "work/ed7_rowname" / RUN
OVL = Path(__import__("os").environ["CW_BASE_PAGE"])
SRC = R / "out/edN/edfig7_on_de306df_src.pdf"
SRC_MD5 = "18c766f0d444d49b74e1b3c165b052a0"
OLD, NEW = "Reconstruction encoder", "Count VAE encoder"
OLD_TJ = b"[(Reconstruction)-278.00004(encoder)]TJ"
GEOM = WORK / "ed7_rowname_labels_geom.json"
NAME = "ed7_rowname_labels"
LAB_W = WORK / "panels" / f"{NAME}_w.svg"
LAB_AL = WORK / f"{NAME}_w_aligned_v2.pdf"
LAB_ONLY = WORK / f"{NAME}_only_aligned_v2.pdf"
PAGE_W = WORK / "edfig7_countvaeencoder_on_de306df.pdf"
OUT = R / "out/edN/edfig7_countvaeencoder_on_de306df.pdf"
CHK = R / "out/edN/edfig7_countvaeencoder_on_de306df_checks.json"
BOARD = R / "review/walk_20261126/ed7d_rowname/ed7d_rowname_before_after_v2.png"
RSCRIPT = __import__("os").popen("command -v Rscript").read().strip()
for p in (WORK, OUT, CHK, BOARD):
    assert not p.exists(), f"{p} exists; never overwrite"
MM = 25.4 / 72
G = {}


def gate(item, ok, value):
    G[item] = {"pass": bool(ok), "value": value}
    print(("ok   " if ok else "FAIL ") + f"{item}: {value}")


TT = TTFont(__import__("os").path.join(__import__("os").environ.get("CW_FONT_DIR", "/System/Library/Fonts/Supplemental"), "Arial.ttf"))
CM, HM, UPM, GLYF = TT.getBestCmap(), TT["hmtx"], TT["head"].unitsPerEm, TT["glyf"]


def adv(s, size):
    """advance width of s in Arial Regular at size pt, in pt"""
    return sum(HM[CM[ord(ch)]][0] for ch in s) / UPM * size


def ink(chars, size):
    """ink box (font outline boxes) of texttrace chars [(code, gid, origin, bbox)], pt"""
    r = fitz.Rect()
    for code, _g, (ox, oy), _bb in chars:
        g = GLYF[CM[code]]
        if g.numberOfContours:
            r |= fitz.Rect(ox + size * g.xMin / UPM, oy - size * g.yMax / UPM, ox + size * g.xMax / UPM, oy - size * g.yMin / UPM)
    return r


def label_chars(page, y_base, x_lo=0.0, x_hi=72.0, types=(0,)):
    """chars on the baseline y_base (+/- 0.01 pt) with origin x in [x_lo, x_hi], from the page's fill-text spans: (chars, spans)"""
    out, spans = [], []
    for t in page.get_texttrace():
        if t["type"] not in types:
            continue
        cs = [c for c in t["chars"] if abs(c[2][1] - y_base) < 0.01 and x_lo <= c[2][0] <= x_hi]
        if cs:
            out += cs
            spans.append(t)
    return out, spans


# ---- 0. the source page -----------------------------------------------------------------------------------------------------------------
WORK.mkdir(parents=True)
if not SRC.exists():
    shutil.copyfile(OVL, SRC)
md5 = hashlib.md5(SRC.read_bytes()).hexdigest()
gate("0a. source copy out/edN/edfig7_on_de306df_src.pdf = the base page CW_BASE_PAGE (md5)", md5 == hashlib.md5(OVL.read_bytes()).hexdigest(), md5)
sd = fitz.open(SRC); sp = sd[0]
PW_, PH_ = sp.rect.width, sp.rect.height
# the old label: its two words, its glyphs on its baseline
wo = [w for w in sp.get_text("words") if w[4] in ("Reconstruction", "encoder") and abs(w[1] - 449.795) < 0.01]
X0_OLD, X1_OLD = wo[0][0], wo[-1][2]
oc = [c for t in sp.get_texttrace() if t["type"] == 0 for c in t["chars"] if abs(c[2][1] - 455.225) < 0.01 and c[2][0] < 72]
YB = oc[0][2][1]
OLD_TXT = "".join(chr(c[0]) for c in oc)
OLD_INK = ink(oc, 6.0)
gate("0b. old label read from the page: words x0 7.207, x1 70.567, baseline 455.225 pt (0.001 pt); text; ArialMT 6 pt",
     len(wo) == 2 and abs(X0_OLD - 7.207) < 0.001 and abs(X1_OLD - 70.567) < 0.001 and abs(YB - 455.225) < 0.001
     and OLD_TXT == OLD.replace(" ", ""),                                          # texttrace keeps no spaces (the TJ spaces by kerning)
     {"x0": round(X0_OLD, 4), "x1": round(X1_OLD, 4), "baseline": round(YB, 4), "text": OLD_TXT,
      "ink_pt": [round(v, 3) for v in OLD_INK]})
# the panel's y-axis line beside the row names (Information gain plot)
yax = [d for d in sp.get_drawings() if d["type"] == "s" and d["rect"].width < 0.01 and d["rect"].height > 50
       and d["rect"].y0 < YB < d["rect"].y1 and X1_OLD < d["rect"].x0 < X1_OLD + 10]
gate("0c. the Information gain plot's y-axis line right of the row names: one, 0.67 pt", len(yax) == 1 and abs(yax[0]["width"] - 0.67) < 1e-3,
     [[round(v, 3) for v in d["rect"]] + [round(d["width"], 3)] for d in yax])
YAX_INNER = yax[0]["rect"].x0 - yax[0]["width"] / 2

# ---- 1. the new label: geometry -> R -> export -> label only ----------------------------------------------------------------------------
W_NEW = adv(NEW, 6.0)
x0 = X1_OLD - W_NEW
labels = [{"kind": "row", "text": NEW, "y": round(YB * MM, 5), "size": 6.0, "colour": "#000000", "x0": x0 * MM, "x1": X1_OLD * MM,
           "parts": [{"text": NEW, "face": "plain", "x": round(x0 * MM, 5)}]}]
json.dump({"W": round(PW_ * MM, 5), "H": round(PH_ * MM, 5), "labels": labels}, open(GEOM, "w"), indent=1)
env = {**__import__("os").environ, "LC_ALL": "en_US.UTF-8", "LANG": "en_US.UTF-8", "FIG_FT": "6"}
rr = subprocess.run([str(RSCRIPT), str(R / "scripts/edN/labels_ed7_rowname_v1.R"), str(GEOM), str(WORK / "panels"), NAME], capture_output=True,
                    text=True, env=env)
print(rr.stdout[-1500:], rr.stderr[-1500:])
gate("1a. R label panel: ran, its gates pass", rr.returncode == 0 and LAB_W.exists(), rr.stdout.strip().splitlines()[-3:] if rr.stdout else rr.stderr[-300:])
if rr.returncode:
    sys.exit("STOP: R failed")
cnt = svg2pdf_aligned_v2.convert(str(LAB_W), str(LAB_AL))
la = fitz.open(LAB_AL)[0]
gate("1b. label export: canvas = the page (pt)", abs(la.rect.width - PW_) < 0.01 and abs(la.rect.height - PH_) < 0.01,
     [round(la.rect.width, 3), round(la.rect.height, 3), cnt])
lt = [t for t in la.get_texttrace() if t["type"] == 0]
lchars = [c for t in lt for c in t["chars"]]
KEEP = ink(lchars, 6.0)
KEEP = fitz.Rect(KEEP.x0 - 0.85, KEEP.y0 - 0.85, KEEP.x1 + 0.85, KEEP.y1 + 0.85)          # glyph ink + 0.3 mm
RKEEP = KEEP | fitz.Rect([min(c[3][0] for c in lchars) - 0.14, min(c[3][1] for c in lchars) - 0.14,
                          max(c[3][2] for c in lchars) + 0.14, max(c[3][3] for c in lchars) + 0.14])
ld = fitz.open(LAB_AL); lp = ld[0]
xs = sorted({0.0, lp.rect.width, RKEEP.x0, RKEEP.x1}); ys = sorted({0.0, lp.rect.height, RKEEP.y0, RKEEP.y1})
for i in range(len(xs) - 1):
    for j in range(len(ys) - 1):
        cell = fitz.Rect(xs[i], ys[j], xs[i + 1], ys[j + 1])
        if cell.width > 1e-6 and cell.height > 1e-6 and not RKEEP.contains(cell):
            lp.add_redact_annot(cell, fill=False)
lp.apply_redactions(images=fitz.PDF_REDACT_IMAGE_REMOVE, graphics=fitz.PDF_REDACT_LINE_ART_REMOVE_IF_TOUCHED, text=fitz.PDF_REDACT_TEXT_REMOVE)
ld.save(LAB_ONLY, garbage=3, deflate=True)
fl = fitz.open(LAB_ONLY)[0]
FLD = fl.get_drawings()
ftx = "".join(chr(c[0]) for t in fl.get_texttrace() if t["type"] == 0 for c in t["chars"])
gate("1c. label-only export: its text, every mark inside the label box, no raster, one 0.2-pt outline",
     ftx.replace(" ", "") == NEW.replace(" ", "") and all(KEEP.contains(d["rect"]) for d in FLD) and not fl.get_images(full=True)
     and len(FLD) == 1 and abs(FLD[0]["width"] - 0.2) < 1e-6,
     {"text": ftx, "marks": len(FLD), "box_pt": [round(v, 3) for v in KEEP], "kB": round(LAB_ONLY.stat().st_size / 1024, 1)})
og = outline_gate_v2.check(str(LAB_ONLY))
gate("1d. label-only export: outline gate v2, 1 label, failed 0", og["failed"] == 0 and og["labels"] == 1,
     {x: og[x] for x in ("labels", "failed", "worst", "skipped", "unpaired")})

# ---- 2. the old label removed in place in xref 48 ---------------------------------------------------------------------------------------
doc = fitz.open(SRC); page = doc[0]
gate("2a. structure: page contents [56, 49, 57]; xref 49 draws /Fm1 = xref 47 (its only use), xref 47 draws /Fm1 = xref 48",
     page.get_contents() == [56, 49, 57] and doc.xref_get_key(page.xref, "Resources/XObject/Fm1") == ("xref", "47 0 R")
     and doc.xref_get_key(47, "Resources/XObject/Fm1") == ("xref", "48 0 R") and doc.xref_stream(47).strip() == b"/Fm1 Do"
     and doc.xref_stream(49).count(b"/Fm1 Do") == 1,
     {"contents": page.get_contents(), "page_Fm1": doc.xref_get_key(page.xref, "Resources/XObject/Fm1"),
      "47_Fm1": doc.xref_get_key(47, "Resources/XObject/Fm1")})
S0 = doc.xref_stream(48)
S49 = doc.xref_stream(49)
i = S0.find(OLD_TJ)
ctx = S0[i - 60:i + len(OLD_TJ) + 40]
stroke_twin = [t for t in sp.get_texttrace() if t["type"] == 1 and any(abs(c[2][1] - YB) < 0.01 and c[2][0] < 72 for c in t["chars"])]
gate("2b. xref 48: the old label is one TJ, once, after its Td; on the page it is filled and stroked (render mode 2, 0.2 pt) by that one TJ",
     S0.count(OLD_TJ) == 1 and S0.count(b"Reconstruction") == 1 and S0[i - 21:i] in (b"1.003906 -1.296224 Td", b"1.003906 -1.296224 TD")
     and len(stroke_twin) == 1 and abs(stroke_twin[0]["linewidth"] - 0.2) < 1e-6,
     {"offset": i, "removed": OLD_TJ.decode(), "context": ctx.decode("latin1"),
      "stroke_twin_linewidth": [round(t["linewidth"], 4) for t in stroke_twin]})
S1 = S0[:i] + S0[i + len(OLD_TJ):]
gate("2c. xref 48: every other byte identical (new = old with the removed bytes cut out)",
     S1 == S0[:i] + S0[i + len(OLD_TJ):] and len(S0) - len(S1) == len(OLD_TJ) and S1[:i] == S0[:i] and S1[i:] == S0[i + len(OLD_TJ):],
     {"bytes_old": len(S0), "bytes_new": len(S1), "removed_bytes": len(OLD_TJ)})
doc.update_stream(48, S1)
# The label goes over the page at its top-left corner (show_pdf_page makes the form /fzFrm0 in page space), but it is drawn from inside
# panel d's outer form (xref 47, right after panel d's content) instead of from a stream appended after the page's last object. Reason
# : the page's last object is the panel letter "d"; a label appended
# after it follows it directly in drawing order, and outline_gate_v2 reads every fill-text run before an outline as one label, so it paired
# "d" with the new label (worst 74.8 pt, 'd CountVAEencoder') although the outline lies on the label (0.004 pt on the label-only export).
# Drawn after panel d's last object (a stroke-text), the label is preceded by no fill-text and the gate tests it alone. Nothing overlaps
# the label, so the order changes no pixel (check 6). xref 47 gains the one invocation, with the inverse of its /Matrix so the form
# stays in page space; its BBox (page y 374.5-488.6 pt from the top) holds the label.
S47 = doc.xref_stream(47)
assert doc.xref_get_key(47, "Matrix") == ("array", "[1 0 0 1 0 163.27057]")
page.show_pdf_page(fitz.Rect(0, 0, fl.rect.width, fl.rect.height), fitz.open(LAB_ONLY), 0)
added = [x for x in page.get_contents() if x not in (56, 49, 57)]
frm = doc.xref_get_key(page.xref, "Resources/XObject/fzFrm0")
assert len(added) == 1 and doc.xref_stream(added[0]).strip() == b"q /fzFrm0 Do Q" and frm[0] == "xref", (added, frm)
CALL = b"\nq 1 0 0 1 0 -163.27057 cm /fzFrm0 Do Q"
doc.update_stream(47, S47 + CALL)
doc.xref_set_key(47, "Resources/XObject/fzFrm0", frm[1])
doc.xref_set_key(page.xref, "Contents", "[56 0 R 49 0 R 57 0 R]")
doc.xref_set_key(page.xref, "Resources/XObject", sd.xref_get_key(sp.xref, "Resources/XObject")[1])    # the source's: <</Fm1 47 0 R>>
doc.save(PAGE_W, garbage=1, deflate=True)
nd = fitz.open(PAGE_W); npg = nd[0]
gate("2d. saved page: contents [56, 49, 57] byte for byte as the source's; xref 48 = the edited stream; xref 47 = the source's + the one "
     "label invocation; the page dictionary as the source's",
     npg.get_contents() == [56, 49, 57] and all(nd.xref_stream(x) == sd.xref_stream(x) for x in (56, 49, 57)) and nd.xref_stream(48) == S1
     and nd.xref_stream(47) == S47 + CALL and nd.xref_object(npg.xref) == sd.xref_object(sp.xref),
     {"contents": npg.get_contents(), "xref47": nd.xref_stream(47).decode("latin1"), "xref47_resources": nd.xref_get_key(47, "Resources")[1],
      "page_dict_equal": nd.xref_object(npg.xref) == sd.xref_object(sp.xref)})

# ---- 3. checks on the page --------------------------------------------------------------------------------------------------------------
# check 1
ras = lambda pg: sorted([[img[2], img[3], [round(v, 2) for v in r]] for img in pg.get_images(full=True) for r in pg.get_image_rects(img[0])])
gate("1. page size = the source's; one page; embedded images (count, sizes) unchanged",
     len(nd) == 1 and abs(npg.rect.width - PW_) < 1e-6 and abs(npg.rect.height - PH_) < 1e-6 and ras(sp) == ras(npg),
     {"size_pt": [round(npg.rect.width, 3), round(npg.rect.height, 3)], "pages": len(nd), "images_src": ras(sp), "images_new": ras(npg),
      "kB_src": round(SRC.stat().st_size / 1024, 1), "kB_new": round(PAGE_W.stat().st_size / 1024, 1)})
# check 2
txt_s, txt_n = sp.get_text(), npg.get_text()
nc, nspans = label_chars(npg, YB)
nfill = [t for t in npg.get_texttrace() if t["type"] == 0 and any(abs(c[2][1] - YB) < 0.01 and c[2][0] < 72 for c in t["chars"])]
N_TXT = "".join(chr(c[0]) for c in nc)
N_X0, N_X1 = nc[0][3][0], nc[-1][3][2]
N_BASE = sorted({round(c[2][1], 4) for c in nc})
faces = sorted({t["font"].split("+")[-1] for t in nfill}); sizes = sorted({round(t["size"], 3) for t in nfill})
cols = sorted({tuple(round(v, 4) for v in t["color"]) for t in nfill})
gate("2. text: 'Reconstruction encoder' gone; 'Count VAE encoder' once (source: none); ArialMT 6 pt black; right edge 70.567 +/- 0.05, "
     "baseline 455.225 +/- 0.05 pt",
     txt_s.count("Reconstruction") == 1 and txt_n.count("Reconstruction") == 0 and txt_s.count(NEW) == 0 and txt_n.count(NEW) == 1
     and N_TXT == NEW.replace(" ", "") and faces == ["ArialMT"] and sizes == [6.0] and cols == [(0.0, 0.0, 0.0)]
     and abs(N_X1 - 70.567) <= 0.05 and len(N_BASE) == 1 and abs(N_BASE[0] - 455.225) <= 0.05,
     {"text": N_TXT, "count_src": txt_s.count(NEW), "count_new": txt_n.count(NEW), "old_count_new": txt_n.count("Reconstruction"),
      "font": faces, "size": sizes, "colour": cols, "x0_x1": [round(N_X0, 4), round(N_X1, 4)], "width_pt": round(N_X1 - N_X0, 4),
      "baseline": N_BASE, "spans": len(nfill)})
# check 3
key = lambda w: (round(w[0], 3), round(w[1], 3), round(w[2], 3), round(w[3], 3), w[4])
ws = sorted(key(w) for w in sp.get_text("words") if not (w[4] in ("Reconstruction", "encoder") and abs(w[1] - 449.795) < 0.01))
lab_box = fitz.Rect(N_X0 - 0.01, 449.0, N_X1 + 0.01, 457.0)
wn_lab = [w for w in npg.get_text("words") if lab_box.contains(fitz.Rect(w[:4]))]
wn = sorted(key(w) for w in npg.get_text("words") if w not in wn_lab)
gate("3. every other word identical to the source (text and box, 0.001 pt), the label's words left out",
     ws == wn and [w[4] for w in wn_lab] == NEW.split(), {"words_src_others": len(ws), "words_new_others": len(wn),
                                                         "label_words_new": [w[4] for w in wn_lab]})
# check 4
og_s, og_n = outline_gate_v2.check(str(SRC)), outline_gate_v2.check(str(PAGE_W))
gate("4. outline gate v2 on the new page: failed 0, unpaired 0, labels = the source's + 1 (the new label)",
     og_n["failed"] == 0 and og_n["unpaired"] == 0 and og_n["labels"] == og_s["labels"] + 1,
     {"src": {x: og_s[x] for x in ("labels", "failed", "worst", "skipped", "unpaired")},
      "new": {x: og_n[x] for x in ("labels", "failed", "worst", "worst_text", "skipped", "unpaired")}})
# check 5
fc = {}
font_check.font_checks(LAB_W.read_text(), str(PAGE_W), lambda item, ok, note: fc.__setitem__(item, [bool(ok), note]), "abcdefgh")
gate("5. fonts (font_check.py): label SVG Arial; every PDF glyph Arial (no Greek on the page); type 5-7 pt besides the 8-pt letters",
     len(fc) == 3 and all(v[0] for v in fc.values()), fc)
# check 6
S6 = 600 / 72
pa, pb = (fitz.open(p)[0].get_pixmap(dpi=600, alpha=False) for p in (SRC, PAGE_W))
# white-background reference of the new label alone, rendered in the page's own context: the new page with panel d's form (xref 48) emptied,
# so the label is drawn on the page's white exactly as on the new page (same page group, same form nesting). (Run r1 compared with the
# label-only export rendered on its own: <= 2/255 at 1514 band pixels, the label's antialiased edge rendered through a different nesting.)
rd = fitz.open(PAGE_W); rd.update_stream(48, b"")
pr = rd[0].get_pixmap(dpi=600, alpha=False)
pr_direct = fl.get_pixmap(dpi=600, alpha=False)
arr = lambda pm: np.frombuffer(pm.samples, np.uint8).reshape(pm.height, pm.width, 3).astype(np.int16)
A, B, C = arr(pa), arr(pb), arr(pr)
assert A.shape == B.shape == C.shape
DA = np.abs(A - B).max(axis=2)
box = np.zeros(DA.shape, bool)
box[int(np.floor(448 * S6)):int(np.ceil(458 * S6)), 0:int(np.ceil(72 * S6))] = True
# inside the box: the band of the old and new labels' ink (grown 0.3 pt) must equal the reference; the rest of the box must equal the source
band_r = (OLD_INK | ink(nc, 6.0))
band_r = fitz.Rect(band_r.x0 - 0.3, band_r.y0 - 0.3, band_r.x1 + 0.3, band_r.y1 + 0.3)
band = np.zeros(DA.shape, bool)
band[int(np.floor(band_r.y0 * S6)):int(np.ceil(band_r.y1 * S6)), int(np.floor(band_r.x0 * S6)):int(np.ceil(band_r.x1 * S6))] = True
assert not (band & ~box).any()
DC = np.abs(B - C).max(axis=2)
old_ink_px = int(((A.min(axis=2) < 255) & band).sum())
fringe = int(((DC > 0) & band).sum())
rest = int(((DA > 0) & box & ~band).sum())
ref_out = int(((C.min(axis=2) < 255) & box & ~band).sum())
DD = np.abs(B - arr(pr_direct)).max(axis=2)
direct = {"px_differing": int(((DD > 0) & band).sum()), "max": int(DD[band].max())}
gate("6. pixels at 600 dpi: no differing pixel outside x 0-72, y 448-458 pt; inside, in the labels' ink band (grown 0.3 pt) the new page = "
     "the white-background render of the new label alone (no fringe of the old glyphs), elsewhere in the box = the source",
     int((DA[~box] > 0).sum()) == 0 and fringe == 0 and rest == 0 and ref_out == 0 and int((DA[box] > 0).sum()) > 0,
     {"outside_box": int((DA[~box] > 0).sum()), "inside_box_changed": int((DA[box] > 0).sum()), "band_pt": [round(v, 3) for v in band_r],
      "band_px_differing_from_reference": fringe, "box_outside_band_differing_from_source": rest, "reference_ink_outside_band": ref_out,
      "source_ink_px_in_band": old_ink_px, "max_abs_diff_to_reference": int(DC[band].max()),
      "info_band_vs_label_export_rendered_alone": direct})
# check 7
NEW_INK = ink(nc, 6.0)
gap_old, gap_new = YAX_INNER - OLD_INK.x1, YAX_INNER - NEW_INK.x1
gate("7. the new label's ink right edge = the old one's (0.01 pt), the gap to the y-axis line unchanged (0.01 pt) and positive",
     abs(NEW_INK.x1 - OLD_INK.x1) <= 0.01 and abs(gap_new - gap_old) <= 0.01 and gap_new > 0 and abs(N_X1 - X1_OLD) <= 0.05,
     {"ink_x1_old": round(OLD_INK.x1, 4), "ink_x1_new": round(NEW_INK.x1, 4), "axis_inner_edge": round(YAX_INNER, 4),
      "gap_old_pt": round(gap_old, 4), "gap_new_pt": round(gap_new, 4), "gap_new_mm": round(gap_new * MM, 3),
      "advance_x1_old_new": [round(X1_OLD, 4), round(N_X1, 4)], "ink_new_pt": [round(v, 3) for v in NEW_INK]})

n_pass = sum(v["pass"] for v in G.values())
print(f"{n_pass} of {len(G)} checks pass")
json.dump(G, open(WORK / "checks.json", "w"), indent=1, default=str)
if n_pass != len(G):
    sys.exit("STOP: a check failed; nothing copied to out/ or review/")

# ---- 4. outputs and board ---------------------------------------------------------------------------------------------------------------
shutil.copyfile(PAGE_W, OUT)
gate("outputs: the page in out/ = the checked page (md5)", hashlib.md5(OUT.read_bytes()).hexdigest() == hashlib.md5(PAGE_W.read_bytes()).hexdigest(),
     hashlib.md5(OUT.read_bytes()).hexdigest())


def render(pdf, dpi, clip=None):
    pm = fitz.open(pdf)[0].get_pixmap(dpi=dpi, clip=clip, alpha=False)
    return Image.frombytes("RGB", (pm.width, pm.height), pm.samples)


FONT = __import__("os").path.join(__import__("os").environ.get("CW_FONT_DIR", "/System/Library/Fonts/Supplemental"), "Arial.ttf")
f_lab, f_ttl = ImageFont.truetype(FONT, 40), ImageFont.truetype(FONT, 48)
PAD, RED = 40, (220, 30, 30)
GREY, GREEN = (90, 90, 90), (0, 120, 60)
mark = fitz.Rect(min(X0_OLD, N_X0) - 1.5, 448.6, X1_OLD + 1.5, 457.6)


def marked(pdf, dpi, clip=None):
    im = render(pdf, dpi, clip)
    o = clip.tl if clip else fitz.Point(0, 0)
    s = dpi / 72
    ImageDraw.Draw(im).rectangle([(mark.x0 - o.x) * s, (mark.y0 - o.y) * s, (mark.x1 - o.x) * s, (mark.y1 - o.y) * s],
                                 outline=RED, width=max(2, round(dpi / 150)))
    return im


def label(im, text, colour):
    o = Image.new("RGB", (im.width, im.height + 64), "white")
    ImageDraw.Draw(o).text((6, 8), text, font=f_lab, fill=colour); o.paste(im, (0, 64))
    return o


# print scale: the page at 300 dpi (180 mm wide = its printed width); panel d at 900 dpi beside it
pages = [label(marked(SRC, 300), "Before: Extended Data Fig. 7 (base page)", GREY),
         label(marked(OUT, 300), "After: this row of d renamed Count VAE encoder, nothing else changed", GREEN)]
clipd = fitz.Rect(0, 374.0, 260.0, 490.0)
pans = [label(marked(SRC, 900, clipd), "d enlarged (before): Reconstruction encoder", GREY),
        label(marked(OUT, 900, clipd), "d enlarged (after): Count VAE encoder (right edge and baseline unchanged)", GREEN)]
cw = max(pages[0].width + PAD + pans[0].width, 2 * pages[0].width + PAD)
Ht = 90 + pages[0].height + PAD + pans[0].height + pans[1].height + PAD * 3
board = Image.new("RGB", (pages[0].width + PAD + pans[0].width + 2 * PAD, max(90 + pages[0].height * 2 + PAD * 3, Ht)), "white")
ImageDraw.Draw(board).text((PAD, 20), "Extended Data Fig. 7d: row name Reconstruction encoder → Count VAE encoder (left: print size; right: d enlarged; red box: the change)",
                           font=f_ttl, fill=(0, 0, 0))
y0 = 90 + PAD
board.paste(pages[0], (PAD, y0)); board.paste(pages[1], (PAD, y0 + pages[0].height + PAD))
board.paste(pans[0], (2 * PAD + pages[0].width, y0)); board.paste(pans[1], (2 * PAD + pages[0].width, y0 + pans[0].height + PAD))
board.save(BOARD)
gate("board written", BOARD.exists(), str(BOARD))
json.dump(G, open(CHK, "w"), indent=1, default=str)
print(f"{sum(v['pass'] for v in G.values())} of {len(G)} checks pass -> {CHK}")
assert all(v["pass"] for v in G.values())
