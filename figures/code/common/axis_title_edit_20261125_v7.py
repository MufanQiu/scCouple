"""Fig. 5c and Extended Data Fig. 7d: the information-gain axis gets its unit; reference-line labels leave the axis-title
place.

Use: python scripts/common/axis_title_edit_20261125_v7.py v1  (the tag names the outputs; an existing output stops the run;
     a tag starting with "trial" writes to out/trials_axis_title_20261125/)
v2 of axis_title_edit_20261125.py, which never ran: Page.insert_text takes no font buffer, so the subset face is now
registered with Page.insert_font first; trial tags added.
v3: the new title is drawn right before the page letters (in v2 trial1 it followed letter c, and outline_gate_v2 read the
two texts as one label); a box sum fixed.
v4: the new streams are told apart from the q/Q wrapper that insert_text puts around the page's content.
v5: the outline is drawn at the glyph origins read back from the written text (v4 used the font's advances, 0.037 pt off at
the end of the title against the PDF's 1/1000-em widths, and outline_gate_v2 failed it); Rect area computed directly.
v6: clearance measured glyph by glyph (v5 took a whole text run as one box, and the run of page letters spans the page).
v7: the gap to the Energy distance plot is measured to that plot (v6 took everything right of the axis, the difference column
included, which is nearer; a lower bound, not the named gap).

Step of the figure replay (figures/README.md).
Fig. 5: edits the page of the previous step in place (CW_BASE_PAGE) and writes the changed page.
Extended Data Fig. 7: edits the page of the previous step in place (CW_BASE_PAGE) and writes the changed page.
"""
from __future__ import annotations

import csv
import io
import re
import subprocess
import sys
from pathlib import Path

import fitz
import numpy as np
from fontTools import subset as ftsubset
from fontTools.pens.basePen import BasePen
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / "scripts/common"))
import outline_gate_v2  # noqa: E402

OVERLEAF = None                                         # the manuscript checkout; not read in a replay
BASE_COMMIT = "previous step"
ARIAL = __import__("os").path.join(__import__("os").environ.get("CW_FONT_DIR", "/System/Library/Fonts/Supplemental"), "Arial.ttf")
NEW_TITLE = "Nats per clonal relative"
PAD = 0.45                      # pt around the old text when it is removed (as group_names.py)
MIN_GAP_MM = 0.8
MM = 25.4 / 72
DPI = 600

JOBS = [
    {"name": "fig5", "base": Path(__import__("os").environ.get("CW_BASE_PAGE", "")), "git": "figures/fig5.pdf",
     "out": R / "out/fig5N/page/fig5_axis_title_{tag}", "board": R / "review/fig5_axis_title_{tag}_before_after.png",
     "panel": (0, 105, 262, 222),                       # panel c, between the letters c and d/e
     "refs": [("Round", (272.42, 329.82)), ("Objective", (79.08, 96.85))],
     "edits": [{"old": "population composition", "new": NEW_TITLE}]},
    {"name": "edfig7", "base": Path(__import__("os").environ.get("CW_BASE_PAGE", "")), "git": "figures/edfig7.pdf",
     "out": R / "out/edN/edfig7_axis_title_{tag}", "board": R / "review/edfig7_axis_title_{tag}_before_after.png",
     "panel": (0, 336, 510, 458),                       # panel c, between the letters c and d
     "refs": [("Round", (100.0, 327.44)), ("Difference from base", (187.53, 199.75))],
     "edits": [{"old": "population composition", "new": NEW_TITLE}, {"old": "chance", "new": None}]},
]


# ---- fonts --------------------------------------------------------------------------------------------------------------------------
def subset_font(text: str) -> bytes:
    """The system Arial cut to the characters of text (names kept), as TrueType bytes."""
    opts = ftsubset.Options()
    opts.name_IDs = ["*"]
    opts.notdef_outline = True
    opts.layout_features = []
    tt = TTFont(ARIAL)
    sub = ftsubset.Subsetter(opts)
    sub.populate(text=text)
    sub.subset(tt)
    buf = io.BytesIO()
    tt.save(buf)
    return buf.getvalue()


ARIAL_TT = TTFont(ARIAL)
UPM = ARIAL_TT["head"].unitsPerEm
CMAP = ARIAL_TT.getBestCmap()
GLYPHS = ARIAL_TT.getGlyphSet()
GLYF = ARIAL_TT["glyf"]
HMTX = ARIAL_TT["hmtx"]
_INK = {}                                                # glyph boxes of the Arial faces, em units, y up


def ink_table(fontname: str):
    base = fontname.split("+")[-1]
    files = dict(outline_gate_v2._FILES)
    files.update({"Arial": files["ArialMT"], "Arial Regular": files["ArialMT"], "Arial Bold": files["Arial-BoldMT"]})
    if base not in files:
        return None
    if base not in _INK:
        tt = TTFont(files[base])
        upm, glyf, cmap = tt["head"].unitsPerEm, tt["glyf"], tt.getBestCmap()
        _INK[base] = {c: (glyf[g].xMin / upm, glyf[g].yMin / upm, glyf[g].xMax / upm, glyf[g].yMax / upm)
                      for c, g in cmap.items() if glyf[g].numberOfContours != 0}
    return _INK[base]


class PagePen(BasePen):

    def __init__(self, shape, ox, oy, scale):
        super().__init__(GLYPHS)
        self.s, self.ox, self.oy, self.k = shape, ox, oy, scale
        self.cur = None

    def P(self, p):
        return fitz.Point(self.ox + p[0] * self.k, self.oy - p[1] * self.k)

    def _moveTo(self, p):
        self.cur = self.start = p

    def _lineTo(self, p):
        self.s.draw_line(self.P(self.cur), self.P(p))
        self.cur = p

    def _curveToOne(self, p1, p2, p3):
        self.s.draw_bezier(self.P(self.cur), self.P(p1), self.P(p2), self.P(p3))
        self.cur = p3

    def _qCurveToOne(self, p1, p2):
        p0 = self.cur
        c1 = (p0[0] + 2 / 3 * (p1[0] - p0[0]), p0[1] + 2 / 3 * (p1[1] - p0[1]))
        c2 = (p2[0] + 2 / 3 * (p1[0] - p2[0]), p2[1] + 2 / 3 * (p1[1] - p2[1]))
        self._curveToOne(c1, c2, p2)

    def _closePath(self):
        if self.cur != self.start:
            self._lineTo(self.start)
        self.s.draw_cont += "h\n"
        self.s.last_point = None

    _endPath = _closePath


# ---- reading the page ---------------------------------------------------------------------------------------------------------------
def lines_of(page, clip=None):
    out = []
    for b in page.get_text("rawdict", clip=clip)["blocks"]:
        for ln in b.get("lines", []):
            chars = [c for s in ln["spans"] for c in s["chars"]]
            t = "".join(c["c"] for c in chars).strip()
            if t:
                s0 = ln["spans"][0]
                out.append({"text": t, "origin": chars[0]["origin"], "size": s0["size"], "font": s0["font"],
                            "color": s0["color"], "bbox": fitz.Rect(ln["bbox"]), "dir": ln["dir"]})
    return out


def text_inks(page):
    """Ink box of every text span on the page (glyph outlines of the Arial faces at the glyph origins; else the char boxes)."""
    out = []
    for sp in page.get_texttrace():
        tab = ink_table(sp["font"])
        (dx, dy) = sp["dir"]
        size = sp["size"]
        xs, ys = [], []
        for code, _g, (ox, oy), bb in sp["chars"]:
            if tab is not None:
                if code not in tab:
                    continue
                x0, y0, x1, y1 = tab[code]
                for u, v in ((x0, y0), (x1, y0), (x0, y1), (x1, y1)):
                    xs.append(ox + size * (u * dx + v * dy))
                    ys.append(oy + size * (u * dy - v * dx))
            else:
                xs += [bb[0], bb[2]]
                ys += [bb[1], bb[3]]
        if xs:
            w = (sp.get("linewidth") or 0) / 2 if sp["type"] in (1, 2) else 0
            out.append({"text": "".join(chr(c[0]) for c in sp["chars"]), "seqno": sp["seqno"], "type": sp["type"],
                        "rect": fitz.Rect(min(xs), min(ys), max(xs), max(ys))})
    return out


def char_inks(page):
    """Ink box of every glyph on the page, one per character (a span can hold labels far apart, such as the page letters)."""
    out = []
    for sp in page.get_texttrace():
        tab = ink_table(sp["font"])
        (dx, dy) = sp["dir"]
        size = sp["size"]
        span = "".join(chr(c[0]) for c in sp["chars"])
        for code, _g, (ox, oy), bb in sp["chars"]:
            if tab is not None:
                if code not in tab:
                    continue
                x0, y0, x1, y1 = tab[code]
                pts = [(ox + size * (u * dx + v * dy), oy + size * (u * dy - v * dx)) for u, v in ((x0, y0), (x1, y0), (x0, y1), (x1, y1))]
                r = fitz.Rect(min(q[0] for q in pts), min(q[1] for q in pts), max(q[0] for q in pts), max(q[1] for q in pts))
            else:
                r = fitz.Rect(bb)
            if not r.is_empty:
                out.append({"char": chr(code), "span": span, "seqno": sp["seqno"], "rect": r})
    return out


def find_line(lines, text, near=None, tol=0.6):
    hits = [l for l in lines if l["text"] == text]
    if near is not None and hits:            # titles that share a text: the one nearest the named point, which only says which of them
        hits = [min(hits, key=lambda l: abs(l["origin"][0] - near[0]) + abs(l["origin"][1] - near[1]))]
    if len(hits) != 1:
        sys.exit(f"{text!r} found {len(hits)} times, expected once")
    return hits[0]


def measure_ref(page, line):
    """Face, size, colour of an x-axis title, and its outline: the stroked path drawn directly after its text."""
    tr = [s for s in page.get_texttrace() if s["type"] == 0 and abs(s["chars"][0][2][0] - line["origin"][0]) < 0.05
          and abs(s["chars"][0][2][1] - line["origin"][1]) < 0.05]
    if len(tr) != 1:
        sys.exit(f"reference {line['text']!r}: {len(tr)} text traces")
    seq = tr[0]["seqno"]
    paths = [d for d in page.get_drawings() if d["seqno"] == seq + 1 and d["type"] == "s"]
    if len(paths) != 1:
        sys.exit(f"reference {line['text']!r}: no outline path right after the text")
    d = paths[0]
    return {"text": line["text"], "font": line["font"].split("+")[-1], "size": round(line["size"], 3),
            "color": tuple(round(v, 4) for v in fitz.sRGB_to_pdf(line["color"])), "outline_width": round(d["width"], 4),
            "outline_color": tuple(round(v, 4) for v in d["color"]), "outline_join": d.get("lineJoin"),
            "outline_cap": d.get("lineCap")}


def x_axis_under(page, panel, line):
    """The black horizontal line nearest above the old text whose span holds the text's middle: that plot's x axis."""
    mid = (line["bbox"].x0 + line["bbox"].x1) / 2
    cand = []
    for d in page.get_drawings():
        r = fitz.Rect(d["rect"])
        if (d["type"] == "s" and d.get("color") and max(d["color"]) < 0.1 and r.height < 0.01 and r.width > 40
                and panel.contains(r) and r.x0 <= mid <= r.x1 and r.y0 < line["origin"][1]):
            cand.append((r, d))
    if not cand:
        sys.exit(f"no x axis above {line['text']!r}")
    return max(cand, key=lambda c: c[0].y0)


def rect_gap(a: fitz.Rect, b: fitz.Rect) -> float:
    dx = max(0.0, b.x0 - a.x1, a.x0 - b.x1)
    dy = max(0.0, b.y0 - a.y1, a.y0 - b.y1)
    return float(np.hypot(dx, dy))


def render(page, dpi=DPI, clip=None):
    pm = page.get_pixmap(dpi=dpi, alpha=False, clip=clip)
    return np.frombuffer(pm.samples, np.uint8).reshape(pm.height, pm.width, 3)


# ---- one page -----------------------------------------------------------------------------------------------------------------------
def edit(job, tag):
    out_pdf = Path(str(job["out"]).format(tag=tag) + ".pdf")
    board = Path(str(job["board"]).format(tag=tag))
    if tag.startswith("trial"):                          # trial runs stay out of the page folders
        out_pdf = R / "out/trials_axis_title_20261125" / out_pdf.name
        board = out_pdf.parent / board.name
    out_png, out_csv = out_pdf.with_suffix(".png"), Path(str(out_pdf.with_suffix("")) + "_checks.csv")
    for p in (out_pdf, out_png, out_csv, board):
        if p.exists():
            sys.exit(f"{p} exists; this script does not overwrite")
    rows = []

    def gate(name, ok, value):
        rows.append({"check": name, "pass": bool(ok), "value": value})
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {value}")

    base_bytes = job["base"].read_bytes()
    gate("base page = CW_BASE_PAGE, the previous step\'s output (not read from the manuscript\'s history)", len(base_bytes) > 0, len(base_bytes))

    doc = fitz.open(job["base"])
    page = doc[0]
    panel = fitz.Rect(job["panel"])
    all_lines = lines_of(page)
    panel_lines = lines_of(page, clip=panel)

    refs = [measure_ref(page, find_line(all_lines, t, near)) for t, near in job["refs"]]
    keys = ("font", "size", "color", "outline_width", "outline_color", "outline_join")
    gate("reference x-axis titles agree in type", all(r[k] == refs[0][k] for r in refs for k in keys),
         [{k: r[k] for k in ("text",) + keys} for r in refs])
    ref = refs[0]

    plans = []
    for e in job["edits"]:
        old = find_line(panel_lines, e["old"])
        if old["dir"] != (1.0, 0.0):
            sys.exit(f"{e['old']!r} is not horizontal")
        plan = {"old": old, "new": e["new"]}
        if e["new"]:
            axis, axd = x_axis_under(page, panel, old)
            mid = (axis.x0 + axis.x1) / 2
            plan.update(axis=axis, axis_width=axd["width"], mid=mid, y=old["origin"][1])
        plans.append(plan)

    # removal: the old text's box, as group_names.py
    n_draw = len(page.get_drawings())
    for p in plans:
        page.add_redact_annot(p["old"]["bbox"] + (-PAD, -PAD, PAD, PAD), fill=False)
    page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_NONE, graphics=fitz.PDF_REDACT_LINE_ART_REMOVE_IF_COVERED,
                          text=fitz.PDF_REDACT_TEXT_REMOVE)
    gate("removal took no drawing (the old outlines are the text's own stroke)", len(page.get_drawings()) == n_draw,
         [n_draw, len(page.get_drawings())])

    # the new title: text in the measured face, then its outline path
    old_streams = set(page.get_contents())
    fontbuf = subset_font(NEW_TITLE)
    font = fitz.Font(fontbuffer=fontbuf)
    page.insert_font(fontname="ArialAxisTitle", fontbuffer=fontbuf)
    boxes = []
    for p in plans:
        boxes.append(p["old"]["bbox"] + (-1, -1, 1, 1))
        if not p["new"]:
            continue
        size = ref["size"]
        w = font.text_length(p["new"], size)
        x0 = p["mid"] - w / 2
        p.update(x0=x0, width=w, size=size)
        page.insert_text((x0, p["y"]), p["new"], fontsize=size, fontname="ArialAxisTitle",
                         color=ref["color"], render_mode=0)
        # the glyph origins as written in the PDF (its width table is in 1/1000 em, so not the font's own advances)
        tr = [s for s in fitz.open("pdf", doc.tobytes())[0].get_texttrace()
              if s["type"] == 0 and "".join(chr(c[0]) for c in s["chars"]) == p["new"] and abs(s["chars"][0][2][1] - p["y"]) < 1e-3]
        if len(tr) != 1:
            sys.exit(f"{p['new']!r}: {len(tr)} written spans found")
        sh = page.new_shape()
        k = size / UPM
        for code, _g, (ox, oy), _bb in tr[0]["chars"]:
            g = CMAP[code]
            if GLYF[g].numberOfContours:
                GLYPHS[g].draw(PagePen(sh, ox, oy, k))
        sh.finish(width=ref["outline_width"], color=ref["outline_color"], fill=None, closePath=False,
                  lineJoin=int(ref["outline_join"]), lineCap=0)
        sh.commit()
        ink = fitz.Rect(x0, p["y"] - size, x0 + w, p["y"] + 0.3 * size)        # generous box for the pixel mask
        boxes.append(ink + (-1, -1, 1, 1))
    # The page letters are the page's last drawing (a text). The new title goes right before them, so the letters stay on
    # top and the title's text is drawn after the panel's last label rather than straight after a letter (outline_gate_v2
    # takes the run of texts drawn directly before an outline as its label).
    cont = page.get_contents()
    new_x = [x for x in cont if x not in old_streams and doc.xref_stream(x).strip() not in (b"q", b"Q")]   # not the q/Q wrapper
    letter_x = [x for x in cont if x in old_streams and len(re.findall(rb"q\s+0 0 0 rg\s+0 0 0 RG\s+BT\s*/ArialBoldLetter", doc.xref_stream(x))) == 1]
    if len(new_x) != 2 or len(letter_x) != 1:
        sys.exit(f"streams: {len(new_x)} new, {len(letter_x)} with the page letters; expected 2 and 1")
    s = doc.xref_stream(letter_x[0])
    m = list(re.finditer(rb"q\s+0 0 0 rg\s+0 0 0 RG\s+BT\s*/ArialBoldLetter", s))[0]
    tail = s[m.start():]
    if tail.count(b"BT") != 1 or not tail.rstrip().endswith(b"Q"):
        sys.exit("the page letters are not the stream's last block")
    add = b"".join(doc.xref_stream(x) for x in new_x)
    doc.update_stream(letter_x[0], s[:m.start()] + b"\n" + add + b"\n" + tail)
    keep = [x for x in cont if x not in new_x]
    doc.xref_set_key(page.xref, "Contents", "[" + " ".join(f"{x} 0 R" for x in keep) + "]")
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out_pdf, garbage=3, deflate=True)

    # ---- checks ---------------------------------------------------------------------------------------------------------------------
    a, b = fitz.open(job["base"])[0], fitz.open(out_pdf)[0]
    gate("page size unchanged", abs(a.rect.width - b.rect.width) < 1e-6 and abs(a.rect.height - b.rect.height) < 1e-6,
         [round(b.rect.width * MM, 2), round(b.rect.height * MM, 2)])
    A, B = render(a).astype(np.int16), render(b).astype(np.int16)
    diff = np.abs(A - B).max(axis=2)
    mask = np.zeros(diff.shape, bool)
    kpx = DPI / 72
    for r in boxes:
        mask[max(0, int(r.y0 * kpx)):int(np.ceil(r.y1 * kpx)), max(0, int(r.x0 * kpx)):int(np.ceil(r.x1 * kpx))] = True
    gate(f"pixels changed outside the edited boxes at {DPI} dpi", int((diff[~mask] > 0).sum()) == 0,
         {"outside": int((diff[~mask] > 0).sum()), "inside": int((diff[mask] > 0).sum()),
          "boxes_pt": [[round(v, 2) for v in r] for r in boxes]})

    removed = sorted(w for p in plans for w in p["old"]["text"].split())
    added = sorted(w for p in plans if p["new"] for w in p["new"].split())
    wa, wb = sorted(w[4] for w in a.get_text("words")), sorted(w[4] for w in b.get_text("words"))
    ok = True
    for w in removed:
        if w in wa:
            wa.remove(w)
        else:
            ok = False
    for w in added:
        if w in wb:
            wb.remove(w)
        else:
            ok = False
    gate("words: base - removed = new - added", ok and wa == wb, {"removed": removed, "added": added, "others": len(wa)})

    new_lines = lines_of(b)
    og_a, og_b = outline_gate_v2.check(str(job["base"])), outline_gate_v2.check(str(out_pdf))
    n_new = sum(1 for p in plans if p["new"])
    gate("outline gate v2: failed 0, labels = base + new titles", og_b["failed"] == 0 and og_b["labels"] == og_a["labels"] + n_new
         and og_b["skipped"] == og_a["skipped"] and og_b["unpaired"] == og_a["unpaired"],
         {"base": {k: og_a[k] for k in ("labels", "failed", "skipped", "unpaired")},
          "new": {k: og_b[k] for k in ("labels", "failed", "worst", "skipped", "unpaired")}})
    ras = lambda pg: sorted(str([round(v, 2) for v in r]) for img in pg.get_images(full=True) for r in pg.get_image_rects(img[0]))
    gate("rasters: the base page's, none added", ras(a) == ras(b), len(ras(b)))

    inks = text_inks(b)
    drawings = b.get_drawings()
    for p in plans:
        if not p["new"]:
            left = [l for l in new_lines if p["old"]["bbox"].intersects(l["bbox"])]
            gate(f"{p['old']['text']!r} removed, nothing in its place", not left, [l["text"] for l in left])
            continue
        nl = [l for l in new_lines if l["text"] == p["new"]]
        gate(f"{p['new']!r} written once", len(nl) == 1, len(nl))
        nl = nl[0]
        gate(f"{p['new']!r}: face {ref['font']} at the measured size {ref['size']} pt (>= 5 pt), colour {ref['color']}",
             nl["font"].split("+")[-1] == ref["font"] and abs(nl["size"] - ref["size"]) < 1e-3 and ref["size"] >= 5
             and tuple(round(v, 4) for v in fitz.sRGB_to_pdf(nl["color"])) == ref["color"],
             {"font": nl["font"], "size": round(nl["size"], 3), "color": nl["color"]})
        gate(f"{p['new']!r}: on the old baseline", abs(nl["origin"][1] - p["y"]) < 1e-3,
             {"old_y": round(p["y"], 3), "new_y": round(nl["origin"][1], 3)})
        mine = [t for t in inks if t["text"].strip() and t["text"].replace("\xa0", " ").strip() == p["new"] and t["type"] == 0]
        ink = mine[0]["rect"]
        outl = [d for d in drawings if d["type"] == "s" and fitz.Rect(d["rect"]).intersects(ink) and len(d["items"]) > 3
                and abs((d.get("width") or 0) - ref["outline_width"]) < 1e-3 and (ink + (-0.5, -0.5, 0.5, 0.5)).contains(fitz.Rect(d["rect"]))]
        gate(f"{p['new']!r}: outline path {ref['outline_width']} pt, colour {ref['outline_color']}, join {ref['outline_join']} (as the reference titles)",
             len(outl) == 1 and tuple(round(v, 4) for v in outl[0]["color"]) == ref["outline_color"] and outl[0].get("lineJoin") == ref["outline_join"],
             {"paths": len(outl), "width": outl[0]["width"] if outl else None, "join": outl[0].get("lineJoin") if outl else None})
        adv_mid = p["x0"] + p["width"] / 2
        gate(f"{p['new']!r}: centred on the x-axis line (advance width)", abs(adv_mid - p["mid"]) < 1e-3,
             {"axis_pt": [round(p["axis"].x0, 3), round(p["axis"].x1, 3)], "axis_mid": round(p["mid"], 3),
              "title_mid": round(adv_mid, 3), "ink_mid": round((ink.x0 + ink.x1) / 2, 3)})
        hw0 = ref["outline_width"] / 2
        inkw = ink + (-hw0, -hw0, hw0, hw0)
        gate(f"{p['new']!r}: within the page", b.rect.contains(inkw), [round(v, 2) for v in inkw])
        # clearance to every other text and drawing (white fills and page-wide backgrounds are no element)
        near = []
        for t in char_inks(b):                           # every glyph but the title's own, with the labels' 0.2-pt outline
            if t["seqno"] == mine[0]["seqno"]:
                continue
            r = t["rect"] + (-hw0, -hw0, hw0, hw0)
            near.append((rect_gap(inkw, r), f"glyph {t['char']!r} of {t['span'].strip()[:30]!r}", r))
        for d in drawings:
            r = fitz.Rect(d["rect"])
            if d in outl or (d["type"] == "f" and d.get("fill") and min(d["fill"]) > 0.99):
                continue
            if r.width * r.height > 0.25 * b.rect.width * b.rect.height:
                continue
            hw = (d.get("width") or 0) / 2 if d["type"] != "f" else 0
            # a path drawn on top of a text (the other labels' outlines) counts as that text
            near.append((rect_gap(inkw, r + (-hw, -hw, hw, hw)), f"drawing {d['type']} at {[round(v, 1) for v in r]}", r))
        near.sort(key=lambda n: n[0])
        # the Energy distance plot: its x-axis line is the next black axis line at the same height to the right; its elements
        # are the glyphs and drawings that lie over that axis's span (ticks, labels, points, axes, its title)
        eaxes = sorted((fitz.Rect(d["rect"]) for d in drawings if d["type"] == "s" and d.get("color") and max(d["color"]) < 0.1
                        and fitz.Rect(d["rect"]).height < 0.01 and fitz.Rect(d["rect"]).width > 40 and panel.contains(fitz.Rect(d["rect"]))
                        and abs(fitz.Rect(d["rect"]).y0 - p["axis"].y0) < 0.05 and fitz.Rect(d["rect"]).x0 > p["axis"].x1), key=lambda r: r.x0)
        if not eaxes:
            sys.exit("no Energy distance axis to the right")
        ea = eaxes[0]
        etitle = [l for l in lines_of(b, clip=panel) if l["text"] == "Energy distance" and ea.x0 <= l["bbox"].x0 <= ea.x1]
        energy = [n for n in near if n[2].x0 >= ea.x0 - 1 and n[2].x1 <= ea.x1 + 3 and n[2].y1 > panel.y0 and n[2].y0 < panel.y1]
        gate(f"{p['new']!r}: clears every neighbouring text and element by >= {MIN_GAP_MM} mm", near[0][0] * MM >= MIN_GAP_MM,
             {"nearest_mm": round(near[0][0] * MM, 3), "nearest": near[0][1],
              "next": [(round(n[0] * MM, 3), n[1]) for n in near[1:4]]})
        gate(f"{p['new']!r}: clears the Energy distance plot at its right by >= {MIN_GAP_MM} mm", len(etitle) == 1 and energy[0][0] * MM >= MIN_GAP_MM,
             {"gap_mm": round(energy[0][0] * MM, 3), "nearest": energy[0][1], "energy_axis_pt": [round(ea.x0, 3), round(ea.x1, 3)],
              "titled_energy_distance": len(etitle) == 1})
    log = b.get_bboxlog()
    gate("page letters still drawn last; the new title right before them", log[-1][0] == "fill-text"
         and all("".join(chr(c[0]) for c in t["chars"]).strip() in "abcdefgh" for t in b.get_texttrace() if t["seqno"] == len(log) - 1), [l[0] for l in log[-4:]])
    gate("file size", True, {"kB": [round(job["base"].stat().st_size / 1024), round(out_pdf.stat().st_size / 1024)]})

    # ---- outputs: page PNG, checks CSV, board -------------------------------------------------------------------------------------
    b.get_pixmap(dpi=DPI, alpha=False).save(out_png)
    with out_csv.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["check", "pass", "value"])
        wr.writeheader()
        wr.writerows(rows)
    make_board(a, b, panel, board, job["name"], tag)
    bad = [r["check"] for r in rows if not r["pass"]]
    print(f"{job['name']}: {len(rows)} checks, failed {len(bad)} {bad}\n  {out_pdf}\n  {out_png}\n  {out_csv}\n  {board}")
    return not bad


def make_board(a, b, panel, path, name, tag):
    """Base and new page at one scale; under them the edited panel of both, enlarged."""
    pa, pb = (Image.fromarray(render(pg, dpi=150)) for pg in (a, b))
    clip = panel + (-2, -2, 2, 2)
    ca, cb = (Image.fromarray(render(pg, dpi=DPI, clip=clip)) for pg in (a, b))
    gap, head = 40, 70
    W = pa.width * 2 + gap * 3
    scale = (W - 2 * gap) / ca.width
    ca, cb = (im.resize((int(im.width * scale), int(im.height * scale)), Image.LANCZOS) for im in (ca, cb))
    H = head + pa.height + gap + 2 * (head + ca.height) + gap
    board = Image.new("RGB", (W, H), "white")
    dr = ImageDraw.Draw(board)
    try:
        f = ImageFont.truetype(ARIAL, 36)
    except OSError:
        f = ImageFont.load_default()
    y = 15
    dr.text((gap, y), f"{name}: base ({BASE_COMMIT})", fill="black", font=f)
    dr.text((gap * 2 + pa.width, y), f"{name}: axis title {tag}", fill="black", font=f)
    y = head
    board.paste(pa, (gap, y))
    board.paste(pb, (gap * 2 + pa.width, y))
    dr.rectangle([gap - 1, y - 1, gap + pa.width, y + pa.height], outline=(160, 160, 160))
    dr.rectangle([gap * 2 + pa.width - 1, y - 1, gap * 2 + 2 * pa.width, y + pb.height], outline=(160, 160, 160))
    y += pa.height + gap
    for lab, im in ((f"edited panel, base ({BASE_COMMIT})", ca), (f"edited panel, {tag}", cb)):
        dr.text((gap, y + 15), lab, fill="black", font=f)
        board.paste(im, (gap, y + head))
        dr.rectangle([gap - 1, y + head - 1, gap + im.width, y + head + im.height], outline=(160, 160, 160))
        y += head + im.height
    path.parent.mkdir(parents=True, exist_ok=True)
    board.save(path)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    tag = sys.argv[1]
    results = [edit(j, tag) for j in JOBS if j["name"] in __import__("os").environ.get("CW_JOBS", ",".join(x["name"] for x in JOBS)).split(",")]
    sys.exit(0 if all(results) else 1)
