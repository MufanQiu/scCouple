"""Gate for the label outlines of a page PDF, from the vector data.

Every label is written twice in the PDF: as text (the fill) and, right after it, as a stroked path of width 0.2 pt (the bold
outline). The outline must lie on the text. For each outline path this script takes the text span drawn just before it, places
the outline of every glyph of that span (from the system Arial file of the span's face) at the glyph's origin in the PDF, and
compares the box of those glyph outlines with the box of the outline path, both measured along and across the label's own
baseline (so rotated labels are judged like horizontal ones; curves of the path are sampled). The deviation of a label is the
largest difference between the two boxes over the four edges, in pt. A label passes at 0.03 pt or less (the outline is 0.2 pt
wide).

Use: python outline_gate_v2.py page.pdf [more.pdf...]   -> one line per page; exit code 1 if any label fails
     as a module: check(pdf_path) -> dict(labels, failed, worst, worst_text, skipped, unpaired)

Part of the figure replay; see figures/README.md.
"""
import sys

import fitz
from fontTools.ttLib import TTFont

TOL = 0.03
_FILES = {
    "ArialMT": __import__("os").path.join(__import__("os").environ.get("CW_FONT_DIR", "/System/Library/Fonts/Supplemental"), "Arial.ttf"),
    "Arial-BoldMT": __import__("os").path.join(__import__("os").environ.get("CW_FONT_DIR", "/System/Library/Fonts/Supplemental"), "Arial Bold.ttf"),
    "Arial-ItalicMT": __import__("os").path.join(__import__("os").environ.get("CW_FONT_DIR", "/System/Library/Fonts/Supplemental"), "Arial Italic.ttf"),
    "Arial-BoldItalicMT": __import__("os").path.join(__import__("os").environ.get("CW_FONT_DIR", "/System/Library/Fonts/Supplemental"), "Arial Bold Italic.ttf"),
}
_FONTS = {}


def _font(name):
    """(glyph boxes by character code in em units with y up, as a dict) for an Arial face, else None."""
    base = name.split("+")[-1]
    if base not in _FILES:
        return None
    if base not in _FONTS:
        tt = TTFont(_FILES[base])
        upm = tt["head"].unitsPerEm
        glyf, cmap = tt["glyf"], tt.getBestCmap()
        boxes = {}
        for code, gname in cmap.items():
            g = glyf[gname]
            if g.numberOfContours == 0:
                continue
            boxes[code] = (g.xMin / upm, g.yMin / upm, g.xMax / upm, g.yMax / upm)
        _FONTS[base] = boxes
    return _FONTS[base]


def _frame(span):
    dx, dy = span["dir"]
    return span["chars"][0][2], (dx, dy), (dy, -dx)


def _expected_box(span, frame):
    """Box (u0, v0, u1, v1) of the glyph outlines of a text span in a label frame: u along the baseline, v up from it."""
    font = _font(span["font"])
    if font is None:
        return None
    (ox, oy), (dx, dy), (ux, uy) = frame
    size = span["size"]
    us, vs = [], []
    for code, _gid, origin, _bbox in span["chars"]:
        if code not in font:
            continue
        x0, y0, x1, y1 = font[code]            # em units, y up
        u = (origin[0] - ox) * dx + (origin[1] - oy) * dy
        v = (origin[0] - ox) * ux + (origin[1] - oy) * uy
        us += [u + size * x0, u + size * x1]
        vs += [v + size * y0, v + size * y1]
    if not us:
        return None
    return (min(us), min(vs), max(us), max(vs))


def _path_box(drawing, frame):
    """Box of a path in a label frame; cubic curves are sampled at 17 points."""
    (ox, oy), (dx, dy), (ux, uy) = frame
    pts = []
    for it in drawing["items"]:
        if it[0] == "l":
            pts += [it[1], it[2]]
        elif it[0] == "c":
            p0, p1, p2, p3 = it[1:5]
            for k in range(17):
                t = k / 16
                a, b, c, d = (1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t * t * (1 - t), t ** 3
                pts.append(fitz.Point(a * p0.x + b * p1.x + c * p2.x + d * p3.x, a * p0.y + b * p1.y + c * p2.y + d * p3.y))
        elif it[0] == "re":
            r = it[1]
            pts += [r.tl, r.tr, r.bl, r.br]
        elif it[0] == "qu":
            q = it[1]
            pts += [q.ul, q.ur, q.ll, q.lr]
    us = [(p.x - ox) * dx + (p.y - oy) * dy for p in pts]
    vs = [(p.x - ox) * ux + (p.y - oy) * uy for p in pts]
    return (min(us), min(vs), max(us), max(vs))


def check(pdf_path, tol=TOL):
    page = fitz.open(pdf_path)[0]
    log = page.get_bboxlog()                   # every drawn object in order; the index is its sequence number
    by_seq = {}                                # one sequence number can hold several spans (a label split by the writer)
    for s in page.get_texttrace():
        by_seq.setdefault(s["seqno"], []).append(s)
    outlines = [g for g in page.get_drawings()
                if g["type"] == "s" and g.get("width") is not None and abs(g["width"] - 0.2) < 1e-3 and len(g["items"]) > 3]
    res = dict(labels=0, failed=0, worst=0.0, worst_text="", skipped=0, unpaired=0, fails=[])
    for g in outlines:
        run, j = [], g["seqno"] - 1            # the text spans drawn directly before the outline: one label, sometimes split
        while j >= 0 and log[j][0] == "fill-text" and j in by_seq:
            run.extend(reversed(by_seq[j]))
            j -= 1
        if not run:
            res["unpaired"] += 1
            continue
        frame = _frame(run[-1])                # the label's first span sets the frame
        boxes = [_expected_box(s, frame) for s in run]
        if any(bx is None for bx in boxes):
            res["skipped"] += 1
            continue
        box = (min(bx[0] for bx in boxes), min(bx[1] for bx in boxes), max(bx[2] for bx in boxes), max(bx[3] for bx in boxes))
        r = _path_box(g, frame)
        dev = max(abs(r[k] - box[k]) for k in range(4))
        res["labels"] += 1
        text = " ".join("".join(chr(c[0]) for c in s["chars"]) for s in reversed(run))
        if dev > tol:
            res["failed"] += 1
            res["fails"].append((round(dev, 3), text))
        if dev > res["worst"]:
            res["worst"], res["worst_text"] = dev, text
    return res


if __name__ == "__main__":
    bad = False
    for p in sys.argv[1:]:
        r = check(p)
        bad |= r["failed"] > 0
        print(f"{p}: labels {r['labels']}, displaced {r['failed']}, worst {r['worst']:.3f} pt ({r['worst_text'][:40]!r}), "
              f"other fonts skipped {r['skipped']}, unpaired outlines {r['unpaired']}")
    sys.exit(1 if bad else 0)
