"""Group names in row labels: bold, with a thin light-grey rule between groups.

A panel that lists rows in groups prints each group's name either on a row of its own above the group (Fig. 4a:
"Snapshot baselines", "References") or in a column to the left of the group (Fig. 6f). Set in the same face as the row
labels, a group name reads as one more row. The style is: the group name in Arial Bold at the label size, and a
0.4 pt light-grey rule in the white space between that group and the rows above it, across the labels and the plot
columns.

This module applies the style to a finished page PDF, so that nothing else on the page changes: the group name's text
and the outline path that gives it its weight are removed, the same words are set in bold at the same left edge and
baseline with the 0.2 pt weight every label has (common/text_weight.py), and the rule is drawn. `check()` compares the
page before and after at 600 dpi outside the changed boxes and compares the words.

    from group_names import restyle, check        # see group_names_pages.py for the pages of the manuscript

Needs PyMuPDF and numpy. Arial Bold is read from $ARIAL_BOLD, else from CW_FONT_DIR (default: the macOS system fonts).

Part of the figure replay; see figures/README.md.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import fitz
import numpy as np

ARIAL_BOLD = os.environ.get("ARIAL_BOLD", __import__("os").path.join(__import__("os").environ.get("CW_FONT_DIR", "/System/Library/Fonts/Supplemental"), "Arial Bold.ttf"))
if not Path(ARIAL_BOLD).exists():
    sys.exit(f"Arial Bold not found at {ARIAL_BOLD}; set $ARIAL_BOLD")
BOLD = fitz.Font(fontfile=ARIAL_BOLD)
TEXT_WEIGHT = 0.2                    # pt, the suite's text weight
RULE_GREY = (0.769, 0.761, 0.765)    # the panels' light grey (zero lines)
RULE_W = 0.4                         # pt
MIN_BAND = 3 * RULE_W                # the white band a rule needs
AXIS_GAP = 1.5                       # pt between a rule's end and a vertical axis
CAP, DESC = 0.716, 0.21              # Arial cap height and descender, in em
LINE = 1.22                          # line pitch of a wrapped group name, in em (the pages' own two-line names)
PAD = 0.45                           # pt around the old text when it is removed


def label_lines(page: fitz.Page, clip: fitz.Rect) -> list[dict]:
    """Text lines inside clip: text, left and right edge, baseline, size, font, and the box of the ink."""
    out = []
    for b in page.get_text("rawdict", clip=clip)["blocks"]:
        for ln in b.get("lines", []):
            chars = [c for s in ln["spans"] for c in s["chars"]]
            if not chars or not "".join(c["c"] for c in chars).strip():
                continue
            size = ln["spans"][0]["size"]
            x0, x1, y = chars[0]["origin"][0], max(c["bbox"][2] for c in chars), chars[0]["origin"][1]
            out.append({"text": "".join(c["c"] for c in chars).strip(), "x0": x0, "x1": x1, "y": y, "size": size,
                        "font": ln["spans"][0]["font"], "bbox": fitz.Rect(ln["bbox"]),
                        "ink": fitz.Rect(x0, y - CAP * size, x1, y + DESC * size)})
    return sorted(out, key=lambda l: (l["y"], l["x0"]))


def plot_columns(page: fitz.Page, panel: fitz.Rect) -> list[dict]:
    """The panel's plot columns from its x axes: the black horizontal lines at the lowest height, each with the
    vertical axis at its left end if the panel draws one.
    """
    lines = [(fitz.Rect(d["rect"]), d) for d in page.get_drawings()
             if d["type"] == "s" and len(d["items"]) == 1 and d.get("color") and max(d["color"]) < 0.1 and panel.contains(fitz.Rect(d["rect"]))]
    horiz = [r for r, _ in lines if r.height < 0.01 and r.width > 40]
    vert = [r for r, _ in lines if r.width < 0.01 and r.height > 40]
    if not horiz:
        sys.exit("no x axis found in the panel")
    base = max(r.y0 for r in horiz)
    cols = []
    for r in sorted((r for r in horiz if abs(r.y0 - base) < 0.05), key=lambda r: r.x0):
        cols.append({"x0": r.x0, "x1": r.x1, "axis": any(abs(v.x0 - r.x0) < 0.5 for v in vert)})
    return cols


def rule_segments(x_start: float, cols: list[dict]) -> list[tuple[float, float]]:
    segs = []
    for i, c in enumerate(cols):
        a = x_start if i == 0 else c["x0"]
        if c["axis"]:
            if i == 0:
                segs.append((a, c["x0"] - AXIS_GAP))
            a = c["x0"] + AXIS_GAP
        segs.append((a, c["x1"]))
    return segs


def free_bands(page: fitz.Page, panel: fitz.Rect, x0: float, x1: float) -> list[tuple[float, float]]:
    """White horizontal bands of the panel between x0 and x1: the heights that no text and no drawing occupies. Tall
    thin vertical lines (axes, zero and reference lines) and white fills do not count as occupied.
    """
    spans = [(l["ink"].y0, l["ink"].y1) for l in label_lines(page, panel) if l["ink"].x1 > x0 and l["ink"].x0 < x1]
    for d in page.get_drawings():
        r = fitz.Rect(d["rect"])
        if not r.intersects(panel) or r.x1 < x0 or r.x0 > x1:
            continue
        if d["type"] == "f" and d.get("fill") and min(d["fill"]) > 0.99:
            continue
        if r.width < 1.5 and r.height > 15:
            continue
        if not panel.contains(r) and r.get_area() > 0.5 * panel.get_area():
            continue
        w = (d.get("width") or 0) / 2 if d["type"] != "f" else 0
        spans.append((r.y0 - w, r.y1 + w))
    spans.sort()
    bands, top = [], panel.y0
    for a, b in spans:
        if a > top:
            bands.append((top, a))
        top = max(top, b)
    if top < panel.y1:
        bands.append((top, panel.y1))
    return bands


def restyle(src: Path, dst: Path, panels: list[dict]) -> dict:
    """panels: [{"panel": (x0, y0, x1, y1) in pt, "groups": [{"old": [the name's lines as printed], "new": [lines to
    print] (default: the same), "rule": None, "above_name" or "group_gap"}]}].

    "above_name": the rule goes in the nearest white band above the name (a name on its own row, or a name level with
    its group's first row). "group_gap": the nearest white band above the name's middle that is at least twice as high
    as the panel's usual band between rows (a name centred on its group).
    """
    if dst.exists():
        sys.exit(f"{dst} exists; this script does not overwrite")
    doc = fitz.open(src)
    page = doc[0]
    plans = []
    for p in panels:
        panel = fitz.Rect(p["panel"])
        cols = plot_columns(page, panel)
        lines = label_lines(page, panel)
        for g in p["groups"]:
            old = []
            for t in g["old"]:
                hits = [l for l in lines if l["text"] == t and l["x0"] < cols[0]["x0"] and l not in old]
                if len(hits) != 1:
                    sys.exit(f"{src.name}: {t!r} starts {len(hits)} times in the panel's label column, expected once")
                if "Bold" in hits[0]["font"]:
                    sys.exit(f"{src.name}: {t!r} is already bold; this page has been restyled")
                old.append(hits[0])
            new = g.get("new") or g["old"]
            size, x0 = old[0]["size"], old[0]["x0"]
            pitch = (old[1]["y"] - old[0]["y"]) if len(old) > 1 else LINE * size
            ys = [old[0]["y"] + i * pitch for i in range(len(new))]
            widths = [BOLD.text_length(t, size) for t in new]
            others = [l for l in lines if l not in old]
            for t, y, w in zip(new, ys, widths):
                box = fitz.Rect(x0, y - CAP * size, x0 + w, y + DESC * size)
                for o in others:
                    if box.intersects(o["ink"] + (-1.5, 0, 1.5, 0)):
                        sys.exit(f"{src.name}: {t!r} in bold ({w:.1f} pt wide) would come within 1.5 pt of {o['text']!r}; wrap the name")
                for d in page.get_drawings():                         # and of every mark and axis of the panel
                    r = fitz.Rect(d["rect"])
                    if (d["type"] == "f" and d.get("fill") and min(d["fill"]) > 0.99) or r.get_area() > 0.5 * panel.get_area():
                        continue
                    if any((o["bbox"] + (-PAD, -PAD, PAD, PAD)).contains(r) for o in old):       # the old name's own outline, removed below
                        continue
                    half = (d.get("width") or 0) / 2 if d["type"] != "f" else 0
                    if box.intersects(r + (-half - 1.0, -half, half + 1.0, half)):
                        sys.exit(f"{src.name}: {t!r} in bold ({w:.1f} pt wide, to x = {x0 + w:.1f}) would come within 1 pt of a line or "
                                 f"mark at x = {r.x0:.1f}; the label column is too narrow")
            rule = None
            if g.get("rule"):
                segs = rule_segments(x0, cols)
                bands = free_bands(page, panel, segs[0][0], segs[-1][1])
                top = old[0]["y"] - CAP * size
                if g["rule"] == "above_name":
                    cand = [b for b in bands if b[1] <= top + 0.01 and b[1] - b[0] >= MIN_BAND]
                elif g["rule"] == "group_gap":
                    usual = float(np.median([b[1] - b[0] for b in bands[1:-1]]))
                    mid = (top + ys[-1] + DESC * size) / 2
                    cand = [b for b in bands if b[1] <= mid and b[1] - b[0] >= max(MIN_BAND, 2 * usual)]
                else:
                    sys.exit(f"rule: {g['rule']!r}")
                if not cand:
                    sys.exit(f"{src.name}: no white band of {MIN_BAND:.1f} pt for a rule above {g['old'][0]!r}")
                lo, hi = cand[-1]
                rule = {"y": (lo + hi) / 2, "band": [lo, hi], "segments": segs}
            plans.append((g, old, new, size, x0, ys, widths, rule))

    for _, old, *_ in plans:
        for o in old:
            page.add_redact_annot(o["bbox"] + (-PAD, -PAD, PAD, PAD), fill=False)
    page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_NONE, graphics=fitz.PDF_REDACT_LINE_ART_REMOVE_IF_COVERED, text=fitz.PDF_REDACT_TEXT_REMOVE)

    n_before = len(page.get_contents())
    done = []
    for g, old, new, size, x0, ys, widths, rule in plans:
        for t, y in zip(new, ys):
            page.insert_text((x0, y), t, fontsize=size, fontname="ArialBold", fontfile=ARIAL_BOLD, color=(0, 0, 0), fill=(0, 0, 0),
                             render_mode=2, border_width=TEXT_WEIGHT / size)
        boxes = [list(o["bbox"] + (-1, -1, 1, 1)) for o in old]
        boxes += [[x0 - 1, y - CAP * size - 1, x0 + w + 1, y + DESC * size + 1] for y, w in zip(ys, widths)]
        if rule:
            for a, b in rule["segments"]:
                page.draw_line((a, rule["y"]), (b, rule["y"]), color=RULE_GREY, width=RULE_W)
                boxes.append([a - 1, rule["y"] - 1, b + 1, rule["y"] + 1])
        done.append({"old": g["old"], "new": new, "size": size, "x0": x0, "baselines": ys, "rule": rule, "boxes": boxes})

    for xref in page.get_contents()[n_before:]:                      # round joins on the stroked text, as in the suite's export
        s = doc.xref_stream(xref)
        if b" Tr" in s:
            doc.update_stream(xref, s.replace(b"2 Tr", b"1 j 2 Tr"))
    doc.subset_fonts(fallback=True)
    # The text layer: the generated ToUnicode map names the last code point that shares a glyph (U+00A0 for the space,
    # U+00AD for the hyphen), so it is replaced by a map of exactly the characters written here.
    used = sorted({ch for _, _, new, *_ in plans for t in new for ch in t})
    pairs = "".join(f"<{BOLD.has_glyph(ord(ch)):04X}> <{ord(ch):04X}>\n" for ch in used)
    cmap = ("/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n"
            "/CIDSystemInfo <</Registry(Adobe)/Ordering(UCS)/Supplement 0>> def\n/CMapName /Adobe-Identity-UCS def\n/CMapType 2 def\n"
            "1 begincodespacerange\n<0000> <FFFF>\nendcodespacerange\n"
            f"{len(used)} beginbfchar\n{pairs}endbfchar\nendcmap\nCMapName currentdict /CMap defineresource pop\nend\nend\n")
    for xref in range(1, doc.xref_length()):
        if doc.xref_get_key(xref, "BaseFont")[1].endswith("Arial Bold") and doc.xref_get_key(xref, "ToUnicode")[0] == "xref":
            doc.update_stream(int(doc.xref_get_key(xref, "ToUnicode")[1].split()[0]), cmap.encode())
    dst.parent.mkdir(parents=True, exist_ok=True)
    doc.save(dst, garbage=3, deflate=True)
    return {"src": src.name, "dst": dst.name, "groups": done}


def check(src: Path, dst: Path, record: dict, dpi: int = 600) -> dict:
    """Outside the changed boxes the two pages are the same picture; every other word is the same; the bold text at the
    label size is exactly the group names.
    """
    a, b = fitz.open(src)[0], fitz.open(dst)[0]
    if abs(a.rect.width - b.rect.width) > 1e-3 or abs(a.rect.height - b.rect.height) > 1e-3:
        sys.exit(f"{dst.name}: page size changed")
    pa, pb = a.get_pixmap(dpi=dpi, alpha=False), b.get_pixmap(dpi=dpi, alpha=False)
    A = np.frombuffer(pa.samples, np.uint8).reshape(pa.height, pa.width, 3).astype(np.int16)
    B = np.frombuffer(pb.samples, np.uint8).reshape(pb.height, pb.width, 3).astype(np.int16)
    diff = np.abs(A - B).max(axis=2)
    k = dpi / 72
    mask = np.zeros(diff.shape, bool)
    for g in record["groups"]:
        for x0, y0, x1, y1 in g["boxes"]:
            mask[max(0, int(y0 * k)):int(np.ceil(y1 * k)), max(0, int(x0 * k)):int(np.ceil(x1 * k))] = True
    outside = int((diff[~mask] > 0).sum())
    old_words = sorted(w for g in record["groups"] for t in g["old"] for w in t.split())
    new_words = sorted(w for g in record["groups"] for t in g["new"] for w in t.split())
    rest_a, rest_b = sorted(w[4] for w in a.get_text("words")), sorted(w[4] for w in b.get_text("words"))
    for w in old_words:
        rest_a.remove(w)
    for w in new_words:
        rest_b.remove(w)
    size = record["groups"][0]["size"]
    bold = sorted(w for bl in b.get_text("dict")["blocks"] for ln in bl.get("lines", []) for s in ln["spans"]
                  if "Bold" in s["font"] and abs(s["size"] - size) < 0.01 for w in s["text"].split())
    was_bold = sorted(w for bl in a.get_text("dict")["blocks"] for ln in bl.get("lines", []) for s in ln["spans"]
                      if "Bold" in s["font"] and abs(s["size"] - size) < 0.01 for w in s["text"].split())
    for w in was_bold:
        bold.remove(w)
    out = {"page": dst.name, "pixels_changed_outside_boxes": outside, "other_words_same": rest_a == rest_b,
           "new_bold_words_are_group_names": bold == new_words, "rules": sum(1 for g in record["groups"] if g["rule"]),
           "kB": [round(src.stat().st_size / 1024), round(dst.stat().st_size / 1024)]}
    print("  ", out)
    if outside or rest_a != rest_b or bold != new_words:
        sys.exit(f"{dst.name}: the page changed outside the group names")
    return out
