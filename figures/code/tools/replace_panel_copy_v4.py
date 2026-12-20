"""Replace one panel on a finished page PDF by a new panel PDF, leaving the rest of the page as it is.

v2 of the copy: replace_panel_copy.py with one change, the panel letter's font resource is named per letter
(see the comment at insert_text); everything else is the copy as it was.
v3: v2 with replace_row() and check_row() added for panels of one row whose widths change: the boxes of the
named letters are cleared together, each new panel is put at the position given, and each letter is set again at its panel's new left
edge on its old baseline. replace() and check() are v2's.
v4: v3 with crop_panel(), a clean copy of one panel of the page (everything outside a given rectangle and the
panel's own letter removed, the page cropped to the rectangle) so that a panel can be moved unchanged, and replace_row(letter_dy_mm=)
to set the letters lower or higher by the same amount as the row. Everything else is v3's.

    python replace_panel_copy_v3.py --row <page.pdf> <out.pdf> <letter> <panel.pdf> <x mm> <y mm> [<letter> <panel.pdf> <x mm> <y mm>...]

For a page whose page script is not at hand: everything inside the panel's box is removed from the page (text, vector
graphics), the new panel is placed at the box's top-left corner at its own size, and the panel letter is set again where it
was. `check()` then compares the page before and after at 600 dpi outside the box and compares the words outside the box.

The box comes from the page itself: `letter_boxes()` reads the bold panel letters and gives each panel the region from its
letter to the next letter's column and row. The new panel has to fit inside the box; the script stops if it does not.

    python replace_panel.py <page.pdf> <panel letter> <new panel.pdf> <out.pdf>

Needs PyMuPDF, numpy and fontTools. Arial Bold is read from $ARIAL_BOLD, else from CW_FONT_DIR (default: the macOS system fonts). Never overwrites.

Part of the figure replay; see figures/README.md.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import fitz
import numpy as np
from fontTools import subset

ARIAL_BOLD = os.environ.get("ARIAL_BOLD", __import__("os").path.join(__import__("os").environ.get("CW_FONT_DIR", "/System/Library/Fonts/Supplemental"), "Arial Bold.ttf"))
LETTER_PT = 8.0
EDGE = 0.5          # pt kept clear of the neighbouring panels at the box's right and bottom edges


def letters(page: fitz.Page) -> dict[str, dict]:
    """Panel letters: single lower-case letters in bold at 8 pt. {letter: {origin, bbox}}."""
    out = {}
    for b in page.get_text("dict")["blocks"]:
        for ln in b.get("lines", []):
            for s in ln["spans"]:
                t = s["text"].strip()
                if "Bold" in s["font"] and abs(s["size"] - LETTER_PT) < 0.05 and len(t) == 1 and t.islower():
                    out[t] = {"origin": tuple(s["origin"]), "bbox": fitz.Rect(s["bbox"])}
    return out


def letter_boxes(page: fitz.Page) -> dict[str, fitz.Rect]:
    """Each panel's box in pt: from its letter's left edge and the top of its row to the next letter on the row (or the page's
    right edge) and to the next row's top (or the page's bottom). Rows are letters whose tops lie within 2 pt.
    """
    L = letters(page)
    tops = sorted({round(v["bbox"].y0 / 2) * 2 for v in L.values()})
    rows = {t: sorted((k for k, v in L.items() if round(v["bbox"].y0 / 2) * 2 == t), key=lambda k: L[k]["bbox"].x0) for t in tops}
    out = {}
    for i, t in enumerate(tops):
        y0 = 0.0 if i == 0 else min(L[k]["bbox"].y0 for k in rows[t])
        y1 = page.rect.height if i == len(tops) - 1 else min(L[k]["bbox"].y0 for k in rows[tops[i + 1]])
        for j, k in enumerate(rows[t]):
            x0 = L[k]["bbox"].x0
            x1 = page.rect.width if j == len(rows[t]) - 1 else L[rows[t][j + 1]]["bbox"].x0
            out[k] = fitz.Rect(x0, y0, x1, y1)
    return out


def crop_panel(src: Path, letter: str, keep_mm, dst: Path) -> dict:
    """v4: one panel of a finished page as its own one-page PDF, to move it unchanged. keep_mm = (x0, y0, x1, y1), inside the panel's box.
    Text, vector graphics and rasters touching the page outside keep_mm are removed, then the panel's own letter (text only, the page step
    sets it again); the page is cropped to keep_mm.
    """
    if dst.exists():
        sys.exit(f"{dst} exists; this script does not overwrite")
    doc = fitz.open(src)
    page = doc[0]
    k = 72 / 25.4
    keep = fitz.Rect(*[v * k for v in keep_mm])
    box = letter_boxes(page)[letter]
    if not box.contains(keep):
        sys.exit(f"keep {keep_mm} mm is not inside the box of {letter}, {[round(v / k, 3) for v in box]} mm")
    pr = page.rect
    for r in (fitz.Rect(pr.x0, pr.y0, pr.x1, keep.y0), fitz.Rect(pr.x0, keep.y1, pr.x1, pr.y1),
              fitz.Rect(pr.x0, keep.y0, keep.x0, keep.y1), fitz.Rect(keep.x1, keep.y0, pr.x1, keep.y1)):
        if r.width > 0 and r.height > 0:
            page.add_redact_annot(r, fill=False)
    page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_REMOVE, graphics=fitz.PDF_REDACT_LINE_ART_REMOVE_IF_TOUCHED, text=fitz.PDF_REDACT_TEXT_REMOVE)
    lb = letters(page)[letter]["bbox"]
    page.add_redact_annot(lb, fill=False)
    page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_NONE, graphics=fitz.PDF_REDACT_LINE_ART_NONE, text=fitz.PDF_REDACT_TEXT_REMOVE)
    if letter in letters(page):
        sys.exit(f"letter {letter} still on the cropped page")
    page.set_cropbox(keep)
    dst.parent.mkdir(parents=True, exist_ok=True)
    doc.save(dst, garbage=3, deflate=True)
    return {"src": src.name, "dst": dst.name, "letter": letter, "keep_mm": list(keep_mm), "box_mm": [round(v / k, 3) for v in box]}


def replace(src: Path, letter: str, panel_pdf: Path, dst: Path) -> dict:
    if dst.exists():
        sys.exit(f"{dst} exists; this script does not overwrite")
    doc = fitz.open(src)
    page = doc[0]
    boxes, L = letter_boxes(page), letters(page)
    if letter not in boxes:
        sys.exit(f"{src.name}: no panel letter {letter!r} (found {sorted(boxes)})")
    box = boxes[letter]
    inner = fitz.Rect(box.x0, box.y0, box.x1 - EDGE, box.y1 - EDGE)
    panel = fitz.open(panel_pdf)
    pw, ph = panel[0].rect.width, panel[0].rect.height
    if pw > inner.width + 1e-6 or ph > inner.height + 1e-6:
        sys.exit(f"the new panel is {pw / 72 * 25.4:.1f} x {ph / 72 * 25.4:.1f} mm, the box of panel {letter} "
                 f"{inner.width / 72 * 25.4:.1f} x {inner.height / 72 * 25.4:.1f} mm")
    origin = L[letter]["origin"]

    page.add_redact_annot(inner, fill=False)
    page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_NONE, graphics=fitz.PDF_REDACT_LINE_ART_REMOVE_IF_COVERED, text=fitz.PDF_REDACT_TEXT_REMOVE)
    left_words = [w[4] for w in page.get_text("words", clip=inner)]
    left_marks = [d for d in page.get_drawings()
                  if fitz.Rect(d["rect"]).intersects(inner) and not fitz.Rect(d["rect"]).contains(inner)
                  and not (d["type"] == "f" and d.get("fill") and min(d["fill"]) > 0.99)]
    if left_words or left_marks:
        sys.exit(f"{src.name}: {len(left_words)} words and {len(left_marks)} marks are still in the box of panel {letter} after clearing it")

    place = fitz.Rect(inner.x0, inner.y0, inner.x0 + pw, inner.y0 + ph)
    page.show_pdf_page(place, panel, 0)
    # The letter is set from a font file that holds only this glyph. The document's fonts are not subset again: PyMuPDF's
    # subset_fonts() rewrites the page's existing subsets too (panel letters and italic labels of other panels went missing), and
    # MuPDF 1.28 crashes on a page that carries a placed panel's fonts.
    with tempfile.TemporaryDirectory() as tmp:
        one = Path(tmp) / "letter.ttf"
        opt = subset.Options(); opt.notdef_outline = True; opt.name_IDs = ["*"]
        font = subset.load_font(ARIAL_BOLD, opt)
        sub = subset.Subsetter(opt); sub.populate(text=letter); sub.subset(font)
        subset.save_font(font, str(one), opt)
        page.insert_text(origin, letter, fontsize=LETTER_PT, fontname=f"ArialBoldLetter{letter}", fontfile=str(one), color=(0, 0, 0))
    dst.parent.mkdir(parents=True, exist_ok=True)
    doc.save(dst, garbage=3, deflate=True)
    return {"src": src.name, "dst": dst.name, "letter": letter, "box_pt": list(box), "cleared_pt": list(inner), "placed_pt": list(place),
            "panel": panel_pdf.name, "panel_mm": [pw / 72 * 25.4, ph / 72 * 25.4]}


def check(src: Path, dst: Path, record: dict, panel_pdf: Path, dpi: int = 600) -> dict:
    """Outside the box: the same picture and the same words. Inside: the new panel's words, and the panel letter."""
    a, b = fitz.open(src)[0], fitz.open(dst)[0]
    if abs(a.rect.width - b.rect.width) > 1e-3 or abs(a.rect.height - b.rect.height) > 1e-3:
        sys.exit(f"{dst.name}: page size changed")
    pa, pb = a.get_pixmap(dpi=dpi, alpha=False), b.get_pixmap(dpi=dpi, alpha=False)
    A = np.frombuffer(pa.samples, np.uint8).reshape(pa.height, pa.width, 3).astype(np.int16)
    B = np.frombuffer(pb.samples, np.uint8).reshape(pb.height, pb.width, 3).astype(np.int16)
    diff = np.abs(A - B).max(axis=2)
    k = dpi / 72
    x0, y0, x1, y1 = record["box_pt"]
    mask = np.zeros(diff.shape, bool)
    mask[max(0, int(y0 * k)):int(np.ceil(y1 * k)), max(0, int(x0 * k)):int(np.ceil(x1 * k))] = True
    outside = int((diff[~mask] > 0).sum())
    box = fitz.Rect(record["box_pt"])

    def centre_in_box(w):                                # by the word's centre: a neighbouring panel's letter touches the box's edge, and
        return box.contains(fitz.Point((w[0] + w[2]) / 2, (w[1] + w[3]) / 2))   # which side of it a rewritten page puts the letter is rounding

    def words_outside(p):
        return sorted(w[4] for w in p.get_text("words") if not centre_in_box(w))

    inside = sorted(w[4] for w in b.get_text("words") if centre_in_box(w))
    want = sorted([w[4] for w in fitz.open(panel_pdf)[0].get_text("words")] + [record["letter"]])
    out = {"page": dst.name, "pixels_changed_outside_box": outside, "words_outside_same": words_outside(a) == words_outside(b),
           "words_in_box_are_new_panel_and_letter": inside == want, "kB": [round(src.stat().st_size / 1024), round(dst.stat().st_size / 1024)]}
    print("  ", out)
    if outside or not out["words_outside_same"] or not out["words_in_box_are_new_panel_and_letter"]:
        sys.exit(f"{dst.name}: the page changed outside panel {record['letter']}, or the panel's words are not the new panel's")
    return out


def _set_letter(page: fitz.Page, letter: str, origin) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        one = Path(tmp) / "letter.ttf"
        opt = subset.Options(); opt.notdef_outline = True; opt.name_IDs = ["*"]
        font = subset.load_font(ARIAL_BOLD, opt)
        sub = subset.Subsetter(opt); sub.populate(text=letter); sub.subset(font)
        subset.save_font(font, str(one), opt)
        page.insert_text(origin, letter, fontsize=LETTER_PT, fontname=f"ArialBoldLetter{letter}", fontfile=str(one), color=(0, 0, 0))


def replace_row(src: Path, items: list, dst: Path, letter_dy_mm: float = 0.0) -> dict:
    """items: [(letter, panel.pdf, x_mm, y_mm),...] in left-to-right order, the letters' boxes side by side on one row. Clears the union of
    their boxes, puts each panel with its top-left corner at (x_mm, y_mm) from the page's top-left, and sets each letter at (x_mm, its old
    baseline). Each panel must lie inside the cleared region and end before the next panel's x (by EDGE).
    """
    if dst.exists():
        sys.exit(f"{dst} exists; this script does not overwrite")
    doc = fitz.open(src)
    page = doc[0]
    boxes, L = letter_boxes(page), letters(page)
    ks = [it[0] for it in items]
    if any(k not in boxes for k in ks):
        sys.exit(f"{src.name}: letters {ks}, found {sorted(boxes)}")
    bx = [boxes[k] for k in ks]
    if any(abs(a.y0 - b.y0) > 1e-6 or abs(a.y1 - b.y1) > 1e-6 or abs(a.x1 - b.x0) > 1e-6 for a, b in zip(bx, bx[1:])):
        sys.exit(f"{src.name}: the boxes of {ks} are not side by side on one row")
    region = fitz.Rect(bx[0].x0, bx[0].y0, bx[-1].x1, bx[0].y1)
    inner = fitz.Rect(region.x0, region.y0, region.x1 - EDGE, region.y1 - EDGE)
    k_pt = 72 / 25.4
    places, panels = [], []
    for i, (k, pdf, x_mm, y_mm) in enumerate(items):
        pan = fitz.open(pdf); pw, ph = pan[0].rect.width, pan[0].rect.height
        r = fitz.Rect(x_mm * k_pt, y_mm * k_pt, x_mm * k_pt + pw, y_mm * k_pt + ph)
        right = items[i + 1][2] * k_pt - EDGE if i + 1 < len(items) else inner.x1
        if r.x0 < inner.x0 - 1e-6 or r.y0 < inner.y0 - 1e-6 or r.x1 > right + 1e-6 or r.y1 > inner.y1 + 1e-6:
            sys.exit(f"panel {k} at {[round(v / k_pt, 3) for v in r]} mm is not inside its new box (right edge {right / k_pt:.3f} mm)")
        places.append(r); panels.append(pan)
    page.add_redact_annot(inner, fill=False)
    page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_NONE, graphics=fitz.PDF_REDACT_LINE_ART_REMOVE_IF_COVERED, text=fitz.PDF_REDACT_TEXT_REMOVE)
    left_words = [w[4] for w in page.get_text("words", clip=inner)]
    left_marks = [d for d in page.get_drawings()
                  if fitz.Rect(d["rect"]).intersects(inner) and not fitz.Rect(d["rect"]).contains(inner)
                  and not (d["type"] == "f" and d.get("fill") and min(d["fill"]) > 0.99)]
    if left_words or left_marks:
        sys.exit(f"{src.name}: {len(left_words)} words and {len(left_marks)} marks are still in the region of {ks} after clearing it")
    for r, pan in zip(places, panels):
        page.show_pdf_page(r, pan, 0)
    origins = {}
    for (k, _pdf, x_mm, _y), r in zip(items, places):
        origins[k] = (x_mm * k_pt, L[k]["origin"][1] + letter_dy_mm * k_pt)       # v4: the row's shift
        _set_letter(page, k, origins[k])
    dst.parent.mkdir(parents=True, exist_ok=True)
    doc.save(dst, garbage=3, deflate=True)
    return {"src": src.name, "dst": dst.name, "letters": ks, "region_pt": list(region), "cleared_pt": list(inner),
            "placed_pt": {k: list(r) for k, r in zip(ks, places)}, "letter_origin_pt": origins,
            "old_boxes_pt": {k: list(boxes[k]) for k in ks}, "panels": [str(it[1]) for it in items]}


def check_row(src: Path, dst: Path, record: dict, dpi: int = 600) -> dict:
    """Outside the cleared region: the same picture and the same words. Inside: the new panels' words and the letters."""
    a, b = fitz.open(src)[0], fitz.open(dst)[0]
    if abs(a.rect.width - b.rect.width) > 1e-3 or abs(a.rect.height - b.rect.height) > 1e-3:
        sys.exit(f"{dst.name}: page size changed")
    pa, pb = a.get_pixmap(dpi=dpi, alpha=False), b.get_pixmap(dpi=dpi, alpha=False)
    A = np.frombuffer(pa.samples, np.uint8).reshape(pa.height, pa.width, 3).astype(np.int16)
    B = np.frombuffer(pb.samples, np.uint8).reshape(pb.height, pb.width, 3).astype(np.int16)
    diff = np.abs(A - B).max(axis=2)
    k = dpi / 72
    x0, y0, x1, y1 = record["region_pt"]
    mask = np.zeros(diff.shape, bool)
    mask[max(0, int(y0 * k)):int(np.ceil(y1 * k)), max(0, int(x0 * k)):int(np.ceil(x1 * k))] = True
    outside = int((diff[~mask] > 0).sum())
    region = fitz.Rect(record["region_pt"])

    def centre_in(w):
        return region.contains(fitz.Point((w[0] + w[2]) / 2, (w[1] + w[3]) / 2))

    def words_outside(p):
        return sorted(w[4] for w in p.get_text("words") if not centre_in(w))

    inside = sorted(w[4] for w in b.get_text("words") if centre_in(w))
    want = sorted([w[4] for pdf in record["panels"] for w in fitz.open(pdf)[0].get_text("words")] + list(record["letters"]))
    out = {"page": dst.name, "pixels_changed_outside_region": outside, "words_outside_same": words_outside(a) == words_outside(b),
           "words_in_region_are_new_panels_and_letters": inside == want,
           "kB": [round(src.stat().st_size / 1024), round(dst.stat().st_size / 1024)]}
    print("  ", out)
    if outside or not out["words_outside_same"] or not out["words_in_region_are_new_panels_and_letters"]:
        sys.exit(f"{dst.name}: the page changed outside the region of {record['letters']}, or its words are not the new panels'")
    return out


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--row":
        a_ = sys.argv[2:]
        if len(a_) < 6 or (len(a_) - 2) % 4:
            sys.exit(__doc__)
        its = [(a_[i], Path(a_[i + 1]), float(a_[i + 2]), float(a_[i + 3])) for i in range(2, len(a_), 4)]
        rec_ = replace_row(Path(a_[0]), its, Path(a_[1]))
        check_row(Path(a_[0]), Path(a_[1]), rec_)
        sys.exit(0)
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    src, letter, panel_pdf, dst = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])
    rec = replace(src, letter, panel_pdf, dst)
    check(src, dst, rec, panel_pdf)
