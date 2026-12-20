"""Add one panel under the last row of a finished page PDF, leaving the page above it as it is.

For a page whose page script is not at hand, or whose panels should not be drawn again: the new page is the old page with
GAP of white and the new panel below it. The old page is placed as it is (vectors and text), the new panel at its own size with
its left edge on the page's left edge, and the next panel letter is set at the new panel's top-left corner the way the page
compositors set theirs: Arial Bold 8 pt, baseline 2.05 mm under the panel's top. `check()` then compares the old page with the
upper part of the new one at 600 dpi, pixel by pixel, and the words of both.

    python append_panel.py <page.pdf> <new panel.pdf> <out.pdf> [gap in mm, default 3.5: the page compositors' row gap]

Needs PyMuPDF, numpy and fontTools (through replace_panel.py). Never overwrites.

Step of the figure replay (figures/README.md).
Extended Data Fig. 8: edits the page of the previous step in place (CW_BASE_PAGE) and writes the changed page.
"""
from __future__ import annotations

import collections
import sys
from pathlib import Path

import fitz
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from replace_panel import letters, put_letter      # noqa: E402

MM = 72 / 25.4
GAP_MM = 3.5            # between the rows of a page
BASELINE_MM = 2.05      # panel letter: baseline under the panel's top


def append(src: Path, panel_pdf: Path, dst: Path, gap_mm: float = GAP_MM) -> dict:
    if dst.exists():
        sys.exit(f"{dst} exists; this script does not overwrite")
    old = fitz.open(src)
    if len(old) != 1:
        sys.exit(f"{src.name}: {len(old)} pages")
    have = letters(old[0])
    letter = chr(ord(max(have)) + 1) if have else "a"
    panel = fitz.open(panel_pdf)
    w, h = old[0].rect.width, old[0].rect.height
    pw, ph = panel[0].rect.width, panel[0].rect.height
    if pw > w + 0.02 * MM:                                         # panels are written at 180.00 mm, pages at 180 mm to the pt's rounding
        sys.exit(f"the new panel is {pw / MM:.2f} mm wide, the page {w / MM:.2f} mm")
    pw = min(pw, w)
    top = h + gap_mm * MM
    doc = fitz.open()
    page = doc.new_page(width=w, height=top + ph)
    page.show_pdf_page(fitz.Rect(0, 0, w, h), old, 0)
    place = fitz.Rect(0, top, pw, top + ph)                         # at most 0.02 mm narrower than the panel's own width
    page.show_pdf_page(place, panel, 0)
    put_letter(page, (0, top + BASELINE_MM * MM), letter)
    dst.parent.mkdir(parents=True, exist_ok=True)
    doc.save(dst, garbage=3, deflate=True)
    return {"src": src.name, "dst": dst.name, "letter": letter, "letters_before": sorted(have), "page_mm_before": [w / MM, h / MM],
            "page_mm_after": [w / MM, (top + ph) / MM], "gap_mm": gap_mm, "panel": panel_pdf.name, "panel_mm": [pw / MM, ph / MM],
            "placed_pt": list(place), "placed_mm": [v / MM for v in place]}


def check(src: Path, dst: Path, record: dict, panel_pdf: Path, dpi: int = 600) -> dict:
    """Above the new panel: the same picture and the same words as the old page. Below: the new panel's words and its letter."""
    a, b = fitz.open(src)[0], fitz.open(dst)[0]
    pa, pb = a.get_pixmap(dpi=dpi, alpha=False), b.get_pixmap(dpi=dpi, alpha=False)
    A = np.frombuffer(pa.samples, np.uint8).reshape(pa.height, pa.width, 3).astype(np.int16)
    B = np.frombuffer(pb.samples, np.uint8).reshape(pb.height, pb.width, 3).astype(np.int16)
    if A.shape[1] != B.shape[1]:
        sys.exit(f"{dst.name}: page width changed")
    # whole pixels of the old page: its size is not a whole number of pixels, and the fractional last row and column are blended with
    # what lies beyond the page (nothing before, white now), so they are compared apart, by level
    rows, cols = int(np.floor(a.rect.height * dpi / 72)), int(np.floor(a.rect.width * dpi / 72))
    changed = int((np.abs(A[:rows, :cols] - B[:rows, :cols]).max(axis=2) > 0).sum())
    edge = int(max(np.abs(A[:rows, cols:] - B[:rows, cols:]).max(initial=0), np.abs(A[rows:] - B[rows:A.shape[0]]).max(initial=0)))
    gap = B[A.shape[0]:int(np.floor(record["placed_pt"][1] * dpi / 72))]
    cut = a.rect.height + 0.5 * record["gap_mm"] * MM

    def words(p, upper):
        return collections.Counter(w[4] for w in p.get_text("words") if ((w[1] + w[3]) / 2 < cut) == upper)

    want = collections.Counter(w[4] for w in fitz.open(panel_pdf)[0].get_text("words")) + collections.Counter([record["letter"]])
    spans = [s for bl in b.get_text("dict")["blocks"] for ln in bl.get("lines", []) for s in ln["spans"] if s["text"].strip()]
    out = {"page": dst.name, "pixels_changed_above_the_new_panel": changed, "levels_changed_on_the_fractional_edge": edge,
           "gap_not_white": int((gap < 255).sum()), "words_above_same": words(a, True) == words(b, True),
           "words_below_are_new_panel_and_letter": words(b, False) == want, "letters_after": sorted(letters(b)),
           "type_pt": [round(min(s["size"] for s in spans), 2), round(max(s["size"] for s in spans), 2)],
           "kB": [round(src.stat().st_size / 1024), round(dst.stat().st_size / 1024)]}
    print("  ", out)
    if changed or edge > 2 or out["gap_not_white"] or not out["words_above_same"] or not out["words_below_are_new_panel_and_letter"] \
            or out["letters_after"] != record["letters_before"] + [record["letter"]]:
        sys.exit(f"{dst.name}: the page changed above the new panel, or the new panel's words or letter are not as expected")
    return out


if __name__ == "__main__":
    if len(sys.argv) not in (4, 5):
        sys.exit(__doc__)
    src, panel_pdf, dst = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    rec = append(src, panel_pdf, dst, float(sys.argv[4]) if len(sys.argv) == 5 else GAP_MM)
    check(src, dst, rec, panel_pdf)
