"""Bands of a one-page PDF: keep a horizontal band of the page and place it lower, so a table page can gain a row.

A page that gains a row is not redrawn. What is above the row stays where it is and what is below moves down. Each part is
the page itself with the rest taken out (PyMuPDF redaction, nothing painted over), so the kept text stays text in the page's
own fonts and no text is left hidden under a clip. New pieces (a typeset row, a typeset note) are placed as vector pages of
another PDF.

    lines(page)                        the text lines of the page, top to bottom
    chars(page, y0, y1)                its characters with their places; same_place(a, b) compares two such lists
    rules(page), rule_rects(page)      the y of its horizontal rules; their rectangles
    cut_between(page, upper, lower)    a y in the white between two lines (or a rule and a line) that touches neither
    band(pdf, y0, y1)                  a one-page document: the page with everything outside y0..y1 removed
    put_band(page, band, dy)           place it dy lower on a new page
    put_piece(page, doc, pno, clip, at)   place a clip of a page of another PDF with its top-left corner at a point
    raster(page, zoom)                 the page's pixels
    shift_zoom(dy, dpi)                a zoom near dpi at which dy is a whole number of pixels (for comparing moved bands)

All y and x are points from the top-left corner of the visible page (its crop box).

Part of the figure replay; see figures/README.md.
"""
from __future__ import annotations

import fitz
import numpy as np


def lines(page) -> list[dict]:
    """Text lines by baseline: y (baseline), top, bottom, x0, x1, text, spans [(x0, x1, text, font)]."""
    spans = sorted((s for b in page.get_text("dict")["blocks"] for ln in b.get("lines", []) for s in ln["spans"] if s["text"].strip()), key=lambda s: s["origin"][1])
    groups: list[list] = []
    for s in spans:
        if groups and s["origin"][1] - groups[-1][0]["origin"][1] < 0.05:
            groups[-1].append(s)
        else:
            groups.append([s])
    out = []
    for ss in groups:
        ss.sort(key=lambda s: s["origin"][0])
        out.append({"y": ss[0]["origin"][1], "top": min(s["bbox"][1] for s in ss), "bottom": max(s["bbox"][3] for s in ss), "x0": ss[0]["origin"][0],
                    "x1": max(s["bbox"][2] for s in ss), "text": " ".join(" ".join(s["text"] for s in ss).split()),
                    "spans": [(s["origin"][0], s["bbox"][2], " ".join(s["text"].split()), s["font"].split("+")[-1]) for s in ss]})
    return out


def chars(page, y0: float = float("-inf"), y1: float = float("inf")) -> list[tuple]:
    """The characters whose baseline lies in y0..y1, in reading order: (character, x, y) of each one's origin."""
    cs = sorted(((c["c"], c["origin"][0], c["origin"][1]) for b in page.get_text("rawdict")["blocks"] for ln in b.get("lines", []) for s in ln["spans"] for c in s["chars"]
                 if c["c"].strip() and y0 <= c["origin"][1] < y1), key=lambda c: c[2])
    groups: list[list] = []
    for c in cs:
        if groups and c[2] - groups[-1][0][2] < 0.05:
            groups[-1].append(c)
        else:
            groups.append([c])
    return [c for g in groups for c in sorted(g, key=lambda c: c[1])]


def same_place(a: list[tuple], b: list[tuple]) -> tuple[bool, float]:
    """Whether two lists from chars() hold the same characters in order, and the largest distance (x or y) between a character of b
    and its place in a after the shift that puts b's first character on a's.
    """
    if not a or [c[0] for c in a] != [c[0] for c in b]:
        return False, float("inf")
    dx, dy = b[0][1] - a[0][1], b[0][2] - a[0][2]
    return True, max(max(abs(q[1] - p[1] - dx), abs(q[2] - p[2] - dy)) for p, q in zip(a, b))


def rule_rects(page) -> list:
    return sorted((d["rect"] for d in page.get_drawings() if d["rect"].height < 0.5 and d["rect"].width > 10), key=lambda r: r.y0)


def rules(page) -> list[float]:
    return [r.y0 for r in rule_rects(page)]


def cut_between(page, upper: float, lower: float) -> float:
    """The middle of upper..lower (the bottom of what is above, the top of what is below); stops unless it lies in white."""
    y = (upper + lower) / 2
    if not lower > upper:
        raise SystemExit(f"no white between {upper:.2f} and {lower:.2f}")
    touched = [ln["text"][:30] for ln in lines(page) if ln["top"] < y < ln["bottom"]] + [f"rule {r:.2f}" for r in rules(page) if abs(r - y) < 0.3]
    if touched:
        raise SystemExit(f"a cut at {y:.2f} touches {touched}")
    return y


def band(pdf, y0: float, y1: float):
    """The page of `pdf` with everything above y0 and below y1 removed."""
    doc = fitz.open(pdf)
    page = doc[0]
    r = page.rect
    for a, b in ((r.y0, y0), (y1, r.y1)):
        if b - a > 1e-6:
            page.add_redact_annot(fitz.Rect(r.x0, a, r.x1, b), fill=False)
    page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_NONE, graphics=fitz.PDF_REDACT_LINE_ART_REMOVE_IF_TOUCHED, text=fitz.PDF_REDACT_TEXT_REMOVE)
    return doc


def put_band(page, band_doc, dy: float = 0.0) -> None:
    r = band_doc[0].rect
    page.show_pdf_page(fitz.Rect(0, dy, r.width, r.height + dy), band_doc, 0)


def put_piece(page, doc, pno: int, clip, at) -> None:
    clip = fitz.Rect(clip)
    page.show_pdf_page(fitz.Rect(at[0], at[1], at[0] + clip.width, at[1] + clip.height), doc, pno, clip=clip)


def raster(page, zoom: float) -> np.ndarray:
    pm = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
    return np.frombuffer(pm.samples, np.uint8).reshape(pm.height, pm.width, 3).astype(np.int16)


def shift_zoom(dy: float, dpi: float = 600) -> tuple[float, int]:
    """(zoom, pixels): the zoom nearest dpi/72 at which a shift of dy points is a whole number of pixels."""
    n = round(dy * dpi / 72)
    return n / dy, n
