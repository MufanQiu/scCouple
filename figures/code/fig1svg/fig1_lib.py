"""Reading the Illustrator SVG of Fig. 1 (class styles, element boxes) and measuring text with HarfBuzz.

The Arial font files are read from CW_FONT_DIR (default: the folder macOS keeps them in).

Part of the figure replay; see figures/README.md.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import svgelements as se
import uharfbuzz as hb

SVG = "{http://www.w3.org/2000/svg}"
XML_SPACE = "{http://www.w3.org/XML/1998/namespace}space"
FONT_DIR = Path(os.environ.get("CW_FONT_DIR", "/System/Library/Fonts/Supplemental"))
FONT_FILES = {"ArialMT": "Arial.ttf", "Arial-BoldMT": "Arial Bold.ttf", "Arial-ItalicMT": "Arial Italic.ttf",
              "Arial-BoldItalicMT": "Arial Bold Italic.ttf", "ArialNarrow": "Arial Narrow.ttf",
              "ArialNarrow-Italic": "Arial Narrow Italic.ttf", "ArialUnicodeMS": "Arial Unicode.ttf"}


def css_classes(root) -> dict[str, dict[str, str]]:
    """{class: {property: value}} of the style sheet."""
    rules: dict[str, dict[str, str]] = {}
    for sel, body in re.findall(r"([^{}]+)\{([^{}]*)\}", root.find(f".//{SVG}style").text):
        props = dict((k.strip(), v.strip()) for k, v in (p.split(":", 1) for p in body.split(";") if ":" in p))
        for c in sel.split(","):
            c = c.strip()
            if c.startswith("."):
                rules.setdefault(c[1:], {}).update(props)
    return rules


def boxes(path: Path) -> dict[str, tuple[float, float, float, float]]:
    """Boxes (viewBox units) of the shapes and groups that have an id; a group without one is keyed "group:<n>" in document
    order. Text is left out: its box comes from tbox() and the measured width.
    """
    out, n = {}, 0
    for e in se.SVG.parse(str(path), reify=True).elements():
        if isinstance(e, (se.SVGText, se.SVG)) or not hasattr(e, "values"):
            continue
        i = e.values.get("id")
        if not i and isinstance(e, se.Group):
            i, n = f"group:{n}", n + 1
        if i:
            try:
                b = e.bbox()
            except Exception:
                b = None
            if b is not None:
                out[i] = tuple(float(v) for v in b)
    return out


_FONT: dict[str, tuple] = {}


def width(text: str, ps: str, size: float) -> float:
    """Advance width of a string set in the font with this PostScript name at this size, kerning on."""
    if not text:
        return 0.0
    if ps not in _FONT:
        face = hb.Face(hb.Blob.from_file_path(str(FONT_DIR / FONT_FILES[ps])))
        _FONT[ps] = (hb.Font(face), face.upem)
    font, upem = _FONT[ps]
    buf = hb.Buffer()
    buf.add_str(text)
    buf.guess_segment_properties()
    hb.shape(font, buf, {"kern": True, "liga": True})
    return sum(p.x_advance for p in buf.glyph_positions) * size / upem


def font_of(props: dict[str, str]) -> tuple[str, float]:
    """(PostScript name, size) of a resolved style."""
    return props["font-family"].split(",")[0].strip().strip("'\""), float(props["font-size"].replace("px", ""))


def origin(t) -> tuple[float, float]:
    m = re.fullmatch(r"translate\(([-\d.]+)[ ,]+([-\d.]+)\)", t.get("transform"))
    return float(m.group(1)), float(m.group(2))


def text_of(t) -> str:
    return "".join(t.itertext())


def tbox(x: float, y: float, w: float, size: float) -> list[float]:
    """Box of a line of text from its baseline origin: Arial's ascent and descent of the letters, 0.74 and 0.21 em."""
    return [x, y - 0.74 * size, x + w, y + 0.21 * size]
