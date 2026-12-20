"""SVG page -> PDF with the bold outline of every label drawn exactly on its text.

Why. The labels are Arial with a 0.2 pt outline in the text's own colour.
CairoSVG draws such a label twice: the outline as a path, letter by letter, and the fill as text. It places every letter with
cairo's own advance widths, and cairo 1.18 on macOS reports advances that are too wide for some glyphs (Arial "f" 303 instead of
278 units; many letters in Arial Italic). In the PDF the fill is written as strings that a viewer spaces with the font's true
widths, so the fill does not sit where CairoSVG placed it, while the outline path does: the outline is displaced and the label
looks double.

Use: python svg2pdf_aligned_v2.py page.svg out.pdf

Step of the figure replay (figures/README.md).
Extended Data Fig. 1: exports the page as an aligned PDF.
"""
import inspect
import io
import sys

import cairosvg
import cairosvg.surface as _S
import cairosvg.text as _T
import fitz

OUTLINE_PT_MAX = 0.2005          # label outlines are 0.2 pt (0.15 pt where a page scales its text); drawn lines are 0.25 pt or more
_ORIGINAL = _T.text
_STATE = {"runs": None, "k": 0, "cur": None, "x0": None, "used": 0, "moved": 0}


def _read_runs(pdf_bytes):
    """For every label outline in drawing order: (letters without spaces, offsets of the glyph origins along the baseline in em)."""
    page = fitz.open(stream=pdf_bytes, filetype="pdf")[0]
    log = page.get_bboxlog()
    by_seq = {}
    for s in page.get_texttrace():
        by_seq.setdefault(s["seqno"], []).append(s)
    runs = []
    for g in sorted(page.get_drawings(), key=lambda d: d["seqno"]):
        if g["type"] != "s" or g.get("width") is None or g["width"] > OUTLINE_PT_MAX:
            continue
        j = g["seqno"] - 1
        if j < 0 or log[j][0] != "fill-text" or j not in by_seq:
            continue                             # a thin stroke that does not follow text is not a label outline
        spans, j2 = [], j
        while j2 >= 0 and log[j2][0] == "fill-text" and j2 in by_seq:
            spans = by_seq[j2] + spans
            j2 -= 1
        first = spans[0]
        (ox, oy), (dx, dy), size = first["chars"][0][2], first["dir"], first["size"]
        letters, offs = [], []
        for s in spans:
            for code, _gid, origin, _bbox in s["chars"]:
                if chr(code).isspace():
                    continue
                letters.append(chr(code))
                offs.append(((origin[0] - ox) * dx + (origin[1] - oy) * dy) / size)
        runs.append(("".join(letters), offs))
    return runs


def _begin(node):
    _STATE["cur"], _STATE["x0"] = None, None
    stroke = node.get("stroke")
    text = node.text or ""
    letters = "".join(ch for ch in text if not ch.isspace())
    if _STATE["runs"] is None or stroke in (None, "none") or not letters:
        return
    k = _STATE["k"]
    if k >= len(_STATE["runs"]):
        raise RuntimeError(f"pass 1 found {len(_STATE['runs'])} outlined labels, the SVG has more (at {text!r})")
    run_letters, offs = _STATE["runs"][k]
    if run_letters != letters:
        raise RuntimeError(f"label {k}: pass 1 read {run_letters!r}, the SVG node holds {letters!r}")
    _STATE["k"] = k + 1
    _STATE["cur"] = iter(offs)


def _place(surface, letter, x):
    """Outline pass of pass 2: x of this letter, from the fill's glyph origin read in pass 1."""
    if _STATE["cur"] is None or letter.isspace():
        return x
    off = next(_STATE["cur"]) * surface.font_size
    if _STATE["x0"] is None:
        _STATE["x0"] = x - off                   # the first letter keeps CairoSVG's position (its offset is 0)
    new = _STATE["x0"] + off
    _STATE["used"] += 1
    if abs(new - x) > 1e-4:
        _STATE["moved"] += 1
    return new


_src = inspect.getsource(_ORIGINAL)
_a = "    if node.text:\n        for i, ((x, y, dx, dy, r), letter) in enumerate(letters_positions):\n"
_b = "                if i:\n                    x += letter_spacing\n"
assert _src.count(_a) == 1 and _src.count(_b) == 1, "CairoSVG's text() changed; check the patch"
_src = _src.replace(_a, "    if not draw_as_text:\n        _begin(node)\n" + _a)
_src = _src.replace(_b, _b + "                if not draw_as_text:\n                    x = _place(surface, letter, x)\n")
_ns = dict(_T.__dict__)
_ns.update(_begin=_begin, _place=_place)
exec(compile(_src, "cairosvg_text_aligned_v2", "exec"), _ns)
_PATCHED = _ns["text"]


def _use(fn):
    _T.text = fn
    _S.text = fn
    for k in ("text", "textPath", "tspan"):
        _S.TAGS[k] = fn


def convert(svg_path, pdf_path):
    """Two passes; returns counts: outlined labels, letters placed, letters moved from CairoSVG's position."""
    _use(_ORIGINAL)
    first = cairosvg.svg2pdf(url=svg_path)
    runs = _read_runs(first)
    _STATE.update(runs=runs, k=0, cur=None, x0=None, used=0, moved=0)
    _use(_PATCHED)
    try:
        cairosvg.svg2pdf(url=svg_path, write_to=pdf_path)
    finally:
        _use(_ORIGINAL)
    if _STATE["k"] != len(runs):
        raise RuntimeError(f"pass 1 found {len(runs)} outlined labels, pass 2 used {_STATE['k']}")
    return dict(labels=len(runs), letters=_STATE["used"], moved=_STATE["moved"])


if __name__ == "__main__":
    print(convert(sys.argv[1], sys.argv[2]))
