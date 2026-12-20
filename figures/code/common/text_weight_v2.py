"""Text weight for the panels without a second text layer: Arial Regular with each glyph outline stroked 0.2 pt in the
text's own colour, as common/text_weight.py, but written so that the outline cannot leave its glyph.

text_weight.py adds the stroke in the SVG and lets cairosvg write the PDF. cairosvg draws such a text twice: the fill as PDF text
(show_text, one letter at a time; cairo joins the letters into runs, which a PDF viewer then spaces by the glyph widths of the embedded
font) and the stroke as a separate path of glyph outlines placed by cairo's own advances. Where the two disagree the layers drift
apart: on macOS cairo reports an advance of 1.82 pt for an Arial "f" at 6 pt, the font's width is 1.67 pt, so every outline after an
"f" sits 0.15 pt to the right of its glyph (two after "ff"), and italic labels drift in the same way. The labels then look doubled.

Here the plain SVG (no stroke) is converted with cairosvg, and the text objects of the PDF are switched to text rendering mode 2
(fill, then stroke) with the fill colour as stroke colour, a line width of 0.2 pt on the page and round joins. Fill and outline are
then one text object: the same glyphs at the same positions, still text (selectable and editable). The PNG is rendered from that PDF.

  python text_weight_v2.py <dir> <stem> [<stem>...] [--out <dir>]
reads <dir>/<stem>.svg (svglite) and writes <stem>_w.pdf and <stem>_w.png (600 dpi) into --out (default: <dir>/aligned); it does not
overwrite a file.

Step of the figure replay (figures/README.md).
Fig. 4: exports the page as an aligned PDF.
Fig. 5: exports the page as an aligned PDF.
Fig. 6: exports the page as an aligned PDF.
Extended Data Fig. 7: exports the page as an aligned PDF.
Extended Data Fig. 8: draws a panel.
"""
import re
import sys
from pathlib import Path

import cairosvg
import fitz

sys.path.insert(0, str(Path(__file__).resolve().parent))
from text_weight import STROKE_PT, flatten_images                      # noqa: E402

FILL_TO_STROKE = {b"rg": b"RG", b"g": b"G", b"k": b"K"}
N_OPERANDS = {b"rg": 3, b"g": 1, b"k": 4, b"RG": 3, b"G": 1, b"K": 4, b"w": 1, b"j": 1, b"cm": 6}
DELIM = b" \t\r\n\x0c\x00"


def tokens(data: bytes):
    """(token, start, end) of a content stream: operands and operators; strings, hex strings and dictionaries as single tokens."""
    i, n = 0, len(data)
    while i < n:
        c = data[i:i + 1]
        if c in DELIM:
            i += 1
        elif c == b"%":
            while i < n and data[i:i + 1] not in b"\r\n":
                i += 1
        elif c == b"(":
            j, depth = i + 1, 1
            while depth:
                ch = data[j:j + 1]
                if ch == b"\\":
                    j += 1
                elif ch == b"(":
                    depth += 1
                elif ch == b")":
                    depth -= 1
                j += 1
            yield data[i:j], i, j
            i = j
        elif data[i:i + 2] == b"<<":
            j = data.index(b">>", i) + 2
            yield data[i:j], i, j
            i = j
        elif c == b"<":
            j = data.index(b">", i) + 1
            yield data[i:j], i, j
            i = j
        elif c in b"[]":
            yield c, i, i + 1
            i += 1
        else:
            j = i + 1
            while j < n and data[j:j + 1] not in DELIM + b"()<>[]%" and not (data[j:j + 1] == b"/" and j > i):
                j += 1
            yield data[i:j], i, j
            i = j


def num(v: float) -> bytes:
    return (b"%.4f" % v).rstrip(b"0").rstrip(b".") or b"0"


def weight_stream(data: bytes, state: dict, width: float) -> tuple[bytes, int]:
    """Insert the stroke settings around every text object. state: the graphics state the stream itself has set so far (fill and
    stroke colour, line width, join, scale of the CTM) and its q/Q stack; it carries over to the next stream of the page.
    """
    out, last, operands, in_text, n_text = [], 0, [], False, 0

    def stroke_settings() -> bytes:
        if state["fill"] is None:                                       # a pattern or another colour space: leave the text as it is
            return b""
        return b" ".join(state["fill"][0]) + b" " + FILL_TO_STROKE[state["fill"][1]] + b" " + num(width / state["scale"]) + b" w 1 j\n"

    for tok, a, b in tokens(data):
        if re.fullmatch(rb"[A-Za-z'\"*]+", tok) and tok not in (b"true", b"false", b"null"):
            assert tok not in (b"BI", b"ID"), "inline image in the content stream"
            k = N_OPERANDS.get(tok)
            args = operands[-k:] if k else []
            if tok == b"q":
                state["stack"].append({key: state[key] for key in ("fill", "stroke", "w", "j", "scale")})
            elif tok == b"Q" and state["stack"]:
                state.update(state["stack"].pop())
            elif tok == b"cm":
                m = [float(x) for x in args]
                state["scale"] *= abs(m[0] * m[3] - m[1] * m[2]) ** 0.5
            elif tok in FILL_TO_STROKE:
                state["fill"] = (args, tok)
                if in_text and state["on"]:                             # a new colour inside a text object: its outline follows
                    out += [data[last:b], b" " + b" ".join(args) + b" " + FILL_TO_STROKE[tok]]
                    last = b
            elif tok in (b"sc", b"scn", b"cs"):
                state["fill"] = None
            elif tok in (b"RG", b"G", b"K"):
                state["stroke"] = (args, tok)
            elif tok in (b"SC", b"SCN", b"CS"):
                state["stroke"] = None
            elif tok == b"w":
                state["w"] = args[0]
            elif tok == b"j":
                state["j"] = args[0]
            elif tok == b"BT":
                s = stroke_settings()
                state["on"] = bool(s)
                if s:
                    out += [data[last:a], s, b"BT 2 Tr"]
                    last, n_text = b, n_text + 1
                in_text = True
            elif tok == b"ET":
                if state["on"]:                                         # back to what the stream itself had set
                    back = b" 0 Tr\n" + (b" ".join(state["stroke"][0]) + b" " + state["stroke"][1] if state["stroke"] else b"") + \
                           b" " + state["w"] + b" w " + state["j"] + b" j"
                    out += [data[last:b], back]
                    last = b
                in_text = False
            assert tok != b"Tr", "the stream sets a text rendering mode itself"
            operands = []
        else:
            operands.append(tok)
    out.append(data[last:])
    return b"".join(out), n_text


def weight_pdf(pdf: bytes, width: float = STROKE_PT) -> tuple[bytes, int]:
    doc = fitz.open(stream=pdf, filetype="pdf")
    total = 0
    for page in doc:
        state = {"fill": ([b"0"], b"g"), "stroke": ([b"0"], b"G"), "w": b"1", "j": b"0", "scale": 1.0, "stack": [], "on": False}
        for xref in page.get_contents():
            new, n = weight_stream(doc.xref_stream(xref), state, width)
            doc.update_stream(xref, new)
            total += n
    for xref in range(1, doc.xref_length()):                            # text inside a form XObject is not reached: report it
        obj = doc.xref_object(xref, compressed=True)
        if "/Subtype/Form" in obj and b"BT" in (doc.xref_stream(xref) or b""):
            raise SystemExit(f"text inside form XObject {xref}: not handled")
    return doc.tobytes(garbage=3, deflate=True), total


def main(d: str, names: list[str], out: str | None):
    outd = Path(out) if out else Path(d) / "aligned"
    outd.mkdir(parents=True, exist_ok=True)
    for n in names:
        pdf, png = outd / f"{n}_w.pdf", outd / f"{n}_w.png"
        if pdf.exists() or png.exists():
            raise SystemExit(f"{pdf} exists; never overwrite")
        svg = flatten_images((Path(d) / f"{n}.svg").read_text())
        svg = re.sub(r"<svg ", "<svg xml:space='preserve' ", svg, count=1)
        data, n_text = weight_pdf(cairosvg.svg2pdf(bytestring=svg.encode()))
        pdf.write_bytes(data)
        fitz.open(stream=data, filetype="pdf")[0].get_pixmap(dpi=600, alpha=False).save(png)
        print(f"{n}: {len(re.findall(r'<text ', svg))} text elements in {n_text} text objects, fill and {STROKE_PT} pt outline in one -> {pdf.name}, {png.name}")


if __name__ == "__main__":
    argv = sys.argv[1:]
    out = argv.pop(argv.index("--out") + 1) if "--out" in argv else None
    argv = [a for a in argv if a != "--out"]
    main(argv[0], argv[1:], out)
