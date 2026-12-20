"""Font check for composed pages. Replaces the
compositors' "fonts: Arial only" with NMI's rule: every Greek character (U+0370-U+03FF) in Symbol, every other character in Arial,
checked twice, on the page SVG (each <text> element's family against its characters) and on the written PDF (PyMuPDF rawdict spans, one
font per glyph, no synthesized spaces); and every PDF glyph 5-7 pt except the 8-pt bold panel letters. Arial keeps the minus and
multiplication signs (the rule names Greek characters).

Part of the figure replay; see figures/README.md.
"""
import re

import fitz


def is_greek(c):
    return 0x0370 <= ord(c) <= 0x03FF


def font_checks(svg, pdf_path, check, letters):
    """svg: the page SVG text; pdf_path: the page PDF; check(item, ok, note): the compositor's check; letters: the panel letters drawn."""
    bad, n_g, n_o = [], 0, 0
    for m in re.finditer(r"<text\b([^>]*)>([^<]*)</text>", svg):
        fam = re.search(r"font-family: ?\"?([^\";']+)", m.group(1)); fam = fam.group(1) if fam else "?"
        chars = [c for c in m.group(2) if not c.isspace()]
        g = [c for c in chars if is_greek(c)]; o = [c for c in chars if not is_greek(c)]
        n_g += len(g); n_o += len(o)
        if g and (fam != "Symbol" or o): bad.append(f"{m.group(2)!r} in {fam}")
        if o and fam != "Arial": bad.append(f"{m.group(2)!r} in {fam}")
    fams = sorted(set(re.findall(r"font-family: ?\"?([^\";']+)", svg)))
    check("SVG fonts: Greek in Symbol, everything else in Arial", not bad and set(fams) <= {"Arial", "Symbol"},
          "; ".join(bad[:4]) or f"{n_g} Greek characters in Symbol, {n_o} other characters in Arial; families {', '.join(fams)}")
    doc = fitz.open(pdf_path); badp, sizes, gl, fonts, lett = [], [], [], set(), 0
    for page in doc:
        for b in page.get_text("rawdict", flags=fitz.TEXT_INHIBIT_SPACES)["blocks"]:
            for ln in b.get("lines", []):
                for sp in ln["spans"]:
                    f = sp["font"]; fonts.add(f)
                    for ch in sp["chars"]:
                        c = ch["c"]
                        if c.isspace(): continue
                        if is_greek(c):
                            gl.append(c)
                            if "Symbol" not in f: badp.append(f"{c} {f}")
                        elif not f.split("+")[-1].startswith("Arial"):
                            badp.append(f"{c} {f}")
                        if "Bold" in f and abs(sp["size"] - 8) < 0.05 and c in letters: lett += 1
                        else: sizes.append(sp["size"])
    check("PDF fonts: every Greek glyph in Symbol, every other glyph in Arial", not badp,
          "; ".join(badp[:4]) or f"Greek {''.join(gl) or 'none'} in Symbol; fonts {', '.join(sorted(x.split('+')[-1] for x in fonts))}")
    check("PDF type 5-7 pt (panel letters 8 pt apart)", bool(sizes) and min(sizes) >= 4.95 and max(sizes) <= 7.05,
          f"{min(sizes):.2f}-{max(sizes):.2f} pt over {len(sizes)} glyphs; {lett} letter glyphs at 8 pt")
    return gl
