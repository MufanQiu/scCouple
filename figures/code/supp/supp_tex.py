"""The LaTeX setting of the supplementary tables: for typesetting a whole table, and a piece of a table placed on an existing page.

The setting is that of supp/build_supp_v1.py, which the tables were first built with: Arial 7 pt on 8.6 pt, text columns set
ragged right in p columns 1.5 mm apart, no hyphenation, the note under a table in a 180 mm box. A whole table adds thin
booktabs rules (0.4 pt; 0.5 mm of white above a rule and 0.6 mm below), a bold title, and blocks that each have a caption in
the body weight over a tabular.

Pieces (supp/supp_table2_celltempo_v1.py; a script that uses them shows that this still is the page's setting by typesetting
rows and the note that are on the page and comparing them with the page):

    typeset(pieces, tex, pdf)    one piece per page, each from the top-left corner of the text area; XeLaTeX
    row(cells, widths_mm)        a table of rows without rules; a cell's lines are broken by LaTeX or with NEWLINE
    span(text, columns)          a cell across columns, in italics (a group heading)
    note(text)                   the note under a table
    semicolons(doc)              Arial's semicolon glyph is written to the PDF's text layer as U+037E; set it back to U+003B
    engine()                     xelatex when it is on the path, otherwise tectonic from its local cache

Whole tables (supp/build_supp1_v2.py, build_supp2_v2.py, build_supp3_v1.py):

    preamble(paper, tables)      the document's preamble (PRE is preamble() for pieces)
    block(caption, cols, head, rows, widths_mm, fill)    one block: its caption, then a tabular with rules
    document(paper, title, body, note_tex)               title, blocks and the note as one LaTeX document
    compile_table(tex, stem, files)                      writes stem.tex and compiles it; returns the PDF (semicolons set back)
    table_engine()               tectonic from its local cache (CW_TECTONIC), else XeLaTeX (CW_XELATEX): the tables' pages
                                 were compiled with tectonic 0.17 (their producer is xdvipdfmx)
    frame(doc, recorded)         set the page's crop box to the frame the table's page has, grown where text would reach it
    text_box(page), grid(page, y0, y1, bounds), lines(page), page_text(page), Checks
                                 reading the page back and recording the checks

The model's name: the tables' sources name the model by its identifier. compile_table() typesets the source under the display
name (common/display_name.py, disp), and grid(), lines() and page_text() read the page back with the identifier (ident), so a
build script compares what it reads with its export as before.

Part of the figure replay; see figures/README.md.
"""
from __future__ import annotations

import csv
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from display_name import disp, ident                                      # noqa: E402  the model's name as shown, and as the data have it

SIZE_PT, LEAD_PT = 7, 8.6          # TeX points
LEAD = LEAD_PT * 72 / 72.27        # the line pitch in PDF points
SEP_MM, WIDTH_MM = 1.5, 180.0
PAD_MM = 2.0                       # white around the text of a cropped page
NEWLINE = "\\newline "
MM = 72 / 25.4


def preamble(paper: str = "a4paper", tables: bool = False) -> str:
    """The preamble. tables: booktabs rules and the right-aligned (Q) and centred (C) column types of whole tables."""
    lines = [r"\documentclass{article}", rf"\usepackage[{paper},margin=15mm]{{geometry}}", r"\usepackage{fontspec}\setmainfont{Arial}"]
    if tables:
        lines += [r"\usepackage{array,booktabs,graphicx,xcolor}",
                  r"\setlength{\heavyrulewidth}{0.4pt}\setlength{\lightrulewidth}{0.4pt}\setlength{\cmidrulewidth}{0.4pt}",
                  r"\setlength{\aboverulesep}{0.5mm}\setlength{\belowrulesep}{0.6mm}"]
    else:
        lines += [r"\usepackage{array}"]
    lines += [r"\setlength{\parindent}{0pt}\pagestyle{empty}", r"\hyphenpenalty=10000\exhyphenpenalty=10000",
              r"\newcolumntype{L}[1]{>{\raggedright\arraybackslash}p{#1}}"]
    if tables:
        lines += [r"\newcolumntype{Q}[1]{>{\raggedleft\arraybackslash}p{#1}}", r"\newcolumntype{C}[1]{>{\centering\arraybackslash}p{#1}}"]
    lines += [r"\begin{document}", r"\fontsize{%s}{%s}\selectfont" % (SIZE_PT, LEAD_PT),
              rf"\setlength{{\tabcolsep}}{{{SEP_MM}mm}}\renewcommand{{\arraystretch}}{{1.0}}"]
    return "\n".join(lines) + "\n"


PRE = preamble()


def esc(s: str) -> str:
    s = s.replace("\\", "\\textbackslash{}").replace("&", "\\&").replace("%", "\\%").replace("#", "\\#").replace("_", "\\_")
    return s.replace("/", "/\\allowbreak{}")


def span(text: str, columns: int) -> list[str]:
    return [f"\\multicolumn{{{columns}}}{{@{{}}l}}{{\\textit{{{esc(text)}}}}}"]


def row(rows: list[list[str]], widths_mm: list[float]) -> str:
    """rows: escaped cells, one list per row (or one span). The last column fills the width, as in the tables."""
    fill = WIDTH_MM - sum(widths_mm) - 2 * SEP_MM * len(widths_mm)
    spec = "@{}" + "".join(f"L{{{w:.2f}mm}}" for w in widths_mm) + f"p{{{fill:.2f}mm}}@{{}}"
    return f"\\begin{{tabular}}{{{spec}}}\n" + "\n".join(" & ".join(r + [""]) + " \\\\" for r in rows) + "\n\\end{tabular}\\par"


def note(text: str) -> str:
    return f"\\begin{{minipage}}{{{WIDTH_MM:.0f}mm}}{esc(text)}\\end{{minipage}}\\par"


def engine() -> list[str]:
    x = shutil.which("xelatex")
    if x:
        return [x, "-interaction=nonstopmode", "-halt-on-error"]
    t = shutil.which("tectonic") or os.environ.get("CW_TECTONIC", "tectonic")
    return [t, "-X", "compile", "-C"]


def typeset(pieces: list[str], tex: Path, pdf: Path) -> list[str]:
    """Writes the source to `tex` and the PDF to `pdf`; returns the engine's overfull-box warnings."""
    tex.write_text(PRE + "\n\\newpage\n".join(pieces) + "\n\\end{document}\n", encoding="utf-8")
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copy(tex, f"{tmp}/t.tex")
        r = subprocess.run(engine() + ["t.tex"], cwd=tmp, capture_output=True, text=True)
        if r.returncode or not os.path.exists(f"{tmp}/t.pdf"):
            raise SystemExit(f"typesetting {tex.name} failed\n{r.stdout[-2000:]}{r.stderr[-1500:]}")
        log = (open(f"{tmp}/t.log", errors="replace").read() if os.path.exists(f"{tmp}/t.log") else "") + r.stderr
        shutil.copy(f"{tmp}/t.pdf", pdf)
    return [ln for ln in log.splitlines() if "Overfull" in ln]


def semicolons(doc) -> int:
    """Rewrites ToUnicode entries that point at U+037E to U+003B (the drawn glyph is the same); returns how many."""
    n = 0
    for x in range(1, doc.xref_length()):
        k = doc.xref_get_key(x, "ToUnicode")
        if k[0] != "xref":
            continue
        tu = int(k[1].split()[0])
        s = doc.xref_stream(tu).decode("latin-1")
        s2, m = re.subn(r"(<[0-9A-Fa-f]{4}>\s*)<037[Ee]>", r"\g<1><003B>", s)
        if "037E" in s2.upper():
            raise SystemExit("U+037E left in a ToUnicode map")
        if m:
            doc.update_stream(tu, s2.encode("latin-1"))
            n += m
    return n


# ---------------------------------------------------------------- whole tables

def block(caption: str, cols: list[str], head: list[list[str]], rows: list[list[str]], widths_mm: list[float], fill: bool = True) -> str:
    """One block of a table: its caption (escaped here), 2.2 mm under what is above, then a tabular with a rule over it, a rule
    under the head rows (when there are any) and a rule under the rows. cols: column types with W for the width (LW, QW, CW);
    cells are escaped TeX. fill: a last column takes the rest of the 180 mm (the rules then span 180 mm); without it the
    tabular is as wide as its columns.
    """
    spec = "@{}" + "".join(c.replace("W", f"{{{w:.2f}mm}}") for c, w in zip(cols, widths_mm))
    extra = []
    if fill:
        rest = WIDTH_MM - sum(widths_mm) - 2 * SEP_MM * len(cols)
        if rest < 0:
            raise SystemExit(f"block {caption!r}: the columns are wider than {WIDTH_MM} mm")
        spec += f"p{{{rest:.2f}mm}}"
        extra = [""]
    spec += "@{}"
    out = [f"\\vspace{{2.2mm}}{esc(caption)}\\par\\vspace{{0.4mm}}", f"\\begin{{tabular}}{{{spec}}}", "\\toprule"]
    out += [" & ".join(h + extra) + r" \\" for h in head]
    if head:
        out.append("\\midrule")
    out += [" & ".join(r + extra) + r" \\" for r in rows]
    out += ["\\bottomrule", "\\end{tabular}\\par"]
    return "\n".join(out)


def document(paper: str, title: str, body: str, note_tex: str) -> str:
    """The table as a document: the title in bold (escaped here), 0.6 mm, the blocks, 2.5 mm, the note (TeX) in a 180 mm box."""
    return (preamble(paper, tables=True) + f"\\textbf{{{esc(title)}}}\\par\\vspace{{0.6mm}}\n" + body +
            f"\n\\vspace{{2.5mm}}\\begin{{minipage}}{{{WIDTH_MM:.0f}mm}}{note_tex}\\end{{minipage}}\n\\end{{document}}\n")


def table_engine() -> tuple[str, list[str]]:
    """(name, command): tectonic from its local cache only (-C: nothing is downloaded; TECTONIC_CACHE_DIR names the cache),
    else XeLaTeX. CW_TECTONIC and CW_XELATEX name the programs; otherwise they are looked up on the path.
    """
    t = os.environ.get("CW_TECTONIC") or shutil.which("tectonic")
    if t and Path(t).exists():
        return "tectonic", [t, "-X", "compile", "-C"]
    x = os.environ.get("CW_XELATEX") or shutil.which("xelatex")
    if x and Path(x).exists():
        return "xelatex", [x, "-interaction=nonstopmode", "-halt-on-error"]
    raise SystemExit("neither tectonic (CW_TECTONIC) nor XeLaTeX (CW_XELATEX) is there")


def compile_table(tex: str, stem: Path, files: dict[str, Path] | None = None):
    """Writes stem.tex, compiles it (files: {name in the build folder: file or folder to copy there}) and returns
    (the PDF as a PyMuPDF document with the semicolons set back, a record: engine, its version, overfull and underfull boxes,
    semicolon entries rewritten). Never overwrites stem.tex.
    """
    import fitz
    src = stem.with_suffix(".tex")
    if src.exists():
        raise SystemExit(f"{src} exists; never overwrite")
    tex = disp(tex)                                                       # what is typeset carries the display name
    src.write_text(tex, encoding="utf-8")
    name, cmd = table_engine()
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copy(src, f"{tmp}/t.tex")
        for k, p in (files or {}).items():
            (shutil.copytree if Path(p).is_dir() else shutil.copy)(p, f"{tmp}/{k}")
        r = subprocess.run(cmd + ["t.tex"], cwd=tmp, capture_output=True, text=True)
        if r.returncode or not os.path.exists(f"{tmp}/t.pdf"):
            raise SystemExit(f"compiling {src.name} with {name} failed\n{r.stdout[-2000:]}{r.stderr[-2000:]}")
        log = (open(f"{tmp}/t.log", errors="replace").read() if os.path.exists(f"{tmp}/t.log") else "") + r.stdout + r.stderr
        doc = fitz.open(stream=open(f"{tmp}/t.pdf", "rb").read(), filetype="pdf")
    version = subprocess.run([cmd[0], "--version"], capture_output=True, text=True).stdout.splitlines()[:1]
    n = semicolons(doc)
    return doc, {"engine": name, "version": version[0] if version else "", "boxes": [ln.strip() for ln in log.splitlines() if "Overfull" in ln or "Underfull" in ln],
                 "semicolon_entries_rewritten": n}


def text_box(page):
    import fitz
    r = fitz.Rect()
    for b in page.get_text("blocks"):
        r |= fitz.Rect(b[:4])
    return r


def frame(doc, recorded: tuple[float, float, float, float], least_mm: float = 1.0) -> dict:
    """Crops the first page to `recorded` (x0, y0, x1, y1: PDF points from the bottom-left corner of the paper, as the page's
    /CropBox has them), grown on any side where the text would come nearer than least_mm to the edge (a longer row, another
    model name). Returns the crop box written and the white between the text and each edge, in mm.
    """
    import fitz
    page = doc[0]
    h = page.mediabox.height
    page.set_cropbox(page.mediabox)
    t = text_box(page)
    x0, y1, x1, y0 = recorded[0], h - recorded[1], recorded[2], h - recorded[3]
    m = least_mm * MM
    grown = fitz.Rect(min(x0, t.x0 - m), min(y0, t.y0 - m), max(x1, t.x1 + m), max(y1, t.y1 + m))
    page.set_cropbox(grown)
    return {"crop_box_pdf": [round(grown.x0, 5), round(h - grown.y1, 5), round(grown.x1, 5), round(h - grown.y0, 5)],
            "grown": grown != fitz.Rect(x0, y0, x1, y1),
            "white_mm": {k: round(v / MM, 3) for k, v in (("left", t.x0 - grown.x0), ("top", t.y0 - grown.y0), ("right", grown.x1 - t.x1),
                                                          ("bottom", grown.y1 - t.y1))}}


def grid(page, y0: float, y1: float, bounds: list[float]) -> list[dict]:
    """The text between y0 and y1 by line: [{"y": baseline, "cells": [text of each column]}], a word belonging to the column
    whose bounds hold its middle (bounds: the columns' left edges and the last column's right edge, in points).
    """
    lines: list[dict] = []
    for w in sorted(page.get_text("words"), key=lambda w: (round(w[3], 1), w[0])):
        y = w[3]
        if not y0 <= y < y1:
            continue
        mid = (w[0] + w[2]) / 2
        cols = [j for j in range(len(bounds) - 1) if bounds[j] - 0.5 <= mid < bounds[j + 1] + 0.5]
        if not cols:
            continue
        if not lines or abs(lines[-1]["y"] - y) > 0.5:
            lines.append({"y": y, "cells": [[] for _ in bounds[:-1]]})
        lines[-1]["cells"][cols[0]].append(w[4])
    return [{"y": ln["y"], "cells": [ident(" ".join(c)) for c in ln["cells"]]} for ln in lines]


def lines(page) -> list[dict]:
    """common/page_bands.lines with the text of each line and of its spans read under the identifier."""
    import page_bands as PB
    return [{**ln, "text": ident(ln["text"]), "spans": [type(sp)(ident(x) for x in sp) for sp in ln.get("spans", [])]} for ln in PB.lines(page)]


def page_text(page) -> str:
    """The page's text, read under the identifier."""
    return ident(page.get_text())


def bounds_mm(left_pt: float, widths_mm: list[float]) -> list[float]:
    """Column bounds of a tabular @{}...@{} whose first column starts at left_pt (columns 2 x 1.5 mm apart): the first column's
    left edge, the middle of each gap between columns, and the last column's right edge, in points.
    """
    starts = [left_pt + (sum(widths_mm[:i]) + 2 * SEP_MM * i) * MM for i in range(len(widths_mm))]
    return [left_pt] + [x - SEP_MM * MM for x in starts[1:]] + [starts[-1] + widths_mm[-1] * MM]


class Checks:
    """Check rows (item, got, want, pass), written as a CSV the replay reads."""

    def __init__(self) -> None:
        self.rows: list[tuple] = []

    def add(self, item: str, got, want, tol: float | None = None) -> bool:
        ok = (abs(got - want) <= tol) if tol is not None else (got == want)
        self.rows.append((item, got, want, "pass" if ok else "FAIL"))
        if not ok:
            print(f"FAIL {item}: got {got!r}, want {want!r}" + ("" if tol is None else f" within {tol}"))
        return ok

    @property
    def failed(self) -> list[str]:
        return [r[0] for r in self.rows if r[3] != "pass"]

    def write(self, path: Path) -> None:
        if path.exists():
            raise SystemExit(f"{path} exists; never overwrite")
        with open(path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([("item", "got", "want", "pass")] + self.rows)
