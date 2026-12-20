"""python supp/build_supp1_v2.py        (CW_FIG_ROOT = the root, CW_REPO = the repository; after supp/export_supp_v2.py 1)

Checks (out/supp/page/supptable1_v2_checks.csv): every mark read back from the drawing (score and colour) equals capability.csv's
score (property C9 printed inverted: the survey asks whether extra measurements are needed); every method and publication read
back equals the export and capability.csv; the key's three marks; the footnote mark; no overfull or underfull box; the
semicolons of the text layer; the frame. Writes supptable1_v2.{tex,pdf,png} and supptable1_v2_{checks.csv,record.json}.
Never overwrites.

Step of the figure replay (figures/README.md).
Supplementary Table 1: puts the panels on the page.
"""
from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import fitz
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                           # noqa: E402
from matplotlib.patches import Circle, Wedge                              # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "common"))
import page_bands as PB                                                   # noqa: E402
import supp_tex as ST                                                     # noqa: E402

ROOT, REPO = Path(os.environ["CW_FIG_ROOT"]), Path(os.environ["CW_REPO"])
DATA, OUT = ROOT / "data/supp", ROOT / "out/supp/page"
STEM = OUT / "supptable1_v2"
CAPABILITY = REPO / "results/readings/supplementary_table1/survey/capability.csv"
OURS = "Chreode"
GREY, ORANGE = "#555459", "#E97717"                                       # cw_common.R COL$ref_line, COL$chreode
FRAME = (36.85039, 212.01786, 791.7305, 553.87509)
TITLE = "Supplementary Table 1 | Capabilities of related methods"
FOOT = "Population configuration only."
FOOT_AT = "Cross-study pretraining"
NOTE = ("Each method (rows) is scored yes, partly or no for {n} properties (columns) against its publication (right) and released code; "
        "Chreode’s marks are orange. Unpaired snapshots: trains on snapshots without lineage barcodes and without paired cells. Several "
        "outcomes: one source cell can reach more than one outcome. Fate without lineage: predicts fate without lineage barcodes. Per-cell fate: "
        "outputs a fate for each source cell. Unseen cells without re-solving: the fitted method predicts a cell that was not part of fitting, "
        "without refitting; methods whose output is a coupling or a Markov chain over the observed cells must be re-solved to include it, as WOT "
        "and CoSpar, references in Fig. 4, are in our evaluation. Cross-study pretraining: pretrained on other studies and transferred. Growth, "
        "death: models proliferation or cell death. Lineage evaluation: the method’s own publication evaluates it against lineage-tracing ground "
        "truth. No velocity or labelling: needs no RNA velocity, metabolic labelling or other extra measurement. Public code: the code is "
        "released. CoSpar is scored twice, inferring transitions from cell states alone and with lineage barcodes.")
NUMBER = {8: "eight", 9: "nine", 10: "ten", 11: "eleven", 12: "twelve"}
FIRST_MM, PROP_MM, TOTAL_MM = 27.0, 13.8, 267.0                          # the method column, each property, the table (landscape text width)
MARK_MM = 2.4


def mark(path: Path, kind: str, colour: str) -> None:
    """A 2.4 mm mark: Y a filled circle, P an outline with its left half filled, N an outline (0.5 pt)."""
    fig = plt.figure(figsize=(MARK_MM / 25.4, MARK_MM / 25.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-1.2, 1.2)
    ax.axis("off")
    if kind == "P":
        ax.add_patch(Wedge((0, 0), 1.0, 90, 270, facecolor=colour, edgecolor="none"))
    ax.add_patch(Circle((0, 0), 1.0, facecolor=colour if kind == "Y" else "none", edgecolor=colour, linewidth=0.5))
    fig.savefig(path, transparent=True)
    plt.close(fig)


def main() -> None:
    marks_dir = OUT / "supptable1_v2_marks"
    made = [STEM.with_suffix(x) for x in (".tex", ".pdf", ".png")] + [OUT / "supptable1_v2_checks.csv", OUT / "supptable1_v2_record.json", marks_dir]
    if any(p.exists() for p in made):
        sys.exit(f"never overwrites: {[p.name for p in made if p.exists()]} in {OUT}")
    with open(DATA / "supptable1_v2_capability.csv", newline="", encoding="utf-8") as f:
        cap = list(csv.reader(f))
    heads, rows = cap[0][3:-1], cap[1:]
    marks_dir.mkdir(parents=True)
    for k in "YPN":
        for name, colour in (("grey", GREY), ("orange", ORANGE)):
            mark(marks_dir / f"{k}_{name}.pdf", k, colour)
    inc = lambda k, c: f"\\raisebox{{-0.45mm}}{{\\includegraphics[height={MARK_MM}mm]{{marks_v1/{k}_{c}.pdf}}}}"     # noqa: E731
    rest = TOTAL_MM - FIRST_MM - PROP_MM * len(heads) - 2 * ST.SEP_MM * (len(heads) + 1)
    spec = f"@{{}}L{{{FIRST_MM:g}mm}}" + f"C{{{PROP_MM}mm}}" * len(heads) + f"L{{{rest:.2f}mm}}@{{}}"
    t = [f"\\begin{{tabular}}{{{spec}}}", "\\toprule",
         "Method & " + " & ".join(f"\\multicolumn{{1}}{{>{{\\centering\\arraybackslash}}b{{{PROP_MM}mm}}}}{{{ST.esc(h)}}}" for h in heads) + " & Publication \\\\",
         "\\midrule"]
    group = ""
    for r in rows:
        if r[0] != group:
            if group:
                t.append("\\addlinespace[0.8mm]")
            t.append(f"\\multicolumn{{{len(heads) + 2}}}{{@{{}}l}}{{\\textit{{{ST.esc(r[0])}}}}} \\\\")
            group = r[0]
        colour = "orange" if r[1] == OURS else "grey"
        cells = [inc(v, colour) + ("\\rlap{\\textsuperscript{a}}" if r[1] == OURS and heads[j] == FOOT_AT else "") for j, v in enumerate(r[3:-1])]
        t.append(f"\\hspace*{{2mm}}{ST.esc(r[1])} & " + " & ".join(cells) + f" & {ST.esc(r[2])} \\\\")
    t += ["\\bottomrule", "\\end{tabular}\\par", "\\vspace{1.2mm}",
          f"{inc('Y', 'grey')}\\,yes\\quad {inc('P', 'grey')}\\,partly\\quad {inc('N', 'grey')}\\,no\\qquad \\textsuperscript{{a}}{ST.esc(FOOT)}\\par"]
    note = NOTE.format(n=NUMBER[len(heads)])
    doc, rec = ST.compile_table(ST.document("a4paper,landscape", TITLE, "\n".join(t), ST.esc(note)), STEM, {"marks_v1": marks_dir})
    fr = ST.frame(doc, FRAME)
    doc.save(made[1], garbage=0, deflate=True)
    doc.close()

    # ---- read the page back
    C = ST.Checks()
    d = fitz.open(made[1])
    page = d[0]
    C.add("pages", len(d), 1)
    C.add("no overfull or underfull box", rec["boxes"], [])
    text = ST.page_text(page)
    C.add("text layer: U+037E (Arial's semicolon glyph read as a Greek question mark)", text.count("\u037e"), 0)
    C.add("text layer: semicolons, as many as the note has", text.count(";"), note.count(";"))
    C.add("frame: the recorded crop box, not grown", (fr["crop_box_pdf"], fr["grown"]), (list(FRAME), False))
    C.add("frame: white left of and above the text (mm)", [fr["white_mm"]["left"], fr["white_mm"]["top"]], [ST.PAD_MM, ST.PAD_MM])
    C.add("frame: white right of the text (mm)", fr["white_mm"]["right"], ST.PAD_MM, 0.001)
    C.add("frame: white under the text, 2 mm and one line of the note (mm)", fr["white_mm"]["bottom"], ST.PAD_MM + ST.LEAD / ST.MM, 0.001)

    # marks: a full circle filled is yes, an outline is no, an outline with a filled left half is partly; the hue gives the colour
    dr = page.get_drawings()
    circles = [x for x in dr if 5 < x["rect"].width < 7 and 5 < x["rect"].height < 7]
    halves = [x for x in dr if x["type"] == "f" and 2 < x["rect"].width < 3.5 and 5 < x["rect"].height < 7]
    centre = lambda x: ((x["rect"].x0 + x["rect"].x1) / 2, (x["rect"].y0 + x["rect"].y1) / 2)     # noqa: E731
    hue = lambda c: "orange" if c and c[0] - c[2] > 0.5 else "grey"                                 # noqa: E731

    def read(x) -> tuple[str, str]:
        cx, cy = centre(x)
        if x["type"] == "fs":
            return "Y", hue(x["fill"])
        h = [y for y in halves if abs(y["rect"].x1 - cx) < 0.6 and abs(centre(y)[1] - cy) < 0.6]
        return ("P" if len(h) == 1 else "N"), hue(x["color"])
    key_y = max(centre(x)[1] for x in circles)
    grid = sorted([x for x in circles if centre(x)[1] < key_y - 2], key=lambda x: (round(centre(x)[1]), centre(x)[0]))
    keyrow = sorted([x for x in circles if centre(x)[1] >= key_y - 2], key=lambda x: centre(x)[0])
    C.add("marks drawn in the table", len(grid), len(rows) * len(heads))
    C.add("marks with a half filled: the partly marks of the table and the key's", len(halves), sum(v == "P" for r in rows for v in r[3:-1]) + 1)
    C.add("the key: yes, partly, no in grey", [read(x) for x in keyrow], [("Y", "grey"), ("P", "grey"), ("N", "grey")])
    with open(CAPABILITY, newline="", encoding="utf-8") as f:
        score = {(r["method"], r["column_id"]): r for r in csv.DictReader(f)}
    ids = [f"C{j + 1}" for j in range(len(heads))]
    flip = {"Y": "N", "N": "Y", "P": "P"}
    got = [read(x) for x in grid]
    for i, r in enumerate(rows):
        for j, h in enumerate(heads):
            s = score[(r[-1], ids[j])]
            want = flip[s["value"]] if "extra measurements" in s["column_name"] else s["value"]
            C.add(f"mark | {r[1]} | {h}: score and colour against capability.csv {ids[j]}", got[i * len(heads) + j] if len(got) == len(rows) * len(heads) else None,
                  (want, "orange" if r[1] == OURS else "grey"))
    # methods and publications, by line
    rr = PB.rule_rects(page)
    left, pub_x = rr[0].x0, rr[0].x0 + (FIRST_MM + 2 * ST.SEP_MM + (PROP_MM + 2 * ST.SEP_MM) * len(heads)) * ST.MM
    lines = [ln for ln in ST.lines(page) if rr[1].y0 < ln["y"] < rr[2].y0]
    body = [ln for ln in lines if ln["spans"][0][3].endswith("ItalicMT") or ln["spans"][0][0] < pub_x - 1]
    C.add("group headings read back, in italics", [ln["text"] for ln in body if ln["spans"][0][3].endswith("ItalicMT")], list(dict.fromkeys(r[0] for r in rows)))
    named = [ln for ln in body if not ln["spans"][0][3].endswith("ItalicMT") and ln["text"] != "a"]       # "a": the footnote mark's line
    papers = {}
    with open(CAPABILITY, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            papers[r["method"]] = r["paper"].split("; ")[0]
    for r, ln in zip(rows, named):
        name = " ".join(s[2] for s in ln["spans"] if s[0] < pub_x - 1 and s[2] != "a")
        pub = " ".join(s[2] for x in lines if ln["y"] - 0.1 < x["y"] < ln["y"] + 1.5 * ST.LEAD and (x is ln or x["spans"][0][0] >= pub_x - 1)
                       for s in x["spans"] if s[0] >= pub_x - 1)
        C.add(f"row | {r[1]}: method, indented 2 mm", (name, round(ln["spans"][0][0] - left, 2)), (r[1], round(2 * ST.MM, 2)))
        C.add(f"row | {r[1]}: publication as exported, and capability.csv's", pub, r[2] if r[1] == OURS else papers[r[-1]])
    C.add("rows read back", len(named), len(rows))
    a = [ln for ln in ST.lines(page) if ln["text"] == "a"]
    ours_y = next(ln["y"] for ln in named if ln["spans"][0][2] == OURS)
    C.add("footnote mark a: one, beside our method's mark for cross-study pretraining", len(a) == 2 and abs(a[0]["y"] - ours_y) < 4
          and abs(a[0]["x0"] - (left + (FIRST_MM + ST.SEP_MM + (PROP_MM + 2 * ST.SEP_MM) * heads.index(FOOT_AT) + ST.SEP_MM + PROP_MM / 2) * ST.MM)) < 4, True)
    C.add("the note: the number of properties", f"for {NUMBER[len(heads)]} properties" in " ".join(text.split()), True)

    page.get_pixmap(dpi=300, alpha=False).save(made[2])
    rec.update({"page_mm": [round(page.rect.width / ST.MM, 2), round(page.rect.height / ST.MM, 2)], "frame": fr, "checks": {"n": len(C.rows), "failed": C.failed}})
    C.write(made[3])
    made[4].write_text(json.dumps(rec, indent=1, ensure_ascii=False) + "\n")
    print(f"Supplementary Table 1: {rec['engine']} ({rec['version']}); {len(C.rows) - len(C.failed)} of {len(C.rows)} checks pass -> {made[1].relative_to(ROOT)}")
    if C.failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
