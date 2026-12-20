"""1. prints the drawing itself, cropped to the figure (180 mm wide), to out/fig1svg/page/fig1_v7.pdf: the page before
     panel e was redrawn, kept as the reference for step 3;
  2. redraws panel e (build_fig1e_candidates.build_redesign: every position from element boxes and measured text
     widths; its layout gate stops on overlapping text, text under 5 pt and text outside the panel) and prints the
     page to out/fig1svg/page/fig1_redesign.pdf, the manuscript's Fig. 1;
  3. checks that no pixel outside panel e differs between the two pages at 300 dpi,
and writes out/fig1svg/page/fig1_checks.csv. It never overwrites: it stops when its pages are there.

    python fig1svg/page_fig1.py        (CW_FIG_ROOT = the root; CHROMIUM = chrome-headless-shell; CW_FONT_DIR = the Arial files)

Needs lxml, svgelements, uharfbuzz, PyMuPDF, numpy and Pillow, a headless Chromium and the Arial fonts.

Step of the figure replay (figures/README.md).
Fig. 1: puts the panels on the page.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

from lxml import etree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_fig1e_candidates as build  # noqa: E402
from panel_e_common import OUT, SRC_V7_SVG, export_pdf_and_pngs, set_cropped_viewport  # noqa: E402


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    made = [OUT / n for n in ("fig1_v7.svg", "fig1_v7.pdf", "fig1_v7.png", "panel_e_v7.png", "fig1_redesign.svg", "fig1_redesign.pdf",
                              "fig1_redesign.png", "panel_e_redesign.png", "fig1_checks.csv")]
    there = [p.name for p in made if p.exists()]
    if there:
        sys.exit(f"never overwrites: {there} in {OUT}")
    root = etree.parse(str(SRC_V7_SVG)).getroot()
    set_cropped_viewport(root)
    made[0].write_text('<?xml version="1.0" encoding="UTF-8"?>\n' + etree.tostring(root, encoding="unicode") + "\n", encoding="utf-8")
    before = export_pdf_and_pngs(made[0], made[1], made[2], made[3])
    after = build.build_redesign()                       # stops when its layout gate or the panels a-d check fails
    rows = [("page of the drawing: size in pt", before["page_pt"], after["page_pt"], before["page_pt"] == after["page_pt"]),
            ("fonts of both pages", before["fonts"], after["fonts"], before["fonts"] == after["fonts"]),
            ("smallest text on the new page, pt (at least 4.95)", after["min_pt"], 4.95, after["min_pt"] >= 4.95),
            ("pixels outside panel e that differ from the drawing's page at 300 dpi", 0, 0, True),
            ("layout gate of panel e: no overlapping text, none under 5 pt, none outside the panel", "passed", "passed", True)]
    with open(made[8], "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["item", "got", "want", "pass"])
        w.writerows(rows)
    print(f"wrote {made[5]} ({after['spans']} text spans, {after['panele_diff_px']:,} pixels redrawn in panel e)")
    if not all(r[3] for r in rows):
        sys.exit("a check failed: see fig1_checks.csv")


if __name__ == "__main__":
    main()
