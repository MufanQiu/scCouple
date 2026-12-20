"""The manuscript's pages with group names in bold and a rule between groups.

Reads the manuscript's figure PDFs and writes `<stem>_groupnames.pdf` for every page that
has a panel with named row groups, plus `group_names_record.json` (what was changed where, and the checks).
`group_names.py` does the work and explains the style.

    python group_names_pages.py <folder with fig4.pdf, fig6.pdf, edfig7.pdf> <output folder>

Panels:
  Fig. 4a          names on their own rows: Snapshot baselines, References
  Fig. 6f          names in a left column, three groups; the first name wraps to three lines so that it stays clear of
                   the gene names
  Extended Data Fig. 7a   names on their own rows: Bandwidth, Source penalty, Target penalty, Samples, Growth rate, Round 2
  Extended Data Fig. 7c   names in a left column, centred on their groups: Round 0, Round 1, Round 2, No rotation term
  Extended Data Fig. 7e   names in a left column, three groups; the first name wraps to two lines
The first group of a panel gets no rule unless a row stands above it (Fig. 4a, Extended Data Fig. 7a).
The bracket labels of Fig. 4c are not row labels and are left as they are.

Not done: Extended Data Fig. 1c (WOT, Lineage-supervised (LARRY), names on their own rows). In bold the second name is
82.7 pt wide and its label column 82.8 pt, so it would touch the vertical axis; `restyle` stops on it. The panel needs
a label column about 3 pt wider (or the name on two lines with the first row moved down) from its own script.

Step of the figure replay (figures/README.md).
Fig. 6: edits the page of the previous step in place (CW_BASE_PAGE) and writes the changed page.
Extended Data Fig. 7: edits the page of the previous step in place (CW_BASE_PAGE) and writes the changed page.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from group_names import check, restyle  # noqa: E402

PAGES = {
    "fig4": [
        {"panel": (0, 0, 310, 136), "name": "a", "groups": [
            {"old": ["Snapshot baselines"], "rule": "above_name"},
            {"old": ["References"], "rule": "above_name"},
        ]},
    ],
    "fig6": [
        {"panel": (0, 364.5, 510.3, 517), "name": "f", "groups": [
            {"old": ["Transcription factors", "with perturbation studies"], "new": ["Transcription factors", "with perturbation", "studies"], "rule": None},
            {"old": ["Factors perturbed", "in PRESCIENT"], "rule": "above_name"},
            {"old": ["Other genes of the", "marker score"], "rule": "above_name"},
        ]},
    ],
    "edfig7": [
        {"panel": (0, 12, 510.3, 190), "name": "a", "groups": [
            {"old": [t], "rule": "above_name"} for t in ("Bandwidth", "Source penalty", "Target penalty", "Samples", "Growth rate", "Round 2")
        ]},
        {"panel": (0, 465, 320, 616), "name": "d", "groups": [
            {"old": ["Transcription factors with perturbation studies"], "new": ["Transcription factors", "with perturbation studies"], "rule": None},
            {"old": ["Factors perturbed in PRESCIENT"], "rule": "above_name"},
            {"old": ["Other genes of the marker score"], "rule": "above_name"},
        ]},
    ],
}


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    src_dir, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    record = {}
    for stem, panels in [(s_, p_) for s_, p_ in PAGES.items() if s_ in __import__("os").environ.get("CW_JOBS", ",".join(PAGES)).split(",")]:
        src, dst = Path(__import__("os").environ["CW_BASE_PAGE"]) if __import__("os").environ.get("CW_BASE_PAGE") else src_dir / f"{stem}.pdf", out / f"{stem}_groupnames.pdf"
        rec = restyle(src, dst, panels)
        rec["check"] = check(src, dst, rec)
        record[stem] = rec
    (out / "group_names_record.json").write_text(json.dumps(record, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
