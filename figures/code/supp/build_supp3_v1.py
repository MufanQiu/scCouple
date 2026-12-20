"""python supp/build_supp3_v1.py        (CW_FIG_ROOT = the root, CW_REPO = the repository; after supp/export_supp_v2.py 3)

Reads data/supp/supptable3_v2_{energy,best,text}.csv and typesets them with the tables' setting (supp/supp_tex.py): an A4 page,
two blocks (energy distance of each model, mean and s.d. over three seeds; Chreode (pretrained) minus the best published model,
paired by seed, with its 95% interval) and the note, compiled with tectonic from its local cache. The page is not cropped: the
manuscript's page is the whole A4 sheet. The wording (title, captions, column and row heads, the note) is this script's; the
number words in it (six time courses, three seeds, 2 degrees of freedom) are read from the export.

Step of the figure replay (figures/README.md).
Supplementary Table 3: puts the panels on the page.
"""
from __future__ import annotations

import csv
import json
import os
import re
import sys
from pathlib import Path

import fitz

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "common"))
import page_bands as PB                                                   # noqa: E402
import supp_tex as ST                                                     # noqa: E402

ROOT, REPO = Path(os.environ["CW_FIG_ROOT"]), Path(os.environ["CW_REPO"])
DATA, OUT = ROOT / "data/supp", ROOT / "out/supp/page"
STEM = OUT / "supptable3_v1"
MINUS = "−"
WIDTHS = [30.0] + [21.5] * 6                                              # mm: the row heads, then one column per time course
COLS = ["LW"] + ["QW"] * 6


def rd(name: str) -> list[list[str]]:
    with open(DATA / f"supptable3_v2_{name}.csv", newline="", encoding="utf-8") as f:
        return list(csv.reader(f))


def rows_of(lines: list[dict]) -> list[list[str]]:
    """Table rows from grid lines: a line with only a row head continues the row above (a row head broken over two lines)."""
    out: list[list[str]] = []
    for ln in lines:
        if any(ln["cells"][1:]) or not out:
            out.append(list(ln["cells"]))
        else:
            out[-1] = [(a + " " + b).strip() for a, b in zip(out[-1], ln["cells"])]
    return out


def num(s: str) -> list[float]:
    return [float(x.replace(MINUS, "-")) for x in re.findall(rf"[{MINUS}-]?\d+\.\d+", s)]


def main() -> None:
    made = [STEM.with_suffix(x) for x in (".tex", ".pdf", ".png")] + [OUT / "supptable3_v1_checks.csv", OUT / "supptable3_v1_record.json"]
    if any(p.exists() for p in made):
        sys.exit(f"never overwrites: {[p.name for p in made if p.exists()]} in {OUT}")
    energy, best, words = rd("energy"), rd("best"), {r[0]: r[1] for r in rd("text")[1:]}
    heads = energy[0][1:-1]
    rows1 = [[ST.esc(r[0])] + r[1:-1] for r in energy[1:]]
    rows2 = [[ST.esc(c) for c in r[:-1]] for r in best[1:]]
    published = [r[0] for r in energy[1:] if not r[0].startswith("Chreode")]
    body = "\n".join([
        ST.block(f"Energy distance to the test cells, mean ± s.d. over {words['seeds']} seeds", COLS, [["Method"] + heads], rows1, WIDTHS, fill=False),
        ST.block(f"Chreode (pretrained) {MINUS} best published model, paired by seed", COLS, [[""] + heads], rows2, WIDTHS, fill=False)])
    note = (f"{words['time_courses'].capitalize()} time courses chosen before any result and run with the protocol of Fig.~2a: the test cells of the "
            "first time point generate every later observed time point, and the energy distance between predicted and test cells is averaged over the "
            "later time points (lower is better). Methods as in Fig.~2a, retrained on the same encoder states. Best published model, the lowest mean "
            f"among {', '.join(published[:-1])} and {published[-1]}. Difference, Chreode (pretrained) minus that model, paired by seed, with a "
            f"\\textit{{t}} 95\\% confidence interval (CI) over the {words['seeds']} seeds ({words['degrees_of_freedom']} degrees of freedom), which "
            "reflects training-seed variation only.")
    title = f"Supplementary Table 3 | {words['time_courses'].capitalize()} further time courses"
    OUT.mkdir(parents=True, exist_ok=True)
    doc, rec = ST.compile_table(ST.document("a4paper", title, body, note), STEM)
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
    C.add("text layer: minus signs are U+2212", text.count("-0."), 0)
    rules = PB.rules(page)
    C.add("rules: over, under the head and under the rows of each block", len(rules), 6)
    bounds = ST.bounds_mm(min(r.x0 for r in PB.rule_rects(page)), WIDTHS)
    values = json.loads((REPO / "values.json").read_text())["suppds"]["datasets"]
    keys = list(values)
    for (top, mid, bottom), table, name in (((rules[0], rules[1], rules[2]), energy, "energy distance"), ((rules[3], rules[4], rules[5]), best, "best published model")):
        head = ST.grid(page, top, mid, bounds)
        C.add(f"{name}: the head read back", [ln["cells"] for ln in head], [["Method" if name == "energy distance" else ""] + heads])
        got = rows_of(ST.grid(page, mid, bottom, bounds))
        C.add(f"{name}: rows read back", len(got), len(table) - 1)
        for g, want in zip(got, table[1:]):
            for j, h in enumerate(heads):
                C.add(f"{name} | {want[0]} | {h}: printed as exported", g[1 + j], want[1 + j])
            C.add(f"{name} | {want[0]}: row head", g[0], want[0])
    # every number on the page against values.json
    key = {r[0]: re.search(r"methods\.(\w+)$", r[-1]).group(1) for r in energy[1:]}
    for cells in rows_of(ST.grid(page, rules[1], rules[2], bounds)):
        g = {"cells": cells}
        m = key[g["cells"][0]]
        for j, k in enumerate(keys):
            e = values[k]["methods"][m]
            C.add(f"energy distance | {g['cells'][0]} | {heads[j]}: mean and s.d. against values.json (half a unit of the third decimal)",
                  max(abs(a - b) for a, b in zip(num(g["cells"][1 + j]), (e["value"], e["sd"]))), 0.0, 0.0005)
    lines = [{"cells": c} for c in rows_of(ST.grid(page, rules[4], rules[5], bounds))]
    names = {r[0]: re.search(r"methods\.(\w+)$", r[-1]).group(1) for r in energy[1:]}
    for j, k in enumerate(keys):
        rd_ = values[k]["readings"]["pretrained_minus_best"]["energy"]
        model = names[lines[0]["cells"][1 + j]]
        C.add(f"best published model | {heads[j]}: the model values.json names", model, values[k]["readings"]["best_baseline"]["energy"])
        C.add(f"best published model | {heads[j]}: the lowest mean of {len(published)} published models", model,
              min((names[n] for n in published), key=lambda x: values[k]["methods"][x]["value"]))
        C.add(f"difference | {heads[j]}: against values.json", abs(num(lines[1]["cells"][1 + j])[0] - rd_["value"]), 0.0, 0.0005)
        C.add(f"95% CI | {heads[j]}: both ends against values.json", max(abs(a - b) for a, b in zip(num(lines[2]["cells"][1 + j]), rd_["ci95"])), 0.0, 0.0005)
        C.add(f"difference | {heads[j]}: Chreode (pretrained) minus {lines[0]['cells'][1 + j]}", (rd_["first"], rd_["second"]), ("pretrained", model))
    words_on_page = " ".join(text.split())
    C.add("title and note name the number of time courses", (f"{words['time_courses'].capitalize()} further time courses" in words_on_page,
          f"{words['time_courses'].capitalize()} time courses chosen" in words_on_page, len(keys)), (True, True, len(keys)))
    C.add("the note: seeds and degrees of freedom", f"over the {words['seeds']} seeds ({words['degrees_of_freedom']} degrees of freedom)" in words_on_page, True)

    page.get_pixmap(dpi=300, alpha=False).save(made[2])
    rec.update({"page_mm": [round(page.rect.width / ST.MM, 2), round(page.rect.height / ST.MM, 2)], "crop": "none (the A4 sheet)",
                "checks": {"n": len(C.rows), "failed": C.failed}})
    C.write(made[3])
    made[4].write_text(json.dumps(rec, indent=1, ensure_ascii=False) + "\n")
    print(f"Supplementary Table 3: {rec['engine']} ({rec['version']}); {len(C.rows) - len(C.failed)} of {len(C.rows)} checks pass -> {made[1].relative_to(ROOT)}")
    if C.failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
