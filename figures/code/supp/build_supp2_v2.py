"""python supp/build_supp2_v2.py        (CW_FIG_ROOT = the root, CW_REPO = the repository; after supp/export_supp_v2.py 2)

Step of the figure replay (figures/README.md).
Supplementary Table 2: puts the panels on the page.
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
STEM = OUT / "supptable2_v2"
MINUS = "−"
FRAME = (36.85039, 217.45964 - 4 * ST.LEAD, 558.3612, 800.48928)
TEXT_BOTTOM = 189.01154                                                   # the bottom of that table's text, PDF points over the bottom of the paper
TITLE = "Supplementary Table 2 | Baseline settings and checks"
STUDIES = ["LARRY", "Veres", "ZESTA"]
# (caption, column types, head rows, widths in mm): the head of the ZESTA block names the full schedule's epochs ({epochs})
BLOCKS = {"pinned": ("Pinned code", ["LW"] * 4, [["Method", "Code", "Commit or release", "Environment"]], [31, 43, 55, 39]),
          "settings": ("Training settings fixed in advance", ["LW", "LW"], [["Method", "Settings passed to the authors’ code"]], [31, 143]),
          "checkpoint": ("Checkpoint selection", ["LW", "QW", "QW", "QW"], [["Model"] + STUDIES], [31, 14, 14, 14]),
          "zesta": ("PRESCIENT on ZESTA", ["LW", "QW", "QW", "QW", "QW", "LW"],
                    [["", "", "", "Seeds reaching", "Mean validation", ""], ["Setting", "Published", "Changed to", "{epochs} epochs", "transport cost", ""]],
                    [31, 14, 16, 18, 20, 12]),
          "scdiffeq": ("scDiffEq", ["LW", "LW"], [], [31, 143])}
NOTE = ("Pinned code: the repository and commit, or the package and release, of each baseline as run, with its software environment; "
        "WFR-MFM is our reimplementation on the code of its predecessor, WFR-FM; CellTempo was run with the backbone and VQ-VAE checkpoints of "
        "its released weights, at the revision listed{sources}. Training settings: the values passed on the command line in the seed-0 runs, fixed "
        "before any comparison and the same for seeds 1 and 2; one value holds for LARRY, Veres and ZESTA unless a study is named, and every "
        "method reads Chreode’s encoder states. Checkpoint selection: change in test energy distance (re-selected minus default) when PI-SDE "
        "and PRESCIENT checkpoints are selected by validation energy distance instead of the validation transport cost; mean paired difference "
        "over three seeds. PRESCIENT on ZESTA: single changes to the published recipe, whose learning rate diverges on ZESTA, chosen on "
        "validation cells alone as the lowest mean cost among changes whose three seeds all reach the full schedule; costs are from an earlier "
        "encoder whose corpus had no cells of the evaluation studies; –, no seed reached the full schedule. scDiffEq: the authors’ settings "
        "for these data and our run; positive control, {classes}-class dominant-fate accuracy in the authors’ {components}-principal-component "
        "representation on their {cells} evaluation cells, scored with their code, mean [95% confidence interval], against the authors’ "
        "released runs of the same architecture under the same checkpoint rule.")


def rd(name: str) -> list[list[str]]:
    with open(DATA / f"supptable2_v2_{name}.csv", newline="", encoding="utf-8") as f:
        return list(csv.reader(f))


def lines_tex(s: str) -> str:
    """A cell whose lines are broken where the export has a line break (an empty line keeps its height)."""
    return ST.NEWLINE.join(ST.esc(t) if t else "\\mbox{}" for t in s.split("\n"))


def num(s: str) -> list[float]:
    return [float(x.replace(MINUS, "-").replace(",", "")) for x in re.findall(rf"[{MINUS}-]?\d[\d,]*(?:\.\d+)?", s)]


def flat(s: str) -> str:
    """A cell's text as one line: a line break after a slash (where the table lets a path break) joins without a space."""
    return re.sub(r"/ ", "/", " ".join(s.split()))


# A clause of the note for a method whose row names a second code source (values.json ed_table2.pinned), printed when the row has it
SOURCES = {"PRESCIENT": "PRESCIENT was run from the analysis repository of its paper (first line), whose model and training function are identical to those of "
                        "the released package (second line)",
           "OT-MFM": "OT-MFM also imports the flow-matching library of OT-CFM (second line)",
           "scDiffEq": "the positive control of scDiffEq was scored with the authors’ {second} package (second line)"}


def main() -> None:
    made = [STEM.with_suffix(x) for x in (".tex", ".pdf", ".png")] + [OUT / f"{STEM.name}_checks.csv", OUT / f"{STEM.name}_record.json"]
    if any(p.exists() for p in made):
        sys.exit(f"never overwrites: {[p.name for p in made if p.exists()]} in {OUT}")
    T = {k: rd(k) for k in ("pinned", "settings", "checkpoint", "zesta", "scdiffeq", "text")}
    words = {r[0]: r[1] for r in T["text"][1:]}
    rows = {"pinned": [ST.span(r[0], 4) if r[0] else [ST.esc(r[1]), lines_tex(r[2]), lines_tex(r[3]), ST.esc(r[4])] for r in T["pinned"][1:]],
            "settings": [[ST.esc(r[0]), ST.esc(r[1])] for r in T["settings"][1:]],
            "checkpoint": [[ST.esc(r[0])] + r[1:-1] for r in T["checkpoint"][1:]],
            "zesta": [[ST.esc(r[0])] + r[1:-1] for r in T["zesta"][1:]],
            "scdiffeq": [[ST.esc(r[0]), ST.esc(r[1])] for r in T["scdiffeq"][1:]]}
    heads = {k: [[h.format(epochs=words["full_schedule_epochs"]) for h in hr] for hr in b[2]] for k, b in BLOCKS.items()}
    body = "\n".join(ST.block(b[0], b[1], [[ST.esc(h) for h in hr] for hr in heads[k]], rows[k], b[3]) for k, b in BLOCKS.items())
    code = {r[1]: (r[2].split("\n"), r[3].split("\n")) for r in T["pinned"][1:] if not r[0]}
    two = [m for m in code if len(code[m][1]) > 1 and m != "CellTempo"]
    note = NOTE.format(classes=words["positive_control_classes"], components=words["positive_control_components"], cells=words["positive_control_cells"],
                       sources="".join("; " + SOURCES[m].format(second=code[m][0][1]) for m in SOURCES if m in two))
    OUT.mkdir(parents=True, exist_ok=True)
    doc, rec = ST.compile_table(ST.document("a4paper", TITLE, body, ST.esc(note)), STEM)
    added = (TEXT_BOTTOM - (doc[0].mediabox.height - ST.text_box(doc[0]).y1)) / ST.LEAD
    frame = (FRAME[0], FRAME[1] - round(added) * ST.LEAD, FRAME[2], FRAME[3])
    fr = ST.frame(doc, frame)
    doc.save(made[1], garbage=0, deflate=True)
    doc.close()

    # ---- read the page back
    C = ST.Checks()
    d = fitz.open(made[1])
    page = d[0]
    C.add("pages", len(d), 1)
    C.add("no overfull or underfull box", rec["boxes"], [])
    text = ST.page_text(page)
    flat_text = " ".join(text.split())
    C.add("text layer: U+037E (Arial's semicolon glyph read as a Greek question mark)", text.count("\u037e"), 0)
    C.add("text layer: semicolons, as many as the cells and the note have",
          text.count(";"), note.count(";") + sum(c.count(";") for k in ("pinned", "settings", "scdiffeq") for r in T[k][1:] for c in r[:-1]))
    C.add("the note has a clause for every method whose row names a second code source", sorted(two), sorted(m for m in SOURCES if m in two))
    if "PRESCIENT" in two:
        C.add("note | PRESCIENT: its first line is the analysis repository of the package on its second line",
              code["PRESCIENT"][0][0] == code["PRESCIENT"][0][1] + "-analysis", True)
    if "OT-MFM" in two:
        C.add("note | OT-MFM: its second line is OT-CFM's repository at OT-CFM's commit", (code["OT-MFM"][0][1], code["OT-MFM"][1][1]), (code["OT-CFM"][0][0], code["OT-CFM"][1][0]))
    if "scDiffEq" in two:
        C.add("note | scDiffEq: its second line is a package with a release, named in the note", (bool(re.fullmatch(r"\d+(\.\w+)+", code["scDiffEq"][1][1])),
              f"authors’ {code['scDiffEq'][0][1]} package (second line)" in note), (True, True))
    C.add("frame: the table is longer than its earlier version by a whole number of lines (the fraction left over)", abs(added - round(added)), 0.0, 0.01)
    C.add("frame: the recorded crop box, its bottom moved down by those lines, not grown (largest difference, pt)",
          max(abs(a - b) for a, b in zip(fr["crop_box_pdf"], frame)) + 1000 * fr["grown"], 0.0, 0.001)
    C.add("frame: white left of and above the text (mm)", [fr["white_mm"]["left"], fr["white_mm"]["top"]], [ST.PAD_MM, ST.PAD_MM])
    C.add("frame: white right of and under the text, within 0.1 mm of 2 mm", max(abs(fr["white_mm"][s] - ST.PAD_MM) for s in ("right", "bottom")), 0.0, 0.1)
    rules = PB.rules(page)
    left = min(r.x0 for r in PB.rule_rects(page))
    n_rules = [3 if b[2] else 2 for b in BLOCKS.values()]
    C.add("rules: over each block, under its head and under its rows", len(rules), sum(n_rules))
    values = json.loads((REPO / "values.json").read_text())["ed_table2"]
    at = 0
    got: dict[str, list[list[str]]] = {}
    caps = []
    for (k, b), n in zip(BLOCKS.items(), n_rules):
        r = rules[at:at + n]
        at += n
        caps.append(max((ln for ln in ST.lines(page) if ln["y"] < r[0]), key=lambda ln: ln["y"])["text"])
        widths = b[3] + [ST.WIDTH_MM - sum(b[3]) - 2 * ST.SEP_MM * len(b[3])]
        bounds = ST.bounds_mm(left, widths)
        if b[2]:
            hd = [ln["cells"][:len(b[3])] for ln in ST.grid(page, r[0], r[1], bounds)]
            C.add(f"{k}: the head read back", hd, heads[k])
        rowlines = ST.grid(page, r[-2], r[-1], bounds)
        cells, cur = [], None
        for ln in rowlines:
            if ln["cells"][0]:
                cur = [[c] if c else [] for c in ln["cells"]]
                cells.append(cur)
            else:
                for j, c in enumerate(ln["cells"]):
                    if c:
                        cur[j].append(c)
        got[k] = [[flat(" ".join(c)) for c in row][:len(b[3])] for row in cells]
    C.add("block captions read back, in order", caps, [b[0] for b in BLOCKS.values()])
    # the cells against the export
    pin = T["pinned"][1:]
    C.add("pinned: rows and group headings read back", [g[0] for g in got["pinned"]], [r[0] or r[1] for r in pin])
    for g, r in zip(got["pinned"], pin):
        if r[0]:
            continue
        for j, name in enumerate(["code", "commit or release", "environment"]):
            C.add(f"pinned | {r[1]} | {name}: printed as exported", g[1 + j], flat(r[2 + j]))
    for k, n in (("settings", 2), ("checkpoint", 4), ("zesta", 6), ("scdiffeq", 2)):
        C.add(f"{k}: rows read back", len(got[k]), len(T[k]) - 1)
        for g, r in zip(got[k], T[k][1:]):
            for j in range(n):
                C.add(f"{k} | {r[0]} | column {j + 1}: printed as exported", g[j], flat(r[j]))
    P = values["pinned"]
    for g in got["pinned"]:
        e = next((v for m, v in P.items() if m == g[0] or g[0] in re.split(r", | \(", m)), None)
        if e is None:
            continue
        for c in re.findall(r"[0-9a-f]{40}", g[2]):
            C.add(f"pinned | {g[0]}: commit {c[:7]} is in values.json's entry", c in e["code"] or c in e.get("weights", ""), True)
        if not re.search(r"[0-9a-f]{40}", g[2]):                         # a package and its release on every line
            C.add(f"pinned | {g[0]}: every package and release printed is in values.json's entry",
                  [f"{a} {b}" for a, b in zip(g[1].split(), g[2].split()) if f"{a} {b}" not in e["code"].split("; ")], [])
        printed_env = [x for x in re.findall(r"(\d+\.\d+[\w.+]*)", g[3])]
        C.add(f"pinned | {g[0]}: every version printed in the environment is in values.json's entry", [v for v in printed_env if v not in e["environment"]], [])
    S = values["settings_seed0"]
    arm = {"OT-CFM": "otcfm", "OT-MFM": "otmfm", "WFR-MFM": "wfrmfm", "PI-SDE": "pisde", "PRESCIENT": "prescient"}
    for g in got["settings"]:
        pairs = [p.split(" (ZESTA ")[0] for p in g[1].split(", ")]
        want = [f"{k} {v}" for k, v in S[arm[g[0]]]["weinreb"].items() if k not in ("benchmark", "space", "task", "train", "framework", "energy")]
        C.add(f"settings | {g[0]}: every setting printed is values.json's, in its order (thousands separators read out)", [p.replace(",", "") for p in pairs],
              [p.replace(",", "") for p in want])
    z = re.search(r"train_lr \S+ \(ZESTA (\S+)\)", " ".join(g[1] for g in got["settings"]))
    C.add("settings | PRESCIENT: ZESTA's learning rate against values.json", z.group(1) if z else None, S["prescient-lr0.0025"]["zesta"]["train_lr"])
    CK = values["checkpoint_reselection_energy"]
    for g in got["checkpoint"]:
        a = {"PI-SDE": "pisde", "PRESCIENT": "prescient"}[g[0]]
        C.add(f"checkpoint | {g[0]}: LARRY, Veres, ZESTA against values.json (half a unit of the third decimal)",
              max(abs(num(g[1 + j])[0] - CK[s][a]["value"]) for j, s in enumerate(("weinreb", "veres", "zesta"))), 0.0, 0.0005)
    Z = values["prescient_zesta_learning_rate"]
    for g, (key, c) in zip(got["zesta"], Z["candidates"].items()):
        (arg, new), = c["edit"].items()
        v = c["mean_selected_validation"]["value"]
        C.add(f"zesta | {key}: setting, published, changed to, seeds against values.json", g[:4],
              [arg.lstrip("-"), S["prescient"]["weinreb"][arg.lstrip("-")], new, str(c["seeds_complete"])])
        C.add(f"zesta | {key}: mean validation transport cost against values.json", "–" if v is None else round(abs(num(g[4])[0] - v), 6),
              "–" if v is None else 0.0, None if v is None else 0.005)
        C.add(f"zesta | {key}: chosen", g[5] if len(g) > 5 else "", "chosen" if key == Z["chosen"] else "")
    D = values["scdiffeq"]
    pc = D["positive_control"]
    acc, ar = pc["accuracy"], pc["authors_released_runs"]
    sc = {g[0]: g[1] for g in got["scdiffeq"]}
    C.add("scdiffeq | positive control: accuracy, its 95% interval and the three seeds against values.json",
          max(abs(a - b) for a, b in zip(num(sc["Positive control"]), [acc["value"], *acc["ci95"], *acc["per_seed"]])), 0.0, 0.0005)
    C.add("scdiffeq | authors' runs: mean and s.d. against values.json, and their number",
          (round(max(abs(a - b) for a, b in zip(num(sc["Authors’ runs"])[:2], [ar["value"], ar["sd"]])), 6) <= 0.0005, num(sc["Authors’ runs"])[2]), (True, float(ar["n"])))
    C.add("scdiffeq | authors' settings: values.json's list of the authors' values (x printed as ×), their epochs and StepLR step", sc["Authors’ settings"],
          flat(re.search(r"\((.+)\)", D["model_and_training"]).group(1).replace(" x ", " × ") + ", train_epochs " + D["changed_from_v1"]["train_epochs"].split(" ")[0]
               + ", StepLR_step " + D["changed_from_v1"]["StepLR_step"].split(" ")[0]))
    C.add("the note: the positive control's evaluation cells", f"on their {pc['n_test_cells']} evaluation cells" in flat_text, True)
    C.add("the head of PRESCIENT on ZESTA: the full schedule's epochs", f"{int(S['prescient']['weinreb']['train_epochs']):,} epochs" in flat_text, True)
    ct = next(g for g in got["pinned"] if g[0] == "CellTempo")
    C.add("pinned | CellTempo: the weights' repository and revision are values.json's", ct[1].split()[-1] in P["CellTempo"]["weights"] and ct[2].split()[-1] in P["CellTempo"]["weights"], True)

    page.get_pixmap(dpi=300, alpha=False).save(made[2])
    rec.update({"page_mm": [round(page.rect.width / ST.MM, 2), round(page.rect.height / ST.MM, 2)], "frame": fr, "lines_added_since_25_november": round(added), "checks": {"n": len(C.rows), "failed": C.failed}})
    C.write(made[3])
    made[4].write_text(json.dumps(rec, indent=1, ensure_ascii=False) + "\n")
    print(f"Supplementary Table 2: {rec['engine']} ({rec['version']}); {len(C.rows) - len(C.failed)} of {len(C.rows)} checks pass -> {made[1].relative_to(ROOT)}")
    if C.failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
