"""Supplementary Table 2 with a row for CellTempo under "Pinned code".

  1. the page is cut in the white under the row of CoSpar and everything below moves down by the new row's lines (common/page_bands.py);
  2. the row is typeset with the tables' own LaTeX setting (supp/supp_tex.py) and placed in the opening, its first baseline one
     line pitch under CoSpar's, its columns on the page's columns;
  3. the note under the table is typeset again with half a sentence on CellTempo's weights added to its first sentence, and
     takes the place of the old note; the page grows by the lines added.

Control: every row of "Pinned code" and the note as they stand are typeset the same way and compared with the page, character
by character (the same characters in order, each within 0.02 pt of its place on the page). This shows that the setting used
here is the page's. (Pixels are not compared for the control: the two typesettings write positions that differ in the third
decimal of a point, and a renderer snaps thin strokes to whole pixels.)

Checks on the new page: the words above the cut are where they were; the words between the cut and the note are the same words
one row lower; the rules likewise; at a zoom where the shift is a whole number of pixels, the pixels above the cut are
identical and the pixels below are identical after the shift; the new row's cells are the cells below; fonts are Arial only.

    python supp_table2_celltempo_v1.py <the manuscript's figures/supptable2.pdf> <output folder> [values.json]

values.json defaults to this repository's values.json.

Writes supptable2.pdf, supptable2.png (300 dpi), supptable2_pieces.tex and supptable2_control.tex (the typeset sources),
supptable2_gates.csv and supptable2_record.json. Never overwrites.

Part of the figure replay; see figures/README.md.
"""
from __future__ import annotations

import csv
import json
import re
import subprocess
import sys
from pathlib import Path

import fitz
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "common"))
import page_bands as PB                                                   # noqa: E402
import supp_tex as ST                                                     # noqa: E402

VALUES = HERE.parents[2] / "data" / "values.json"
AFTER, METHOD = "CoSpar", "CellTempo"
SHOWN = {"Python": "Python", "torch": "PyTorch", "transformers": "Transformers", "diffusers": "Diffusers", "numpy": "NumPy"}   # printed, under the table's names
NOTE_AT = "WFR-FM."                                                       # the end of the note's sentence on pinned code
NOTE_ADD = "; CellTempo was run with the backbone and VQ-VAE checkpoints of its released weights, at the revision listed"
HEAD = ["Method", "Code", "Commit or release", "Environment"]
MM = 72 / 25.4
GATES: list[tuple] = []


def gate(item: str, got, want, tol: float | None = None) -> bool:
    ok = (abs(got - want) <= tol) if tol is not None else (got == want)
    GATES.append((item, got, want, "pass" if ok else "FAIL"))
    print(("ok   " if ok else "FAIL ") + f"{item}: {got} (want {want}{'' if tol is None else f' within {tol}'})")
    return ok


def words(page, y0: float, y1: float) -> list[tuple]:
    return sorted((w for w in page.get_text("words") if y0 <= (w[1] + w[3]) / 2 < y1), key=lambda w: (round(w[3], 1), w[0]))


def row_of(values: dict) -> dict:
    e = values["ed_table2"]["pinned"][METHOD]
    repo, commit = re.fullmatch(r"(\S+) `([0-9a-f]{40})`", e["code"]).groups()
    where, weights, revision = re.match(r"(Hugging Face \w+) (\S+) `([0-9a-f]{40})`", e["weights"]).groups()
    have = dict(x.rsplit(" ", 1) for x in e["environment"].removeprefix("its own: ").split(", "))
    return {"method": METHOD, "code": [repo, f"weights: {where}", weights], "commit": [commit, "", revision],
            "environment": "own: " + ", ".join(f"{SHOWN[k]} {have[k]}" for k in SHOWN), "not_printed": [f"{k} {v}" for k, v in have.items() if k not in SHOWN],
            "weights_entry": e["weights"]}


def cells_of(row: list[dict], colx: list[float]) -> list[list[str]]:
    """The lines of each cell of a row on the page: a span belongs to the column it starts in."""
    out = [["" for _ in row] for _ in colx]
    for i, ln in enumerate(row):
        for x0, _x1, text, _font in ln["spans"]:
            c = max(j for j, x in enumerate(colx) if x <= x0 + 0.5)
            out[c][i] = (out[c][i] + " " + text).strip()
    for col in out:
        while col and not col[-1]:
            col.pop()
    return out


def cell_tex(lines: list[str]) -> str:
    return ST.NEWLINE.join(ST.esc(t) if t else "\\mbox{}" for t in lines)


def main(src_pdf: Path, out: Path, values: Path = VALUES) -> None:
    ROW = row_of(json.loads(Path(values).read_text()))
    out.mkdir(parents=True, exist_ok=True)
    P = {k: out / f"supptable2{v}" for k, v in (("pdf", ".pdf"), ("png", ".png"), ("pieces", "_pieces.tex"), ("control", "_control.tex"), ("gates", "_gates.csv"),
                                                 ("record", "_record.json"))}
    for p in P.values():
        if p.exists():
            sys.exit(f"{p} exists; never overwrite")
    src = fitz.open(src_pdf)
    gate("the manuscript's table: pages", len(src), 1)
    page = src[0]
    W, H = page.rect.width, page.rect.height
    L, RU = PB.lines(page), PB.rules(page)
    gate("the title", L[0]["text"].startswith("Supplementary Table 2 |"), True)
    gate("no row for CellTempo yet", "CellTempo" in page.get_text(), False)
    gate("the note's half sentence names the two checkpoints the registered entry names", ("backbone and VQ-VAE checkpoints" in NOTE_ADD,
         "two checkpoints only: backbone" in ROW["weights_entry"], "; VQ-VAE " in ROW["weights_entry"]), (True, True, True))

    # ---- the block "Pinned code": its columns and rows
    head = [ln for ln in L if RU[0] < ln["y"] < RU[1]]
    gate("the block's header", [s[2] for s in head[0]["spans"]] if len(head) == 1 else head, HEAD)
    colx = [s[0] for s in head[0]["spans"]]
    widths = [round((colx[i + 1] - colx[i]) / MM - 2 * ST.SEP_MM, 2) for i in range(3)]
    widths.append(round(ST.WIDTH_MM - (colx[3] - colx[0]) / MM - 2 * ST.SEP_MM, 2))
    body = [ln for ln in L if RU[1] < ln["y"] < RU[2]]
    rows: list[list[dict]] = []
    for ln in body:
        if abs(ln["spans"][0][0] - colx[0]) < 0.5:
            rows.append([ln])
        else:
            rows[-1].append(ln)
    italic = [r[0]["spans"][0][3].endswith("ItalicMT") for r in rows]
    names = [cells_of(r, colx)[0][0] for r in rows]
    gate("methods with a row (group headings in brackets)", ", ".join(f"[{n}]" if it else n for n, it in zip(names, italic)),
         "OT-CFM, OT-MFM, WFR-MFM, PI-SDE, PRESCIENT, scDiffEq, CoSpar, [Extended Data Fig. 5 only], MIOFlow, TIGON")
    i = names.index(AFTER)
    above, below = rows[i][-1], rows[i + 1][0]
    gate("the line pitch of the block's rows on the page is the setting's (largest difference, pt)", round(max(abs(b["y"] - a["y"] - ST.LEAD) for a, b in zip(body, body[1:])), 4), 0.0, 0.002)
    legend = [ln for ln in L if ln["y"] > RU[-1]]
    gate("no line of the note ends with a hyphen", [ln["text"][-12:] for ln in legend if ln["text"].endswith("-")], [])
    note_old = " ".join(ln["text"] for ln in legend)
    gate("the note has the sentence end the half sentence goes before, once", note_old.count(NOTE_AT), 1)
    note_new = note_old.replace(NOTE_AT, NOTE_AT[:-1] + NOTE_ADD + NOTE_AT[-1])
    gate("words of the note, before and after (limit 300)", (len(note_old.split()), len(note_new.split()), len(note_new.split()) < 300),
         (len(note_old.split()), len(note_old.split()) + len(NOTE_ADD.split()) - 1, True))
    cut_a = PB.cut_between(page, RU[1] + 0.3, body[0]["top"])               # over the first row
    cut_b = PB.cut_between(page, body[-1]["bottom"], RU[2] - 0.3)           # under the last row
    cut1 = PB.cut_between(page, above["bottom"], below["top"])              # where the row goes in
    cut2 = PB.cut_between(page, RU[-1] + 0.3, legend[0]["top"])             # over the note

    # ---- control: the block's rows and the note as they stand, typeset here
    crow = [ST.span(names[k], 4) if italic[k] else [cell_tex(c) for c in cells_of(r, colx)] for k, r in enumerate(rows)]
    over = ST.typeset([ST.row(crow, widths), ST.note(note_old)], P["control"], out / "_control.pdf")
    gate("control: overfull boxes", over, [])
    ctl = fitz.open(out / "_control.pdf")
    ST.semicolons(ctl)
    ca, cb = PB.chars(page, cut_a, cut_b), PB.chars(ctl[0])
    same, dev = PB.same_place(ca, cb)
    gate("control: the block's rows typeset here are the page's characters, in order", (same, len(cb)), (True, len(ca)))
    gate("control: a character of the rows is at most this far from its place on the page (pt)", round(dev, 3), 0.0, 0.02)
    na, nb = PB.chars(page, cut2, H), PB.chars(ctl[1])
    same, dev_n = PB.same_place(na, nb)
    gate("control: the note typeset here is the page's characters, in order, in as many lines", (same, len(nb), len(PB.lines(ctl[1]))), (True, len(na), len(legend)))
    gate("control: a character of the note is at most this far from its place on the page (pt)", round(dev_n, 3), 0.0, 0.02)
    control = {"rows": {"characters": len(ca), "largest_distance_pt": round(dev, 4)}, "note": {"characters": len(na), "lines": len(legend), "largest_distance_pt": round(dev_n, 4)}}

    # ---- the new row and the new note
    new_row = [ST.esc(ROW["method"]), cell_tex(ROW["code"]), cell_tex(ROW["commit"]), ST.esc(ROW["environment"])]
    over = ST.typeset([ST.row([new_row], widths), ST.note(note_new)], P["pieces"], out / "_pieces.pdf")
    gate("the row and the note: overfull boxes", over, [])
    pc = fitz.open(out / "_pieces.pdf")
    n_semi = ST.semicolons(pc)
    rl, nl = PB.lines(pc[0]), PB.lines(pc[1])
    n_row = len(rl)
    gate("lines of the new row", n_row, 3)
    gate("the new row's lines are a line pitch apart (largest difference, pt)", round(max(abs(b["y"] - a["y"] - ST.LEAD) for a, b in zip(rl, rl[1:])), 4), 0.0, 0.002)
    got = cells_of(rl, [x + rl[0]["x0"] - colx[0] for x in colx])
    env_lines = got[3]
    gate("the new row's cells as typeset: method, code, commit", got[:3], [[ROW["method"]], ROW["code"], ROW["commit"]])
    gate("the new row's environment, its lines joined", " ".join(env_lines), ROW["environment"])
    gate("the new row's cells start on the page's columns (largest difference, pt)",
         round(max(abs(s[0] - rl[0]["x0"] - (colx[max(j for j, x in enumerate(colx) if x - colx[0] <= s[0] - rl[0]["x0"] + 0.5)] - colx[0])) for ln in rl for s in ln["spans"][:1]), 3),
         0.0, 0.05)
    right = max(r.x1 for r in PB.rule_rects(page))
    gate("the new row ends inside the table (its right end, the table's; pt)", max(ln["x1"] for ln in rl) - rl[0]["x0"] + colx[0] <= right, True)
    gate("the new note is the old note with the half sentence, word for word", " ".join(ln["text"] for ln in nl), note_new)
    delta, grow = n_row * ST.LEAD, (len(nl) - len(legend)) * ST.LEAD
    H2 = H + delta + grow
    rx, ry = rl[0]["x0"] - colx[0], rl[0]["y"] - (above["y"] + ST.LEAD)
    lx, ly = nl[0]["x0"] - legend[0]["x0"], nl[0]["y"] - (legend[0]["y"] + delta)
    doc = fitz.open()
    pg = doc.new_page(width=W, height=H2)
    PB.put_band(pg, PB.band(src_pdf, 0, cut1))
    PB.put_piece(pg, pc, 0, (rx, cut1 + ry, rx + W, cut1 + delta + ry), (0, cut1))
    PB.put_band(pg, PB.band(src_pdf, cut1, cut2), delta)
    PB.put_piece(pg, pc, 1, (lx, cut2 + delta + ly, lx + W, H2 + ly), (0, cut2 + delta))
    doc.save(P["pdf"], garbage=4, deflate=True)
    doc.close()

    # ---- the new page
    new = fitz.open(P["pdf"])
    q = new[0]
    gate("the new page: pages, width (pt)", (len(new), round(q.rect.width, 3)), (1, round(W, 3)))
    gate("the new page: height grows by the row's lines and the note's added lines (pt)", round(q.rect.height - H, 3), round(delta + grow, 3))
    wa, wb = words(page, 0, cut1), words(q, 0, cut1)
    gate("above the row: the same words in the same places (largest difference, pt)", round(max(max(abs(a[k] - b[k]) for k in range(4)) for a, b in zip(wa, wb)), 3)
         if [w[4] for w in wa] == [w[4] for w in wb] else "other words", 0.0, 0.01)
    wa, wb = words(page, cut1, cut2), words(q, cut1 + delta, cut2 + delta)
    gate("below the row, down to the note: the same words one row lower (largest difference, pt)",
         round(max(max(abs(a[0] - b[0]), abs(a[2] - b[2]), abs(a[1] + delta - b[1]), abs(a[3] + delta - b[3])) for a, b in zip(wa, wb)), 3)
         if [w[4] for w in wa] == [w[4] for w in wb] else "other words", 0.0, 0.01)
    gate("the rules: those above in place, those below one row lower (pt)", [round(r, 2) for r in PB.rules(q)], [round(r + (delta if r > cut1 else 0), 2) for r in RU])
    wr = words(q, cut1, cut1 + delta)
    gate("the row on the page, read back", " ".join(w[4] for w in wr),
         " ".join(" ".join(x for x in ln if x) for ln in zip(*[c + [""] * (n_row - len(c)) for c in ([ROW["method"]], ROW["code"], ROW["commit"], env_lines)])))
    ql = PB.lines(q)
    k = [ln["text"].split()[0] for ln in ql].index(ROW["method"])
    gate("the row's first baseline is one line pitch under CoSpar's, and the heading one under the row's last (differences, pt)",
         round(max(abs(ql[k]["y"] - above["y"] - ST.LEAD), abs(ql[k + n_row]["y"] - ql[k + n_row - 1]["y"] - ST.LEAD)), 4), 0.0, 0.002)
    gate("the line under the row is the heading that was under CoSpar", ql[k + n_row]["text"], below["text"])
    gate("the note on the page, read back", " ".join(w[4] for w in words(q, cut2 + delta, H2)), note_new)
    gate("words on the page: those above, the row, those below, the note, and no others", len(q.get_text("words")),
         len(words(page, 0, cut2)) + len(wr) + len(note_new.split()))
    text = q.get_text()
    gate("the page's text: U+037E", text.count("\u037e"), 0)
    gate("the page's text: semicolons (one more than before, in the note)", text.count(";"), page.get_text().count(";") + 1)
    gate("the page's text: CellTempo (the row and the note)", text.count("CellTempo"), 3)
    gate("fonts", sorted({f[3].split("+")[-1] for f in q.get_fonts()}), sorted({f[3].split("+")[-1] for f in page.get_fonts()}))
    z, n = PB.shift_zoom(delta)
    A, B = PB.raster(page, z), PB.raster(q, z)
    c1 = int(np.floor(cut1 * z))
    gate(f"pixels above the row at {z * 72:.1f} dpi: differing", int((A[:c1] != B[:c1]).sum()), 0)
    a0, a1 = int(np.ceil(cut1 * z)), int(np.floor(cut2 * z))
    gate(f"pixels from the row down to the note, after a shift of {n} pixels: differing", int((A[a0:a1] != B[a0 + n:a1 + n]).sum()), 0)
    band_px = B[a0:a0 + n]
    gate("the opening holds the row (inked pixels)", int((band_px.min(axis=2) < 128).sum()) > 0, True)
    q.get_pixmap(dpi=300, alpha=False).save(P["png"])
    eng = subprocess.run(ST.engine()[:1] + ["--version"], capture_output=True, text=True).stdout.splitlines()[0]
    rec = {"source": "the manuscript's figures/supptable2.pdf", "page_mm_before": [round(W / MM, 2), round(H / MM, 2)], "page_mm_after": [round(W / MM, 2), round(H2 / MM, 2)],
           "row": {"after": AFTER, "from": f"values.json ed_table2.pinned.{METHOD}",
                   "cells": {"method": ROW["method"], "code": ROW["code"], "commit_or_release": ROW["commit"], "environment": env_lines},
                   "environment_listed_but_not_printed": ROW["not_printed"], "lines": n_row, "height_mm": round(delta / MM, 3)},
           "note": {"added": NOTE_ADD, "before_sentence_end": NOTE_AT, "words_before": len(note_old.split()), "words_after": len(note_new.split()),
                    "lines_before": len(legend), "lines_after": len(nl)},
           "cuts_pt": {"under_" + AFTER: round(cut1, 3), "over_the_note": round(cut2, 3)}, "moved_down_pt": round(delta, 4), "column_widths_mm": widths,
           "control": control, "comparison_zoom_dpi": round(z * 72, 3), "shift_pixels": n, "semicolon_entries_rewritten": n_semi, "engine": eng,
           "gates": {"n": len(GATES), "failed": [g[0] for g in GATES if g[3] == "FAIL"]}}
    with open(P["gates"], "w", newline="") as f:
        csv.writer(f).writerows([("item", "got", "want", "result")] + GATES)
    P["record"].write_text(json.dumps(rec, indent=1, ensure_ascii=False))
    for tmp in ("_control.pdf", "_pieces.pdf"):
        (out / tmp).unlink()
    bad = [g for g in GATES if g[3] == "FAIL"]
    print(f"gates: {len(GATES) - len(bad)} of {len(GATES)} pass")
    print(f"page {W / MM:.1f} x {H / MM:.1f} mm -> {W / MM:.1f} x {H2 / MM:.1f} mm; row of {n_row} lines; note {len(legend)} -> {len(nl)} lines")
    if bad:
        sys.exit(1)


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        sys.exit(__doc__)
    main(*(Path(a) for a in sys.argv[1:]))
