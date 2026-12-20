"""Rename the ablation row 'Population objective' to 'No self-coupling' on a finished page, in place.

Fig. 5c (page fig5) or Extended Data Fig. 7d (page edfig7). The page is read from CW_BASE_PAGE (the page the previous step of a
replay wrote); the edited page is written to the path given as the second argument, its checks to <out stem>_checks.csv and a
before/after picture to <out stem>_before_after.png. Never overwrites a file.

    CW_BASE_PAGE=<page.pdf> python replay/edit_rowname_v1.py fig5|edfig7 <out.pdf>

Checks (all must pass, else the script stops with exit status 1 after writing the table):
  0a  the old label, its baseline and its stroke width (0.2 pt) are found once in the panel; the y-axis next to the row names;
  0b  every character of the new label has a width and a ToUnicode entry in the embedded font;
  1   one page, same size, same rasters, page content streams and outer Form XObject unchanged, only the inner form's stream changed;
  2   the page text holds the new label once and the old label nowhere (PyMuPDF);
  3   the new label is ArialMT 6 pt, black, filled and stroked 0.2 pt as one text object; the outline gate (common/outline_gate_v2.py)
      fails nothing and finds as many labels as before; common/font_check.py on the page;
  4   the new label sits on the old baseline, its ink ends within 0.01 pt of the old label's and of the right-aligned rows
      'Deterministic' and 'No cell-cycle regression'; every other word on the page is where it was (within 0.001 pt);
  5   at 600 dpi no pixel outside the box of the old and new labels differs, and some inside do.

Step of the figure replay (figures/README.md).
Fig. 5: edits the page of the previous step in place (CW_BASE_PAGE) and writes the changed page.
Extended Data Fig. 7: edits the page of the previous step in place (CW_BASE_PAGE) and writes the changed page.
"""
from __future__ import annotations

import csv
import json
import os
import re
import sys
from pathlib import Path

import fitz
import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import font_check       # noqa: E402
import outline_gate_v2  # noqa: E402

ARIAL_PATH = os.environ.get("ARIAL", __import__("os").path.join(__import__("os").environ.get("CW_FONT_DIR", "/System/Library/Fonts/Supplemental"), "Arial.ttf"))
TT = TTFont(ARIAL_PATH)
CM, UPM, GLYF = TT.getBestCmap(), TT["head"].unitsPerEm, TT["glyf"]

OLD_LABEL = "Population objective"
NEW_LABEL = "No self-coupling"
OLD_TJ = b"[(Population)-278.00004(objective)]TJ"
SPACE_KERN = -278.00004          # the space kerning cairo wrote for the other row names of both panels
X_MAX = 74.0                     # pt: the row names lie left of this on both pages
MM = 25.4 / 72.0

PAGES = {
    "fig5": {"what": "Fig. 5c", "panel_y_range": (118.0, 205.0), "panel_letters": "abcdef",
             "zoom_clip": fitz.Rect(0.0, 118.0, 165.0, 220.0), "expected_pop_other": 2},     # panel a holds "Population" twice
    "edfig7": {"what": "Extended Data Fig. 7d", "panel_y_range": (385.0, 476.0), "panel_letters": "abcdefgh",
               "zoom_clip": fitz.Rect(0.0, 385.0, 180.0, 492.0), "expected_pop_other": 0},
}


def ink_rect(chars, size: float) -> fitz.Rect:
    """Glyph-outline box of texttrace chars (TrueType glyph boxes of the system Arial at the glyph origins)."""
    r = fitz.Rect()
    for code, _gid, (ox, oy), _bb in chars:
        if code not in CM:
            continue
        g = GLYF[CM[code]]
        if g.numberOfContours:
            r |= fitz.Rect(ox + size * g.xMin / UPM, oy - size * g.yMax / UPM, ox + size * g.xMax / UPM, oy - size * g.yMin / UPM)
    return r


def row_chars(page, y_base: float, rtype: int = 0):
    """Texttrace chars on the baseline y_base (within 0.02 pt) left of X_MAX, and their spans."""
    chars, spans = [], []
    for t in page.get_texttrace():
        if t["type"] != rtype:
            continue
        cs = [c for c in t["chars"] if abs(c[2][1] - y_base) < 0.02 and c[2][0] <= X_MAX]
        if cs:
            chars.extend(cs)
            spans.append(t)
    return chars, spans


def forms_and_font(doc: fitz.Document, page: fitz.Page) -> dict:
    """The Form XObject whose stream shows the old label (inner), the Form XObject that draws it (outer) and the font the label
    is shown in (the last Tf before the label in the inner stream, resolved through the inner form's resources).
    """
    inner = [x for x in range(1, doc.xref_length()) if doc.xref_is_stream(x) and (doc.xref_stream(x) or b"").count(OLD_TJ) == 1]
    if len(inner) != 1:
        sys.exit(f"the old label's text operator is in {len(inner)} streams, expected 1")
    ix = inner[0]
    if doc.xref_get_key(ix, "Subtype") != ("name", "/Form"):
        sys.exit(f"object {ix}, which shows the old label, is not a Form XObject")
    ref = re.compile(rb"/(\S+)\s+%d\s+0\s+R" % ix)
    outer = [x for x in range(1, doc.xref_length()) if x != ix and doc.xref_get_key(x, "Subtype") == ("name", "/Form")
             and ref.search(doc.xref_object(x).encode())]
    if len(outer) != 1:
        sys.exit(f"{len(outer)} Form XObjects draw object {ix}, expected 1")
    s = doc.xref_stream(ix)
    tfs = list(re.finditer(rb"/(\S+)\s+[\d.]+\s+Tf", s[:s.find(OLD_TJ)]))
    if not tfs:
        sys.exit("no font set before the old label")
    fname = tfs[-1].group(1).decode()
    fonts = doc.xref_get_key(ix, "Resources/Font")[1]
    m = re.search(r"/%s\s+(\d+)\s+0\s+R" % re.escape(fname), fonts)
    if not m:
        sys.exit(f"font /{fname} is not in the inner form's resources {fonts}")
    return {"inner": ix, "outer": outer[0], "font": int(m.group(1)), "font_name": fname, "page_contents": page.get_contents()}


def advance_and_ink(doc, font_xref: int, words: list[str], size: float) -> tuple[float, float]:
    """(advance, right ink edge from the origin) in pt of [(w0) SPACE_KERN (w1)...]TJ in the embedded font at `size`."""
    fc = int(doc.xref_get_key(font_xref, "FirstChar")[1])
    widths = [float(x) for x in doc.xref_get_key(font_xref, "Widths")[1].strip("[]").split()]
    x_em, ink = 0.0, -1e9
    for wi, w in enumerate(words):
        if wi > 0:
            x_em += -SPACE_KERN / 1000.0
        for ch in w:
            g = GLYF[CM[ord(ch)]]
            if g.numberOfContours:
                ink = max(ink, (x_em + g.xMax / UPM) * size)
            if widths[ord(ch) - fc] <= 0:
                sys.exit(f"{ch!r} has no width in font object {font_xref}")
            x_em += widths[ord(ch) - fc] / 1000.0
    return x_em * size, ink


def render(pdf: Path, dpi: int, clip: fitz.Rect | None = None) -> np.ndarray:
    pm = fitz.open(pdf)[0].get_pixmap(dpi=dpi, clip=clip, alpha=False)
    return np.frombuffer(pm.samples, np.uint8).reshape(pm.height, pm.width, 3).copy()


def main() -> None:
    if len(sys.argv) != 3 or sys.argv[1] not in PAGES or not os.environ.get("CW_BASE_PAGE"):
        sys.exit(__doc__)
    job = PAGES[sys.argv[1]]
    src, out_pdf = Path(os.environ["CW_BASE_PAGE"]), Path(sys.argv[2])
    stem = out_pdf.with_suffix("")
    out_csv, out_board = Path(f"{stem}_checks.csv"), Path(f"{stem}_before_after.png")
    for p in (out_pdf, out_csv, out_board):
        if p.exists():
            sys.exit(f"{p} exists; this script does not overwrite")
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    rows = []

    def gate(name: str, ok: bool, value) -> None:
        rows.append({"check": name, "pass": bool(ok), "value": json.dumps(value, default=str)})
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {value}")

    sd = fitz.open(src)
    sp = sd[0]
    ylo, yhi = job["panel_y_range"]
    obj = forms_and_font(sd, sp)

    # 0a. the old label, its baseline, its stroke; the y-axis right of the row names; the other rows
    old_words = [w for w in sp.get_text("words") if w[4] in ("Population", "objective") and ylo <= w[1] <= yhi and w[2] <= X_MAX]
    if [w[4] for w in old_words] != ["Population", "objective"]:
        sys.exit(f"old label words in the panel: {[w[4] for w in old_words]}")
    ys = sorted({round(c[2][1], 5) for t in sp.get_texttrace() if t["type"] == 0 for c in t["chars"]
                 if ylo <= c[2][1] <= yhi and c[2][0] <= X_MAX and abs(c[2][1] - old_words[0][3]) < 3.0})
    if len(ys) != 1:
        sys.exit(f"baselines near the old label: {ys}")
    YB = ys[0]
    old_fill, _ = row_chars(sp, YB, 0)
    _, old_stroke_spans = row_chars(sp, YB, 1)
    old_x0 = old_fill[0][2][0]
    old_ink = ink_rect(old_fill, 6.0)
    yax = [d for d in sp.get_drawings() if d["type"] == "s" and d["rect"].width < 0.05 and d["rect"].height > 40
           and 70.0 < d["rect"].x0 < 80.0 and d["rect"].y0 < YB < d["rect"].y1]
    if len(yax) != 1:
        sys.exit(f"{len(yax)} y-axes next to the row names")
    yax_inner = yax[0]["rect"].x0 - yax[0]["width"] / 2.0
    siblings = {}
    for sy in sorted({round(c[2][1], 4) for t in sp.get_texttrace() if t["type"] == 0 for c in t["chars"]
                      if ylo <= c[2][1] <= yhi and c[2][0] <= X_MAX and t["font"].split("+")[-1] == "ArialMT"}):
        sc, _ = row_chars(sp, sy, 0)
        siblings["".join(chr(c[0]) for c in sc)] = {"y": round(sy, 4), "ink_x1": round(ink_rect(sc, 6.0).x1, 4)}
    gate("0a old label found once, stroked 0.2 pt; y-axis found", "".join(chr(c[0]) for c in old_fill) == "Populationobjective"
         and len(old_stroke_spans) == 1 and abs(old_stroke_spans[0]["linewidth"] - 0.2) < 1e-5,
         {"baseline_y": round(YB, 5), "old_ink_x1": round(old_ink.x1, 5), "yax_inner": round(yax_inner, 5), "objects": obj})

    # 0b. the new label's characters in the embedded font
    fx = obj["font"]
    fc = int(sd.xref_get_key(fx, "FirstChar")[1])
    widths = [float(x) for x in sd.xref_get_key(fx, "Widths")[1].strip("[]").split()]
    tu = sd.xref_stream(int(sd.xref_get_key(fx, "ToUnicode")[1].split()[0])).decode("latin1").lower()
    req = sorted(set(NEW_LABEL) - {" "})
    miss_w = [ch for ch in req if widths[ord(ch) - fc] <= 0]
    miss_tu = [ch for ch in req if f"<{ord(ch):02x}> <{ord(ch):04x}>" not in tu]
    gate("0b new label's characters in the embedded font (widths, ToUnicode)", not miss_w and not miss_tu,
         {"font_xref": fx, "missing_widths": miss_w, "missing_tounicode": miss_tu})

    # 2. shift along the baseline so that the new ink ends where the old ink ended; one measured correction for the 1/1000-em widths
    _, new_ink_from_origin = advance_and_ink(sd, fx, NEW_LABEL.split(" "), 6.0)
    dx_em = round((old_ink.x1 - new_ink_from_origin - old_x0) / 6.0, 6)
    ix, ox = obj["inner"], obj["outer"]
    S0 = sd.xref_stream(ix)
    at = S0.find(OLD_TJ)

    def stream(shift: float) -> bytes:
        ops = f" {shift:.6f} 0 Td[(No){SPACE_KERN}(self-coupling)]TJ {-shift:.6f} 0 Td".encode("ascii")
        return S0[:at] + ops + S0[at + len(OLD_TJ):]

    probe = fitz.open(src)
    probe.update_stream(ix, stream(dx_em))
    pc, _ = row_chars(fitz.open("pdf", probe.tobytes())[0], YB, 0)
    dx_em = round(dx_em + (old_ink.x1 - ink_rect(pc, 6.0).x1) / 6.0, 6)

    # 3. the edit: the inner form's stream only
    doc = fitz.open(src)
    S1 = stream(dx_em)
    doc.update_stream(ix, S1)
    doc.save(out_pdf, garbage=0, deflate=True)
    doc.close()

    nd = fitz.open(out_pdf)
    np_ = nd[0]
    ras = lambda pg: sorted([[im[2], im[3], [round(v, 3) for v in r]] for im in pg.get_images(full=True) for r in pg.get_image_rects(im[0])])
    gate("1 page structure: size, rasters, page streams and outer form unchanged; inner form edited",
         len(nd) == 1 and abs(np_.rect.width - sp.rect.width) < 1e-6 and abs(np_.rect.height - sp.rect.height) < 1e-6 and ras(sp) == ras(np_)
         and np_.get_contents() == obj["page_contents"] and all(nd.xref_stream(x) == sd.xref_stream(x) for x in obj["page_contents"])
         and nd.xref_stream(ox) == sd.xref_stream(ox) and nd.xref_stream(ix) == S1 and nd.xref_object(np_.xref) == sd.xref_object(sp.xref),
         {"size_mm": [round(np_.rect.width * MM, 2), round(np_.rect.height * MM, 2)], "rasters": len(ras(np_))})

    mu_s, mu_n = sp.get_text(), np_.get_text()
    pop_other = [w for w in np_.get_text("words") if w[4] == "Population"]
    gate("2 page text: old label gone, new label once", mu_s.count(OLD_LABEL) == 1 and mu_n.count(OLD_LABEL) == 0 and mu_s.count(NEW_LABEL) == 0
         and mu_n.count(NEW_LABEL) == 1 and len(pop_other) == job["expected_pop_other"],
         {"old": [mu_s.count(OLD_LABEL), mu_n.count(OLD_LABEL)], "new": [mu_s.count(NEW_LABEL), mu_n.count(NEW_LABEL)], "other_Population": len(pop_other)})

    nf, nfs = row_chars(np_, YB, 0)
    _, nss = row_chars(np_, YB, 1)
    og_s, og_n = outline_gate_v2.check(str(src)), outline_gate_v2.check(str(out_pdf))
    fc_res = {}
    font_check.font_checks("<svg><text style='font-family: \"Arial\";'>No self-coupling</text></svg>", str(out_pdf),
                           lambda item, ok, note: fc_res.__setitem__(item, [bool(ok), note]), job["panel_letters"])
    gate("3 new label: ArialMT 6 pt black, fill and 0.2-pt stroke in one text object; outline gate; font checks",
         "".join(chr(c[0]) for c in nf) == NEW_LABEL.replace(" ", "") and sorted({t["font"].split("+")[-1] for t in nfs}) == ["ArialMT"]
         and sorted({round(t["size"], 4) for t in nfs}) == [6.0] and sorted({tuple(round(v, 4) for v in t["color"]) for t in nfs}) == [(0.0, 0.0, 0.0)]
         and len(nss) == 1 and sorted({round(t["linewidth"], 4) for t in nss}) == [0.2]
         and og_n["failed"] == 0 and og_n["unpaired"] == 0 and og_n["skipped"] == 0 and og_n["labels"] == og_s["labels"]
         and all(v[0] for v in fc_res.values()),
         {"outline_gate": {k: og_n[k] for k in ("labels", "failed", "worst", "skipped", "unpaired")}, "font_check": fc_res})

    new_ink = ink_rect(nf, 6.0)
    nb = sorted({round(c[2][1], 5) for c in nf})
    in_label = lambda w: ylo <= w[1] <= yhi and abs(w[1] - old_words[0][1]) < 1.0 and w[2] <= X_MAX
    ws = sorted((w[4], w[0], w[1], w[2], w[3]) for w in sp.get_text("words") if not (w[4] in ("Population", "objective") and ylo <= w[1] <= yhi and w[2] <= X_MAX))
    wl = [w for w in np_.get_text("words") if in_label(w)]
    wn = sorted((w[4], w[0], w[1], w[2], w[3]) for w in np_.get_text("words") if not in_label(w))
    dmax = max(max(abs(a[k] - b[k]) for k in range(1, 5)) for a, b in zip(ws, wn)) if len(ws) == len(wn) and [a[0] for a in ws] == [b[0] for b in wn] else 999.0
    gate("4 geometry: old baseline, ink end as the old label and the right-aligned rows; other words in place",
         len(nb) == 1 and abs(nb[0] - YB) <= 0.01 and abs(new_ink.x1 - old_ink.x1) <= 0.01
         and abs(new_ink.x1 - siblings["Deterministic"]["ink_x1"]) <= 0.01 and abs(new_ink.x1 - siblings["Nocell-cycleregression"]["ink_x1"]) <= 0.01
         and yax_inner - new_ink.x1 > 0 and dmax <= 0.001 and [w[4] for w in wl] == ["No", "self-coupling"],
         {"ink_x1_old_new": [round(old_ink.x1, 5), round(new_ink.x1, 5)], "gap_to_y_axis_mm": round((yax_inner - new_ink.x1) * MM, 4),
          "max_other_word_shift_pt": round(dmax, 7), "new_label_words": [w[4] for w in wl]})

    A, B = render(src, 600).astype(np.int16), render(out_pdf, 600).astype(np.int16)
    diff = np.abs(A - B).max(axis=2)
    box = (old_ink | new_ink) + (-0.5, -0.5, 0.5, 0.5)
    k = 600 / 72.0
    mask = np.zeros(diff.shape, bool)
    mask[max(0, int(np.floor(box.y0 * k))):int(np.ceil(box.y1 * k)), max(0, int(np.floor(box.x0 * k))):int(np.ceil(box.x1 * k))] = True
    gate("5 pixels at 600 dpi: none outside the label box differs, some inside do", int((diff[~mask] > 0).sum()) == 0 and int((diff[mask] > 0).sum()) > 0,
         {"outside": int((diff[~mask] > 0).sum()), "inside": int((diff[mask] > 0).sum()), "box_pt": [round(v, 3) for v in box]})

    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["check", "pass", "value"])
        w.writeheader()
        w.writerows(rows)

    clip = job["zoom_clip"]
    before, after = Image.fromarray(render(src, 900, clip)), Image.fromarray(render(out_pdf, 900, clip))
    pad, head = 24, 60
    board = Image.new("RGB", (before.width * 2 + pad * 3, before.height + head + pad), "white")
    dr = ImageDraw.Draw(board)
    font = ImageFont.truetype(ARIAL_PATH, 26)
    for i, (cap, im) in enumerate(((f"{job['what']}, before", before), (f"{job['what']}, after: {NEW_LABEL}", after))):
        x = pad + i * (before.width + pad)
        dr.text((x, 16), cap, font=font, fill=(0, 0, 0))
        board.paste(im, (x, head))
        dr.rectangle([x - 1, head - 1, x + im.width, head + im.height], outline=(180, 180, 180), width=2)
    board.save(out_board)

    bad = [r["check"] for r in rows if not r["pass"]]
    print(f"{job['what']}: {len(rows)} checks, failed {len(bad)} {bad}\n  {out_pdf}\n  {out_csv}\n  {out_board}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
