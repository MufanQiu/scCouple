"""Re-export the 16 manuscript pages with each label's bold outline on its text, v2.

As export_aligned_20261112.py, with svg2pdf_aligned_v2.convert (outline letters placed at the fill glyph origins read from a
first plain pass) instead of v1. The source check reuses check/<name>_plain.pdf from the first run when it exists.

  python export_aligned_20261112.py gates   steps 1-3: source check (plain CairoSVG = current page), aligned export, gates a-e
                                             -> <name>_aligned_v2.pdf, gates_v2.csv, check/<name>_plain.pdf, check/<name>_diff_v2.png
  python export_aligned_20261112.py board   step 4: label_before_after_v3.png (six labels, current above new, 14x zoom)

edfig2 and edfig8 were capped at 300 dpi after conversion. No script names those files; the call was identified by reproducing
both manuscript files from their uncapped PDFs (same byte size and image pixels): pdf_cap_dpi_v2.py <in.pdf> <out.pdf> 300.

Part of the figure replay; see figures/README.md.
"""
import csv
import os
import subprocess
import sys

import fitz
import numpy as np
from PIL import Image, ImageDraw, ImageFont

H = os.environ["CW_FIG_ROOT"]
OUT = f"{H}/out/aligned_20261112"
CHK = f"{OUT}/check"
PY = sys.executable
CAP = f"{H}/scripts/common/pdf_cap_dpi_v2.py"
sys.path.insert(0, f"{H}/scripts/common")

PAGES = [
    ("fig1", "out/fig1R/page/fig1R_page_v3d.pdf", "out/fig1R/page/fig1R_page_v3d.svg", False),
    ("fig2", "out/fig2N/page/fig2N_page_v2.pdf", "out/fig2N/page/fig2N_page_v2.svg", False),
    ("fig3", "out/fig3N/page/fig3N_page_v2.pdf", "out/fig3N/page/fig3N_page_v2.svg", False),
    ("fig4", "out/fig4N/page/fig4N_page_v3.pdf", "out/fig4N/page/fig4N_page_v3.svg", False),
    ("fig5", "out/fig5N/page/fig5N_page_v2.pdf", "out/fig5N/page/fig5N_page_v2.svg", False),
    ("fig6", "out/fig6N/page/fig6N_page_v2.pdf", "out/fig6N/page/fig6N_page_v2.svg", False),
    ("edfig1", "out/edR/page/ed1_page_v3.pdf", "out/edR/page/ed1_page_v3.svg", False),
    ("edfig2", "out/edR/page/ed3_page_v3_300dpi_b.pdf", "out/edR/page/ed3_page_v3.svg", True),
    ("edfig3", "out/edN/page/edfig3_v3.pdf", "out/edN/page/edfig3_v3.svg", False),
    ("edfig4", "out/edR/page/ed4_page_v1.pdf", "out/edR/page/ed4_page_v1.svg", False),
    ("edfig5", "out/edN/page/edfig5_v2.pdf", "out/edN/page/edfig5_v2.svg", False),
    ("edfig6", "out/edN/page/edfig6_v2.pdf", "out/edN/page/edfig6_v2.svg", False),
    ("edfig7", "out/edN/page/edfig7_v2.pdf", "out/edN/page/edfig7_v2.svg", False),
    ("edfig8", "out/edN/page/edfig8_v3_300dpi.pdf", "out/edN/page/edfig8_v3.svg", True),
    ("edtable1", "out/edR/panels/edt1_v1d_w.pdf", "out/edR/panels/edt1_v1d_w.svg", False),
    ("edtable2", "out/edR/panels/edt2_v1b_w.pdf", "out/edR/panels/edt2_v1b_w.svg", False),
]
TOL = 0.005


def new(path):
    assert not os.path.exists(path), f"{path} exists; never overwrite"
    return path


def cap(src, out):
    subprocess.run([PY, CAP, src, new(out), "300"], check=True)


def plain_pdf(svg, out):
    """Plain CairoSVG in a separate process (svg2pdf_aligned_v1 patches CairoSVG when imported)."""
    subprocess.run([PY, "-c", "import sys, cairosvg; cairosvg.svg2pdf(url=sys.argv[1], write_to=sys.argv[2])", svg, new(out)],
                   check=True)


def spans(page):
    return [dict(text="".join(chr(c[0]) for c in s["chars"]), font=s["font"].split("+")[-1], size=s["size"],
                 color=tuple(s["color"]), origins=[c[2] for c in s["chars"]]) for s in page.get_texttrace()]


def text_cmp(a, b):
    """(ok, note): same spans, strings in order, fonts, sizes, colours, every glyph origin within TOL."""
    sa, sb = spans(a), spans(b)
    if len(sa) != len(sb):
        return False, f"spans {len(sa)} vs {len(sb)}"
    worst = 0.0
    for x, y in zip(sa, sb):
        if (x["text"], x["font"], x["color"]) != (y["text"], y["font"], y["color"]) or abs(x["size"] - y["size"]) > 1e-4:
            return False, f"span differs: {x['text'][:30]!r} {x['font']} {x['size']} vs {y['text'][:30]!r} {y['font']} {y['size']}"
        for p, q in zip(x["origins"], y["origins"]):
            worst = max(worst, abs(p[0] - q[0]), abs(p[1] - q[1]))
    return worst <= TOL, f"spans {len(sa)}; worst glyph origin shift {worst:.4f} pt"


def is_outline(g):
    return g["type"] == "s" and g.get("width") is not None and abs(g["width"] - 0.2) < 1e-3 and len(g["items"]) > 3


def close(u, v):
    if u is None or v is None:
        return u is None and v is None
    return len(u) == len(v) and all(abs(p - q) <= 1e-6 for p, q in zip(u, v))


def other_cmp(a, b):
    """(ok, note): page size, images (pixel size, placement), non-outline drawings in order, outline count."""
    if max(abs(a.rect[k] - b.rect[k]) for k in range(4)) > TOL:
        return False, f"page size {a.rect} vs {b.rect}"
    ia = [(i[2], i[3]) for i in a.get_images(full=True)]
    ib = [(i[2], i[3]) for i in b.get_images(full=True)]
    if ia != ib:
        return False, f"images {ia} vs {ib}"
    pa = [tuple(i["bbox"]) for i in a.get_image_info()]
    pb = [tuple(i["bbox"]) for i in b.get_image_info()]
    if len(pa) != len(pb) or any(abs(p - q) > TOL for u, v in zip(pa, pb) for p, q in zip(u, v)):
        return False, "image placement differs"
    da, db = a.get_drawings(), b.get_drawings()
    oa, ob = [g for g in da if is_outline(g)], [g for g in db if is_outline(g)]
    na, nb = [g for g in da if not is_outline(g)], [g for g in db if not is_outline(g)]
    if len(na) != len(nb):
        return False, f"other drawings {len(na)} vs {len(nb)}"
    for k, (x, y) in enumerate(zip(na, nb)):
        same = (x["type"] == y["type"] and close(x.get("color"), y.get("color")) and close(x.get("fill"), y.get("fill"))
                and ((x.get("width") is None and y.get("width") is None)
                     or (x.get("width") is not None and y.get("width") is not None and abs(x["width"] - y["width"]) <= 1e-6))
                and max(abs(x["rect"][j] - y["rect"][j]) for j in range(4)) <= TOL)
        if not same:
            return False, f"drawing {k} differs: {x['type']} {x['rect']} vs {y['type']} {y['rect']}"
    changed = sum(1 for x, y in zip(oa, ob) if max(abs(x["rect"][j] - y["rect"][j]) for j in range(4)) > TOL)
    note = (f"size {a.rect.width:.2f}x{a.rect.height:.2f}; images {len(ia)}; other drawings {len(na)}; "
            f"outlines {len(oa)} vs {len(ob)} ({changed} with box moved > {TOL} pt)")
    return len(oa) == len(ob), note


def fonts_ok(page):
    f = page.get_fonts(full=True)
    bad = [x for x in f if x[1] != "ttf" or x[2] == "Type3"]
    return not bad, f"{len(f)} fonts: " + ", ".join(sorted({f'{x[2]}/{x[1]}' for x in f})) + (f"; bad {bad}" if bad else "")


def grey(page, dpi=300):
    pix = page.get_pixmap(dpi=dpi, colorspace=fitz.csGRAY, alpha=False)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width).astype(np.int16)


def render_cmp(a, b, out_png):
    ga, gb = grey(a), grey(b)
    if ga.shape != gb.shape:
        return False, f"render size {ga.shape} vs {gb.shape}"
    d = np.abs(ga - gb) > 40
    s = 300 / 72
    lab = np.zeros_like(d)
    for t in a.get_texttrace():                # the label boxes of the current page, 1 pt margin
        x0, y0, x1, y1 = t["bbox"]
        lab[max(0, int((y0 - 1) * s)):int((y1 + 1) * s) + 1, max(0, int((x0 - 1) * s)):int((x1 + 1) * s) + 1] = True
    n = int(d.sum())
    on = int((d & lab).sum())
    img = np.repeat((255 - (255 - ga.clip(0, 255)) * 0.25).astype(np.uint8)[:, :, None], 3, axis=2)
    img[d] = (220, 0, 0)
    if not os.path.exists(out_png):            # the first run already saved the images of 15 pages; never overwrite
        Image.fromarray(img).save(out_png)
    return True, f"{n / d.size * 100:.4f} % of pixels differ > 40 grey levels ({n} px); {on / n * 100 if n else 100:.1f} % of them on labels"


def gates():
    import outline_gate_v2
    import svg2pdf_aligned_v2
    rows = []
    stopped = []
    fcsv = open(new(f"{OUT}/gates_v2.csv"), "w", newline="")   # written row by row, so a crash keeps the rows so far
    wcsv = csv.writer(fcsv)
    wcsv.writerow(["page", "gate", "pass", "measured_new", "measured_current"])

    def log(row):
        wcsv.writerow(row)
        fcsv.flush()
    for name, cur, svg, capped in PAGES:
        cur, svg = f"{H}/{cur}", f"{H}/{svg}"
        # step 1: source check
        plain = f"{CHK}/{name}_plain.pdf"
        if not os.path.exists(plain):
            if capped:
                plain_pdf(svg, f"{CHK}/{name}_plain_uncapped.pdf")
                cap(f"{CHK}/{name}_plain_uncapped.pdf", plain)
            else:
                plain_pdf(svg, plain)
        pc, pp = fitz.open(cur)[0], fitz.open(plain)[0]
        ok_t, nt = text_cmp(pc, pp)
        same_size = max(abs(pc.rect[k] - pp.rect[k]) for k in range(4)) <= TOL
        nd = (len(pc.get_drawings()), len(pp.get_drawings()))
        ni = (len(pc.get_images(full=True)), len(pp.get_images(full=True)))
        ok_s = ok_t and same_size and nd[0] == nd[1] and ni[0] == ni[1]
        rows.append([name, "source", ok_s, f"{nt}; size same {same_size}; drawings {nd[1]} vs {nd[0]}; images {ni[1]} vs {ni[0]}", ""])
        log(rows[-1])
        print(name, "source", ok_s, rows[-1][3], flush=True)
        if not ok_s:
            stopped.append((name, "source"))
            continue
        # step 2: aligned export
        out = f"{OUT}/{name}_aligned_v2.pdf"
        if os.path.exists(out):                # written by a first run that crashed in CPython finalization; gated below
            rows.append([name, "convert", True, "reused from the first run (not reconverted)", ""])
            log(rows[-1])
        else:
          try:
            if capped:
                st = svg2pdf_aligned_v2.convert(svg, new(f"{CHK}/{name}_aligned_v2_uncapped.pdf"))
                cap(f"{CHK}/{name}_aligned_v2_uncapped.pdf", out)
            else:
                st = svg2pdf_aligned_v2.convert(svg, new(out))
          except RuntimeError as e:
            rows.append([name, "convert", False, f"raised: {e}", ""])
            log(rows[-1])
            print(name, "convert raised:", e, flush=True)
            stopped.append((name, "convert"))
            continue
          rows.append([name, "convert", True, f"labels {st['labels']}, letters {st['letters']}, moved {st['moved']}", ""])
          log(rows[-1])
        pn = fitz.open(out)[0]
        # step 3: gates
        ga, gc = outline_gate_v2.check(out), outline_gate_v2.check(cur)
        fmt = lambda r: f"labels {r['labels']}, failed {r['failed']}, worst {r['worst']:.3f} pt, skipped {r['skipped']}, unpaired {r['unpaired']}"
        rows.append([name, "a_outline", ga["failed"] == 0, fmt(ga), fmt(gc)])
        ok_b, nb = text_cmp(pc, pn)
        rows.append([name, "b_text", ok_b, nb, ""])
        ok_c, nc = other_cmp(pc, pn)
        rows.append([name, "c_other", ok_c, nc, ""])
        ok_d, nd_ = fonts_ok(pn)
        rows.append([name, "d_fonts", ok_d, nd_, fonts_ok(pc)[1]])
        ok_e, ne = render_cmp(pc, pn, f"{CHK}/{name}_diff_v2.png")
        rows.append([name, "e_render", ok_e, ne, ""])
        for r in rows[-5:]:
            log(r)
            print(*r, sep=" | ", flush=True)
        failed = [r[1] for r in rows[-5:-1] if not r[2]]
        if failed:
            stopped.append((name, ",".join(failed)))
    fcsv.close()
    print("STOPPED:", stopped if stopped else "none")


# label, page, text, region (x0, y0, x1, y1) on the page that holds the wanted occurrence
LABELS = [
    ("Fig. 6a", "fig6", "Undifferentiated", (0, 0, 520, 135)),
    ("Fig. 5c", "fig5", "Shuffled targets", None),
    ("Fig. 4a", "fig4", "scDiffEq", (0, 0, 310, 137)),
    ("Extended Data Fig. 6d", "edfig6", "Information gain for each seed, day 6", None),
    ("Extended Data Table 1", "edtable1", "Time-series files", None),
    ("Extended Data Table 1", "edtable1", "Mouse fibroblasts to pluripotency", None),
]


def board():
    cur = {n: f"{H}/{c}" for n, c, _s, _k in PAGES}
    zoom, pad = 14, 2.0
    font = ImageFont.truetype(__import__("os").path.join(__import__("os").environ.get("CW_FONT_DIR", "/System/Library/Fonts/Supplemental"), "Arial.ttf"), 34)
    tiles = []
    for fig, name, text, region in LABELS:
        pc, pn = fitz.open(cur[name])[0], fitz.open(f"{OUT}/{name}_aligned_v2.pdf")[0]
        hits = [r for r in pc.search_for(text) if region is None or fitz.Rect(region).contains(r)]
        r = hits[0]
        clip = fitz.Rect(r.x0 - pad, r.y0 - pad, r.x1 + pad, r.y1 + pad)
        ims = [Image.frombytes("RGB", (p.width, p.height), p.samples)
               for p in (pg.get_pixmap(matrix=fitz.Matrix(zoom, zoom), clip=clip, alpha=False) for pg in (pc, pn))]
        cap_h = 48
        c1, c2 = f"{fig} “{text}”: current page", "new page (outline on the text)"
        tw = max(ims[0].width, *(8 + int(font.getlength(c)) for c in (c1, c2)))   # v2: tile as wide as its captions
        t = Image.new("RGB", (tw, cap_h * 2 + ims[0].height * 2 + 10), "white")
        d = ImageDraw.Draw(t)
        d.text((4, 6), c1, fill=(130, 130, 130), font=font)
        t.paste(ims[0], (0, cap_h))
        d.text((4, cap_h + ims[0].height + 16), c2, fill=(130, 130, 130), font=font)
        t.paste(ims[1], (0, cap_h * 2 + ims[0].height + 10))
        tiles.append(t)
    wmax = max(t.width for t in tiles)
    gap = 40
    b = Image.new("RGB", (wmax + 40, sum(t.height for t in tiles) + gap * (len(tiles) + 1)), "white")
    y = gap
    for t in tiles:
        b.paste(t, (20, y))
        y += t.height + gap
    b.save(new(f"{OUT}/label_before_after_v3.png"))      # from the v2 pages; layout of picture v2
    print(f"{OUT}/label_before_after_v3.png", b.size)


if __name__ == "__main__":
    {"gates": gates, "board": board}[sys.argv[1]]()
