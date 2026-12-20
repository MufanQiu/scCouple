"""Cap embedded raster resolution in a figure PDF, v2. As pdf_cap_dpi.py, but the image object's own stream is
rewritten in place (Flate, DeviceRGB or DeviceGray, with its soft mask if any), so no second copy of the image stays in the file (v1's
replace_image left one). Usage: pdf_cap_dpi_v2.py <in.pdf> <out.pdf> [max_dpi=300]. Never overwrites.

Part of the figure replay; see figures/README.md.
"""
import math, os, sys
import fitz
from PIL import Image

src, out = sys.argv[1], sys.argv[2]
MAX = float(sys.argv[3]) if len(sys.argv) > 3 else 300.0
assert not os.path.exists(out), f"{out} exists; never overwrite"


def placements(doc):
    res = []
    for pno, pg in enumerate(doc):
        for img in pg.get_images(full=True):
            xref, smask, w = img[0], img[1], img[2]
            for r in pg.get_image_rects(xref):
                if r.width > 0:
                    res.append((pno, xref, smask, r, w / (r.width / 72)))
    return res


def rewrite(doc, xref, im):
    mode = im.mode
    cs = "/DeviceGray" if mode == "L" else "/DeviceRGB"
    doc.update_stream(xref, im.tobytes(), compress=True)
    for k, v in (("Width", str(im.width)), ("Height", str(im.height)), ("BitsPerComponent", "8"), ("ColorSpace", cs),
                 ("Filter", "/FlateDecode"), ("DecodeParms", "null")):
        doc.xref_set_key(xref, k, v)


doc = fitz.open(src)
before = placements(doc)
text0 = [pg.get_text() for pg in doc]; draw0 = [len(pg.get_drawings()) for pg in doc]
done = set()
for pno, xref, smask, r, dpi in sorted(before, key=lambda t: -t[4]):
    if dpi <= MAX + 0.5 or xref in done:
        continue
    pix = fitz.Pixmap(doc, xref)
    if pix.alpha:
        pix = fitz.Pixmap(pix, 0)
    if pix.colorspace is None or pix.colorspace.n not in (1, 3):
        pix = fitz.Pixmap(fitz.csRGB, pix)
    im = Image.frombytes("L" if pix.n == 1 else "RGB", (pix.width, pix.height), pix.samples)
    nw = max(1, math.ceil(r.width / 72 * MAX)); nh = max(1, round(nw * pix.height / pix.width))
    rewrite(doc, xref, im.resize((nw, nh), Image.LANCZOS))
    if smask:
        m = fitz.Pixmap(doc, smask)
        mi = Image.frombytes("L", (m.width, m.height), m.samples).resize((nw, nh), Image.LANCZOS)
        rewrite(doc, smask, mi)
    done.add(xref)
doc.save(out, garbage=4, deflate=True, use_objstms=True)
doc2 = fitz.open(out)
after = placements(doc2)
assert [pg.get_text() for pg in doc2] == text0, "page text changed"
assert [len(pg.get_drawings()) for pg in doc2] == draw0, "vector drawings changed"
mx = lambda pl: max([p[4] for p in pl], default=0)
print(f"{os.path.basename(src)} -> {os.path.basename(out)}: {os.path.getsize(src)/1e6:.2f} MB -> {os.path.getsize(out)/1e6:.2f} MB; "
      f"images resampled {len(done)}; largest dpi {mx(before):.0f} -> {mx(after):.0f}; text and vector drawings unchanged")
