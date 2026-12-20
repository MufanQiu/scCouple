"""Arial Regular with each text outline stroked 0.2 pt in the text's own colour. The text stays Arial and editable (no conversion to paths, NMI's rule on outlined text).
For each panel stem it reads <dir>/<stem>.svg (svglite) and writes <stem>_w.svg, <stem>_w.pdf and <stem>_w.png (600 dpi) through cairosvg.
Usage: python text_weight.py <dir> <stem> [<stem>...]

Part of the figure replay; see figures/README.md.
"""
import re
import sys
from pathlib import Path

import cairosvg

STROKE_PT = 0.2

def flatten_images(svg: str) -> str:
    import base64, io
    import numpy as np
    from PIL import Image

    def fix(m):
        im = Image.open(io.BytesIO(base64.b64decode(m.group(1))))
        if im.mode not in ("RGBA", "LA", "P"):
            return m.group(0)
        a = np.asarray(im.convert("RGBA")).astype(float)
        al = a[..., 3:4] / 255.0; part = (al > 0) & (al < 1)
        rgb = a[..., :3] * al + 255.0 * (1 - al)                     # straight alpha over white
        out = a.copy(); out[..., :3] = np.where(part, rgb, a[..., :3]); out[..., 3] = np.where(part[..., 0], 255, a[..., 3])
        out[..., :3] = np.where(al == 0, 255.0, out[..., :3])         # transparent pixels white, not black: viewers that shrink the colour
                                                                  # and the mask separately (MuPDF) otherwise mix black into the edges
        out[..., 3] = 255                                           # and opaque: no soft mask in the PDF. Safe only because each image is
                                                                  # the first thing drawn in its area (B's clouds are B's first layer;
                                                                  # icons and A's UMAP sit on blank page); check this before adding images
        buf = io.BytesIO(); Image.fromarray(out.round().astype(np.uint8), "RGBA").save(buf, "PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    import re as _re
    return _re.sub(r"data:image/png;base64,([A-Za-z0-9+/=]+)", fix, svg)


def weighted(svg: str) -> str:
    svg = flatten_images(svg)
    svg = re.sub(r"<svg ", "<svg xml:space='preserve' ", svg, count=1)

    def stroke(m):
        tag = m.group(0)
        f = re.search(r"fill:\s*(#[0-9A-Fa-f]{6})", tag)
        col = f.group(1) if f else "#000000"
        if "style='" in tag:
            return tag.replace("style='", f"style='stroke: {col}; stroke-width: {STROKE_PT:.2f}px; stroke-linejoin: round; ", 1)
        return tag[:-1] + f" style='stroke: {col}; stroke-width: {STROKE_PT:.2f}px; stroke-linejoin: round;'>"
    return re.sub(r"<text [^>]*>", stroke, svg)


def main(d, names):
    for n in names:
        src = Path(d) / f"{n}.svg"
        s = weighted(src.read_text())
        n_text = len(re.findall(r"<text ", s))
        (Path(d) / f"{n}_w.svg").write_text(s)
        cairosvg.svg2pdf(bytestring=s.encode(), write_to=str(Path(d) / f"{n}_w.pdf"))
        cairosvg.svg2png(bytestring=s.encode(), write_to=str(Path(d) / f"{n}_w.png"), dpi=600, background_color="white")
        print(f"{n}: {n_text} text elements stroked {STROKE_PT} pt -> _w.svg, _w.pdf, _w.png")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
