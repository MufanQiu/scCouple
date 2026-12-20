"""Every position is computed from element bounding boxes and HarfBuzz-measured Arial widths.
Panels a-d of mainfigure_v7.svg are preserved byte-for-byte (verified at 300 dpi: 0 differing
pixels outside panel e).

Paths: the drawing is data/fig1svg/mainfigure_v7.svg under CW_FIG_ROOT; pages are written to
out/fig1svg/page/. The page of the drawing itself (fig1_v7.pdf there, written by page_fig1.py)
is the reference of the panels a-d check. CHROMIUM names the chrome-headless-shell that prints
the SVG to PDF.

Part of the figure replay; see figures/README.md.
"""
from __future__ import annotations

import copy
import glob
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pymupdf
import svgelements as se
from lxml import etree
from PIL import Image

ROOT = Path(os.environ["CW_FIG_ROOT"])
SRC_V7_SVG = ROOT / "data" / "fig1svg" / "mainfigure_v7.svg"
OUT = ROOT / "out" / "fig1svg" / "page"
SRC_V7_PDF = OUT / "fig1_v7.pdf"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig1_lib  # noqa: E402

SVG_NS = "http://www.w3.org/2000/svg"
NS = "{%s}" % SVG_NS
VIEWBOX = (11.440, 1.150, 580.000, 419.560)
WIDTH_MM = 180.000
HEIGHT_MM = 130.208
PT_PER_UNIT = (WIDTH_MM / 25.4 * 72.0) / VIEWBOX[2]  # 0.879717 pt / unit
MIN_FONT_PX = 5.68  # = 5.00 pt on the 180 mm figure (Nature floor)

# Exact Fig. 1 v7 palette (no alien colors introduced)
PAL = {
    "ink": "#0a0b0b",
    "stroke": "#111718",
    "muted": "#48585e",
    "divider": "#889ca2",
    "divider_soft": "#a4b3b7",
    "pill_bg": "#e2e2e2",
    "plate_bg": "#efefef",
    "band_bg": "#f7f9f9",
    "band_edge": "#d5dfe1",
    "box_bg": "#f6f7f7",
    "box_white": "#ffffff",
    "box_edge": "#56676c",
    "box_edge_metric": "#506166",
    # Chreode sage-teal family (from progenitor cells & transformer outer nodes)
    "sage_bg": "#e6f0ed",
    "sage_card": "#f3f8f6",
    "sage_edge": "#6e908b",
    "sage_text": "#2c4e49",
    # Chreode warm-orange family (from adapter square & transformer inner nodes)
    "orange_sq_bg": "#f9bd64",
    "orange_sq_edge": "#ce6813",
    "orange_bg": "#fef3e0",
    "orange_card": "#fffaf2",
    "orange_edge": "#d4832c",
    "orange_text": "#a14906",
    # Fate red & blue
    "fate_red": "#d13920",
    "fate_blue": "#385e9b",
    "barcode": "#48585e",
}


def f2(v: float) -> str:
    s = f"{v:.2f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def text_width(s: str, font_ps: str = "ArialMT", size_px: float = 5.68) -> float:
    return fig1_lib.width(s, font_ps, size_px)


def load_v7_source():
    """Parse mainfigure_v7.svg and return (root, panel_e_elements, extracted_groups)."""
    raw = SRC_V7_SVG.read_text(encoding="utf-8")
    root = etree.fromstring(raw.encode("utf-8"))
    doc = se.SVG.parse(str(SRC_V7_SVG), reify=True)

    svg_children = [
        c for c in root if isinstance(c.tag, str) and etree.QName(c).localname not in ("defs", "style")
    ]
    se_children = [e for e in doc if not isinstance(e, se.SVG)]
    assert len(svg_children) == len(se_children), f"DOM mismatch: {len(svg_children)} vs {len(se_children)}"

    panel_e_nodes = []
    buckets: dict[str, list[tuple[etree._Element, tuple[float, float, float, float]]]] = {}

    def classify(eid, b):
        x0, y0, x1, y1 = b
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        if eid in ("line-0863", "line-0864"):
            return "left_cartoons_dividers"
        if eid == "rect-0777":
            return "left_header_pill"
        if eid == "rect-0939":
            return "right_header_pill"
        if cx < 455:
            if cy < 368:
                if cx < 306:
                    return "other_tc"
                if cx < 346.5:
                    return "pretrain"
                if cx < 394.5:
                    return "tuning_boxes_arrows"
                if eid == "path-0857":
                    return "ed_bracket"
                if eid == "polygon-0841":
                    return "tuning_boxes_arrows"
                if cx < 423:
                    return "pred_cells"
                return "test_cells"
            if eid in ("v3-courses-bracket", "v3-courses-arrow", "v3-courses-head"):
                return "courses_bracket"
            if cx < 322:
                return "larry_3cells" if cy > 403 else "larry_mouse"
            if cx < 383:
                return "veres_islets"
            return "zesta_fish"
        if cy < 333:
            return "right_rounds"
        if eid in ("path-0956", "polygon-0957"):
            return "right_round2_arrow"
        if eid in ("line-0965", "polygon-0966"):
            return "right_prog_arrow"
        if eid in ("rect-0969", "rect-0970"):
            return "right_fate_bar"
        if eid and eid.startswith("v2-rect-"):
            return "right_prog_barcode"
        if cx < 486 and cy < 375:
            return "right_prog_cell"
        if eid and (eid.startswith("rect-09") or eid.startswith("rect-100")):
            return "right_clonal_barcodes"
        if eid == "path-1009":
            return "right_clonal_bracket"
        if eid in ("line-1011", "polygon-1012", "rect-1013"):
            return "right_ig_box"
        if cx >= 518 and cy < 370:
            if cx < 536:
                return "right_clonal_cell_1"
            if cx < 553:
                return "right_clonal_cell_2"
            if cx < 570:
                return "right_clonal_cell_3"
            return "right_clonal_cell_4"
        return "other_right"

    for xc, sc in zip(svg_children, se_children):
        tag = etree.QName(xc).localname
        eid = xc.get("id")
        if eid == "Panel_dividers":
            continue
        if tag == "g" and any(True for _ in xc.iter(NS + "text")):
            t0 = next(xc.iter(NS + "text"))
            m = re.search(r"translate\(([-\d.]+)[ ,]+([-\d.]+)\)", t0.get("transform") or "")
            if m:
                tx, ty = float(m.group(1)), float(m.group(2))
                if 248 <= tx <= 592 and 285 <= ty <= 425:
                    panel_e_nodes.append(xc)
                    buckets.setdefault("texts", []).append((xc, (tx, ty, tx, ty)))
            continue
        try:
            b = sc.bbox()
        except Exception:
            b = None
        if not b:
            continue
        x0, y0, x1, y1 = [float(v) for v in b]
        if x1 >= 249 and x0 <= 592 and y1 >= 286 and y0 <= 425:
            panel_e_nodes.append(xc)
            bk = classify(eid, (x0, y0, x1, y1))
            buckets.setdefault(bk, []).append((xc, (x0, y0, x1, y1)))

    # Group helper: returns (deep-copied elements, bbox)
    def pack(names: list[str]):
        els, bs = [], []
        for nm in names:
            for el, b in buckets.get(nm, []):
                els.append(copy.deepcopy(el))
                bs.append(b)
        assert els, f"Empty artwork pack: {names}"
        bbox = (
            min(b[0] for b in bs),
            min(b[1] for b in bs),
            max(b[2] for b in bs),
            max(b[3] for b in bs),
        )
        return els, bbox

    artwork = {
        "other_tc": pack(["other_tc"]),
        "pretrain_box": pack(["pretrain"]),
        "pred_cells": pack(["pred_cells"]),
        "test_cells": pack(["test_cells"]),
        "larry_mouse": pack(["larry_mouse"]),
        "larry_3cells": pack(["larry_3cells"]),
        "veres_islets": pack(["veres_islets"]),
        "zesta_fish": pack(["zesta_fish"]),
        "right_prog_cell": pack(["right_prog_cell"]),
        "right_clonal_1": pack(["right_clonal_cell_1"]),
        "right_clonal_2": pack(["right_clonal_cell_2"]),
        "right_clonal_3": pack(["right_clonal_cell_3"]),
        "right_clonal_4": pack(["right_clonal_cell_4"]),
        "right_clonal_all": pack(
            ["right_clonal_cell_1", "right_clonal_cell_2", "right_clonal_cell_3", "right_clonal_cell_4"]
        ),
        "right_fate_bar": pack(["right_fate_bar"]),
    }

    # For pretrain_box without the incoming arrow (line-0804, polygon-0805)
    pt_els, pt_bs = [], []
    for el, b in buckets["pretrain"]:
        if el.get("id") not in ("line-0804", "polygon-0805"):
            pt_els.append(copy.deepcopy(el))
            pt_bs.append(b)
    artwork["pretrain_only"] = (
        pt_els,
        (min(b[0] for b in pt_bs), min(b[1] for b in pt_bs), max(b[2] for b in pt_bs), max(b[3] for b in pt_bs)),
    )

    return root, panel_e_nodes, buckets, artwork


def strip_ids(el: etree._Element) -> etree._Element:
    """Remove duplicate id attributes when cloning reusable artwork."""
    if "id" in el.attrib:
        del el.attrib["id"]
    for ch in el:
        if isinstance(ch.tag, str):
            strip_ids(ch)
    return el


def place_artwork(
    parent: etree._Element,
    art: tuple[list[etree._Element], tuple[float, float, float, float]],
    cx: float,
    cy: float,
    scale: float = 1.0,
    gid: str | None = None,
    keep_ids: bool = False,
) -> tuple[float, float, float, float]:
    """Place a cloned artwork pack centered at (cx, cy) with uniform scale. Returns placed bbox."""
    els, (x0, y0, x1, y1) = art
    ox, oy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    tx = cx - ox * scale
    ty = cy - oy * scale
    g = etree.SubElement(parent, NS + "g")
    if gid:
        g.set("id", gid)
    g.set("transform", f"translate({f2(tx)} {f2(ty)})" + ("" if abs(scale - 1.0) < 1e-6 else f" scale({scale:.5f})"))
    for el in els:
        cl = copy.deepcopy(el)
        if not keep_ids:
            strip_ids(cl)
        g.append(cl)
    w, h = (x1 - x0) * scale, (y1 - y0) * scale
    return (cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0)


def set_cropped_viewport(root: etree._Element) -> None:
    root.set("viewBox", " ".join(f"{v:.3f}" for v in VIEWBOX))
    root.set("width", f"{WIDTH_MM:.3f}mm")
    root.set("height", f"{HEIGHT_MM:.3f}mm")


class PanelECanvas:

    def __init__(self, parent: etree._Element):
        self.g = etree.SubElement(parent, NS + "g", id="fig1e-new")
        self.text_boxes: list[tuple[str, list[float], float]] = []  # (text, bbox, font_px)
        self.all_boxes: list[tuple[str, list[float]]] = []

    def rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        fill: str = "none",
        stroke: str = "none",
        sw: float = 0.69,
        rx: float = 0.0,
        dash: str | None = None,
        gid: str | None = None,
    ) -> list[float]:
        attrs = {"x": f2(x), "y": f2(y), "width": f2(w), "height": f2(h), "fill": fill}
        if stroke != "none":
            attrs["stroke"] = stroke
            attrs["stroke-width"] = f"{sw:.2f}px"
            attrs["stroke-linejoin"] = "round"
        if rx > 0:
            attrs["rx"] = f2(rx)
            attrs["ry"] = f2(rx)
        if dash:
            attrs["stroke-dasharray"] = dash
        if gid:
            attrs["id"] = gid
        etree.SubElement(self.g, NS + "rect", **attrs)
        b = [x, y, x + w, y + h]
        self.all_boxes.append((gid or "rect", b))
        return b

    def line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        stroke: str = PAL["stroke"],
        sw: float = 0.69,
        dash: str | None = None,
    ) -> None:
        attrs = {
            "x1": f2(x1),
            "y1": f2(y1),
            "x2": f2(x2),
            "y2": f2(y2),
            "fill": "none",
            "stroke": stroke,
            "stroke-width": f"{sw:.2f}px",
            "stroke-linecap": "round",
        }
        if dash:
            attrs["stroke-dasharray"] = dash
        etree.SubElement(self.g, NS + "line", **attrs)

    def path(
        self,
        d: str,
        stroke: str = PAL["stroke"],
        sw: float = 0.69,
        fill: str = "none",
    ) -> None:
        attrs = {
            "d": d,
            "fill": fill,
            "stroke": stroke,
            "stroke-width": f"{sw:.2f}px",
            "stroke-linecap": "round",
            "stroke-linejoin": "round",
        }
        etree.SubElement(self.g, NS + "path", **attrs)

    def arrow(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        sw: float = 0.72,
        head_len: float = 2.6,
        head_hw: float = 1.25,
        color: str = PAL["stroke"],
    ) -> None:
        """Straight arrow whose arrowhead tip sits exactly at (x2, y2) with zero shaft overhang."""
        dx, dy = x2 - x1, y2 - y1
        dist = float(np.hypot(dx, dy))
        assert dist > head_len + 0.5, f"Arrow too short: {dist:.2f}"
        ux, uy = dx / dist, dy / dist
        px, py = -uy, ux
        # Stop shaft cleanly inside the flat base of the arrowhead (butt cap prevents any tip/side bulge)
        sx2, sy2 = x2 - ux * (head_len * 0.86), y2 - uy * (head_len * 0.86)
        etree.SubElement(
            self.g,
            NS + "line",
            x1=f2(x1),
            y1=f2(y1),
            x2=f2(sx2),
            y2=f2(sy2),
            fill="none",
            stroke=color,
            **{"stroke-width": f"{sw:.2f}px", "stroke-linecap": "butt"},
        )
        bx, by = x2 - ux * head_len, y2 - uy * head_len
        pts = [
            (x2, y2),
            (bx + px * head_hw, by + py * head_hw),
            (bx - px * head_hw, by - py * head_hw),
            (x2, y2),
        ]
        pstr = " ".join(f"{f2(x)},{f2(y)}" for x, y in pts)
        etree.SubElement(
            self.g,
            NS + "polygon",
            points=pstr,
            fill=color,
            stroke=color,
            **{"stroke-width": "0.10px", "stroke-linejoin": "round"},
        )

    def arrowhead(
        self,
        tip_x: float,
        tip_y: float,
        ux: float,
        uy: float,
        head_len: float = 2.6,
        head_hw: float = 1.25,
        color: str = PAL["stroke"],
    ) -> None:
        px, py = -uy, ux
        bx, by = tip_x - ux * head_len, tip_y - uy * head_len
        pts = [
            (tip_x, tip_y),
            (bx + px * head_hw, by + py * head_hw),
            (bx - px * head_hw, by - py * head_hw),
            (tip_x, tip_y),
        ]
        pstr = " ".join(f"{f2(x)},{f2(y)}" for x, y in pts)
        etree.SubElement(
            self.g,
            NS + "polygon",
            points=pstr,
            fill=color,
            stroke=color,
            **{"stroke-width": "0.10px", "stroke-linejoin": "round"},
        )

    def curly_brace_h(
        self,
        x0: float,
        x1: float,
        y_base: float,
        depth: float = 2.6,
        point_down: bool = True,
        sw: float = 0.58,
        color: str = PAL["muted"],
    ) -> None:
        """Crisp, mirror-symmetric horizontal curly brace with a centered apex tip.
        y_base is the y of the two outer tips; apex sits at y_base + depth (point_down=True)
        or y_base - depth (point_down=False).
        """
        xm = (x0 + x1) / 2.0
        half = (x1 - x0) / 2.0
        r = min(depth * 0.50, half * 0.28, 1.8)
        s = 1.0 if point_down else -1.0
        ym = y_base + s * (depth * 0.50)
        ya = y_base + s * depth
        # Left outer corner -> horizontal run -> center apex -> horizontal run -> right outer corner
        d = (
            f"M{f2(x0)},{f2(y_base)} "
            f"Q{f2(x0)},{f2(ym)} {f2(x0 + r)},{f2(ym)} "
            f"H{f2(xm - r)} "
            f"Q{f2(xm)},{f2(ym)} {f2(xm)},{f2(ya)} "
            f"Q{f2(xm)},{f2(ym)} {f2(xm + r)},{f2(ym)} "
            f"H{f2(x1 - r)} "
            f"Q{f2(x1)},{f2(ym)} {f2(x1)},{f2(y_base)}"
        )
        self.path(d, stroke=color, sw=sw)

    def bracket_h(
        self,
        x0: float,
        x1: float,
        y: float,
        depth: float = 2.4,
        open_down: bool = True,
        sw: float = 0.61,
        color: str = PAL["stroke"],
    ) -> None:
        """Clean rounded-corner horizontal bracket matching v7's path-0857 / v3-courses-bracket."""
        r = min(1.4, depth * 0.6)
        if open_down:
            # Inverted U: feet at y + depth, bar at y
            d = (
                f"M{f2(x0)},{f2(y + depth)}v-{f2(depth - r)}"
                f"c0,-{f2(r * 0.67)},{f2(r * 0.33)},-{f2(r)},{f2(r)},-{f2(r)}"
                f"h{f2((x1 - x0) - 2 * r)}"
                f"c{f2(r * 0.67)},0,{f2(r)},{f2(r * 0.33)},{f2(r)},{f2(r)}"
                f"v{f2(depth - r)}"
            )
        else:
            # U shape: feet at y - depth, bar at y
            d = (
                f"M{f2(x0)},{f2(y - depth)}v{f2(depth - r)}"
                f"c0,{f2(r * 0.67)},{f2(r * 0.33)},{f2(r)},{f2(r)},{f2(r)}"
                f"h{f2((x1 - x0) - 2 * r)}"
                f"c{f2(r * 0.67)},0,{f2(r)},-{f2(r * 0.33)},{f2(r)},-{f2(r)}"
                f"v-{f2(depth - r)}"
            )
        self.path(d, stroke=color, sw=sw)

    def text(
        self,
        s: str,
        x: float,
        y: float,
        size_px: float = 5.68,
        bold: bool = False,
        italic: bool = False,
        color: str = PAL["ink"],
        anchor: str = "start",
        vcenter: bool = False,
    ) -> list[float]:
        """Place live Arial text using HarfBuzz-measured advance width.
        If vcenter=True, y is the vertical visual center of caps (baseline = y + 0.355 * size_px).
        """
        assert size_px >= MIN_FONT_PX - 1e-4, f"Font size {size_px:.2f}px < {MIN_FONT_PX}px floor for {s!r}"
        if bold and italic:
            ps, ff, fw, fs = "Arial-BoldItalicMT", "Arial-BoldItalicMT, Arial", "700", "italic"
        elif bold:
            ps, ff, fw, fs = "Arial-BoldMT", "Arial-BoldMT, Arial", "700", "normal"
        elif italic:
            ps, ff, fw, fs = "Arial-ItalicMT", "Arial-ItalicMT, Arial", "400", "italic"
        else:
            ps, ff, fw, fs = "ArialMT", "ArialMT, Arial", "400", "normal"

        w = text_width(s, ps, size_px)
        baseline = y + 0.355 * size_px if vcenter else y
        if anchor == "middle":
            tx = x - w / 2.0
        elif anchor == "end":
            tx = x - w
        else:
            tx = x

        style = f"font-family:{ff};font-size:{size_px:.2f}px;font-weight:{fw};fill:{color};isolation:isolate"
        if fs == "italic":
            style += ";font-style:italic"
        t = etree.SubElement(
            self.g,
            NS + "text",
            transform=f"translate({f2(tx)} {f2(baseline)})",
            style=style,
        )
        t.text = s
        tb = fig1_lib.tbox(tx, baseline, w, size_px)
        self.text_boxes.append((s, tb, size_px))
        self.all_boxes.append((f"text:{s}", tb))
        return tb

    def pill(
        self,
        label: str,
        x: float,
        y: float,
        h: float = 8.54,
        w: float | None = None,
        pad_x: float = 3.8,
        size_px: float = 5.68,
        bold: bool = True,
        fill: str = PAL["sage_bg"],
        stroke: str = PAL["sage_edge"],
        sw: float = 0.55,
        text_color: str = PAL["sage_text"],
        rx: float | None = None,
        align_right: bool = False,
    ) -> list[float]:
        """Draw a rounded pill with HarfBuzz-measured width. If align_right=True, x is the right edge."""
        ps = "Arial-BoldMT" if bold else "ArialMT"
        tw = text_width(label, ps, size_px)
        pw = w if w is not None else tw + 2.0 * pad_x
        px = (x - pw) if align_right else x
        rad = rx if rx is not None else min(3.44, h / 2.0)
        box = self.rect(px, y, pw, h, fill=fill, stroke=stroke, sw=sw, rx=rad)
        self.text(label, px + pw / 2.0, y + h / 2.0, size_px=size_px, bold=bold, color=text_color, anchor="middle", vcenter=True)
        return box

    def barcode(self, cx: float, y0: float, width: float = 9.0, height: float = 4.6, color: str = PAL["barcode"]) -> list[float]:
        """Draw a crisp 7-bar lineage barcode matching v7's rect-0975..rect-0981 proportions."""
        # Normalized (offset, bar_w) from v7's progenitor barcode (total width 10.17)
        bars = [
            (0.00, 0.80),
            (1.59, 0.60),
            (2.98, 1.07),
            (4.85, 0.40),
            (6.04, 0.91),
            (7.74, 0.60),
            (9.13, 0.87),
        ]
        sc = width / 10.0
        x0 = cx - width / 2.0
        for off, bw in bars:
            self.rect(x0 + off * sc, y0, bw * sc, height, fill=color, stroke="none")
        return [x0, y0, x0 + width, y0 + height]

    def stacked_card(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        fill: str = PAL["sage_card"],
        stroke: str = PAL["sage_edge"],
        back_fill: str = "#edf3f1",
        sw: float = 0.65,
        rx: float = 3.0,
        dx: float = 1.4,
        dy: float = 1.4,
    ) -> list[float]:
        """Draw a 3-layer stacked card motif (subtle visual cue for '+ 6 further time courses')."""
        fw, fh = w - 2 * dx, h - 2 * dy
        self.rect(x + 2 * dx, y + 2 * dy, fw, fh, fill=back_fill, stroke=PAL["divider"], sw=0.45, rx=rx)
        self.rect(x + dx, y + dy, fw, fh, fill="#f3f6f5", stroke=PAL["divider"], sw=0.50, rx=rx)
        return self.rect(x, y, fw, fh, fill=fill, stroke=stroke, sw=sw, rx=rx)

    def place_art(
        self,
        art,
        cx: float,
        cy: float,
        scale: float = 1.0,
        gid: str | None = None,
    ) -> list[float]:
        b = list(place_artwork(self.g, art, cx, cy, scale=scale, gid=gid))
        self.all_boxes.append((gid or "art", b))
        return b

    def check_gates(self, label: str, bounds=(249.0, 286.0, 586.5, 417.8)) -> None:
        """Fail fast on any text overlap, text under 5 pt, or element outside panel e bounds."""
        errs = []
        # 1. Text-vs-text overlap check (allow tiny 0.15u touch on descenders)
        pad = -0.15
        for i in range(len(self.text_boxes)):
            s1, b1, sz1 = self.text_boxes[i]
            if sz1 < MIN_FONT_PX - 1e-4:
                errs.append(f"font < 5pt: {s1!r} ({sz1:.2f}px)")
            if b1[0] < bounds[0] or b1[1] < bounds[1] or b1[2] > bounds[2] or b1[3] > bounds[3]:
                errs.append(f"text outside panel e: {s1!r} box={[round(v,2) for v in b1]}")
            for j in range(i + 1, len(self.text_boxes)):
                s2, b2, _ = self.text_boxes[j]
                if not (b1[2] + pad <= b2[0] or b2[2] + pad <= b1[0] or b1[3] + pad <= b2[1] or b2[3] + pad <= b1[1]):
                    errs.append(
                        f"text overlap: {s1!r} {[round(v,1) for v in b1]} vs {s2!r} {[round(v,1) for v in b2]}"
                    )
        if errs:
            raise AssertionError(f"[{label}] Layout gate failed:\n  " + "\n  ".join(errs))
        print(f"[{label}] Layout gate PASS: {len(self.text_boxes)} text items, 0 overlaps, all >= {MIN_FONT_PX}px, inside bounds")


def chromium_bin() -> str:
    if os.environ.get("CHROMIUM"):
        return os.environ["CHROMIUM"]
    hits = []
    for cache in ("Library/Caches/ms-playwright", ".cache/ms-playwright"):
        hits += glob.glob(str(Path.home() / cache / "chromium_headless_shell-*/*/chrome-headless-shell"))
    if not hits:
        sys.exit("no chrome-headless-shell found")
    return sorted(hits)[-1]


def export_pdf_and_pngs(
    svg_path: Path,
    pdf_path: Path,
    full_png_path: Path,
    panele_png_path: Path,
    dpi_full: int = 300,
    dpi_panele: int = 450,
) -> dict:
    """Export cropped SVG to live-text PDF via headless Chromium (--mute-audio) and render PNGs."""
    root = etree.parse(str(svg_path)).getroot()
    w_mm = float(root.get("width").replace("mm", ""))
    h_mm = float(root.get("height").replace("mm", ""))
    page_css = (
        f"@page{{size:{w_mm:.3f}mm {h_mm:.3f}mm;margin:0}}"
        f"html,body{{margin:0;padding:0;width:{w_mm:.3f}mm;height:{h_mm:.3f}mm;overflow:hidden;background:transparent}}"
        "svg{display:block}"
    )
    inline = etree.tostring(root, encoding="unicode")
    with tempfile.TemporaryDirectory() as tmp:
        html = Path(tmp) / "print.html"
        html.write_text(
            f"<!doctype html><html><head><meta charset='utf-8'><style>{page_css}</style></head><body>{inline}</body></html>",
            encoding="utf-8",
        )
        subprocess.run(
            [chromium_bin(), "--headless", "--mute-audio", "--no-pdf-header-footer", f"--print-to-pdf={pdf_path}", html.as_uri()],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    doc = pymupdf.open(pdf_path)
    assert len(doc) == 1, f"Expected 1 page, got {len(doc)}"
    page = doc[0]
    rect = page.rect
    want_w, want_h = w_mm / 25.4 * 72.0, h_mm / 25.4 * 72.0
    assert abs(rect.width - want_w) <= 0.6 and abs(rect.height - want_h) <= 0.6, (
        f"Page size mismatch: {rect.width:.2f}x{rect.height:.2f} vs {want_w:.2f}x{want_h:.2f}"
    )

    spans = [
        s
        for b in page.get_text("dict")["blocks"]
        for ln in b.get("lines", [])
        for s in ln["spans"]
        if s["text"].strip()
    ]
    assert spans, "No live text in PDF"
    min_pt = min(s["size"] for s in spans)
    assert min_pt >= 4.95, f"PDF contains text smaller than 5 pt: {min_pt:.2f} pt"
    fonts = sorted({f[3].split("+")[-1] for f in page.get_fonts()})

    # Full page PNG
    page.get_pixmap(dpi=dpi_full, alpha=False).save(str(full_png_path))

    # Panel e PNG (exact clip from horizontal rule line-1018 y=282 and vertical divider line-1019 x=245)
    k = rect.width / VIEWBOX[2]
    clip = pymupdf.Rect(
        (246.0 - VIEWBOX[0]) * k,
        (283.0 - VIEWBOX[1]) * k,
        rect.width,
        rect.height,
    )
    page.get_pixmap(dpi=dpi_panele, alpha=False, clip=clip).save(str(panele_png_path))

    return {
        "page_pt": [round(rect.width, 2), round(rect.height, 2)],
        "spans": len(spans),
        "min_pt": round(min_pt, 2),
        "fonts": fonts,
    }


def verify_panels_ad_identical(pdf_path: Path, ref_pdf: Path = SRC_V7_PDF, dpi: int = 300) -> int:
    """Assert ZERO differing pixels outside panel e (x >= 247.5, y >= 284.0) at 300 dpi."""
    pa = pymupdf.open(ref_pdf)[0]
    pb = pymupdf.open(pdf_path)[0]
    pma = pa.get_pixmap(dpi=dpi, alpha=False)
    pmb = pb.get_pixmap(dpi=dpi, alpha=False)
    A = np.frombuffer(pma.samples, dtype=np.uint8).reshape(pma.height, pma.width, 3).astype(np.int16)
    B = np.frombuffer(pmb.samples, dtype=np.uint8).reshape(pmb.height, pmb.width, 3).astype(np.int16)
    assert A.shape == B.shape, f"Shape mismatch: {A.shape} vs {B.shape}"

    k = pb.rect.width / VIEWBOX[2]
    s = dpi / 72.0
    ex0 = int((247.5 - VIEWBOX[0]) * k * s)
    ey0 = int((284.0 - VIEWBOX[1]) * k * s)

    diff = np.abs(A - B).max(axis=2) > 0
    mask_e = np.zeros(diff.shape, dtype=bool)
    mask_e[ey0:, ex0:] = True
    outside_diff = int((diff & ~mask_e).sum())
    inside_diff = int((diff & mask_e).sum())
    assert outside_diff == 0, f"Panels a-d NOT pixel-identical! {outside_diff} pixels differ outside panel e"
    print(f"  Pixel-identity check PASS ({pdf_path.name} vs fig1_v7.pdf @ {dpi} dpi): 0 differing px in panels a-d ({inside_diff:,} px updated inside panel e)")
    return inside_diff
