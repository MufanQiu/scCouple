# !/usr/bin/env python3
"""Fig. 1, panel e: draws the panel from values.json into the drawing of Fig. 1 (two layouts; the second is the published one).

Part of the figure replay; see figures/README.md.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from lxml import etree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from panel_e_common import (  # noqa: E402
    OUT,
    PAL,
    PanelECanvas,
    SRC_V7_SVG,
    export_pdf_and_pngs,
    f2,
    load_v7_source,
    set_cropped_viewport,
    text_width,
    verify_panels_ad_identical,
)


def remove_panel_e_and_set_divider(root: etree._Element, panel_e_nodes: list[etree._Element], divider_x: float) -> None:
    """Remove all original panel e elements (leaving panels a-d completely intact) and position line-1020."""
    for node in panel_e_nodes:
        parent = node.getparent()
        if parent is not None:
            parent.remove(node)
    div = root.xpath("//*[@id='line-1020']")[0]
    div.set("x1", f2(divider_x))
    div.set("x2", f2(divider_x))
    div.set("y1", "301.2")
    div.set("y2", "415.85")


def draw_panel_e_title(cv: PanelECanvas) -> None:
    cv.text("e", 255.60, 296.20, size_px=9.09, bold=True, color=PAL["ink"])
    cv.text("Training and evaluation", 263.88, 296.20, size_px=7.96, bold=True, color=PAL["ink"])


def build_minor() -> dict:
    root, panel_e_nodes, _buckets, art = load_v7_source()
    DIV_X = 455.76  # identical to v7
    remove_panel_e_and_set_divider(root, panel_e_nodes, DIV_X)
    cv = PanelECanvas(root)
    draw_panel_e_title(cv)

    # --- Shared subheader band (y = 301.20..309.74, exact v7 heights) ---
    HY, HH = 301.20, 8.54
    cv.pill("Population prediction", 257.61, HY, h=HH, w=88.29, size_px=7.96, bold=True,
            fill=PAL["pill_bg"], stroke="none", text_color=PAL["ink"], rx=3.44)
    cv.pill("9 time courses", 349.5, HY, h=HH, pad_x=3.8, size_px=5.68, bold=True,
            fill=PAL["sage_bg"], stroke=PAL["sage_edge"], sw=0.55, text_color=PAL["sage_text"], rx=3.44)

    cv.pill("Per-cell fate", 459.39, HY, h=HH, w=51.61, size_px=7.96, bold=True,
            fill=PAL["pill_bg"], stroke="none", text_color=PAL["ink"], rx=3.44)
    cv.pill("2 barcoded systems", 514.5, HY, h=HH, pad_x=3.8, size_px=5.68, bold=True,
            fill=PAL["sage_bg"], stroke=PAL["sage_edge"], sw=0.55, text_color=PAL["sage_text"], rx=3.44)

    # ==================== LEFT COLUMN: Population prediction (x = 253..453) ====================
    # 1. Other time courses (reused v7 icons at 0.88x for clean horizontal clearance)
    otc_b = cv.place_art(art["other_tc"], cx=276.2, cy=340.5, scale=0.88, gid="minor-other-tc")
    cv.text("Other time courses", 276.2, 324.4, size_px=6.00, color=PAL["ink"], anchor="middle")

    # 2. Arrow -> Pretrain (reused v7 transformer icon at 0.92x)
    pt_cx, pt_cy = 321.5, 340.0
    pt_b = cv.place_art(art["pretrain_only"], cx=pt_cx, cy=pt_cy, scale=0.92, gid="minor-pretrain")
    cv.text("Pretrain", pt_cx, pt_b[1] - 2.6, size_px=7.00, bold=True, color=PAL["ink"], anchor="middle")
    cv.arrow(otc_b[2] + 2.0, pt_cy, pt_b[0] - 1.2, pt_cy, sw=0.78)

    tx0, tw = 346.2, 51.0
    tx1 = tx0 + tw
    plate_b = cv.rect(tx0 - 2.2, 320.2, tw + 4.4, 37.8, fill=PAL["plate_bg"], stroke="none", rx=3.5, gid="minor-tuning-plate")

    # Upper box: Full tuning + [all 9] (generous 4.0u gap between text and pill)
    ft_y, ft_h = 322.2, 12.6
    ft_cy = ft_y + ft_h / 2.0
    cv.rect(tx0, ft_y, tw, ft_h, fill=PAL["box_bg"], stroke=PAL["box_edge"], sw=0.69, rx=2.6)
    cv.text("Full tuning", tx0 + 2.8, ft_cy, size_px=5.68, color=PAL["ink"], vcenter=True)
    cv.pill("all 9", tx1 - 2.2, ft_y + 2.4, h=7.8, w=16.8, size_px=5.68, bold=True,
            fill=PAL["sage_bg"], stroke=PAL["sage_edge"], sw=0.50, text_color=PAL["sage_text"], rx=2.4, align_right=True)

    fa_y, fa_h = 338.2, 17.6
    fa_cy = fa_y + fa_h / 2.0
    cv.rect(tx0, fa_y, tw, fa_h, fill=PAL["box_bg"], stroke="#718183", sw=0.69, rx=2.6)
    cv.text("Frozen +", tx0 + 2.8, fa_y + 6.4, size_px=5.68, color=PAL["ink"])
    sq_x = tx0 + 2.8 + text_width("Frozen +", "ArialMT", 5.68) + 2.6
    cv.rect(sq_x, fa_y + 2.2, 4.8, 4.8, fill=PAL["orange_sq_bg"], stroke=PAL["orange_sq_edge"], sw=0.40, rx=0.6)
    cv.text("adapter", tx0 + 2.8, fa_y + 14.2, size_px=5.68, color=PAL["ink"])
    cv.pill("3 main", tx1 - 2.2, fa_y + 8.6, h=7.6, w=22.4, size_px=5.68, bold=True,
            fill=PAL["orange_bg"], stroke=PAL["orange_edge"], sw=0.50, text_color=PAL["orange_text"], rx=2.4, align_right=True)

    # Smooth curved fork arrows from Pretrain -> Full tuning & Frozen + adapter
    fork_x0 = pt_b[2] + 0.8
    fork_mid = (fork_x0 + tx0) / 2.0
    cv.path(f"M{f2(fork_x0)},{f2(pt_cy)} C{f2(fork_mid)},{f2(pt_cy)} {f2(fork_mid)},{f2(ft_cy)} {f2(tx0 - 2.0)},{f2(ft_cy)}", sw=0.78)
    cv.arrowhead(tx0 - 0.5, ft_cy, 1.0, 0.0, head_len=2.5, head_hw=1.25)
    cv.path(f"M{f2(fork_x0)},{f2(pt_cy)} C{f2(fork_mid)},{f2(pt_cy)} {f2(fork_mid)},{f2(fa_cy)} {f2(tx0 - 2.0)},{f2(fa_cy)}", sw=0.78)
    cv.arrowhead(tx0 - 0.5, fa_cy, 1.0, 0.0, head_len=2.5, head_hw=1.25)

    # Merge arrows from tuning boxes -> Predicted / Test cells
    pred_cx, test_cx = 415.8, 442.8
    cells_cy = 335.0
    pred_b = cv.place_art(art["pred_cells"], cx=pred_cx, cy=cells_cy, scale=0.90, gid="minor-pred-cells")
    test_b = cv.place_art(art["test_cells"], cx=test_cx, cy=cells_cy, scale=0.90, gid="minor-test-cells")
    cv.text("Predicted", pred_cx, 321.4, size_px=6.00, color=PAL["ink"], anchor="middle")
    cv.text("Test cells", test_cx, 321.4, size_px=6.00, color=PAL["ink"], anchor="middle")

    mg_x0 = tx1 + 0.8
    mg_tip = pred_b[0] - 1.2
    mg_mid = (mg_x0 + mg_tip) / 2.0
    cv.path(f"M{f2(mg_x0)},{f2(ft_cy)} C{f2(mg_mid)},{f2(ft_cy)} {f2(mg_mid)},{f2(cells_cy)} {f2(mg_tip - 1.6)},{f2(cells_cy)}", sw=0.78)
    cv.path(f"M{f2(mg_x0)},{f2(fa_cy)} C{f2(mg_mid)},{f2(fa_cy)} {f2(mg_mid)},{f2(cells_cy)} {f2(mg_tip - 1.6)},{f2(cells_cy)}", sw=0.78)
    cv.arrowhead(mg_tip, cells_cy, 1.0, 0.0, head_len=2.5, head_hw=1.25)

    # Energy distance bracket + label
    cv.bracket_h(pred_b[0] + 1.5, test_b[2] - 1.5, y=349.0, depth=2.6, open_down=False, sw=0.61)
    cv.text("Energy distance", (pred_b[0] + test_b[2]) / 2.0, 356.0, size_px=6.00, color=PAL["ink"], anchor="middle")

    brk_x0, brk_x1 = 256.5, 451.5
    brk_y = 364.6
    cv.bracket_h(brk_x0, brk_x1, y=brk_y, depth=2.4, open_down=True, sw=0.61)
    arr_x = (plate_b[0] + plate_b[2]) / 2.0
    cv.arrow(arr_x, brk_y, arr_x, plate_b[3] + 0.5, sw=0.78, head_len=2.6, head_hw=1.3)
    cv.text("Fine-tuned & tested on 9 time courses", 257.5, 362.5, size_px=5.68, color=PAL["ink"])

    card_y0, card_y1 = 371.8, 415.8
    card_h = card_y1 - card_y0
    main_x0, main_x1 = 255.8, 390.4
    main_cx = (main_x0 + main_x1) / 2.0
    cv.rect(main_x0, card_y0, main_x1 - main_x0, card_h, fill=PAL["orange_card"], stroke=PAL["orange_edge"], sw=0.58, rx=3.0)
    cv.pill("3 main", main_cx - 11.2, card_y0 - 3.3, h=6.6, w=22.4, size_px=5.68, bold=True,
            fill=PAL["orange_bg"], stroke=PAL["orange_edge"], sw=0.50, text_color=PAL["orange_text"], rx=2.4)

    d1, d2 = 303.7, 343.7
    cv.line(d1, card_y0 + 7.5, d1, card_y1 - 2.8, stroke=PAL["divider_soft"], sw=0.55)
    cv.line(d2, card_y0 + 7.5, d2, card_y1 - 2.8, stroke=PAL["divider_soft"], sw=0.55)

    lbl_y = 382.2
    c1_cx = (main_x0 + d1) / 2.0
    c2_cx = (d1 + d2) / 2.0
    c3_cx = (d2 + main_x1) / 2.0

    cv.text("LARRY", c1_cx, lbl_y, size_px=6.25, color=PAL["ink"], anchor="middle")
    cv.place_art(art["larry_mouse"], cx=c1_cx, cy=393.0, scale=0.74, gid="minor-larry-mouse")
    cv.place_art(art["larry_3cells"], cx=c1_cx, cy=408.6, scale=0.70, gid="minor-larry-cells")

    cv.text("Veres", c2_cx, lbl_y, size_px=6.25, color=PAL["ink"], anchor="middle")
    cv.place_art(art["veres_islets"], cx=c2_cx, cy=399.6, scale=0.71, gid="minor-veres-islets")

    cv.text("ZESTA", c3_cx, lbl_y, size_px=6.25, color=PAL["ink"], anchor="middle")
    cv.place_art(art["zesta_fish"], cx=c3_cx, cy=399.6, scale=0.73, gid="minor-zesta-fish")

    # Slot 4: Stacked card "+ 6 further" [394.6.. 452.2]
    f_x0, f_w = 394.6, 57.6
    front_b = cv.stacked_card(f_x0, card_y0, f_w, card_h, fill=PAL["sage_card"], stroke=PAL["sage_edge"], sw=0.65, rx=3.0)
    fcx = (front_b[0] + front_b[2]) / 2.0
    cv.text("+ 6 further", fcx, 380.8, size_px=6.25, bold=True, color=PAL["sage_text"], anchor="middle")
    cv.line(front_b[0] + 4.0, 384.0, front_b[2] - 4.0, 384.0, stroke="#c7d6d3", sw=0.50)
    for k, line_txt in enumerate(("Lung cancer · EMT", "Cardiac (WT, KO)", "CRISPR · Embryo")):
        cv.text(line_txt, fcx, 391.8 + k * 7.5, size_px=5.68, color="#263438", anchor="middle")

    # ==================== RIGHT COLUMN: Per-cell fate (x = 459..584) ====================
    ry_mid = 321.8
    r_h_big, r_h_sm = 13.8, 10.2
    ri_x0, ri_w = 466.0, 30.0
    cv.rect(ri_x0, ry_mid - r_h_big / 2.0, ri_w, r_h_big, fill=PAL["box_bg"], stroke="#617277", sw=0.69, rx=2.6)
    cv.text("Random", ri_x0 + ri_w / 2.0, ry_mid - 0.8, size_px=5.68, color=PAL["ink"], anchor="middle")
    cv.text("init.", ri_x0 + ri_w / 2.0, ry_mid + 4.8, size_px=5.68, color=PAL["ink"], anchor="middle")

    r0_x0, r0_w = 504.2, 28.4
    cv.arrow(ri_x0 + ri_w + 1.0, ry_mid, r0_x0 - 1.0, ry_mid, sw=0.69, head_len=2.5, head_hw=1.2)
    cv.rect(r0_x0, ry_mid - r_h_sm / 2.0, r0_w, r_h_sm, fill=PAL["box_bg"], stroke="#617277", sw=0.69, rx=2.6)
    cv.text("Round 0", r0_x0 + r0_w / 2.0, ry_mid, size_px=6.00, color=PAL["ink"], anchor="middle", vcenter=True)

    r1_x0, r1_w = 540.4, 11.8
    cv.arrow(r0_x0 + r0_w + 1.0, ry_mid, r1_x0 - 1.0, ry_mid, sw=0.69, head_len=2.5, head_hw=1.2)
    cv.rect(r1_x0, ry_mid - r_h_sm / 2.0, r1_w, r_h_sm, fill=PAL["box_bg"], stroke="#617277", sw=0.69, rx=2.6)
    cv.text("1", r1_x0 + r1_w / 2.0, ry_mid, size_px=6.00, color=PAL["ink"], anchor="middle", vcenter=True)

    r2_x0, r2_w = 560.0, 11.8
    cv.arrow(r1_x0 + r1_w + 1.0, ry_mid, r2_x0 - 1.0, ry_mid, sw=0.69, head_len=2.5, head_hw=1.2)
    cv.rect(r2_x0, ry_mid - r_h_sm / 2.0, r2_w, r_h_sm, fill=PAL["box_bg"], stroke="#617277", sw=0.69, rx=2.6)
    cv.text("2", r2_x0 + r2_w / 2.0, ry_mid, size_px=6.00, color=PAL["ink"], anchor="middle", vcenter=True)

    mid_cy = 357.5
    prog_cx = 472.2
    prog_b = cv.place_art(art["right_prog_cell"], cx=prog_cx, cy=mid_cy, scale=0.92, gid="minor-prog-cell")
    cv.text("Test", prog_cx, 342.4, size_px=5.80, color=PAL["ink"], anchor="middle")
    cv.text("progenitor", prog_cx, 348.0, size_px=5.80, color=PAL["ink"], anchor="middle")
    cv.barcode(prog_cx, prog_b[3] + 1.6, width=9.4, height=5.0)

    bar_x0, bar_w, bar_h = 496.5, 16.5, 9.6
    bar_cx = bar_x0 + bar_w / 2.0
    cv.text("Predicted", bar_cx, 342.4, size_px=5.80, color=PAL["ink"], anchor="middle")
    cv.text("fate", bar_cx, 348.0, size_px=5.80, color=PAL["ink"], anchor="middle")
    cv.rect(bar_x0, mid_cy - bar_h / 2.0, bar_w * 0.70, bar_h, fill=PAL["fate_red"], stroke="none")
    cv.rect(bar_x0 + bar_w * 0.70, mid_cy - bar_h / 2.0, bar_w * 0.30, bar_h, fill=PAL["fate_blue"], stroke="none")

    arr_mid_x = (prog_b[2] + bar_x0) / 2.0
    cv.arrow(prog_b[2] + 2.0, mid_cy, bar_x0 - 1.2, mid_cy, sw=0.78, head_len=2.8, head_hw=1.35)

    r2_cx = r2_x0 + r2_w / 2.0
    hook_y = 333.2
    hook_x = arr_mid_x - 0.5
    r_turn = 2.0
    cv.path(
        f"M{f2(r2_cx)},{f2(ry_mid + r_h_sm / 2.0 + 0.8)} "
        f"V{f2(hook_y - r_turn)} Q{f2(r2_cx)},{f2(hook_y)} {f2(r2_cx - r_turn)},{f2(hook_y)} "
        f"H{f2(hook_x + r_turn)} Q{f2(hook_x)},{f2(hook_y)} {f2(hook_x)},{f2(hook_y + r_turn)} "
        f"V{f2(mid_cy - 3.0)}",
        sw=0.73,
    )
    cv.arrowhead(hook_x, mid_cy - 1.2, 0.0, 1.0, head_len=2.6, head_hw=1.3)

    rel_x0, rel_x1 = 521.5, 583.5
    rel_cx = (rel_x0 + rel_x1) / 2.0
    cv.text("Observed", rel_cx, 340.6, size_px=5.80, color=PAL["ink"], anchor="middle")
    cv.text("clonal relatives", rel_cx, 346.2, size_px=5.80, color=PAL["ink"], anchor="middle")
    rel_b = cv.place_art(art["right_clonal_all"], cx=rel_cx, cy=mid_cy - 2.0, scale=0.94, gid="minor-clonal-cells")
    cell_step = (rel_b[2] - rel_b[0]) / 4.0
    bc_y = rel_b[3] + 1.8
    for i in range(4):
        cv.barcode(rel_b[0] + (i + 0.5) * cell_step, bc_y, width=9.0, height=4.8)
    cv.bracket_h(rel_b[0] + 1.0, rel_b[2] - 1.0, y=bc_y + 7.2, depth=1.8, open_down=False, sw=0.56)
    cv.text("Barcodes for scoring", rel_cx, bc_y + 13.0, size_px=5.68, color=PAL["ink"], anchor="middle")

    # Downward arrow centered right into Information gain box (drops cleanly between fate bar & clonal relatives!)
    ig_cx = 518.5
    ig_y0, ig_h, ig_w = 384.6, 11.4, 70.0
    cv.arrow(ig_cx, 373.8, ig_cx, ig_y0 - 0.8, sw=0.80, head_len=2.8, head_hw=1.4)
    cv.rect(ig_cx - ig_w / 2.0, ig_y0, ig_w, ig_h, fill=PAL["box_bg"], stroke=PAL["box_edge_metric"], sw=0.69, rx=2.8)
    cv.text("Information gain", ig_cx, ig_y0 + ig_h / 2.0, size_px=6.82, color=PAL["ink"], anchor="middle", vcenter=True)

    # Bottom dataset strip: 2 identical 59.5 x 15.6 cards aligned flush bottom with Left y=415.8!
    ds_y0, ds_y1 = 400.2, 415.8
    ds_h = ds_y1 - ds_y0
    c_w, c_gap = 59.5, 4.0
    c_x0 = 460.5
    for idx, (name, sub) in enumerate((("LARRY", "Haematopoiesis"), ("CellTag-multi", "Reprogramming"))):
        cx0 = c_x0 + idx * (c_w + c_gap)
        cv.rect(cx0, ds_y0, c_w, ds_h, fill=PAL["sage_card"], stroke=PAL["sage_edge"], sw=0.60, rx=2.8)
        cv.barcode(cx0 + 7.4, ds_y0 + 3.8, width=7.4, height=8.0)
        tx = cx0 + 13.8
        cv.text(name, tx, ds_y0 + 6.9, size_px=5.80, bold=True, color=PAL["ink"])
        cv.text(sub, tx, ds_y0 + 13.3, size_px=5.68, color=PAL["muted"])

    cv.check_gates("minor")
    set_cropped_viewport(root)
    svg_out = OUT / "fig1_minor.svg"
    svg_out.write_text('<?xml version="1.0" encoding="UTF-8"?>\n' + etree.tostring(root, encoding="unicode") + "\n", encoding="utf-8")
    info = export_pdf_and_pngs(
        svg_out,
        OUT / "fig1_minor.pdf",
        OUT / "fig1_minor.png",
        OUT / "panel_e_minor.png",
    )
    info["panele_diff_px"] = verify_panels_ad_identical(OUT / "fig1_minor.pdf")
    return info


# =================================================================================================
# VERSION 2: Major panel e redesign
# Strict 3-band shared horizontal grid across Left & Right:
#   Band 0 (y=301.2..309.7): Section headers + parallel count pills [9 time courses] | [2 barcoded systems]
#   Band 1 (y=313.0..343.2): Training — mirror-symmetric orthogonal fork from vertically centered Pretrain
#                            | Self-coupling curly brace strictly over 1->2 + "No barcodes in training"
#   Band 2 (y=349.0..383.2): Evaluation & Scoring (identical 41.0 x 17.0 metric boxes, generous Pred. fate room,
#                            and unified curly brace under all barcodes -> "Barcodes for scoring only")
#   Band 3 (y=387.8..415.8): Evaluated Datasets
# =================================================================================================
def build_redesign() -> dict:
    root, panel_e_nodes, _buckets, art = load_v7_source()
    DIV_X = 426.8
    remove_panel_e_and_set_divider(root, panel_e_nodes, DIV_X)
    cv = PanelECanvas(root)
    draw_panel_e_title(cv)

    LX0, LX1 = 254.5, 423.0  # Left column width = 168.5
    RX0, RX1 = 430.8, 584.5  # Right column width = 153.7
    LW, RW = LX1 - LX0, RX1 - RX0

    # --- Band 0: Shared Subheaders (y = 301.20..309.74) ---
    HY, HH = 301.20, 8.54
    cv.pill("Population prediction", LX0, HY, h=HH, w=88.29, size_px=7.96, bold=True,
            fill=PAL["pill_bg"], stroke="none", text_color=PAL["ink"], rx=3.44)
    cv.pill("9 time courses", LX1, HY, h=HH, pad_x=3.8, size_px=5.68, bold=True,
            fill=PAL["sage_bg"], stroke=PAL["sage_edge"], sw=0.55, text_color=PAL["sage_text"], rx=3.44, align_right=True)

    cv.pill("Per-cell fate", RX0, HY, h=HH, w=51.61, size_px=7.96, bold=True,
            fill=PAL["pill_bg"], stroke="none", text_color=PAL["ink"], rx=3.44)
    cv.pill("2 barcoded systems", RX1, HY, h=HH, pad_x=3.8, size_px=5.68, bold=True,
            fill=PAL["sage_bg"], stroke=PAL["sage_edge"], sw=0.55, text_color=PAL["sage_text"], rx=3.44, align_right=True)

    # --- Band 1: TRAINING (shared y = 313.0..343.2, h = 30.2) ---
    B1_Y0, B1_Y1 = 313.0, 343.2
    B1_H = B1_Y1 - B1_Y0
    cv.rect(LX0, B1_Y0, LW, B1_H, fill=PAL["band_bg"], stroke=PAL["band_edge"], sw=0.50, rx=3.2)
    cv.rect(RX0, B1_Y0, RW, B1_H, fill=PAL["band_bg"], stroke=PAL["band_edge"], sw=0.50, rx=3.2)

    # Left Band 1: Exact mirror-symmetric vertical geometry!
    # Both tuning boxes share identical height 11.4, symmetrically placed around y_mid = 328.10!
    t_x0, t_x1 = 341.0, LX1 - 2.6  # w = 79.4
    t_w = t_x1 - t_x0
    pill_w = 21.8
    box_h = 11.4
    b1a_y = 315.2  # 315.2..326.6 -> cy = 320.90
    b1b_y = 329.6  # 329.6..341.0 -> cy = 335.30
    b1a_cy = b1a_y + box_h / 2.0
    b1b_cy = b1b_y + box_h / 2.0
    y_mid = (b1a_cy + b1b_cy) / 2.0  # EXACT midpoint = 328.10 (delta_y = +-7.20!)

    # Other time courses: left-aligned 2.6u cleanly inside LX0=254.5, clear gap before Pretrain!
    otc_label_x = LX0 + 2.6
    cv.text("Other time courses", otc_label_x, 318.8, size_px=5.68, color=PAL["ink"], anchor="start")
    otc_b = cv.place_art(art["other_tc"], cx=276.8, cy=y_mid + 2.3, scale=0.68, gid="redesign-other-tc")

    # Pretrain box vertically centered at EXACT y_mid = 328.10!
    pt_cx = 319.6
    pt_b = cv.place_art(art["pretrain_only"], cx=pt_cx, cy=y_mid, scale=0.76, gid="redesign-pretrain")
    cv.text("Pretrain", pt_cx, pt_b[1] - 2.2, size_px=6.00, bold=True, color=PAL["ink"], anchor="middle")
    cv.arrow(otc_b[2] + 2.0, y_mid, pt_b[0] - 1.1, y_mid, sw=0.72, head_len=2.5, head_hw=1.2)

    # Bar 1: Full tuning [all 9]
    cv.rect(t_x0, b1a_y, t_w, box_h, fill=PAL["box_white"], stroke=PAL["box_edge"], sw=0.65, rx=2.5)
    cv.text("Full tuning", t_x0 + 2.8, b1a_cy, size_px=5.68, color=PAL["ink"], vcenter=True)
    cv.pill("all 9", t_x1 - 2.0, b1a_y + 1.9, h=7.6, w=pill_w, size_px=5.68, bold=True,
            fill=PAL["sage_bg"], stroke=PAL["sage_edge"], sw=0.50, text_color=PAL["sage_text"], rx=2.4, align_right=True)

    cv.rect(t_x0, b1b_y, t_w, box_h, fill=PAL["box_white"], stroke="#718183", sw=0.65, rx=2.5)
    cv.text("Frozen + adapter", t_x0 + 2.8, b1b_cy, size_px=5.68, color=PAL["ink"], vcenter=True)
    sq_x = t_x0 + 2.8 + text_width("Frozen + adapter", "ArialMT", 5.68) + 2.1
    cv.rect(sq_x, b1b_cy - 2.0, 4.0, 4.0, fill=PAL["orange_sq_bg"], stroke=PAL["orange_sq_edge"], sw=0.40, rx=0.6)
    cv.pill("3 main", t_x1 - 2.0, b1b_y + 1.9, h=7.6, w=pill_w, size_px=5.68, bold=True,
            fill=PAL["orange_bg"], stroke=PAL["orange_edge"], sw=0.50, text_color=PAL["orange_text"], rx=2.4, align_right=True)

    # 100% mirror-symmetric orthogonal fork with smooth circular elbows (r=1.8) and dead-horizontal 0-deg entry!
    fk_start = pt_b[2] + 0.7
    fk_tip = t_x0 - 0.7
    fk_head_len = 2.4
    fk_head_hw = 1.18
    fk_end = fk_tip - fk_head_len * 0.86
    fk_r = 1.8
    fk_split = fk_start + 2.4
    etree.SubElement(
        cv.g,
        "{http://www.w3.org/2000/svg}line",
        x1=f2(fk_start), y1=f2(y_mid), x2=f2(fk_split), y2=f2(y_mid),
        fill="none", stroke=PAL["stroke"], **{"stroke-width": "0.72px", "stroke-linecap": "butt"},
    )
    fork_d = (
        f"M{f2(fk_end)},{f2(b1a_cy)} "
        f"H{f2(fk_split + fk_r)} "
        f"A{f2(fk_r)},{f2(fk_r)} 0 0 0 {f2(fk_split)},{f2(b1a_cy + fk_r)} "
        f"V{f2(b1b_cy - fk_r)} "
        f"A{f2(fk_r)},{f2(fk_r)} 0 0 0 {f2(fk_split + fk_r)},{f2(b1b_cy)} "
        f"H{f2(fk_end)}"
    )
    etree.SubElement(
        cv.g,
        "{http://www.w3.org/2000/svg}path",
        d=fork_d, fill="none", stroke=PAL["stroke"],
        **{"stroke-width": "0.72px", "stroke-linecap": "butt", "stroke-linejoin": "round"},
    )
    cv.arrowhead(fk_tip, b1a_cy, 1.0, 0.0, head_len=fk_head_len, head_hw=fk_head_hw)
    cv.arrowhead(fk_tip, b1b_cy, 1.0, 0.0, head_len=fk_head_len, head_hw=fk_head_hw)

    # Right Band 1: Random init. -> Round 0 -> [Self-coupling curly brace over 1 -> 2], plus "No barcodes in training" below!
    # Vertical center of boxes (328.4) aligns harmoniously with Left's Pretrain (328.1)!
    r_mid_y = 328.4
    ri_w, r0_w, r1_w, r2_w, agap = 32.0, 30.0, 13.0, 13.0, 7.6
    chain_w = ri_w + r0_w + r1_w + r2_w + 3 * agap
    cx0 = (RX0 + RX1 - chain_w) / 2.0

    cv.rect(cx0, r_mid_y - 6.2, ri_w, 12.4, fill=PAL["box_white"], stroke="#617277", sw=0.65, rx=2.5)
    cv.text("Random", cx0 + ri_w / 2.0, r_mid_y - 0.8, size_px=5.68, color=PAL["ink"], anchor="middle")
    cv.text("init.", cx0 + ri_w / 2.0, r_mid_y + 4.7, size_px=5.68, color=PAL["ink"], anchor="middle")

    x_r0 = cx0 + ri_w + agap
    cv.arrow(cx0 + ri_w + 0.9, r_mid_y, x_r0 - 0.9, r_mid_y, sw=0.72, head_len=2.5, head_hw=1.2)
    cv.rect(x_r0, r_mid_y - 5.1, r0_w, 10.2, fill=PAL["box_white"], stroke="#617277", sw=0.65, rx=2.5)
    cv.text("Round 0", x_r0 + r0_w / 2.0, r_mid_y, size_px=6.00, color=PAL["ink"], anchor="middle", vcenter=True)

    x_r1 = x_r0 + r0_w + agap
    cv.arrow(x_r0 + r0_w + 0.9, r_mid_y, x_r1 - 0.9, r_mid_y, sw=0.72, head_len=2.5, head_hw=1.2)
    cv.rect(x_r1, r_mid_y - 5.1, r1_w, 10.2, fill=PAL["box_white"], stroke="#617277", sw=0.65, rx=2.5)
    cv.text("1", x_r1 + r1_w / 2.0, r_mid_y, size_px=6.00, color=PAL["ink"], anchor="middle", vcenter=True)

    x_r2 = x_r1 + r1_w + agap
    cv.arrow(x_r1 + r1_w + 0.9, r_mid_y, x_r2 - 0.9, r_mid_y, sw=0.72, head_len=2.5, head_hw=1.2)
    cv.rect(x_r2, r_mid_y - 5.1, r2_w, 10.2, fill=PAL["box_white"], stroke="#617277", sw=0.65, rx=2.5)
    cv.text("2", x_r2 + r2_w / 2.0, r_mid_y, size_px=6.00, color=PAL["ink"], anchor="middle", vcenter=True)

    # Scientifically accurate smooth curly brace strictly spanning rounds 1 -> 2, pointing up to "Self-coupling"!
    sc_x0, sc_x1 = x_r1 + 0.8, x_r2 + r2_w - 0.8
    sc_cx = (sc_x0 + sc_x1) / 2.0
    cv.curly_brace_h(sc_x0, sc_x1, y_base=r_mid_y - 6.0, depth=2.3, point_down=False, sw=0.58, color=PAL["sage_edge"])
    cv.text("Self-coupling", sc_cx, 318.6, size_px=5.68, bold=True, color=PAL["sage_text"], anchor="middle")

    # Clean italic footer applying to the entire training chain (mirrors Band 2's "Barcodes for scoring only"!)
    cv.text("No barcodes in training", (RX0 + RX1) / 2.0, 340.7,
            size_px=5.68, italic=True, color=PAL["muted"], anchor="middle")

    # --- Symmetrical downward connectors: Band 1 -> Band 2 (crisp 5.8u corridor, 5.0u arrows!) ---
    B2_Y0, B2_Y1 = 349.0, 383.2
    B2_H = B2_Y1 - B2_Y0
    cv.arrow((LX0 + LX1) / 2.0, B1_Y1 + 0.4, (LX0 + LX1) / 2.0, B2_Y0 - 0.4, sw=0.72, head_len=2.5, head_hw=1.2)
    cv.arrow((RX0 + RX1) / 2.0, B1_Y1 + 0.4, (RX0 + RX1) / 2.0, B2_Y0 - 0.4, sw=0.72, head_len=2.5, head_hw=1.2)

    # --- Band 2: EVALUATION & SCORING (shared y = 349.0..383.2, h = 34.2) ---
    cv.rect(LX0, B2_Y0, LW, B2_H, fill=PAL["band_bg"], stroke=PAL["band_edge"], sw=0.50, rx=3.2)
    cv.rect(RX0, B2_Y0, RW, B2_H, fill=PAL["band_bg"], stroke=PAL["band_edge"], sw=0.50, rx=3.2)

    # Identical metric box geometry on BOTH columns (41.0 x 17.0, identical y center 365.4!)
    MET_W, MET_H = 41.0, 17.0
    MET_CY = 365.4

    # Left Band 2: Predicted vs Held-out test cells -> [Energy / distance]
    l_pred_cx, l_vs_cx, l_test_cx = 279.5, 302.5, 331.5
    cv.text("Predicted", l_pred_cx, 356.2, size_px=5.68, color=PAL["ink"], anchor="middle")
    cv.text("Held-out test cells", l_test_cx, 356.2, size_px=5.68, color=PAL["ink"], anchor="middle")
    cv.place_art(art["pred_cells"], cx=l_pred_cx, cy=368.0, scale=0.84, gid="redesign-pred-cells")
    cv.text("vs", l_vs_cx, 368.0, size_px=5.68, italic=True, color=PAL["muted"], anchor="middle", vcenter=True)
    lt_b = cv.place_art(art["test_cells"], cx=l_test_cx, cy=368.0, scale=0.84, gid="redesign-test-cells")

    l_met_x0 = LX1 - 2.8 - MET_W  # 378.2..419.2
    cv.arrow(lt_b[2] + 9.0, MET_CY, l_met_x0 - 1.4, MET_CY, sw=0.72, head_len=2.6, head_hw=1.25)
    cv.rect(l_met_x0, MET_CY - MET_H / 2.0, MET_W, MET_H, fill=PAL["box_white"], stroke=PAL["box_edge_metric"], sw=0.72, rx=2.8)
    cv.text("Energy", l_met_x0 + MET_W / 2.0, MET_CY - 1.2, size_px=6.25, bold=True, color=PAL["ink"], anchor="middle")
    cv.text("distance", l_met_x0 + MET_W / 2.0, MET_CY + 5.6, size_px=6.25, bold=True, color=PAL["ink"], anchor="middle")

    # Right Band 2: generous breathing room around Pred. fate + unified curly brace over ALL barcodes!
    rp_cx = 446.5  # "progenitor" starts at 433.7, 3.2u clear of RX0=430.5!
    cv.text("Test", rp_cx, 354.2, size_px=5.68, color=PAL["ink"], anchor="middle")
    cv.text("progenitor", rp_cx, 359.7, size_px=5.68, color=PAL["ink"], anchor="middle")
    rprog_b = cv.place_art(art["right_prog_cell"], cx=rp_cx, cy=365.1, scale=0.60, gid="redesign-prog-cell")
    bc_prog = cv.barcode(rp_cx, 370.1, width=7.4, height=3.4)

    # Generous breathing room around Pred. fate (~3.7u on left, ~3.9u before 'vs')
    rb_x0, rb_w, rb_h = 463.8, 12.0, 7.4
    rb_cx = rb_x0 + rb_w / 2.0
    cv.text("Pred.", rb_cx, 354.2, size_px=5.68, color=PAL["ink"], anchor="middle")
    cv.text("fate", rb_cx, 359.7, size_px=5.68, color=PAL["ink"], anchor="middle")
    cv.rect(rb_x0, 365.1 - rb_h / 2.0, rb_w * 0.70, rb_h, fill=PAL["fate_red"], stroke="none")
    cv.rect(rb_x0 + rb_w * 0.70, 365.1 - rb_h / 2.0, rb_w * 0.30, rb_h, fill=PAL["fate_blue"], stroke="none")
    cv.arrow(rprog_b[2] + 1.5, 365.1, rb_x0 - 1.1, 365.1, sw=0.72, head_len=2.4, head_hw=1.15)

    cv.text("vs", 482.4, 365.1, size_px=5.68, italic=True, color=PAL["muted"], anchor="middle", vcenter=True)

    rel_cx = 509.2
    cv.text("Observed", rel_cx, 354.2, size_px=5.68, color=PAL["ink"], anchor="middle")
    cv.text("clonal relatives", rel_cx, 359.7, size_px=5.68, color=PAL["ink"], anchor="middle")
    rrel_b = cv.place_art(art["right_clonal_all"], cx=rel_cx, cy=365.1, scale=0.64, gid="redesign-clonal-cells")
    cstep = (rrel_b[2] - rrel_b[0]) / 4.0
    bc_last = None
    for i in range(4):
        bc_last = cv.barcode(rrel_b[0] + (i + 0.5) * cstep, 370.1, width=6.4, height=3.4)

    # Crisp curly brace unifying BOTH progenitor & clonal-relative barcodes -> "Barcodes for scoring only"!
    cv.curly_brace_h(bc_prog[0], bc_last[2], y_base=374.1, depth=1.9, point_down=True, sw=0.52, color=PAL["muted"])
    cv.text("Barcodes for scoring only", (bc_prog[0] + bc_last[2]) / 2.0, 380.6,
            size_px=5.68, italic=True, color=PAL["muted"], anchor="middle")

    r_met_x0 = RX1 - 2.8 - MET_W  # 540.7..581.7
    cv.arrow(rrel_b[2] + 1.8, MET_CY, r_met_x0 - 1.3, MET_CY, sw=0.72, head_len=2.6, head_hw=1.25)
    cv.rect(r_met_x0, MET_CY - MET_H / 2.0, MET_W, MET_H, fill=PAL["box_white"], stroke=PAL["box_edge_metric"], sw=0.72, rx=2.8)
    cv.text("Information", r_met_x0 + MET_W / 2.0, MET_CY - 1.2, size_px=6.25, bold=True, color=PAL["ink"], anchor="middle")
    cv.text("gain", r_met_x0 + MET_W / 2.0, MET_CY + 5.6, size_px=6.25, bold=True, color=PAL["ink"], anchor="middle")

    # --- Band 3: EVALUATED DATASETS (shared y = 387.8..415.8, h = 28.0) ---
    B3_Y0, B3_Y1 = 387.8, 415.8
    B3_H = B3_Y1 - B3_Y0

    m_x0, m_x1 = LX0, 362.5
    m_cx = (m_x0 + m_x1) / 2.0
    cv.rect(m_x0, B3_Y0, m_x1 - m_x0, B3_H, fill=PAL["orange_card"], stroke=PAL["orange_edge"], sw=0.62, rx=3.0)
    cv.pill("3 main", m_cx - 11.2, B3_Y0 - 3.3, h=6.6, w=22.4, size_px=5.68, bold=True,
            fill=PAL["orange_bg"], stroke=PAL["orange_edge"], sw=0.50, text_color=PAL["orange_text"], rx=2.4)

    ld1, ld2 = 290.8, 325.0
    cv.line(ld1, B3_Y0 + 6.2, ld1, B3_Y1 - 2.4, stroke=PAL["divider_soft"], sw=0.50)
    cv.line(ld2, B3_Y0 + 6.2, ld2, B3_Y1 - 2.4, stroke=PAL["divider_soft"], sw=0.50)

    lc1, lc2, lc3 = (m_x0 + ld1) / 2.0, (ld1 + ld2) / 2.0, (ld2 + m_x1) / 2.0
    cv.text("LARRY", lc1, 396.4, size_px=5.80, bold=True, color=PAL["ink"], anchor="middle")
    cv.place_art(art["larry_mouse"], cx=lc1, cy=406.8, scale=0.66, gid="redesign-larry-mouse")

    cv.text("Veres", lc2, 396.4, size_px=5.80, bold=True, color=PAL["ink"], anchor="middle")
    cv.place_art(art["veres_islets"], cx=lc2, cy=406.6, scale=0.49, gid="redesign-veres-islets")

    cv.text("ZESTA", lc3, 396.4, size_px=5.80, bold=True, color=PAL["ink"], anchor="middle")
    cv.place_art(art["zesta_fish"], cx=lc3, cy=406.8, scale=0.56, gid="redesign-zesta-fish")

    # Stacked card "+ 6 further" [366.5.. 422.0] (w = 55.5)
    fx0, fw = 366.5, LX1 - 366.5
    fb = cv.stacked_card(fx0, B3_Y0, fw, B3_H, fill=PAL["sage_card"], stroke=PAL["sage_edge"], sw=0.62, rx=3.0, dx=1.2, dy=1.2)
    fcx = (fb[0] + fb[2]) / 2.0
    cv.pill("+ 6 further", fcx - 17.5, B3_Y0 - 3.3, h=6.6, w=35.0, size_px=5.68, bold=True,
            fill=PAL["sage_bg"], stroke=PAL["sage_edge"], sw=0.50, text_color=PAL["sage_text"], rx=2.4)
    for k, line_txt in enumerate(("Lung cancer · EMT", "Cardiac (WT, KO)", "CRISPR · Embryo")):
        cv.text(line_txt, fcx, 397.0 + k * 6.5, size_px=5.68, color="#263438", anchor="middle")

    # Right Band 3: 2 symmetric barcoded system cards [LARRY] & [CellTag-multi]
    rc_gap = 5.0
    rc_w = (RW - rc_gap) / 2.0  # 74.5 each!

    c1x0 = RX0
    c1cx = c1x0 + rc_w / 2.0
    cv.rect(c1x0, B3_Y0, rc_w, B3_H, fill=PAL["sage_card"], stroke=PAL["sage_edge"], sw=0.62, rx=3.0)
    cv.text("LARRY", c1cx, 394.0, size_px=6.10, bold=True, color=PAL["ink"], anchor="middle")
    cv.place_art(art["larry_mouse"], cx=c1cx - 6.8, cy=401.6, scale=0.50, gid="redesign-right-mouse")
    cv.barcode(c1cx + 12.2, 398.6, width=8.2, height=5.8)
    cv.text("Haematopoiesis", c1cx, 413.3, size_px=5.68, color=PAL["muted"], anchor="middle")

    c2x0 = RX0 + rc_w + rc_gap
    c2cx = c2x0 + rc_w / 2.0
    cv.rect(c2x0, B3_Y0, rc_w, B3_H, fill=PAL["sage_card"], stroke=PAL["sage_edge"], sw=0.62, rx=3.0)
    cv.text("CellTag-multi", c2cx, 394.0, size_px=6.10, bold=True, color=PAL["ink"], anchor="middle")
    p1 = cv.place_art(art["right_prog_cell"], cx=c2cx - 17.6, cy=401.6, scale=0.45, gid="redesign-ct-prog")
    p2 = cv.place_art(art["right_clonal_1"], cx=c2cx - 1.4, cy=401.6, scale=0.60, gid="redesign-ct-dest")
    cv.arrow(p1[2] + 1.0, 401.6, p2[0] - 0.9, 401.6, sw=0.65, head_len=2.1, head_hw=1.0)
    cv.barcode(c2cx + 12.8, 398.6, width=8.2, height=5.8)
    cv.text("Reprogramming", c2cx, 413.3, size_px=5.68, color=PAL["muted"], anchor="middle")

    cv.check_gates("redesign")
    set_cropped_viewport(root)
    svg_out = OUT / "fig1_redesign.svg"
    svg_out.write_text('<?xml version="1.0" encoding="UTF-8"?>\n' + etree.tostring(root, encoding="unicode") + "\n", encoding="utf-8")
    info = export_pdf_and_pngs(
        svg_out,
        OUT / "fig1_redesign.pdf",
        OUT / "fig1_redesign.png",
        OUT / "panel_e_redesign.png",
    )
    info["panele_diff_px"] = verify_panels_ad_identical(OUT / "fig1_redesign.pdf")
    return info


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    meta = {
        "source_svg": str(SRC_V7_SVG),
        "minor": build_minor(),
        "redesign": build_redesign(),
    }
    (OUT / "candidates_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\nSummary:", json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
