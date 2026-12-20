"""Step of the figure replay (figures/README.md).
Supplementary Fig. 1: independent validation on CellTag-multi LSK haematopoiesis (GSE216606).
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle

FIG_ROOT = Path(os.environ["CW_FIG_ROOT"])
REPO = Path(os.environ["CW_REPO"])
MODEL_NAME = os.environ.get("CW_MODEL_NAME", "scCouple")

SC = REPO / "supplementary_checks"
if not SC.is_dir():
    SC = REPO.parent / "supplementary_checks"
assert SC.is_dir(), f"supplementary_checks directory not found under {REPO} or {REPO.parent}"

FONT_DIR = Path(os.environ.get("CW_FONT_DIR", "/System/Library/Fonts/Supplemental"))
ARIAL_REG = os.environ.get("ARIAL", str(FONT_DIR / "Arial.ttf"))
ARIAL_BOLD = os.environ.get("ARIAL_BOLD", str(FONT_DIR / "Arial Bold.ttf"))


def make_fp(path: str, size: float, bold: bool = False) -> FontProperties:
    if Path(path).is_file():
        return FontProperties(fname=path, size=size)
    return FontProperties(family="sans-serif", weight="bold" if bold else "normal", size=size)


FP_PANEL = make_fp(ARIAL_BOLD, 8.0, bold=True)
FP_TITLE = make_fp(ARIAL_BOLD, 6.4, bold=True)
FP_HDR = make_fp(ARIAL_BOLD, 5.5, bold=True)
FP_LAB = make_fp(ARIAL_REG, 5.4)
FP_LAB_B = make_fp(ARIAL_BOLD, 5.4, bold=True)
FP_TICK = make_fp(ARIAL_REG, 5.2)
FP_NUM = make_fp(ARIAL_REG, 5.0)
FP_NUM_B = make_fp(ARIAL_BOLD, 5.0, bold=True)
FP_NOTE = make_fp(ARIAL_REG, 4.85)

MINUS = "\u2212"
INK = "#111111"
MUTED = "#555459"
GRID_COL = "#E6E6E6"
AXIS_COL = "#333333"

COL_R2 = "#E97717"
COL_R1 = "#FAC168"
COL_R0 = "#FCE491"
COL_DASH_R2 = "#90490E"
COL_WOT = "#649DD4"
COL_BASE = "#C4C2C3"
COL_SUP = "#858482"
COL_REAL = "#2B2B2B"
COL_TEAL = "#1B7F79"
COL_S0 = "#666666"


def disp(label: str) -> str:
    return label.replace("scCouple", MODEL_NAME)


def rim62(hexcol: str) -> str:
    h = hexcol.lstrip("#")
    rgb = [int(int(h[i:i + 2], 16) * 0.62) for i in (0, 2, 4)]
    return "#{:02x}{:02x}{:02x}".format(*rgb)


def fmt_signed(v: float, dec: int = 3) -> str:
    if abs(v) < 0.5 * (10 ** (-dec)):
        return f"+{0.0:.{dec}f}"
    return (f"{MINUS}{abs(v):.{dec}f}") if v < 0 else f"+{v:.{dec}f}"


def fmt_diff_star(val: float, ci: list[float], dec: int = 3) -> str:
    star = "*" if (ci[0] > 0.0 or ci[1] < 0.0) else ""
    return f"{fmt_signed(val, dec)}{star}"


def fmt_tick(v: float, dec: int = 1) -> str:
    if abs(v) < 1e-12:
        return "0"
    s = f"{abs(v):.{dec}f}"
    return (MINUS + s) if v < 0 else s


def main() -> None:
    R = json.loads((SC / "lsk_third_lineage_results.json").read_text())
    S0_DATA = json.loads((SC / "lsk_s0_ablation.json").read_text())["methods"]

    M = dict(R["methods"])
    C = dict(R["paired_contrasts"])

    gates = []

    def gate(item: str, got, want, tol: float = 5e-4) -> None:
        ok = (abs(got - want) <= tol) if isinstance(want, (int, float)) and isinstance(got, (int, float)) else (got == want)
        gates.append((item, got, want, ok))
        assert ok, (item, got, want)

    gate("LSK round 2 calibrated IG = 0.176", round(M["scCouple (round 2)"]["calibrated_ig"]["point"], 3), 0.176)
    gate("LSK round 2 macro 6-class AUROC = 0.870", round(M["scCouple (round 2)"]["discrimination_and_correlation"]["macro_6class_auroc"]["point"], 3), 0.870)
    gate("LSK S=0 round 2 calibrated IG = 0.071", round(S0_DATA["scCouple S=0 (round 2)"]["calibrated_ig"]["point"], 3), 0.071)
    gate("LSK real clones single-fate rate = 54.5%", round(100.0 * R["dataset"]["real_clones_single_fate_rate"], 1), 54.5)

    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42
    plt.rcParams["axes.unicode_minus"] = False

    W_PT = 510.24
    PAD_L = 8.0
    PAD_R = 8.0

    row_spec = [
        ("row", "scCouple (round 2)", disp("scCouple (round 2)"), COL_R2, True),
        ("row", "scCouple (round 1)", disp("scCouple (round 1)"), COL_R1, False),
        ("row", "scCouple (round 0)", disp("scCouple (round 0)"), COL_R0, False),
        ("hdr", "Snapshot generative baselines", None, None, False),
        ("row", "PRESCIENT", "PRESCIENT (+KEGG)", COL_BASE, False),
        ("row", "PI-SDE", "PI-SDE", COL_BASE, False),
        ("row", "OT-CFM", "OT-CFM", COL_BASE, False),
        ("hdr", "Optimal transport & supervised", None, None, False),
        ("row", "WOT (default)", "WOT (default)", COL_WOT, False),
        ("row", "Lineage-supervised", "Lineage-supervised", COL_SUP, False),
    ]

    a_top = 8.0
    hdr_y = a_top + 19.5
    y_cur = hdr_y + 11.0
    row_ys_a = []
    for item in row_spec:
        if item[0] == "hdr":
            y_cur += 3.5
            row_ys_a.append(y_cur)
            y_cur += 9.5
        else:
            row_ys_a.append(y_cur)
            y_cur += 11.8
    a_axis_y = y_cur + 2.0
    a_foot_y = a_axis_y + 14.5
    div_y = a_foot_y + 8.5

    b_top = div_y + 7.5
    b_hdr_y = b_top + 17.0
    b_leg_y = b_hdr_y + 8.5
    yb_cur = b_leg_y + 9.5
    row_ys_b = []
    for item in row_spec:
        if item[0] == "hdr":
            yb_cur += 3.0
            row_ys_b.append(yb_cur)
            yb_cur += 8.4
        else:
            row_ys_b.append(yb_cur)
            yb_cur += 11.2
    b_axis_y = yb_cur + 1.5
    H_PT = round(b_axis_y + 20.0, 2)

    fig = plt.figure(figsize=(W_PT / 72.0, H_PT / 72.0), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0.0, W_PT)
    ax.set_ylim(H_PT, 0.0)
    ax.axis("off")

    # Panel a
    ax.text(PAD_L, a_top + 6.5, "a", fontproperties=FP_PANEL, color=INK, ha="left", va="center")
    ax.text(
        PAD_L + 11.0, a_top + 6.5,
        "Independent validation on CellTag-multi LSK haematopoiesis (GSE216606, day 2.5 \u2192 5.0; n = 242 test clones)",
        fontproperties=FP_TITLE, color=INK, ha="left", va="center",
    )

    a_lab_r = 108.0
    a1_x0, a1_x1, a1_dr = 114.0, 248.0, 294.0
    a2_x0, a2_x1, a2_dr = 308.0, 456.0, 502.0

    ax.text((a1_x0 + a1_x1) / 2, hdr_y, "Calibrated information gain (nats)", fontproperties=FP_HDR, color=INK, ha="center", va="center")
    ax.text(a1_dr, hdr_y, "Round 2 \u2212 row", fontproperties=FP_HDR, color=MUTED, ha="right", va="center")
    ax.text((a2_x0 + a2_x1) / 2, hdr_y, "Uncalibrated information gain (nats)", fontproperties=FP_HDR, color=INK, ha="center", va="center")
    ax.text(a2_dr, hdr_y, "Round 2 \u2212 row", fontproperties=FP_HDR, color=MUTED, ha="right", va="center")

    a1_min, a1_max = 0.0, 0.58
    a2_min, a2_max = -1.60, 0.60
    sx_a1 = lambda v: a1_x0 + (v - a1_min) / (a1_max - a1_min) * (a1_x1 - a1_x0)
    sx_a2 = lambda v: a2_x0 + (v - a2_min) / (a2_max - a2_min) * (a2_x1 - a2_x0)

    plot_top_a = hdr_y + 5.5
    for tv in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
        tx = sx_a1(tv)
        ax.plot([tx, tx], [plot_top_a, a_axis_y], color=GRID_COL if tv > 0 else AXIS_COL, lw=0.45 if tv > 0 else 0.65, zorder=1)
        ax.plot([tx, tx], [a_axis_y, a_axis_y + 2.2], color=AXIS_COL, lw=0.6)
        ax.text(tx, a_axis_y + 7.2, fmt_tick(tv, 1), fontproperties=FP_TICK, color=INK, ha="center", va="center")
    ax.plot([a1_x0, a1_x1], [a_axis_y, a_axis_y], color=AXIS_COL, lw=0.65)
    ax.plot([sx_a1(M["scCouple (round 2)"]["calibrated_ig"]["point"])] * 2, [plot_top_a, a_axis_y], color=COL_DASH_R2, lw=0.7, ls="--", zorder=2)

    for tv in (-1.5, -1.0, -0.5, 0.0, 0.5):
        tx = sx_a2(tv)
        ax.plot([tx, tx], [plot_top_a, a_axis_y], color=GRID_COL if abs(tv) > 1e-9 else AXIS_COL, lw=0.45 if abs(tv) > 1e-9 else 0.7, zorder=1)
        ax.plot([tx, tx], [a_axis_y, a_axis_y + 2.2], color=AXIS_COL, lw=0.6)
        ax.text(tx, a_axis_y + 7.2, fmt_tick(tv, 1), fontproperties=FP_TICK, color=INK, ha="center", va="center")
    ax.plot([a2_x0, a2_x1], [a_axis_y, a_axis_y], color=AXIS_COL, lw=0.65)
    ax.plot([sx_a2(M["scCouple (round 2)"]["uncalibrated_ig"]["point"])] * 2, [plot_top_a, a_axis_y], color=COL_DASH_R2, lw=0.7, ls="--", zorder=2)

    BAR_H = 6.6
    for (kind, mkey, label_long, fill, is_bold), yc in zip(row_spec, row_ys_a):
        if kind == "hdr":
            ax.text(a_lab_r, yc, mkey, fontproperties=FP_HDR, color=MUTED, ha="right", va="center")
            ax.plot([a1_x0, a1_dr], [yc, yc], color="#EEEEEE", lw=0.5, zorder=0)
            ax.plot([a2_x0, a2_dr], [yc, yc], color="#EEEEEE", lw=0.5, zorder=0)
            continue
        ax.text(a_lab_r, yc, label_long, fontproperties=FP_LAB_B if is_bold else FP_LAB, color=INK, ha="right", va="center")

        cig = M[mkey]["calibrated_ig"]
        v1, lo1, hi1 = cig["point"], cig["ci95"][0], cig["ci95"][1]
        ax.add_patch(Rectangle((sx_a1(min(0.0, v1)), yc - BAR_H / 2), abs(sx_a1(v1) - sx_a1(0.0)), BAR_H, facecolor=fill, edgecolor=rim62(fill), lw=0.55, zorder=3))
        ax.plot([sx_a1(lo1), sx_a1(hi1)], [yc, yc], color=INK, lw=0.75, zorder=4)
        ax.plot([sx_a1(lo1), sx_a1(lo1)], [yc - 1.5, yc + 1.5], color=INK, lw=0.65, zorder=4)
        ax.plot([sx_a1(hi1), sx_a1(hi1)], [yc - 1.5, yc + 1.5], color=INK, lw=0.65, zorder=4)
        if mkey == "scCouple (round 2)":
            ax.text(a1_dr, yc, "ref", fontproperties=FP_NUM_B, color=COL_DASH_R2, ha="right", va="center")
        else:
            cc = C[f"scCouple (round 2) minus {mkey}"]["ig_cal"]
            d_txt = fmt_diff_star(cc["diff"], cc["ci95"], 3)
            ax.text(a1_dr, yc, d_txt, fontproperties=FP_NUM, color=INK if "*" in d_txt else MUTED, ha="right", va="center")

        uig = M[mkey]["uncalibrated_ig"]
        v2, lo2, hi2 = uig["point"], uig["ci95"][0], uig["ci95"][1]
        ax.add_patch(Rectangle((sx_a2(min(0.0, v2)), yc - BAR_H / 2), abs(sx_a2(v2) - sx_a2(0.0)), BAR_H, facecolor=fill, edgecolor=rim62(fill), lw=0.55, zorder=3))
        ax.plot([sx_a2(lo2), sx_a2(hi2)], [yc, yc], color=INK, lw=0.75, zorder=4)
        ax.plot([sx_a2(lo2), sx_a2(lo2)], [yc - 1.5, yc + 1.5], color=INK, lw=0.65, zorder=4)
        ax.plot([sx_a2(hi2), sx_a2(hi2)], [yc - 1.5, yc + 1.5], color=INK, lw=0.65, zorder=4)
        if mkey == "scCouple (round 2)":
            ax.text(a2_dr, yc, "ref", fontproperties=FP_NUM_B, color=COL_DASH_R2, ha="right", va="center")
        else:
            cc2 = C[f"scCouple (round 2) minus {mkey}"]["ig_uncal"]
            d_txt2 = fmt_diff_star(cc2["diff"], cc2["ci95"], 3)
            ax.text(a2_dr, yc, d_txt2, fontproperties=FP_NUM, color=INK if "*" in d_txt2 else MUTED, ha="right", va="center")

    ax.text(
        PAD_L + 11.0, a_foot_y,
        "Right columns: paired difference (round 2 \u2212 row); * 95% CI excludes 0 (2,000 clone-bootstrap resamples).",
        fontproperties=FP_NOTE, color=MUTED, ha="left", va="center",
    )
    ax.plot([PAD_L, W_PT - PAD_R], [div_y, div_y], color="#E0E0E0", lw=0.55)

    # Panel b
    ax.text(PAD_L, b_top + 5.0, "b", fontproperties=FP_PANEL, color=INK, ha="left", va="center")
    ax.text(PAD_L + 11.0, b_top + 5.0, "Uncalibrated discrimination & clonal fate bias", fontproperties=FP_TITLE, color=INK, ha="left", va="center")

    b_lab_r = 108.0
    b1_x0, b1_x1 = 114.0, 188.0
    b2_x0, b2_x1 = 198.0, 264.0
    ax.text((b1_x0 + b1_x1) / 2, b_hdr_y, "AUC (uncalibrated)", fontproperties=FP_HDR, color=INK, ha="center", va="center")
    ax.text((b2_x0 + b2_x1) / 2, b_hdr_y, "Neu/Mo bias r", fontproperties=FP_HDR, color=INK, ha="center", va="center")

    ax.scatter([b1_x0 + 1.0], [b_leg_y], s=13, marker="o", facecolor=COL_R2, edgecolor=INK, lw=0.5, zorder=5)
    ax.text(b1_x0 + 5.2, b_leg_y, "Macro 6-class", fontproperties=FP_NOTE, color=INK, ha="left", va="center")
    ax.scatter([b1_x0 + 44.5], [b_leg_y], s=11, marker="D", facecolor="#FFFFFF", edgecolor=INK, lw=0.65, zorder=5)
    ax.text(b1_x0 + 48.5, b_leg_y, "Neu/Mo", fontproperties=FP_NOTE, color=INK, ha="left", va="center")

    b1_min, b1_max = 0.54, 0.98
    b2_min, b2_max = 0.10, 0.78
    sx_b1 = lambda v: b1_x0 + (v - b1_min) / (b1_max - b1_min) * (b1_x1 - b1_x0)
    sx_b2 = lambda v: b2_x0 + (v - b2_min) / (b2_max - b2_min) * (b2_x1 - b2_x0)

    plot_top_b = b_leg_y + 4.5
    for tv in (0.6, 0.7, 0.8, 0.9):
        tx = sx_b1(tv)
        ax.plot([tx, tx], [plot_top_b, b_axis_y], color=GRID_COL, lw=0.45, zorder=1)
        ax.plot([tx, tx], [b_axis_y, b_axis_y + 2.0], color=AXIS_COL, lw=0.6)
        ax.text(tx, b_axis_y + 7.2, fmt_tick(tv, 1), fontproperties=FP_TICK, color=INK, ha="center", va="center")
    ax.plot([b1_x0, b1_x1], [b_axis_y, b_axis_y], color=AXIS_COL, lw=0.65)
    ax.plot([sx_b1(M["scCouple (round 2)"]["discrimination_and_correlation"]["macro_6class_auroc"]["point"])] * 2, [plot_top_b, b_axis_y], color=COL_DASH_R2, lw=0.65, ls="--", zorder=2)

    for tv in (0.2, 0.4, 0.6):
        tx = sx_b2(tv)
        ax.plot([tx, tx], [plot_top_b, b_axis_y], color=GRID_COL, lw=0.45, zorder=1)
        ax.plot([tx, tx], [b_axis_y, b_axis_y + 2.0], color=AXIS_COL, lw=0.6)
        ax.text(tx, b_axis_y + 7.2, fmt_tick(tv, 1), fontproperties=FP_TICK, color=INK, ha="center", va="center")
    ax.plot([b2_x0, b2_x1], [b_axis_y, b_axis_y], color=AXIS_COL, lw=0.65)
    ax.plot([sx_b2(M["scCouple (round 2)"]["discrimination_and_correlation"]["neu_mo_pearson_r"]["point"])] * 2, [plot_top_b, b_axis_y], color=COL_DASH_R2, lw=0.65, ls="--", zorder=2)

    for (kind, mkey, label_long, fill, is_bold), yc in zip(row_spec, row_ys_b):
        if kind == "hdr":
            ax.text(b_lab_r, yc, mkey, fontproperties=FP_NOTE, color=MUTED, ha="right", va="center")
            ax.plot([b1_x0, b1_x1], [yc, yc], color="#EEEEEE", lw=0.45, zorder=0)
            ax.plot([b2_x0, b2_x1], [yc, yc], color="#EEEEEE", lw=0.45, zorder=0)
            continue
        ax.text(b_lab_r, yc, label_long, fontproperties=FP_LAB_B if is_bold else FP_LAB, color=INK, ha="right", va="center")
        dc = M[mkey]["discrimination_and_correlation"]
        ma, na, nr = dc["macro_6class_auroc"], dc["neu_mo_auroc"], dc["neu_mo_pearson_r"]
        ym, yn = yc - 1.8, yc + 1.8
        ax.plot([sx_b1(ma["ci95"][0]), sx_b1(ma["ci95"][1])], [ym, ym], color=rim62(fill), lw=0.85, zorder=3)
        ax.scatter([sx_b1(ma["point"])], [ym], s=13.5, marker="o", facecolor=fill, edgecolor=INK, lw=0.5, zorder=4)
        ax.plot([sx_b1(na["ci95"][0]), sx_b1(na["ci95"][1])], [yn, yn], color="#777777", lw=0.6, zorder=3)
        ax.scatter([sx_b1(na["point"])], [yn], s=10.0, marker="D", facecolor="#FFFFFF", edgecolor=INK, lw=0.55, zorder=4)
        ax.plot([sx_b2(nr["ci95"][0]), sx_b2(nr["ci95"][1])], [yc, yc], color=INK, lw=0.75, zorder=3)
        ax.scatter([sx_b2(nr["point"])], [yc], s=14.0, marker="o", facecolor=fill, edgecolor=INK, lw=0.5, zorder=4)

    # Panel c
    c_left = 276.0
    ax.text(c_left, b_top + 5.0, "c", fontproperties=FP_PANEL, color=INK, ha="left", va="center")
    ax.text(c_left + 11.0, b_top + 5.0, "Rounds, rotation ablation (S = 0) & fate dispersion", fontproperties=FP_TITLE, color=INK, ha="left", va="center")

    c1_x0, c1_x1 = 298.0, 368.0
    xs_r = [c1_x0 + 11.0, (c1_x0 + c1_x1) / 2.0, c1_x1 - 11.0]
    c1a_y0, c1a_y1 = plot_top_b + 3.0, b_top + 81.5
    ax.text((c1_x0 + c1_x1) / 2, b_hdr_y, "Calibrated IG by round", fontproperties=FP_HDR, color=INK, ha="center", va="center")
    ax.plot([c1_x0 - 2.0, c1_x0 + 4.5], [b_leg_y, b_leg_y], color=COL_R2, lw=1.1)
    ax.text(c1_x0 + 6.0, b_leg_y, "Full", fontproperties=FP_NOTE, color=INK, ha="left", va="center")
    ax.plot([c1_x0 + 19.0, c1_x0 + 25.5], [b_leg_y, b_leg_y], color=COL_S0, lw=0.95, ls="--")
    ax.text(c1_x0 + 27.0, b_leg_y, "No rotation term", fontproperties=FP_NOTE, color=MUTED, ha="left", va="center")

    ig_ymin, ig_ymax = 0.0, 0.31
    sy_c1a = lambda v: c1a_y1 - (v - ig_ymin) / (ig_ymax - ig_ymin) * (c1a_y1 - c1a_y0)
    for tv in (0.0, 0.1, 0.2, 0.3):
        ty = sy_c1a(tv)
        ax.plot([c1_x0, c1_x1], [ty, ty], color=GRID_COL if tv > 0 else AXIS_COL, lw=0.45 if tv > 0 else 0.65, zorder=1)
        ax.plot([c1_x0 - 2.0, c1_x0], [ty, ty], color=AXIS_COL, lw=0.55)
        ax.text(c1_x0 - 3.5, ty, f"{tv:.1f}" if tv > 0 else "0", fontproperties=FP_TICK, color=INK, ha="right", va="center")
    ax.plot([c1_x0, c1_x0], [c1a_y0, c1a_y1], color=AXIS_COL, lw=0.65)
    ax.plot([c1_x0, c1_x1], [c1a_y1, c1a_y1], color=AXIS_COL, lw=0.65)

    r_names = ["scCouple (round 0)", "scCouple (round 1)", "scCouple (round 2)"]
    s0_names = ["scCouple S=0 (round 0)", "scCouple S=0 (round 1)", "scCouple S=0 (round 2)"]
    r_cols = [COL_R0, COL_R1, COL_R2]
    ig_pts = [M[n]["calibrated_ig"]["point"] for n in r_names]
    ig_cis = [M[n]["calibrated_ig"]["ci95"] for n in r_names]
    s0_pts = [S0_DATA[n]["calibrated_ig"]["point"] for n in s0_names]
    s0_cis = [S0_DATA[n]["calibrated_ig"]["ci95"] for n in s0_names]

    ax.plot(xs_r, [sy_c1a(v) for v in s0_pts], color=COL_S0, lw=0.95, ls="--", zorder=2)
    for xr, pt, ci in zip(xs_r, s0_pts, s0_cis):
        ax.plot([xr + 1.8, xr + 1.8], [sy_c1a(max(0.0, ci[0])), sy_c1a(ci[1])], color=COL_S0, lw=0.6, alpha=0.8, zorder=3)
        ax.scatter([xr + 1.8], [sy_c1a(pt)], s=12.0, marker="s", facecolor="#FFFFFF", edgecolor=COL_S0, lw=0.65, zorder=4)
    ax.text(xs_r[2] - 8.5, sy_c1a(0.036), "0.071", fontproperties=FP_NOTE, color=COL_S0, ha="center", va="center")

    ax.plot(xs_r, [sy_c1a(v) for v in ig_pts], color=COL_R2, lw=1.2, zorder=4)
    for idx, (xr, pt, ci, col) in enumerate(zip(xs_r, ig_pts, ig_cis, r_cols)):
        ax.plot([xr - 1.2, xr - 1.2], [sy_c1a(ci[0]), sy_c1a(ci[1])], color=INK, lw=0.7, zorder=4)
        ax.scatter([xr - 1.2], [sy_c1a(pt)], s=17.5, facecolor=col, edgecolor=INK, lw=0.6, zorder=5)
        ax.text(xr - 1.2, sy_c1a(ci[1]) - 3.8, f"+{pt:.3f}", fontproperties=FP_NUM_B if idx == 2 else FP_NUM, color=INK, ha="center", va="center")

    c1b_y0, c1b_y1 = c1a_y1 + 20.5, b_axis_y
    ax.text((c1_x0 + c1_x1) / 2, c1a_y1 + 12.0, "Population energy dist.", fontproperties=FP_HDR, color=INK, ha="center", va="center")
    ed_ymin, ed_ymax = 0.0, 0.036
    sy_c1b = lambda v: c1b_y1 - (v - ed_ymin) / (ed_ymax - ed_ymin) * (c1b_y1 - c1b_y0)
    for tv in (0.0, 0.015, 0.030):
        ty = sy_c1b(tv)
        ax.plot([c1_x0, c1_x1], [ty, ty], color=GRID_COL if tv > 0 else AXIS_COL, lw=0.45 if tv > 0 else 0.65, zorder=1)
        ax.plot([c1_x0 - 2.0, c1_x0], [ty, ty], color=AXIS_COL, lw=0.55)
        ax.text(c1_x0 - 3.5, ty, f"{tv:.3f}" if tv > 0 else "0", fontproperties=FP_TICK, color=INK, ha="right", va="center")
    ax.plot([c1_x0, c1_x0], [c1b_y0, c1b_y1], color=AXIS_COL, lw=0.65)
    ax.plot([c1_x0, c1_x1], [c1b_y1, c1b_y1], color=AXIS_COL, lw=0.65)

    ed_pts = [M[n]["population_energy_distance"]["energy_distance_mean"] for n in r_names]
    ed_seeds = [M[n]["population_energy_distance"]["energy_distance_per_seed"] for n in r_names]
    ax.plot(xs_r, [sy_c1b(v) for v in ed_pts], color=COL_TEAL, lw=1.2, zorder=3)
    for idx, (xr, pt, sds) in enumerate(zip(xs_r, ed_pts, ed_seeds)):
        for j, sv in enumerate(sds):
            ax.scatter([xr + (j - 1) * 2.5], [sy_c1b(sv)], s=6.0, facecolor="#8CD3CE", edgecolor=COL_TEAL, lw=0.4, zorder=4)
        ax.scatter([xr], [sy_c1b(pt)], s=16.5, facecolor=COL_TEAL, edgecolor=INK, lw=0.55, zorder=5)
        ax.text(xr, sy_c1b(max(pt, max(sds))) - 4.5, f"{pt:.4f}", fontproperties=FP_NUM, color=COL_TEAL, ha="center", va="center")
        ax.text(xr, c1b_y1 + 7.2, f"round {idx}", fontproperties=FP_NOTE, color=INK, ha="center", va="center")

    c2_lab_r = 426.0
    c2_x0, c2_x1 = 430.0, 502.0
    ax.text((c2_x0 + c2_x1) / 2 - 2.0, b_hdr_y, "All samples in one fate (%)", fontproperties=FP_HDR, color=INK, ha="center", va="center")
    ax.text((c2_x0 + c2_x1) / 2 - 2.0, b_leg_y, "min(m, 64) draws per clone", fontproperties=FP_NOTE, color=MUTED, ha="center", va="center")

    real_sf = 100.0 * R["dataset"]["real_clones_single_fate_rate"]
    sf_rows = [
        ("Real clones", real_sf, None, COL_REAL, True),
        (disp("scCouple (round 2)"), 100.0 * M["scCouple (round 2)"]["single_fate_collapse"]["single_fate_rate"],
         [100.0 * x for x in M["scCouple (round 2)"]["single_fate_collapse"]["single_fate_ci95"]], COL_R2, True),
        (disp("scCouple (round 1)"), 100.0 * M["scCouple (round 1)"]["single_fate_collapse"]["single_fate_rate"],
         [100.0 * x for x in M["scCouple (round 1)"]["single_fate_collapse"]["single_fate_ci95"]], COL_R1, False),
        (disp("scCouple (round 0)"), 100.0 * M["scCouple (round 0)"]["single_fate_collapse"]["single_fate_rate"],
         [100.0 * x for x in M["scCouple (round 0)"]["single_fate_collapse"]["single_fate_ci95"]], COL_R0, False),
        ("PI-SDE", 100.0 * M["PI-SDE"]["single_fate_collapse"]["single_fate_rate"],
         [100.0 * x for x in M["PI-SDE"]["single_fate_collapse"]["single_fate_ci95"]], COL_BASE, False),
        ("PRESCIENT (+KEGG)", 100.0 * M["PRESCIENT"]["single_fate_collapse"]["single_fate_rate"],
         [100.0 * x for x in M["PRESCIENT"]["single_fate_collapse"]["single_fate_ci95"]], COL_BASE, False),
        ("OT-CFM", 100.0 * M["OT-CFM"]["single_fate_collapse"]["single_fate_rate"],
         [100.0 * x for x in M["OT-CFM"]["single_fate_collapse"]["single_fate_ci95"]], COL_BASE, False),
    ]
    sx_c2 = lambda v: c2_x0 + (v / 105.0) * (c2_x1 - c2_x0)
    c2_top_y = plot_top_b + 5.0
    c2_step = (b_axis_y - c2_top_y - 6.0) / max(1, len(sf_rows) - 1)
    c2_ys = [c2_top_y + i * c2_step for i in range(len(sf_rows))]

    for tv in (0, 50, 100):
        tx = sx_c2(tv)
        ax.plot([tx, tx], [plot_top_b, b_axis_y], color=GRID_COL if tv > 0 else AXIS_COL, lw=0.45 if tv > 0 else 0.65, zorder=1)
        ax.plot([tx, tx], [b_axis_y, b_axis_y + 2.0], color=AXIS_COL, lw=0.6)
        ax.text(tx, b_axis_y + 7.2, f"{tv}", fontproperties=FP_TICK, color=INK, ha="center", va="center")
    ax.plot([c2_x0, c2_x1], [b_axis_y, b_axis_y], color=AXIS_COL, lw=0.65)
    ax.plot([sx_c2(real_sf), sx_c2(real_sf)], [plot_top_b, b_axis_y], color=COL_REAL, lw=0.7, ls="--", zorder=2)

    for (lab, val, ci, col, is_b), yc in zip(sf_rows, c2_ys):
        ax.text(c2_lab_r, yc, lab, fontproperties=FP_LAB_B if is_b else FP_LAB, color=INK, ha="right", va="center")
        ax.add_patch(Rectangle((c2_x0, yc - 3.3), sx_c2(val) - sx_c2(0.0), 6.6, facecolor=col, edgecolor=rim62(col) if col != COL_REAL else INK, lw=0.55, zorder=3))
        if ci is not None and (ci[1] - ci[0]) > 1e-6:
            ax.plot([sx_c2(ci[0]), sx_c2(ci[1])], [yc, yc], color=INK, lw=0.75, zorder=4)
        if val > 75.0:
            x_anchor = sx_c2(ci[0]) - 2.0 if (ci is not None and (ci[1] - ci[0]) > 1e-6) else sx_c2(val) - 2.0
            ax.text(x_anchor, yc, f"{val:.1f}%", fontproperties=FP_NUM, color=INK, ha="right", va="center", zorder=5)
        else:
            x_txt = sx_c2(ci[1] if ci is not None else val) + 1.2
            ax.text(x_txt, yc, f"{val:.1f}%", fontproperties=FP_NUM_B if is_b else FP_NUM, color=INK, ha="left", va="center", zorder=5)

    out_dir = FIG_ROOT / "out/supp/page"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_pdf = out_dir / "suppfig1.pdf"
    fig.savefig(out_pdf, format="pdf", dpi=300)
    plt.close(fig)

    checks_csv = out_dir / "suppfig1_checks.csv"
    with checks_csv.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["item", "got", "want", "pass"])
        w.writerows(gates)
    print(f"wrote {out_pdf} ({out_pdf.stat().st_size} bytes, {W_PT:.2f} x {H_PT:.2f} pt); {len(gates)} gates pass")


if __name__ == "__main__":
    main()
