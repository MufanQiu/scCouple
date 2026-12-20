"""Step of the figure replay (figures/README.md).
Supplementary Fig. 2: clone-size-stratified fate dispersion, reprogramming generative baselines
and 128-dimensional SDE diffusion-scale sensitivity.
"""
from __future__ import annotations

import csv
import json
import math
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
COL_R0 = "#FCE491"
COL_DASH_R2 = "#90490E"
COL_WOT = "#649DD4"
COL_BASE = "#C4C2C3"
COL_REAL = "#2B2B2B"
COL_PRESC = "#B85D5D"
COL_PISDE = "#4E6A7F"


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
    B = json.loads((SC / "dispersion_stratified_and_replay.json").read_text())
    B1 = json.loads((SC / "celltag_reprogramming_gen_baselines.json").read_text())
    B2 = json.loads((SC / "larry_sde_diffusion_scale.json").read_text())

    gates = []

    def gate(item: str, got, want, tol: float = 5e-4) -> None:
        ok = (abs(got - want) <= tol) if isinstance(want, (int, float)) and isinstance(got, (int, float)) else (got == want)
        gates.append((item, got, want, ok))
        assert ok, (item, got, want)

    gate("CellTag reprogramming round 1 (lam=0.3) IG = 0.196", round(B1["methods"]["scCouple (round 1, lam=0.3)"]["ig_cal"]["estimate"], 3), 0.196)
    gate("CellTag reprogramming real clones single-fate = 47.0%", round(100.0 * B1["dataset"]["real_clones_single_fate_share"]["estimate"], 1), 47.0)
    gate("LARRY CF-r2 day-6 energy distance = 0.025", round(B2["arms"]["CF-r2"]["day6"]["population"]["energy"]["mean"], 3), 0.025)
    gate("LARRY m>10 real clones single-fate = 13.6%", round(100.0 * B["larry_day6"]["stratified_dispersion"]["m>10"]["methods"]["Real clones"]["clone_weighted_mc"]["mean"], 1), 13.6)

    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42
    plt.rcParams["axes.unicode_minus"] = False

    W_PT = 510.24
    H_PT = 428.0
    PAD_L, PAD_R = 10.0, 10.0

    fig = plt.figure(figsize=(W_PT / 72.0, H_PT / 72.0), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0.0, W_PT)
    ax.set_ylim(H_PT, 0.0)
    ax.axis("off")

    # PANEL A: Clone-size-stratified single-fate share (LARRY & LSK)
    a_top = 8.0
    ax.text(PAD_L, a_top + 5.5, "a", fontproperties=FP_PANEL, color=INK, ha="left", va="center")
    ax.text(
        PAD_L + 11.0, a_top + 5.5,
        "All samples in one fate by clone size (clone-weighted; 95% CIs)",
        fontproperties=FP_TITLE, color=INK, ha="left", va="center",
    )

    strata = ["m=2", "m=3-5", "m=6-10", "m>10"]
    strata_labs = ["m = 2", "3\u20135", "6\u201310", ">10"]
    curves_larry = [
        ("Real clones", COL_REAL, "s", "--"),
        ("scCouple (round 2)", COL_R2, "o", "-"),
        ("WOT (default)", COL_WOT, "^", "-"),
        ("OT-CFM", "#7A7A7A", "D", ":"),
        ("PI-SDE", COL_PISDE, "v", ":"),
        ("PRESCIENT (uniform)", COL_PRESC, "P", ":"),
    ]
    curves_lsk = [
        ("Real clones", COL_REAL, "s", "--"),
        ("scCouple (round 2)", COL_R2, "o", "-"),
        ("WOT (default)", COL_WOT, "^", "-"),
        ("OT-CFM", "#7A7A7A", "D", ":"),
        ("PI-SDE", COL_PISDE, "v", ":"),
        ("PRESCIENT (+KEGG)", COL_PRESC, "P", ":"),
    ]
    leg_items = [
        ("Real clones", COL_REAL, "s", "--"),
        ("scCouple (round 2)", COL_R2, "o", "-"),
        ("WOT (default)", COL_WOT, "^", "-"),
        ("OT-CFM", "#7A7A7A", "D", ":"),
        ("PI-SDE", COL_PISDE, "v", ":"),
        ("PRESCIENT*", COL_PRESC, "P", ":"),
    ]
    lx = 48.0
    ly = a_top + 16.5
    for lab, col, mk, ls in leg_items:
        ax.plot([lx, lx + 10.0], [ly, ly], color=col, lw=1.1, ls=ls)
        ax.scatter([lx + 5.0], [ly], s=11.5, marker=mk, facecolor=col, edgecolor=INK, lw=0.4)
        ax.text(lx + 12.5, ly, disp(lab), fontproperties=FP_NOTE, color=INK, ha="left", va="center")
        lx += {"Real clones": 58.0, "scCouple (round 2)": 80.0, "WOT (default)": 68.0, "CoSpar (default)": 76.0, "OT-CFM": 52.0, "PI-SDE": 48.0, "PRESCIENT*": 62.0}[lab]

    a_y0, a_y1 = a_top + 33.5, a_top + 96.0
    sy_a = lambda v: a_y1 - (v / 105.0) * (a_y1 - a_y0)

    for (ds_key, ds_title, clist), bx0 in zip(
        [("larry_day6", "LARRY day 6 (n = 230 test clones)", curves_larry),
         ("lsk_day5", "CellTag-multi LSK day 5 (n = 242 test clones)", curves_lsk)],
        [36.0, 278.0],
    ):
        bx1 = bx0 + 212.0
        ax.text((bx0 + bx1) / 2, a_top + 26.5, ds_title, fontproperties=FP_HDR, color=INK, ha="center", va="center")
        for tv in (0, 25, 50, 75, 100):
            ty = sy_a(tv)
            ax.plot([bx0, bx1], [ty, ty], color=GRID_COL if tv > 0 else AXIS_COL, lw=0.45 if tv > 0 else 0.65, zorder=1)
            ax.plot([bx0 - 2.0, bx0], [ty, ty], color=AXIS_COL, lw=0.55)
            ax.text(bx0 - 3.5, ty, f"{tv}%", fontproperties=FP_TICK, color=INK, ha="right", va="center")
        ax.plot([bx0, bx0], [a_y0, a_y1], color=AXIS_COL, lw=0.65)
        ax.plot([bx0, bx1], [a_y1, a_y1], color=AXIS_COL, lw=0.65)

        xs = [bx0 + 24.0 + i * 54.0 for i in range(4)]
        sd = B[ds_key]["stratified_dispersion"]
        for i, (sk, sl) in enumerate(zip(strata, strata_labs)):
            n_c = sd[sk]["n_clones"]
            ax.text(xs[i], a_y1 + 6.5, f"{sl} (n={n_c})", fontproperties=FP_TICK, color=INK, ha="center", va="center")

        offsets = {c[0]: (idx - len(clist) / 2.0) * 1.4 for idx, c in enumerate(clist)}
        for mkey, col, mk, ls in clist:
            ys, los, his = [], [], []
            for sk in strata:
                rec = sd[sk]["methods"][mkey]["clone_weighted_mc"]
                ys.append(100.0 * rec["mean"])
                los.append(100.0 * rec["ci95"][0])
                his.append(100.0 * rec["ci95"][1])
            dx = offsets[mkey]
            xps = [x + dx for x in xs]
            ax.plot(xps, [sy_a(y) for y in ys], color=col, lw=1.25 if mkey in ("Real clones", "scCouple (round 2)") else 0.95, ls=ls, zorder=4 if mkey in ("Real clones", "scCouple (round 2)") else 3)
            for xp, y, lo, hi in zip(xps, ys, los, his):
                if hi - lo > 0.2:
                    ax.plot([xp, xp], [sy_a(lo), sy_a(hi)], color=col, lw=0.6, alpha=0.75, zorder=3)
                ax.scatter([xp], [sy_a(y)], s=15.5 if mkey in ("Real clones", "scCouple (round 2)") else 10.5, marker=mk, facecolor=col, edgecolor=INK, lw=0.45, zorder=5)

    ax.text(
        PAD_L + 11.0, a_y1 + 14.5,
        "*PRESCIENT uses uniform growth weights on LARRY (matching Fig. 5e; +KEGG control: 88.2% overall) and KEGG growth weights on LSK (matching Supplementary Fig. 1).",
        fontproperties=FP_NOTE, color=MUTED, ha="left", va="center",
    )
    div1 = a_y1 + 21.5
    ax.plot([PAD_L, W_PT - PAD_R], [div1, div1], color="#E0E0E0", lw=0.55)

    # PANEL B: Complete 3-seed CellTag-multi reprogramming generative baselines
    b_top = div1 + 6.5
    ax.text(PAD_L, b_top + 5.5, "b", fontproperties=FP_PANEL, color=INK, ha="left", va="center")
    ax.text(
        PAD_L + 11.0, b_top + 5.5,
        disp("CellTag-multi fibroblast reprogramming (n = 115 test clones): scCouple vs retrained generative baselines (3 seeds each)"),
        fontproperties=FP_TITLE, color=INK, ha="left", va="center",
    )

    dm = B1["methods"]
    dc = B1["paired_contrasts"]
    real_ct_sf = 100.0 * B1["dataset"]["real_clones_single_fate_share"]["estimate"]

    d_rows = [
        ("scCouple (round 1, lam=0.3)", disp("scCouple (round 1, \u03bb = 0.3)"), COL_R2, True),
        ("scCouple (round 0)", disp("scCouple (round 0)"), COL_R0, False),
        ("PI-SDE", "PI-SDE", COL_BASE, False),
        ("PRESCIENT (uniform)", "PRESCIENT (uniform)", COL_BASE, False),
        ("OT-CFM", "OT-CFM", COL_BASE, False),
        ("WOT (default)", "WOT (default)", COL_WOT, False),
    ]

    b_lab_r = 108.0
    b1_x0, b1_x1, b1_dr = 114.0, 250.0, 298.0
    b2_x0, b2_x1 = 330.0, 496.0
    b_hdr_y = b_top + 17.5
    ax.text((b1_x0 + b1_x1) / 2, b_hdr_y, "Calibrated information gain (nats)", fontproperties=FP_HDR, color=INK, ha="center", va="center")
    ax.text(b1_dr, b_hdr_y, "Round 1 \u2212 row", fontproperties=FP_HDR, color=MUTED, ha="right", va="center")
    ax.text((b2_x0 + b2_x1) / 2, b_hdr_y, "All samples in one fate (% clones; dashed = real 47.0%)", fontproperties=FP_HDR, color=INK, ha="center", va="center")

    b_plot_top = b_hdr_y + 6.0
    b_ys = [b_plot_top + 6.8 + i * 11.8 for i in range(len(d_rows))]
    b_axis_y = b_ys[-1] + 7.5

    sx_b1 = lambda v: b1_x0 + (v / 0.34) * (b1_x1 - b1_x0)
    sx_b2 = lambda v: b2_x0 + (v / 106.0) * (b2_x1 - b2_x0)

    for tv in (0.0, 0.1, 0.2, 0.3):
        tx = sx_b1(tv)
        ax.plot([tx, tx], [b_plot_top, b_axis_y], color=GRID_COL if tv > 0 else AXIS_COL, lw=0.45 if tv > 0 else 0.65, zorder=1)
        ax.plot([tx, tx], [b_axis_y, b_axis_y + 2.0], color=AXIS_COL, lw=0.6)
        ax.text(tx, b_axis_y + 7.0, fmt_tick(tv, 1), fontproperties=FP_TICK, color=INK, ha="center", va="center")
    ax.plot([b1_x0, b1_x1], [b_axis_y, b_axis_y], color=AXIS_COL, lw=0.65)
    ax.plot([sx_b1(dm["scCouple (round 1, lam=0.3)"]["ig_cal"]["estimate"])] * 2, [b_plot_top, b_axis_y], color=COL_DASH_R2, lw=0.7, ls="--", zorder=2)

    for tv in (0, 25, 50, 75, 100):
        tx = sx_b2(tv)
        ax.plot([tx, tx], [b_plot_top, b_axis_y], color=GRID_COL if tv > 0 else AXIS_COL, lw=0.45 if tv > 0 else 0.65, zorder=1)
        ax.plot([tx, tx], [b_axis_y, b_axis_y + 2.0], color=AXIS_COL, lw=0.6)
        ax.text(tx, b_axis_y + 7.0, f"{tv}%", fontproperties=FP_TICK, color=INK, ha="center", va="center")
    ax.plot([b2_x0, b2_x1], [b_axis_y, b_axis_y], color=AXIS_COL, lw=0.65)
    ax.plot([sx_b2(real_ct_sf)] * 2, [b_plot_top, b_axis_y], color=COL_REAL, lw=0.8, ls="--", zorder=2)

    for (mk, lab, col, is_b), yc in zip(d_rows, b_ys):
        ax.text(b_lab_r, yc, lab, fontproperties=FP_LAB_B if is_b else FP_LAB, color=INK, ha="right", va="center")
        ig = dm[mk]["ig_cal"]
        v, lo, hi = ig["estimate"], ig["ci95"][0], ig["ci95"][1]
        ax.add_patch(Rectangle((b1_x0, yc - 3.4), sx_b1(v) - b1_x0, 6.8, facecolor=col, edgecolor=rim62(col), lw=0.55, zorder=3))
        ax.plot([sx_b1(lo), sx_b1(hi)], [yc, yc], color=INK, lw=0.75, zorder=4)
        if mk == "scCouple (round 1, lam=0.3)":
            ax.text(b1_dr, yc, "ref", fontproperties=FP_NUM_B, color=COL_DASH_R2, ha="right", va="center")
        else:
            ck = f"scCouple (round 1, lam=0.3) - {mk}"
            cd = dc[ck]["ig_cal"]
            dt = fmt_diff_star(cd["estimate"], cd["ci95"], 3)
            ax.text(b1_dr, yc, dt, fontproperties=FP_NUM, color=INK if "*" in dt else MUTED, ha="right", va="center")

        sf = dm[mk]["single_fate_clone_weighted"]
        sv, slo, shi = 100.0 * sf["estimate"], 100.0 * sf["ci95"][0], 100.0 * sf["ci95"][1]
        ax.add_patch(Rectangle((b2_x0, yc - 3.4), sx_b2(sv) - b2_x0, 6.8, facecolor=col, edgecolor=rim62(col), lw=0.55, zorder=3))
        if shi - slo > 0.1:
            ax.plot([sx_b2(slo), sx_b2(shi)], [yc, yc], color=INK, lw=0.75, zorder=4)
        if sv > 75.0:
            x_a = sx_b2(slo) - 2.5 if (shi - slo > 0.1) else sx_b2(sv) - 2.5
            ax.text(x_a, yc, f"{sv:.1f}%", fontproperties=FP_NUM, color=INK, ha="right", va="center", zorder=5)
        else:
            x_txt = max(sx_b2(shi) + 2.5, sx_b2(real_ct_sf) + 3.0) if mk == "scCouple (round 1, lam=0.3)" else sx_b2(shi) + 2.5
            ax.text(x_txt, yc, f"{sv:.1f}%", fontproperties=FP_NUM_B if is_b else FP_NUM, color=INK, ha="left", va="center", zorder=5)

    div2 = b_axis_y + 16.5
    ax.plot([PAD_L, W_PT - PAD_R], [div2, div2], color="#E0E0E0", lw=0.55)

    # PANEL C: 128-dim SDE diffusion-scale sensitivity diagnostic on LARRY
    c_top = div2 + 6.5
    ax.text(PAD_L, c_top + 5.5, "c", fontproperties=FP_PANEL, color=INK, ha="left", va="center")
    ax.text(
        PAD_L + 11.0, c_top + 5.5,
        "128-dimensional SDE diffusion-scale sensitivity on LARRY day 6 (n = 230 test clones; 3 seeds per arm)",
        fontproperties=FP_TITLE, color=INK, ha="left", va="center",
    )

    c_leg_y = c_top + 16.5
    lx = 24.0
    c_legs = [
        ("scCouple (round 2)", COL_R2, "o", "--"),
        ("PRESCIENT (+KEGG)", COL_PRESC, "P", "-"),
        ("PI-SDE", COL_PISDE, "v", "-"),
    ]
    for lab, col, mk, ls in c_legs:
        ax.plot([lx, lx + 11.0], [c_leg_y, c_leg_y], color=col, lw=1.15, ls=ls)
        ax.scatter([lx + 5.5], [c_leg_y], s=12.0, marker=mk, facecolor=col, edgecolor=INK, lw=0.45)
        ax.text(lx + 14.0, c_leg_y, disp(lab), fontproperties=FP_NOTE, color=INK, ha="left", va="center")
        lx += {"scCouple (round 2)": 95.0, "PRESCIENT (+KEGG)": 95.0, "PI-SDE": 60.0}[lab]

    arms = B2["arms"]
    cf_ig = arms["CF-r2"]["day6"]["calibrated_ig"]["estimate"]
    cf_sf = 100.0 * arms["CF-r2"]["day6"]["single_fate_clone_weighted_exact"]["estimate"]
    cf_ed = arms["CF-r2"]["day6"]["population"]["energy"]["mean"]

    c_y0, c_y1 = c_top + 34.5, c_top + 115.0

    c1_x0, c1_x1 = 42.0, 240.0
    ax.text((c1_x0 + c1_x1) / 2, c_top + 26.5, "Retraining across diffusion scales (\u03c3 = 0.1 to 2.0)", fontproperties=FP_HDR, color=INK, ha="center", va="center")
    sx_c1 = lambda v: c1_x0 + (v / 102.0) * (c1_x1 - c1_x0)
    sy_c1 = lambda v: c_y1 - ((v - 0.0) / 0.155) * (c_y1 - c_y0)

    for tv in (0, 25, 50, 75, 100):
        tx = sx_c1(tv)
        ax.plot([tx, tx], [c_y0, c_y1], color=GRID_COL if tv > 0 else AXIS_COL, lw=0.45 if tv > 0 else 0.65, zorder=1)
        ax.plot([tx, tx], [c_y1, c_y1 + 2.0], color=AXIS_COL, lw=0.6)
        ax.text(tx, c_y1 + 6.8, f"{tv}%", fontproperties=FP_TICK, color=INK, ha="center", va="center")
    for tv in (0.0, 0.05, 0.10, 0.15):
        ty = sy_c1(tv)
        ax.plot([c1_x0, c1_x1], [ty, ty], color=GRID_COL if tv > 0 else AXIS_COL, lw=0.45 if tv > 0 else 0.65, zorder=1)
        ax.plot([c1_x0 - 2.0, c1_x0], [ty, ty], color=AXIS_COL, lw=0.55)
        ax.text(c1_x0 - 3.5, ty, f"{tv:.2f}" if tv > 0 else "0", fontproperties=FP_TICK, color=INK, ha="right", va="center")
    ax.plot([c1_x0, c1_x0], [c_y0, c_y1], color=AXIS_COL, lw=0.65)
    ax.plot([c1_x0, c1_x1], [c_y1, c_y1], color=AXIS_COL, lw=0.65)
    ax.text((c1_x0 + c1_x1) / 2, c_y1 + 15.0, "All samples in one fate (% clones)", fontproperties=FP_NOTE, color=INK, ha="center", va="center")
    ax.text(c1_x0 - 26.0, (c_y0 + c_y1) / 2, "Calibrated IG (nats)", fontproperties=FP_NOTE, color=INK, ha="center", va="center", rotation=90)

    ax.plot([c1_x0, c1_x1], [sy_c1(cf_ig), sy_c1(cf_ig)], color=COL_R2, lw=0.75, ls="--", zorder=2)
    ax.scatter([sx_c1(cf_sf)], [sy_c1(cf_ig)], s=26.0, marker="o", facecolor=COL_R2, edgecolor=INK, lw=0.6, zorder=6)
    ax.text(sx_c1(cf_sf) + 5.0, sy_c1(cf_ig) - 1.5, disp("scCouple (round 2)"), fontproperties=FP_NUM_B, color=COL_DASH_R2, ha="left", va="center",
            bbox=dict(facecolor="white", edgecolor="none", pad=0.4, alpha=0.85), zorder=7)

    retrain_series = [
        (COL_PRESC, "P", [
            ("0.1", "PRESCIENT_KEGG_base"),
            ("0.3", "retrain|prescient_kegg|sd_0p3"),
            ("0.5", "retrain|prescient_kegg|sd_0p5"),
            ("1.0", "retrain|prescient_kegg|sd_1p0"),
            ("2.0", "retrain|prescient_kegg|sd_2p0"),
        ], [(4, -7), (2, -7), (0, -7), (0, -7), (-9, -8)]),
        (COL_PISDE, "v", [
            ("0.1", "PI_SDE_base"),
            ("0.3", "retrain|pisde|sigma_0p3"),
            ("0.5", "retrain|pisde|sigma_0p5"),
            ("1.0", "retrain|pisde|sigma_1p0"),
            ("2.0", "retrain|pisde|sigma_2p0"),
        ], [(-2, 8), (3, 8), (0, 8), (0, 8), (11, -1)]),
    ]
    for col, mk, pts, offs in retrain_series:
        xs_p, ys_p = [], []
        for lbl, akey in pts:
            sf = 100.0 * arms[akey]["day6"]["single_fate_clone_weighted_exact"]["estimate"]
            ig = arms[akey]["day6"]["calibrated_ig"]["estimate"]
            xs_p.append(sx_c1(sf))
            ys_p.append(sy_c1(ig))
        ax.plot(xs_p, ys_p, color=col, lw=1.15, zorder=4)
        for (lbl, _), xp, yp, (dx, dy) in zip(pts, xs_p, ys_p, offs):
            ax.scatter([xp], [yp], s=17.0, marker=mk, facecolor=col, edgecolor=INK, lw=0.45, zorder=5)
            ax.text(xp + dx, yp + dy, lbl, fontproperties=FP_NOTE, color=col, ha="center", va="center", zorder=6)

    c2_x0, c2_x1 = 294.0, 494.0
    ax.text((c2_x0 + c2_x1) / 2, c_top + 26.5, "Inference-time diffusion scaling (c = 1\u00d7 to 16\u00d7)", fontproperties=FP_HDR, color=INK, ha="center", va="center")
    sx_c2 = lambda v: c2_x0 + (v / 102.0) * (c2_x1 - c2_x0)
    ed_lo, ed_hi = math.log10(0.015), math.log10(16.0)
    sy_c2 = lambda v: c_y1 - ((math.log10(max(v, 0.015)) - ed_lo) / (ed_hi - ed_lo)) * (c_y1 - c_y0)

    for tv in (0, 25, 50, 75, 100):
        tx = sx_c2(tv)
        ax.plot([tx, tx], [c_y0, c_y1], color=GRID_COL if tv > 0 else AXIS_COL, lw=0.45 if tv > 0 else 0.65, zorder=1)
        ax.plot([tx, tx], [c_y1, c_y1 + 2.0], color=AXIS_COL, lw=0.6)
        ax.text(tx, c_y1 + 6.8, f"{tv}%", fontproperties=FP_TICK, color=INK, ha="center", va="center")
    for tv, tlab in [(0.02, "0.02"), (0.1, "0.1"), (1.0, "1"), (10.0, "10")]:
        ty = sy_c2(tv)
        ax.plot([c2_x0, c2_x1], [ty, ty], color=GRID_COL, lw=0.45, zorder=1)
        ax.plot([c2_x0 - 2.0, c2_x0], [ty, ty], color=AXIS_COL, lw=0.55)
        ax.text(c2_x0 - 3.5, ty, tlab, fontproperties=FP_TICK, color=INK, ha="right", va="center")
    ax.plot([c2_x0, c2_x0], [c_y0, c_y1], color=AXIS_COL, lw=0.65)
    ax.plot([c2_x0, c2_x1], [c_y1, c_y1], color=AXIS_COL, lw=0.65)
    ax.text((c2_x0 + c2_x1) / 2, c_y1 + 15.0, "All samples in one fate (% clones)", fontproperties=FP_NOTE, color=INK, ha="center", va="center")
    ax.text(c2_x0 - 24.0, (c_y0 + c_y1) / 2, "Day-6 energy dist. (log)", fontproperties=FP_NOTE, color=INK, ha="center", va="center", rotation=90)

    ax.plot([c2_x0, c2_x1], [sy_c2(cf_ed), sy_c2(cf_ed)], color=COL_R2, lw=0.75, ls="--", zorder=2)
    ax.scatter([sx_c2(cf_sf)], [sy_c2(cf_ed)], s=26.0, marker="o", facecolor=COL_R2, edgecolor=INK, lw=0.6, zorder=6)
    ax.text(sx_c2(cf_sf) + 5.0, sy_c2(cf_ed) - 4.0, disp("scCouple (round 2): 0.025"), fontproperties=FP_NUM_B, color=COL_DASH_R2, ha="left", va="center",
            bbox=dict(facecolor="white", edgecolor="none", pad=0.4, alpha=0.85), zorder=7)

    infer_series = [
        (COL_PRESC, "P", [
            ("1\u00d7", "infer|prescient_kegg|c_1p0"),
            ("2\u00d7", "infer|prescient_kegg|c_2p0"),
            ("4\u00d7", "infer|prescient_kegg|c_4p0"),
            ("8\u00d7", "infer|prescient_kegg|c_8p0"),
            ("16\u00d7", "infer|prescient_kegg|c_16p0"),
        ], [(4, -7), (2, -7), (0, -7), (-7, 8), (-6, 8)]),
        (COL_PISDE, "v", [
            ("1\u00d7", "infer|pisde|c_1p0"),
            ("2\u00d7", "infer|pisde|c_2p0"),
            ("4\u00d7", "infer|pisde|c_4p0"),
            ("8\u00d7", "infer|pisde|c_8p0"),
            ("16\u00d7", "infer|pisde|c_16p0"),
        ], [(4, -7), (0, -9), (9, -5), (-10, 6), (10, 1)]),
    ]
    for col, mk, pts, offs in infer_series:
        xs_p, ys_p = [], []
        for lbl, akey in pts:
            sf = 100.0 * arms[akey]["day6"]["single_fate_clone_weighted_exact"]["estimate"]
            ed = arms[akey]["day6"]["population"]["energy"]["mean"]
            xs_p.append(sx_c2(sf))
            ys_p.append(sy_c2(ed))
        ax.plot(xs_p, ys_p, color=col, lw=1.15, zorder=4)
        for (lbl, _), xp, yp, (dx, dy) in zip(pts, xs_p, ys_p, offs):
            ax.scatter([xp], [yp], s=17.0, marker=mk, facecolor=col, edgecolor=INK, lw=0.45, zorder=5)
            ax.text(xp + dx, yp + dy, lbl, fontproperties=FP_NOTE, color=col, ha="center", va="center", zorder=6)

    out_dir = FIG_ROOT / "out/supp/page"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_pdf = out_dir / "suppfig2.pdf"
    fig.savefig(out_pdf, format="pdf", dpi=300)
    plt.close(fig)

    checks_csv = out_dir / "suppfig2_checks.csv"
    with checks_csv.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["item", "got", "want", "pass"])
        w.writerows(gates)
    print(f"wrote {out_pdf} ({out_pdf.stat().st_size} bytes, {W_PT:.2f} x {H_PT:.2f} pt); {len(gates)} gates pass")


if __name__ == "__main__":
    main()
