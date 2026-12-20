"""Step of the figure replay (figures/README.md).
Fig. 3: writes the data tables that the panel scripts draw.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import colors as mcolors  # noqa: E402
from mpl_toolkits.mplot3d import proj3d  # noqa: E402

ROOT = os.environ["CW_FIG_ROOT"]
TOY = os.path.join(ROOT, "data/toy-v1")
VALUES = os.path.join(os.environ["CW_REPO"], "values.json")
ap = argparse.ArgumentParser()
ap.add_argument("--stem", required=True)
ap.add_argument("--w", type=float, default=60.0)
ap.add_argument("--h", type=float, default=44.0)
args = ap.parse_args()
MM = 1 / 25.4
T = json.load(open(VALUES))["toy"]; D = T["design"]
ex = np.load(os.path.join(TOY, "exact.npz")); starts = np.load(os.path.join(TOY, "inputs.npz"))["test_starts"]
I = int(np.argmin(np.abs(ex["p_test"] - 0.5)))
OTC = np.load(os.path.join(TOY, "samples_otcfm_seed0.npz"))["test_T"].reshape(len(starts), D["k_model"], 2)[I]
R4 = ["#F1F0F6", "#E8E6F1", "#DDDAED", "#CCC9E4", "#BCB8D9", "#AAA1CC", "#968FC3", "#857BB8", "#775AA3", "#673B90", "#51257F"]
HEIGHT = mcolors.LinearSegmentedColormap.from_list("mathys_r4", R4)
FX, FY, INK = "#DF3D23", "#3F69AD", "#000000"
SEED, N_PATH, T_END, DT = 20261025, 256, float(D["t_fate"]), float(D["dt_sim"])
SIGMA, TILT, KY = float(D["sigma"]), float(D["tilt"]), float(D["ky"])
XR, YR, Z_FLOOR, U_MAX = (-1.55, 1.55), (-0.78, 0.78), -0.9, 3.2


def U(x, y):
    return (x ** 2 - 1) ** 2 - TILT * x + KY * y ** 2


rng = np.random.default_rng(SEED)
xy = np.repeat(starts[I][None, :].astype(float), N_PATH, axis=0); traj = [xy.copy()]
for k in range(1, int(round(T_END / DT)) + 1):
    gx, gy = 4 * xy[:, 0] * (xy[:, 0] ** 2 - 1) - TILT, 2 * KY * xy[:, 1]
    xy = xy + np.stack([-gx, -gy], 1) * DT + SIGMA * np.sqrt(DT) * rng.standard_normal(xy.shape)
    if k % 50 == 0:
        traj.append(xy.copy())
traj = np.stack(traj, 1); ends = xy; fate_x = ends[:, 0] < 0
share = float(fate_x.mean()); p_exact = float(ex["p_test"][I])
se = np.sqrt(p_exact * (1 - p_exact) / N_PATH)
assert abs(share - p_exact) <= 3 * se, (share, p_exact)

fig = plt.figure(figsize=(args.w * MM, args.h * MM), dpi=600)
side = min(args.w, args.h * float(os.environ.get("A_SIDE", "1.0")))
ax = fig.add_axes([(args.w - side) / 2 / args.w, (args.h - side) / 2 / args.h, side / args.w, side / args.h], projection="3d", computed_zorder=False)
ax.set_axis_off(); ax.view_init(elev=42, azim=-58)
ax.set_xlim(*XR); ax.set_ylim(*YR); ax.set_zlim(Z_FLOOR, U_MAX)
ax.set_box_aspect((XR[1] - XR[0], YR[1] - YR[0], 1.8), zoom=float(os.environ.get("A_ZOOM", "1.2")))
GX, GY = np.meshgrid(np.linspace(*XR, 121), np.linspace(*YR, 61)); GZ = U(GX, GY); norm = mcolors.Normalize(-0.3, U_MAX)
ax.plot_surface(GX, GY, GZ, facecolors=HEIGHT(norm(GZ)), rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False, zorder=1)
ax.contour(GX, GY, GZ, levels=[0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5], zdir="z", offset=Z_FLOOR, cmap=HEIGHT, norm=norm, linewidths=0.5, zorder=0.5)
for p, f in zip(traj, fate_x):
    ax.plot(p[:, 0], p[:, 1], U(p[:, 0], p[:, 1]) + 0.03, color=FX if f else FY, lw=0.25, alpha=0.22, zorder=2, solid_capstyle="round")
ax.scatter(ends[:, 0], ends[:, 1], U(ends[:, 0], ends[:, 1]) + 0.03, s=1.3 ** 2, c=np.where(fate_x, FX, FY), linewidths=0, zorder=3, depthshade=False)
sx, sy = (float(v) for v in starts[I]); ox, oy = (float(v) for v in OTC[0])
ax.scatter([sx], [sy], [U(sx, sy) + 0.03], marker="*", s=5.0 ** 2, c=INK, linewidths=0, zorder=5, depthshade=False)
ax.plot([ox], [oy], [U(ox, oy) + 0.03], ls="none", marker="o", ms=3.2, mfc=INK, mec=INK, mew=0.5, zorder=6)
fig.canvas.draw()


def to_mm(x, y, z):
    X2, Y2, _ = proj3d.proj_transform(x, y, z, ax.get_proj()); px, py = ax.transData.transform((X2, Y2))
    return round(px / fig.dpi * 25.4, 3), round(args.h - py / fig.dpi * 25.4, 3)


pos = {"well_X": to_mm(D["wells_x"][0], 0.0, U(D["wells_x"][0], 0.0)), "well_Y": to_mm(D["wells_x"][1], 0.0, U(D["wells_x"][1], 0.0)),
       "otcfm": to_mm(ox, oy, U(ox, oy) + 0.03), "start": to_mm(sx, sy, U(sx, sy) + 0.03), "w": args.w, "h": args.h,
       "start_index": I, "simulated_share_x": round(share, 4), "exact_p_x": round(p_exact, 4), "otcfm_unique": int(len(np.unique(OTC.round(6), axis=0)))}
fig.savefig(args.stem + "_full.png", dpi=600, transparent=True)
# crop to the drawn content with a 0.4-mm margin; positions move with the crop; the content must not touch the full canvas's edges
from PIL import Image  # noqa: E402
im = Image.open(args.stem + "_full.png"); a = np.asarray(im)[..., 3] > 0
assert not (a[0].any() or a[-1].any() or a[:, 0].any() or a[:, -1].any()), "surface clipped by the canvas: lower A_ZOOM or enlarge --h"
ys, xs = np.nonzero(a); k = 600 / 25.4; m = int(round(0.4 * k))
x0, y0, x1, y1 = max(xs.min() - m, 0), max(ys.min() - m, 0), min(xs.max() + m + 1, a.shape[1]), min(ys.max() + m + 1, a.shape[0])
im.crop((x0, y0, x1, y1)).save(args.stem + ".png"); os.remove(args.stem + "_full.png")
dx, dy = x0 / k, y0 / k
for key in ("well_X", "well_Y", "otcfm", "start"):
    pos[key] = (round(pos[key][0] - dx, 3), round(pos[key][1] - dy, 3))
pos["w"], pos["h"] = round((x1 - x0) / k, 3), round((y1 - y0) / k, 3)
json.dump(pos, open(args.stem + ".json", "w"), indent=1)
print(json.dumps(pos))
