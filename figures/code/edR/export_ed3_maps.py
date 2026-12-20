"""Rules copied from explore/pass2/scripts/common.py and a_veres.py, c_larry.py, b_zesta.py:
- matched(n_total, n, tag): all rows if n_total <= n, else a sorted CRC32-seeded choice ('pass2-matched|<tag>').
- extent: min and max of all cells of the day (all splits); 60 x 60 np.histogram2d over it, divided by the total; total variation =
  0.5 x sum |p - q|.
- Veres day d: observed = test-split cells of day d; forecasts rows[matched(len(rows), 1238, 'veres|<label>|<s>|<d>')].
- LARRY day d: observed = test-split cells; forecasts rows[matched(len(rows), 5650, 'weinreb|<label>|<s>|<d>')].
- ZESTA: test bins as scored = cut_index of the test-split bins of the time (metadata order) to n = 234 with tag 'table1-cut|target|<t>'
  (explore/fig2b/scripts/views.py cut_index; t as float); pools under 234 are kept whole (5.25 hpf 113, 10 hpf 208).

Step of the figure replay (figures/README.md).
Extended Data Fig. 2: writes the data tables that the panel scripts draw.
"""
import csv
import os
import zlib

import numpy as np

R = os.environ["CW_FIG_ROOT"]
P2 = f"{R}/explore/pass2"
O = f"{R}/data/edR"
NB = 60
SEEDS = (0, 1, 2)
LABELS = ("Chreode pretrained", "Chreode from scratch", "OT-CFM", "OT-MFM", "WFR-MFM", "PI-SDE", "PRESCIENT")
NM = {"Chreode pretrained": "Chreode (pretrained)", "Chreode from scratch": "Chreode (from scratch)", "OT-CFM": "OT-CFM", "OT-MFM": "OT-MFM",
      "WFR-MFM": "WFR-MFM", "PI-SDE": "PI-SDE", "PRESCIENT": "PRESCIENT"}
CLUSTERS = ("prog_sox2", "prog_nkx61", "neurog3_early", "neurog3_mid", "neurog3_late", "fev_high_isl_low", "sc_beta", "sc_alpha", "sc_ec",
            "phox2a", "sst_hhex", "exo")
VDAYS = (1, 2, 3, 4, 5, 6, 7)
LDAYS = (4, 6)
ZT = (5.25, 10.0, 12.0, 18.0, 24.0)
GATES = []


def gate(item, got, want, ok=None):
    if ok is None:
        ok = got == want
    GATES.append((item, str(got), str(want), bool(ok)))
    if not ok:
        print("FAIL", item, got, want)


def matched(n_total, n, tag):
    if n_total <= n:
        return np.arange(n_total)
    rng = np.random.default_rng(zlib.crc32(f'pass2-matched|{tag}'.encode()))
    return np.sort(rng.choice(n_total, n, replace=False))


def cut_index(n_rows, n, tag):
    if n_rows <= n:
        return np.arange(n_rows)
    rng = np.random.default_rng(zlib.crc32(f'table1-cut|{tag}'.encode()))
    return np.sort(rng.choice(n_rows, n, replace=False))


def extent(xy):
    lo, hi = xy.min(0), xy.max(0)
    return [[lo[0], hi[0]], [lo[1], hi[1]]]


def grid(xy, rng2d):
    h, _, _ = np.histogram2d(xy[:, 0], xy[:, 1], bins=NB, range=rng2d)
    return h / h.sum(), h


def tv(p, q):
    return 0.5 * np.abs(p - q).sum()


def rows_of(path):
    return list(csv.DictReader(open(path)))


C = np.load(f"{P2}/out/ed3_coords.npz")
out = {}


def density_block(bench, xy, tm, split, placed, ntag, nmatch, days, table, ref_row, map_days):
    """Reproduce tv_matched and distinct_matched for every day, label and seed; return summary rows and map tiles."""
    tab = {(int(float(r["day"])), r["row"], r["seed"]): r for r in table}
    n_ok = n_all = 0
    summ, tiles, bg, meta, refs = [], [], [], [], []
    for d in days:
        alld = np.where(np.isclose(tm, d))[0]
        te = np.where(np.isclose(tm, d) & (split == "test"))[0]
        rng2d = extent(xy[alld])
        h_obs, _ = grid(xy[te], rng2d)
        _, h_all = grid(xy[alld], rng2d)
        gate(f"{bench} day {d}: every cell of the day inside the grid", int(h_all.sum()), len(alld))
        if d in map_days:
            for i, j in zip(*np.nonzero(h_all)):
                bg.append((d, int(i), int(j)))
            for i, j in zip(*np.nonzero(h_obs)):
                tiles.append((d, "Observed cells", int(i), int(j), float(h_obs[i, j])))
            meta.append((d, "Observed cells", len(te), rng2d[0][0], rng2d[0][1], rng2d[1][0], rng2d[1][1]))
        gate(f"{bench} day {d}: observed test cells = table n", len(te), int(tab[(d, "observed test cells", "n/a")]["n"]))
        refs.append((d, float(tab[(d, ref_row, "n/a")]["tv_matched"])))
        for lab in LABELS:
            for s in SEEDS:
                rows = placed[f"{lab}|{s}|{d}|row"]
                pick = rows[matched(len(rows), nmatch, f"{ntag}|{lab}|{s}|{d}")]
                h_m, _ = grid(xy[pick], rng2d)
                v_tv = tv(h_m.ravel(), h_obs.ravel())
                v_dn = len(np.unique(pick))
                r = tab[(d, lab, str(s))]
                ok = f"{v_tv:.4f}" == f"{float(r['tv_matched']):.4f}" and v_dn == int(float(r["distinct_matched"])) and len(pick) == int(r["n"])
                n_all += 1
                n_ok += ok
                gate(f"{bench} day {d} {lab} seed {s}: tv_matched (4 decimals), distinct_matched, n", (f"{v_tv:.4f}", v_dn, len(pick)),
                     (f"{float(r['tv_matched']):.4f}", int(float(r["distinct_matched"])), int(r["n"])), ok)
                summ.append((d, NM[lab], s, v_tv, v_dn))
                if s == 0 and d in map_days:
                    for i, j in zip(*np.nonzero(h_m)):
                        tiles.append((d, NM[lab], int(i), int(j), float(h_m[i, j])))
                    meta.append((d, NM[lab], v_dn, rng2d[0][0], rng2d[0][1], rng2d[1][0], rng2d[1][1]))
    print(f"{bench}: {n_ok} of {n_all} density rows reproduced")
    return summ, tiles, bg, meta, refs, (n_ok, n_all)


# ---- Veres -----------------------------------------------------------------------------------------------------------------------------
AP = np.load(f"{P2}/out/A_placed.npz")
vt, vs, vxy = C["veres_time"], C["veres_split"], C["veres_tsne"]
ADEN = rows_of(f"{P2}/tables/A_density.csv")
v_summ, v_tiles, v_bg, v_meta, v_refs, v_cnt = density_block("Veres", vxy, vt, vs, AP, "veres", 1238, VDAYS, ADEN, "training cells as forecast", (1, 4, 7))
gate("Veres: 147 density rows reproduced", v_cnt, (147, 147))
# the training-cell line reproduced too (training-split cells of the day, matched 1,238, tag veres|train|d)
for d in VDAYS:
    alld = np.where(np.isclose(vt, d))[0]
    te = np.where(np.isclose(vt, d) & (vs == "test"))[0]
    tr = np.where(np.isclose(vt, d) & (vs == "train"))[0]
    rng2d = extent(vxy[alld])
    sub = tr[matched(len(tr), 1238, f"veres|train|{d}")]
    v = tv(grid(vxy[sub], rng2d)[0].ravel(), grid(vxy[te], rng2d)[0].ravel())
    gate(f"Veres day {d}: training-cell line reproduced (4 decimals)", f"{v:.4f}", f"{dict(v_refs)[d]:.4f}")

# ---- LARRY -----------------------------------------------------------------------------------------------------------------------------
CP = np.load(f"{P2}/out/C_placed.npz")
lt, ls, lxy = C["larry_time"], C["larry_split"], C["larry_spring"]
CDEN = rows_of(f"{P2}/tables/C_density.csv")
l_summ, l_tiles, l_bg, l_meta, l_refs, l_cnt = density_block("LARRY", lxy, lt, ls, CP, "weinreb", 5650, LDAYS, CDEN, "reference cells as forecast", LDAYS)
gate("LARRY: 42 density rows reproduced", l_cnt, (42, 42))

# ---- ZESTA -----------------------------------------------------------------------------------------------------------------------------
BH = np.load(f"{P2}/out/B_hits_seed0_matched.npz")
zt, zs, zxy = C["zesta_time"], C["zesta_split"], C["zesta_xy"]
BSEC = {(float(r["time"]), r["row"], r["seed"]): r for r in rows_of(f"{P2}/tables/B_sections.csv") if r["kind"] == "matched"}
z_bg, z_pts, z_meta = [], [], []
nz_ok = 0
for t in ZT:
    allb = np.where(np.isclose(zt, t))[0]
    te = np.where(np.isclose(zt, t) & (zs == "test"))[0]
    sc = te[cut_index(len(te), 234, f"target|{float(t)}")]
    for i in allb:
        z_bg.append((t, float(zxy[i, 0]), float(zxy[i, 1])))
    for i in sc:
        z_pts.append((t, "Test bins", float(zxy[i, 0]), float(zxy[i, 1]), 1))
    z_meta.append((t, "Test bins", len(sc), len(allb)))
    gate(f"ZESTA {t:g} hpf: scored test bins = min(234, pool)", len(sc), min(234, len(te)))
    for lab in LABELS:
        cnt = BH[f"{t:g}|{lab}"]
        r = BSEC[(t, lab, "0")]
        ok = (int(cnt.sum()) == 234 and len(cnt) == len(allb) and int((cnt > 0).sum()) == int(r["distinct_bins_hit"])
              and int(cnt.max()) == int(r["max_count"]) and int(r["n_bins_section"]) == len(allb))
        nz_ok += ok
        gate(f"ZESTA {t:g} hpf {lab}: predictions, bins reached, most on one bin, section bins",
             (int(cnt.sum()), int((cnt > 0).sum()), int(cnt.max()), len(cnt)), (234, int(r["distinct_bins_hit"]), int(r["max_count"]), int(r["n_bins_section"])), ok)
        for k in np.nonzero(cnt)[0]:
            z_pts.append((t, NM[lab], float(zxy[allb[k], 0]), float(zxy[allb[k], 1]), int(cnt[k])))
        z_meta.append((t, NM[lab], int((cnt > 0).sum()), len(allb)))
gate("ZESTA: 35 time x method hit vectors reproduce B_sections (matched, seed 0)", nz_ok, 35)
# 24-hpf scored test bins equal Fig. 2b's 234 test positions
b2 = [r for r in rows_of(f"{R}/data/fig2R/b_pts.csv") if r["map"] == "test"]
mine = sorted((x, y) for (t, m, x, y, c) in z_pts if t == 24.0 and m == "Test bins")
fig2 = sorted((float(r["x"]), float(r["y"])) for r in b2)
gate("ZESTA 24 hpf: scored test bins = Fig. 2b's 234 test positions", (len(mine), mine == fig2), (234, True))
gate("ZESTA: largest count on one bin over 5.25-18 hpf", max(c for (t, m, x, y, c) in z_pts if t < 24), 34)

# ---- summary over seeds ----------------------------------------------------------------------------------------------------------------
ACOMP = rows_of(f"{P2}/tables/A_composition.csv")
summary = []
for lab in LABELS:
    for s in SEEDS:
        comp = [float(r["tv_vs_rule_test"]) for r in ACOMP if r["row"] == lab and r["seed"] == str(s)]
        gate(f"composition {lab} seed {s}: seven days", len(comp), 7)
        summary.append(("veres_composition", NM[lab], s, float(np.mean(comp))))
        summary.append(("veres_density", NM[lab], s, float(np.mean([x[3] for x in v_summ if x[1] == NM[lab] and x[2] == s]))))
        summary.append(("veres_cells", NM[lab], s, float(np.mean([x[4] for x in v_summ if x[1] == NM[lab] and x[2] == s]))))
        summary.append(("larry_density", NM[lab], s, float(np.mean([x[3] for x in l_summ if x[1] == NM[lab] and x[2] == s]))))
        summary.append(("larry_cells", NM[lab], s, float(np.mean([x[4] for x in l_summ if x[1] == NM[lab] and x[2] == s]))))
        sh = [float(BSEC[(t, lab, str(s))]["share_bins_hit"]) for t in ZT]
        summary.append(("zesta_bins", NM[lab], s, 100 * float(np.mean(sh))))
gate("summary: 6 columns x 7 methods x 3 seeds", len(summary), 126)
refs = [("veres_density", float(np.mean([v for _, v in v_refs]))), ("larry_density", float(np.mean([v for _, v in l_refs])))]

# ---- composition (Veres) ---------------------------------------------------------------------------------------------------------------
comp = []
for d in VDAYS:
    obs = [r for r in ACOMP if int(float(r["day"])) == d and r["row"] == "test cells labelled by the rule"]
    mean = [r for r in ACOMP if int(float(r["day"])) == d and r["row"] == "Chreode pretrained" and r["seed"] == "mean"]
    seeds = [r for r in ACOMP if int(float(r["day"])) == d and r["row"] == "Chreode pretrained" and r["seed"] in ("0", "1", "2")]
    gate(f"composition day {d}: one observed row, one mean row, three seeds", (len(obs), len(mean), len(seeds)), (1, 1, 3))
    for src, r in (("Observed cells", obs[0]), ("Chreode (pretrained)", mean[0])):
        tot = sum(float(r[c]) for c in CLUSTERS)
        gate(f"composition day {d} {src}: 12 shares sum to 1 (3 decimals)", f"{tot:.3f}", "1.000")
        comp += [(d, src, c, float(r[c])) for c in CLUSTERS]
    for sr in seeds:
        gate(f"composition day {d} Chreode seed {sr['seed']}: 12 shares sum to 1 (3 decimals)", f"{sum(float(sr[c]) for c in CLUSTERS):.3f}", "1.000")
    dev = max(abs(float(mean[0][c]) - np.mean([float(sr[c]) for sr in seeds])) for c in CLUSTERS)
    gate(f"composition day {d}: Chreode mean row = mean of its seeds (within the tables' 4-decimal rounding, 1.5e-4)", round(dev, 6), "<= 0.00015", dev <= 1.5e-4)

# ---- write -----------------------------------------------------------------------------------------------------------------------------
assert all(g[3] for g in GATES), [g for g in GATES if not g[3]]
FILES = {
    "ed3m_comp.csv": (["day", "source", "cluster", "share"], comp),
    "ed3m_summary.csv": (["column", "name", "seed", "value"], summary),
    "ed3m_summary_ref.csv": (["column", "value"], refs),
    "ed3m_veres_tiles.csv": (["day", "map", "i", "j", "share"], v_tiles),
    "ed3m_veres_bg.csv": (["day", "i", "j"], v_bg),
    "ed3m_veres_meta.csv": (["day", "map", "n", "x0", "x1", "y0", "y1"], v_meta),
    "ed3m_larry_tiles.csv": (["day", "map", "i", "j", "share"], l_tiles),
    "ed3m_larry_bg.csv": (["day", "i", "j"], l_bg),
    "ed3m_larry_meta.csv": (["day", "map", "n", "x0", "x1", "y0", "y1"], l_meta),
    "ed3m_zesta_bg.csv": (["time", "x", "y"], z_bg),
    "ed3m_zesta_pts.csv": (["time", "map", "x", "y", "count"], z_pts),
    "ed3m_zesta_meta.csv": (["time", "map", "n_bins", "n_section"], z_meta),
    "ed3m_gates.csv": (["item", "got", "want", "pass"], GATES),
}
for f in FILES:
    assert not os.path.exists(f"{O}/{f}"), f"{f} exists; never overwrite"
for f, (head, rows) in FILES.items():
    with open(f"{O}/{f}", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(head)
        w.writerows(rows)
print(f"{sum(g[3] for g in GATES)} of {len(GATES)} gates pass")
