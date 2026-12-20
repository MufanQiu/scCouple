#!/usr/bin/env python3
"""Per-split readings of the per-cell fate rows on LARRY (and the CellTag-multi dominant-fate accuracy), recomputed on the
CPU from the stored per-source distribution exports of a fate record.

    python -m experiments.analyses.fate_splits      # writes fate-splits.json and fate-splits.md into OUTDIR

Inputs, read only, from the fate record given by CFMAIN_RS_REC (default: the main chains' record as the dataset
repository publishes it; ``fate_splits_common.record_file`` finds its files by the record-layout names below):
- exports/: calibrated and smoothed per-source class distributions of every row and seed (weinreb-dist-day{6,4}.npz,
  celltag-dist-day21.npz), the truth tables of the test sources (truth-weinreb.csv, truth-cospar252.csv,
  truth-celltag.csv), the source tables and the test-side prior (truth.json);
- out/score.json (the scorer's rows and comparisons), out/population.json (the lambda chosen on validation cells and the
  map from logical rows to export rows) and out/c-score.json (CellTag-multi);
- the Cd34 flags of the test sources (CFMAIN_FIGCPU_CELLS, default the published fig3a-cells.csv of the main chains'
  record; gene expression, so the same in every space).
Helpers come unchanged from the clone-level scorer (``experiments.fate.clone_fate_metrics``: per-clone means, clone
bootstrap weights, paired clone test, weighted Pearson, AUROC) and from the CoSpar runner
(``experiments.baselines.cospar_runner``: CoSpar fate bias, Pearson).

Analyses: information gain (IG) by the class of the relatives, by maturity terciles (day-2 diffusion pseudotime) and
dominant-fate accuracy; the LARRY protocol (Pearson r of a Neu score with the clone's Neu / (Neu + Mo)) and the CoSpar
protocol (Pearson R of CoSpar's fate bias); CellTag-multi day 21; the pretrained-start chain; round 2 against each
generative baseline.

The model's rounds 1 and 2, their tables and the permuted table are read at the lambda chosen on
validation cells, through population.json's star map (logical row "D1-r2" -> export row "D1-r2-L3"); the other lambda
rows stay in the exports but are not used here. The pretrained-start rounds 1 and 2 were trained at that lambda.

Gate (the script stops if it fails): every row's total calibrated IG at days 6 and 4 equals score.json within 1e-6, and
the Neu vs Mo r and AUROC over the 168 sources equal score.json within 1e-6 (the exports are stored in float32, so exact
equality ends near 1e-8). Interval differences are reported, not gated. One-sided p values use the normal approximation of
the bootstrap s.e., as the scorer does. numpy 2.0 with Apple's Accelerate raises spurious floating-point warnings in
matmul; they are silenced and every bootstrap result is checked to be finite instead.

Environment: CFMAIN_RS_REC (fate record root), CFMAIN_FIGCPU_CELLS (Cd34 flags), CFMAIN_RS_OUT (output directory),
CFMAIN_RS_DROP (comma-separated rows to leave out, for a run before every row exists).
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np

from experiments.analyses.fate_splits_common import MAIN_RECORD, num, read_csv, record_file
from experiments.common import paths
from experiments.fate import clone_fate_metrics as CF
from experiments.baselines import cospar_runner as CS

# Root of the dataset repository. main() records its last git commit for the inputs when the record lies inside it and
# it is a git checkout.
FATE = paths.data()
REC = Path(os.environ.get("CFMAIN_RS_REC", str(MAIN_RECORD)))
EXP = record_file(REC, "exports/truth.json").parent      # the record's exports folder (either layout)
FIGCPU_CELLS = Path(os.environ.get("CFMAIN_FIGCPU_CELLS",
                                   str(record_file(MAIN_RECORD, "exports/fig-s2xe/fig3a-cells.csv"))))
OUTDIR = Path(os.environ.get("CFMAIN_RS_OUT", str(paths.work("fate_splits"))))
DAYS = (6, 4)
ROWS = ("L-e", "D1-r1", "D1-r2", "OT-CFM", "PRESCIENT", "PI-SDE", "scDiffEq", "WOT", "CoSpar-SPD", "R11", "T-D1-r1",
        "T-D1-r2", "D1-r2-perm", "PT-r0", "PT-r1", "PT-r2")
ROWS = tuple(r for r in ROWS if r not in os.environ.get("CFMAIN_RS_DROP", "").split(","))   # rows not produced yet


def _ok(pairs):
    """The pairs whose two rows are present (all of them when no row is dropped)."""
    return tuple((x, y) for x, y in pairs if x in ROWS and y in ROWS)
LABEL = {"L-e": "round 0", "D1-r1": "round 1", "D1-r2": "round 2", "OT-CFM": "OT-CFM",
         "PI-SDE": "PI-SDE", "WOT": "WOT (default)", "CoSpar-SPD": "CoSpar (default)", "R11": "lineage-supervised",
         "T-D1-r1": "round 1 table",
         "T-D1-r2": "round 2 table", "PRESCIENT": "PRESCIENT", "D1-r2-perm": "permuted table (round 2)",
         "PT-r0": "round 0, pretrained start", "PT-r1": "round 1, pretrained start", "PT-r2": "round 2, pretrained start",
         "scDiffEq": "scDiffEq"}
K = 64
COSPAR_THRESH = 0.1


def reading(test):
    """Short verdict of a paired difference: "better" when the 95% interval lies above 0, "worse" when it lies below 0,
    otherwise "higher by" or "lower by" the estimate, with its one-sided p when the test has one (the strings the
    published result files carry)."""
    est, (lo, hi) = test["estimate"], test["ci95"]
    if lo > 0:
        return "better"
    if hi < 0:
        return "worse"
    words = f"{'higher' if est >= 0 else 'lower'} by {abs(est):.3f}"
    return f"{words}, one-sided p = {test['p_one_sided']:.2f}" if "p_one_sided" in test else words


def finish(test):
    """Add the one-sided p in the observed direction (normal approximation, as the scorer does)."""
    se = test.get("se")
    est = test["estimate"]
    test["p_one_sided"] = CF.normal_sf(abs(est) / se) if se and se > 0 else (0.0 if est != 0 else 1.0)
    test["reading"] = reading(test)
    return test


def boot_test(estimate, boot):
    boot = np.asarray(boot, dtype=np.float64)
    boot = boot[np.isfinite(boot)]
    lo, hi = (float(x) for x in np.quantile(boot, [0.025, 0.975]))
    return finish({"estimate": float(estimate), "ci95": [lo, hi], "se": float(boot.std(ddof=1)), "n_boot": int(len(boot))})


# ------------------------------------------------------------------------------------------------ inputs

TRUTH = read_csv(record_file(REC, "exports/truth-weinreb.csv"))
SOURCES = read_csv(record_file(REC, "exports/weinreb-sources.csv"))
if [r["metadata_row"] for r in TRUTH] != [r["metadata_row"] for r in SOURCES]:
    raise SystemExit("truth and source tables are not in the same order")
TJ = json.loads(record_file(REC, "exports/truth.json").read_text())
CLASSES = TJ["weinreb_prior"]["day6"]["classes"]
if tuple(CLASSES) != tuple(CF.CLASSES):
    raise SystemExit("class order differs from the scorer")
NEU, MO = CLASSES.index("Neutrophil"), CLASSES.index("Monocyte")
SCORE = json.loads(record_file(REC, "out/score.json").read_text())
LAM = json.loads(record_file(REC, "out/population.json").read_text())["lambda"]
STAR = LAM["star_map"]


def P(row):
    """Export and score.json row of a logical row (the validation-chosen lambda where the row has one)."""
    return STAR.get(row, row)
Z = {d: np.load(record_file(REC, f"exports/weinreb-dist-day{d}.npz")) for d in DAYS}
for d in DAYS:
    if [str(c) for c in Z[d]["classes"]] != list(CLASSES):
        raise SystemExit(f"day {d}: class order of the distribution export differs")
CLONE = np.array([int(r["clone"]) for r in TRUTH])
NEU_SHARE = np.array([num(r["clone_neu_fraction"]) for r in TRUTH])
DPT = np.array([num(r["dpt_day2"]) for r in TRUTH])
NM168 = np.array([r["neu_mo_168"] == "True" for r in SOURCES])


def context(day):
    scored = np.array([r[f"scored_day{day}"] == "True" for r in TRUTH])
    q = np.array([[num(r[f"q_day{day}_{c}"]) for c in CLASSES] for r in TRUTH])
    unit = np.array([int(r[f"clone_unit_day{day}"]) for r in TRUTH])
    idx = np.flatnonzero(scored)
    pos = unit[idx]
    n = int(pos.max()) + 1
    if sorted(set(pos.tolist())) != list(range(n)) or not np.isfinite(q[idx]).all():
        raise SystemExit(f"day {day}: clone units or relative counts are incomplete")
    prior = np.array(TJ["weinreb_prior"][f"day{day}"]["prior_hat"], dtype=np.float64)
    return {"day": day, "idx": idx, "q": q[idx], "pos": pos, "n": n, "prior": prior,
            "weights": CF.bootstrap_weights(n)}


CTX = {d: context(d) for d in DAYS}


def seeds(day, row):
    out = sorted({k.split("|")[1] for k in Z[day].files if k.startswith(P(row) + "|") and k.endswith("|calibrated")})
    if not out:
        raise SystemExit(f"day {day}: no export for {row}")
    return out


def calibrated(day, row, seed):
    return np.asarray(Z[day][f"{P(row)}|{seed}|calibrated"], dtype=np.float64)


def raw(day, row, seed):
    """Class fractions before smoothing: smoothed = (64 p + 0.5) / 67. Rows of 64 samples get their counts back exactly
    (rounded), so that tied Neu scores stay tied as in the scorer; transport rows stay continuous."""
    s = np.asarray(Z[day][f"{P(row)}|{seed}|smoothed"], dtype=np.float64)
    p = np.clip((67.0 * s - 0.5) / 64.0, 0.0, None)
    counts = K * p
    if np.abs(counts - np.round(counts)).max() < 1e-4:
        p = np.round(counts) / K
    return p


def neu_score(p):
    """(K p_Neu + 1) / (K (p_Neu + p_Mo) + 2): the Neu score of the scorer and of the figure analyses."""
    return (K * p[:, NEU] + 1.0) / (K * (p[:, NEU] + p[:, MO]) + 2.0)


# ------------------------------------------------------------------------------------------------ per-clone IG

def clone_ig_by_class(c, row):
    """Per-clone IG split by the class of the relatives (seed mean): q (log p - log prior), source mean per clone."""
    out = []
    for s in seeds(c["day"], row):
        p = calibrated(c["day"], row, s)[c["idx"]]
        lg = c["q"] * (np.log(p) - np.log(c["prior"])[None, :])
        out.append(np.stack([CF.per_clone(lg[:, k], c["pos"], c["n"]) for k in range(len(CLASSES))], 1))
    return np.mean(out, 0)


BYCLASS = {d: {row: clone_ig_by_class(CTX[d], row) for row in ROWS} for d in DAYS}
IG = {d: {row: BYCLASS[d][row].sum(1) for row in ROWS} for d in DAYS}


def gate():
    out, worst = {}, 0.0
    for d in DAYS:
        rows = SCORE["endpoints"][f"day{d}"]["rows"]
        for row in ROWS:
            ref = rows[P(row)]["calibrated_ig"]
            g = IG[d][row]
            boot = CTX[d]["weights"] @ g / CTX[d]["n"]
            ci = [float(x) for x in np.quantile(boot, [0.025, 0.975])]
            diff = abs(float(g.mean()) - ref["estimate"])
            worst = max(worst, diff)
            out[f"day{d}|{P(row)}"] = {"ig": float(g.mean()), "score_json": ref["estimate"], "abs_diff": diff,
                                    "ci95": ci, "ci95_score_json": ref["ci95"],
                                    "ci_abs_diff": max(abs(a - b) for a, b in zip(ci, ref["ci95"]))}
    nm = {}
    truth = NEU_SHARE[NM168]
    label = (truth > 0.5).astype(int)
    for row in ROWS:
        ref = SCORE["endpoints"]["day6"]["rows"][P(row)].get("neu_mo")
        if not ref:
            continue
        rs, aucs = [], []
        for s in seeds(6, row):
            sc = neu_score(raw(6, row, s)[NM168])
            rs.append(float(CF.weighted_pearson(sc, truth, np.ones(len(sc)))[0]))
            aucs.append(CF.auroc(label, sc))
        r, a = float(np.mean(rs)), float(np.mean(aucs))
        nm[P(row)] = {"r": r, "r_score_json": ref["r"], "auroc": a, "auroc_score_json": ref["auroc"],
                   "abs_diff": max(abs(r - ref["r"]), abs(a - ref["auroc"]))}
        worst = max(worst, nm[P(row)]["abs_diff"])
    return {"ig": out, "neu_mo_168": nm, "max_abs_diff": worst, "pass": worst <= 1e-6}


# ------------------------------------------------------------------------------------------------ analyses

def by_class(d):
    """IG by the class of the relatives; the self-coupling gain by class (round 2 - round 0, paired)."""
    W = CTX[d]["weights"]
    out = {"rows": {LABEL[r]: dict(zip(CLASSES, BYCLASS[d][r].mean(0).round(6).tolist())) for r in ("L-e", "D1-r2", "WOT")}}
    gain = BYCLASS[d]["D1-r2"] - BYCLASS[d]["L-e"]
    out["gain_round2_minus_round0"] = {c: finish(CF.paired_clone_test(gain[:, k], W)) for k, c in enumerate(CLASSES)}
    total = gain.sum(1)
    nm = gain[:, NEU] + gain[:, MO]
    n = CTX[d]["n"]
    share_boot = (W @ nm / n) / (W @ total / n)
    out["neu_plus_mo_share_of_gain"] = {"estimate": float(nm.mean() / total.mean()),
                                        "ci95": [float(x) for x in np.quantile(share_boot, [0.025, 0.975])]}
    return out


def terciles(d):
    """Maturity: test clones in terciles of their sources' mean day-2 pseudotime (in the shared space); bootstrap
    within each tercile."""
    c = CTX[d]
    clone_d = CF.per_clone(DPT[c["idx"]], c["pos"], c["n"])
    order = np.argsort(clone_d, kind="stable")
    out = {}
    for name, members in zip(("early (low pseudotime)", "middle", "late (high pseudotime)"), np.array_split(order, 3)):
        members = np.sort(members)
        w = CF.bootstrap_weights(len(members))
        rec = {"n_clones": int(len(members)), "mean_pseudotime": float(clone_d[members].mean()), "ig": {}, "diff": {}}
        for row in ("L-e", "D1-r1", "D1-r2", "WOT", "PI-SDE", "PRESCIENT", "PT-r0"):
            rec["ig"][LABEL[row]] = finish(CF.paired_clone_test(IG[d][row][members], w))
        for x, y in (("D1-r2", "L-e"), ("D1-r1", "L-e"), ("D1-r2", "WOT"), ("PT-r0", "L-e")):
            rec["diff"][f"{LABEL[x]} - {LABEL[y]}"] = finish(CF.paired_clone_test(IG[d][x][members] - IG[d][y][members], w))
        if d == 6:
            src = np.isin(c["pos"], members)
            truth = NEU_SHARE[c["idx"]][src]
            fin = np.isfinite(truth)
            cells = c["idx"][src][fin]
            sw = w[:, np.searchsorted(members, c["pos"][src][fin])]
            est, boot = {}, {}
            for row in ("L-e", "D1-r2", "WOT", "PI-SDE"):
                rr, bb = [], []
                for s_ in seeds(6, row):
                    sc = neu_score(raw(6, row, s_)[cells])
                    rr.append(float(CF.weighted_pearson(sc, truth[fin], np.ones(len(sc)))[0]))
                    bb.append(CF.weighted_pearson(sc, truth[fin], sw))
                est[row], boot[row] = float(np.mean(rr)), np.mean(bb, 0)
            rec["neu_mo_r"] = {"n_sources": int(fin.sum()),
                               "rows": {LABEL[r]: boot_test(est[r], boot[r]) for r in est},
                               "diff": {f"{LABEL[x]} - {LABEL[y]}": boot_test(est[x] - est[y], boot[x] - boot[y])
                                        for x, y in (("D1-r2", "L-e"), ("D1-r2", "WOT"))}}
        out[name] = rec
    return out


def dominant(d):
    """Dominant-fate accuracy: share of test clones whose observed majority class equals the argmax of the clone-mean
    calibrated prediction (ties count fractionally); the prior always predicts its own argmax."""
    c = CTX[d]
    n, W = c["n"], c["weights"]
    Q = np.stack([CF.per_clone(c["q"][:, j], c["pos"], n) for j in range(len(CLASSES))], 1)
    hit = np.where(np.isclose(Q, Q.max(1, keepdims=True)), 1.0, 0.0)
    hit = hit / hit.sum(1, keepdims=True)
    acc = {}
    for row in ROWS:
        vals = []
        for s in seeds(d, row):
            pc = calibrated(d, row, s)[c["idx"]]
            mp = np.stack([CF.per_clone(pc[:, j], c["pos"], n) for j in range(len(CLASSES))], 1)
            vals.append(hit[np.arange(n), mp.argmax(1)])
        acc[row] = np.mean(vals, 0)
    out = {"prior": float(hit[:, int(c["prior"].argmax())].mean()), "rows": {}, "diff": {}}
    for row in ROWS:
        out["rows"][LABEL[row]] = finish(CF.paired_clone_test(acc[row], W))
    for x, y in _ok((("D1-r2", "L-e"), ("D1-r2", "WOT"), ("D1-r2", "PI-SDE"), ("D1-r2", "PRESCIENT"),
                 ("D1-r2", "scDiffEq"), ("PI-SDE", "WOT"), ("PRESCIENT", "WOT"), ("scDiffEq", "WOT"), ("PT-r0", "L-e"),
                 ("PT-r0", "WOT"), ("PT-r2", "D1-r2"), ("PT-r2", "PT-r0"))):
        out["diff"][f"{LABEL[x]} - {LABEL[y]}"] = finish(CF.paired_clone_test(acc[x] - acc[y], W))
    return out


def larry_protocol():
    """LARRY protocol: Pearson r of the day-6 Neu score with the clone's Neu / (Neu + Mo) over days 4 and 6 on the
    test sources with Neu or Mo relatives (all), and on the Cd34-detected ones (primary); r is the seed mean; 2,000
    clone resamples (seed 20260924), the same for every row."""
    fc = {r["row"]: r for r in read_csv(FIGCPU_CELLS)}
    meta = [r["metadata_row"] for r in TRUTH]
    if set(meta) - set(fc):
        raise SystemExit("the Cd34 flag table does not cover the 939 sources")
    cd34 = np.array([fc[m]["cd34_detected"] == "1" for m in meta])
    in_all = np.array([fc[m]["in_all"] == "1" for m in meta])
    finite = np.isfinite(NEU_SHARE)
    if not np.array_equal(in_all, finite):
        raise SystemExit("the 'all' set of the Cd34 flag table differs from the finite clone Neu shares")
    out = {}
    for name, mask in (("Cd34+", finite & cd34), ("all", finite)):
        cells = np.flatnonzero(mask)
        _, clone_pos = np.unique(CLONE[cells], return_inverse=True)
        n_cl = int(clone_pos.max()) + 1
        sw = CF.bootstrap_weights(n_cl)[:, clone_pos]
        truth = NEU_SHARE[cells]
        est, boot = {}, {}
        for row in ROWS:
            rs, bs = [], []
            for s in seeds(6, row):
                sc = neu_score(raw(6, row, s)[cells])
                rs.append(float(CF.weighted_pearson(sc, truth, np.ones(len(sc)))[0]))
                bs.append(CF.weighted_pearson(sc, truth, sw))
            est[row], boot[row] = float(np.mean(rs)), np.mean(bs, 0)
        rec = {"n_cells": int(len(cells)), "n_clones": n_cl, "rows": {}, "diff": {}}
        for row in ROWS:
            rec["rows"][LABEL[row]] = boot_test(est[row], boot[row])
        for x in ("D1-r2", "WOT"):
            for y in ROWS:
                if y != x and y not in ("T-D1-r1", "T-D1-r2", "D1-r2-perm", "PT-r1"):
                    rec["diff"][f"{LABEL[x]} - {LABEL[y]}"] = boot_test(est[x] - est[y], boot[x] - boot[y])
        out[name] = rec
    return out


def cospar_protocol():
    """CoSpar protocol: Pearson R of CoSpar's fate bias (norm-sum over the 939 sources, threshold
    0.1) on the day-6 class fractions against the protocol truth of the 252 cells; R is the seed mean; 2,000 cell
    resamples (default_rng(20261010)) and 2,000 clone resamples, the same for every row."""
    tc = read_csv(record_file(REC, "exports/truth-cospar252.csv"))
    cidx = np.array([int(r["index"]) for r in tc])
    truth = np.array([float(r["protocol_truth"]) for r in tc])
    groups = CLONE[cidx]
    rng = np.random.default_rng(20261010)
    cell_draws = [rng.integers(0, len(cidx), len(cidx)) for _ in range(2000)]
    u, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == k) for k in range(len(u))]
    rng = np.random.default_rng(20261010)
    clone_draws = [np.concatenate([members[k] for k in rng.integers(0, len(u), len(u))]) for _ in range(2000)]
    est, boot_cell, boot_clone = {}, {}, {}
    for row in ROWS:
        biases = []
        for s in seeds(6, row):
            p = raw(6, row, s)
            biases.append(CS.cospar_bias(p[:, NEU], p[:, MO], COSPAR_THRESH)[cidx])
        est[row] = float(np.mean([CS.pearson(b, truth) for b in biases]))
        boot_cell[row] = np.array([np.mean([CS.pearson(b[i], truth[i]) for b in biases]) for i in cell_draws])
        boot_clone[row] = np.array([np.mean([CS.pearson(b[i], truth[i]) for b in biases]) for i in clone_draws])
    out = {"n_cells": int(len(cidx)), "n_clones": int(len(u)), "rows": {}, "diff": {}}
    for row in ROWS:
        rec = boot_test(est[row], boot_cell[row])
        rec["ci95_clone"] = [float(x) for x in np.nanquantile(boot_clone[row], [0.025, 0.975])]
        out["rows"][LABEL[row]] = rec
    for x, y in _ok((("D1-r2", "WOT"), ("D1-r2", "CoSpar-SPD"), ("D1-r2", "PI-SDE"), ("D1-r2", "PRESCIENT"), ("D1-r2", "OT-CFM"),
                 ("D1-r2", "scDiffEq"), ("D1-r2", "L-e"), ("PT-r0", "L-e"), ("PT-r0", "WOT"), ("PT-r2", "D1-r2"))):
        rec = boot_test(est[x] - est[y], boot_cell[x] - boot_cell[y])
        rec["ci95_clone"] = [float(v) for v in np.nanquantile(boot_clone[x] - boot_clone[y], [0.025, 0.975])]
        out["diff"][f"{LABEL[x]} - {LABEL[y]}"] = rec
    return out


CT_ROWS = ("L-e-C", "D1-C", "D1-C-r2", "T-D1-C", "T-D1-C-r2", "WOT-C")
CT_LABEL = {"L-e-C": "round 0", "D1-C": "round 1", "D1-C-r2": "round 2", "T-D1-C": "round 1 table",
            "T-D1-C-r2": "round 2 table", "WOT-C": "WOT (default)"}


def celltag():
    """CellTag-multi day 21 (115 test clones): dominant-fate accuracy as for Weinreb. Gate without the test-side prior,
    which is not exported: every contrast of c-score.json is a difference of calibrated IG, in which the prior cancels,
    so mean over clones of the clone-mean q (log p_A - log p_B) must equal it."""
    tc = read_csv(record_file(REC, "exports/truth-celltag.csv"))
    cs = read_csv(record_file(REC, "exports/celltag-sources.csv"))
    if [r["index"] for r in tc] != [r["index"] for r in cs]:
        raise SystemExit("CellTag truth and source tables are not in the same order")
    z = np.load(record_file(REC, "exports/celltag-dist-day21.npz"))
    classes = [str(c) for c in z["classes"]]
    scored = np.array([r["scored_day21"] == "True" for r in tc])
    idx = np.flatnonzero(scored)
    q = np.array([[num(r[f"q_day21_{c}"]) for c in classes] for r in tc])[idx]
    pos = np.array([int(r["clone_unit_day21"]) for r in tc])[idx]
    n = int(pos.max()) + 1
    W = CF.bootstrap_weights(n)
    cscore = json.loads(record_file(REC, "out/c-score.json").read_text())

    def seeds_c(row):
        return sorted({k.split("|")[1] for k in z.files if k.startswith(row + "|") and k.endswith("|calibrated")})

    def logp(row):
        return [np.log(np.asarray(z[f"{row}|{s}|calibrated"], dtype=np.float64)[idx]) for s in seeds_c(row)]

    def clone_term(row):
        return np.mean([CF.per_clone((q * lp).sum(1), pos, n) for lp in logp(row)], 0)

    term = {row: clone_term(row) for row in CT_ROWS}
    gate_c, worst = {}, 0.0
    for name, rec in cscore["contrasts"].items():
        a, b = (x.strip() for x in name.split(" - "))
        if a in term and b in term:
            est = float((term[a] - term[b]).mean())
            diff = abs(est - rec["cal"]["estimate"])
            worst = max(worst, diff)
            gate_c[name] = {"mine": est, "c_score": rec["cal"]["estimate"], "abs_diff": diff}
    if worst > 1e-6 or not gate_c:
        raise SystemExit(f"CellTag gate failed: {worst:.3e}")
    Q = np.stack([CF.per_clone(q[:, j], pos, n) for j in range(len(classes))], 1)
    hit = np.where(np.isclose(Q, Q.max(1, keepdims=True)), 1.0, 0.0)
    hit = hit / hit.sum(1, keepdims=True)
    acc = {}
    for row in CT_ROWS:
        vals = []
        for s in seeds_c(row):
            pc = np.asarray(z[f"{row}|{s}|calibrated"], dtype=np.float64)[idx]
            mp = np.stack([CF.per_clone(pc[:, j], pos, n) for j in range(len(classes))], 1)
            vals.append(hit[np.arange(n), mp.argmax(1)])
        acc[row] = np.mean(vals, 0)
    out = {"n_clones": n, "classes": classes, "gate": {"contrasts": gate_c, "max_abs_diff": worst},
           "majority_class_share": {c: float(hit[:, k].mean()) for k, c in enumerate(classes)},
           "dominant_accuracy": {CT_LABEL[r]: finish(CF.paired_clone_test(acc[r], W)) for r in CT_ROWS}, "diff": {}}
    for x, y in (("D1-C", "L-e-C"), ("D1-C-r2", "L-e-C"), ("D1-C", "WOT-C"), ("D1-C-r2", "WOT-C")):
        out["diff"][f"{CT_LABEL[x]} - {CT_LABEL[y]}"] = finish(CF.paired_clone_test(acc[x] - acc[y], W))
    return out


PT_CHAIN =(("PT-r0", "L-e"), ("PT-r1", "D1-r1"), ("PT-r2", "D1-r2"), ("PT-r1", "PT-r0"), ("PT-r2", "PT-r0"), ("PT-r2", "WOT"))


def pt_chain():
    """The pretrained-start chain (every round initialised from the pretrained dynamics checkpoint, rounds 1 and 2 at the
    validation-chosen lambda): IG of each round and its paired differences against the chain started from scratch, on the
    same clones. Checked against score.json's comparisons of the same pairs."""
    out, worst = {}, 0.0
    if not all(r in ROWS for r in ("PT-r0", "PT-r1", "PT-r2")):     # a run before these rows exist
        return {"skipped": "rounds 1-2 of the pretrained-start chain are not available yet", "gate_max_abs_diff": 0.0,
                **{f"day{d}": {"ig": {}, "diff": {}} for d in DAYS}}
    for d in DAYS:
        W = CTX[d]["weights"]
        cmp = SCORE["endpoints"][f"day{d}"]["comparisons"]
        rec = {"ig": {LABEL[r]: finish(CF.paired_clone_test(IG[d][r], W)) for r in ("PT-r0", "PT-r1", "PT-r2")}, "diff": {}}
        for x, y in PT_CHAIN:
            t = finish(CF.paired_clone_test(IG[d][x] - IG[d][y], W))
            ref = cmp.get(f"{P(x)} - {P(y)}")
            if ref is not None:
                worst = max(worst, abs(t["estimate"] - ref["calibrated_ig"]["difference"]))
                t["assignment_value_score_json"] = {"estimate": ref["assignment_value"]["difference"], "ci95": ref["assignment_value"]["ci95"]}
            rec["diff"][f"{LABEL[x]} - {LABEL[y]}"] = t
        out[f"day{d}"] = rec
    if worst > 1e-6:
        raise SystemExit(f"pretrained-start chain gate failed: {worst:.3e}")
    out["gate_max_abs_diff"] = worst
    return out


GEN_BASELINES = ("PI-SDE", "PRESCIENT", "OT-CFM", "scDiffEq")


def generative(larry, cospar):
    """Round 2 minus each generative baseline: the scorer's paired clone-bootstrap
    contrasts from score.json (calibrated IG, assignment value, Neu vs Mo AUROC and r), the IG part checked against this
    script's own per-clone IG, plus the two fate-bias protocols computed above. Intervals contain clone resampling only
    (per-clone seed means), not seed-to-seed variation. A contrast carries the scorer's one-sided p where score.json
    stores one (p_one_sided_greater); score.json stores none for the AUROC and r contrasts, which then carry no p."""
    out = {"note": "round 2; clone bootstrap of the scorer (2,000, seed 20260924); no seed variation", "days": {}}
    worst = 0.0
    for d in DAYS:
        cmp = SCORE["endpoints"][f"day{d}"]["comparisons"]
        rec = {}
        for b in GEN_BASELINES:
            v = cmp.get(f"{P('D1-r2')} - {b}")
            if v is None:
                rec[b] = None
                continue
            m = {}
            for key in ("calibrated_ig", "assignment_value", "auroc", "r"):
                if key not in v:
                    continue
                est, (lo, hi) = v[key]["difference"], v[key]["ci95"]
                t = {"estimate": est, "ci95": [lo, hi]}
                if "p_one_sided_greater" in v[key]:
                    pg = v[key]["p_one_sided_greater"]
                    t["p_one_sided"] = pg if est >= 0 else 1.0 - pg
                t["reading"] = reading(t)
                m[key] = t
            mine = float((IG[d]["D1-r2"] - IG[d][b]).mean()) if b in IG[d] else None
            if mine is not None:
                worst = max(worst, abs(mine - v["calibrated_ig"]["difference"]))
            rec[b] = m
        out["days"][f"day{d}"] = rec
    if worst > 1e-6:
        raise SystemExit(f"generative gate failed: {worst:.3e}")
    out["gate_max_abs_diff"] = worst
    out["protocols"] = {}
    for b in GEN_BASELINES:
        key = f"round 2 - {LABEL.get(b, b)}"
        out["protocols"][b] = {"larry_cd34": larry["Cd34+"]["diff"].get(key), "larry_all": larry["all"]["diff"].get(key),
                               "cospar": cospar["diff"].get(key)}
    return out


# ------------------------------------------------------------------------------------------------ report

def fmt(t, k=3):
    lo, hi = t["ci95"]
    return f"{t['estimate']:+.{k}f} [{lo:+.{k}f}, {hi:+.{k}f}]"


def markdown(res):
    L = [f"# CPU splits of the fate rows ({res['utc']})", "",
         f"Inputs: the fate record's exports (record last changed at `{res['inputs']['record_head']}`, exports last changed at "
         f"`{res['inputs']['fate_head']}`), score.json {res['inputs']['score_utc']}; the model's rounds 1 and 2, both tables and "
         f"the permuted table are read at the lambda chosen on validation cells "
         f"({', '.join(f'{k} -> {v}' for k, v in res['inputs']['star_map_used'].items())}); the pretrained-start rounds 1 "
         f"and 2 use the same lambda.", "",
         f"Gate: total IG (days 6 and 4, {len(ROWS)} rows) and the Neu vs Mo r and AUROC on the 168 sources against "
         f"score.json, largest difference {res['gate']['max_abs_diff']:.1e}, {'passed' if res['gate']['pass'] else 'failed'}; "
         f"largest difference of the IG intervals from score.json {max(v['ci_abs_diff'] for v in res['gate']['ig'].values()):.1e}.", ""]
    for d in DAYS:
        b = res["by_class"][f"day{d}"]
        L += [f"## Gain by the fate class of the relatives (day {d}, round 2 - round 0)", "",
              "| class | gain [95%] | reading |", "|---|---|---|"]
        L += [f"| {c} | {fmt(t)} | {t['reading']} |" for c, t in b["gain_round2_minus_round0"].items()]
        s = b["neu_plus_mo_share_of_gain"]
        L += ["", f"Neutrophil plus monocyte share of the gain: {s['estimate']:.0%} ([{s['ci95'][0]:.0%}, {s['ci95'][1]:.0%}]).", ""]
    for d in DAYS:
        L += [f"## Maturity terciles (day {d})", "",
              "| tercile | clones | round 2 - round 0 | round 2 - WOT (default) |" + (" Neu/Mo r (round 0 / round 2 / WOT) |" if d == 6 else ""),
              "|---|---|---|---|" + ("---|" if d == 6 else "")]
        for name, rec in res["terciles"][f"day{d}"].items():
            line = (f"| {name} | {rec['n_clones']} | {fmt(rec['diff']['round 2 - round 0'])} ({rec['diff']['round 2 - round 0']['reading']}) | "
                    f"{fmt(rec['diff']['round 2 - WOT (default)'])} ({rec['diff']['round 2 - WOT (default)']['reading']}) |")
            if d == 6:
                r = rec["neu_mo_r"]["rows"]
                line += (f" {r['round 0']['estimate']:.3f} / {r['round 2']['estimate']:.3f} / {r['WOT (default)']['estimate']:.3f}"
                         f" ({rec['neu_mo_r']['n_sources']} sources) |")
            L.append(line)
        L.append("")
        if d == 6:
            L += ["Day 6, Neu/Mo r within each tercile, intervals and paired differences (clone bootstrap within the tercile):", "",
                  "| tercile | round 2 | WOT (default) | round 2 - WOT (default) | round 2 - round 0 |", "|---|---|---|---|---|"]
            for name, rec in res["terciles"]["day6"].items():
                r, df = rec["neu_mo_r"]["rows"], rec["neu_mo_r"]["diff"]
                L.append(f"| {name} | {fmt(r['round 2'])} | {fmt(r['WOT (default)'])} | "
                         f"{fmt(df['round 2 - WOT (default)'])} ({df['round 2 - WOT (default)']['reading']}) | "
                         f"{fmt(df['round 2 - round 0'])} ({df['round 2 - round 0']['reading']}) |")
            L.append("")
    for d in DAYS:
        dm = res["dominant"][f"day{d}"]
        L += [f"## Dominant-fate accuracy (day {d}; the prior always guesses one class: {dm['prior']:.3f})", "",
              "| row | accuracy [95%] |", "|---|---|"]
        L += [f"| {k} | {fmt(v)} |" for k, v in dm["rows"].items()]
        L += ["", "| difference | [95%] | reading |", "|---|---|---|"]
        L += [f"| {k} | {fmt(v)} | {v['reading']} |" for k, v in dm["diff"].items()]
        L.append("")
    for name, rec in res["larry"].items():
        L += [f"## LARRY protocol (Weinreb et al., {name}: {rec['n_cells']} cells, {rec['n_clones']} clones)", "",
              "| row | r [95% clone bootstrap] |", "|---|---|"]
        L += [f"| {k} | {fmt(v)} |" for k, v in rec["rows"].items()]
        L += ["", "| difference | [95%] | reading |", "|---|---|---|"]
        L += [f"| {k} | {fmt(v)} | {v['reading']} |" for k, v in rec["diff"].items()]
        L.append("")
    ct = res["celltag"]
    L += [f"## CellTag-multi day 21 dominant-fate accuracy ({ct['n_clones']} test clones; gate: {len(ct['gate']['contrasts'])} "
          f"contrasts of c-score.json, largest difference {ct['gate']['max_abs_diff']:.1e})", "", "| row | accuracy [95%] |", "|---|---|"]
    L += [f"| {k} | {fmt(v)} |" for k, v in ct["dominant_accuracy"].items()]
    L += ["", "| difference | [95%] | reading |", "|---|---|---|"]
    L += [f"| {k} | {fmt(v)} | {v['reading']} |" for k, v in ct["diff"].items()]
    L.append("")
    gn = res["generative"]
    L += [f"## Round 2 minus each generative baseline (gate: IG difference against score.json {gn['gate_max_abs_diff']:.1e})", "",
          "Intervals contain clone resampling only (each clone takes its seed mean), not seed-to-seed variation. These baselines "
          "were not run on CellTag-multi.", ""]
    for d in DAYS:
        L += [f"Day {d}:", "", "| baseline | calibrated IG | assignment value | Neu vs Mo AUROC | Neu vs Mo r |", "|---|---|---|---|---|"]
        for b, m in gn["days"][f"day{d}"].items():
            if not m:
                L.append(f"| {b} | not scored yet | | | |")
                continue
            cells = [f"{fmt(m[k])} ({m[k]['reading']})" if k in m else "—" for k in ("calibrated_ig", "assignment_value", "auroc", "r")]
            L.append(f"| {b} | " + " | ".join(cells) + " |")
        L.append("")
    L += ["Fate-bias protocols (day 6):", "", "| baseline | LARRY Cd34+ | LARRY all | CoSpar protocol |", "|---|---|---|---|"]
    for b, m in gn["protocols"].items():
        cells = [f"{fmt(m[k])} ({m[k]['reading']})" if m.get(k) else "—" for k in ("larry_cd34", "larry_all", "cospar")]
        L.append(f"| {b} | " + " | ".join(cells) + " |")
    L.append("")
    pc = res["pt_chain"]
    L += [f"## Rounds 0, 1 and 2 started from the pretrained weights (gate: paired differences against score.json {pc['gate_max_abs_diff']:.1e})", "",
          "Every round is initialised from the pretrained dynamics checkpoint; rounds 1 and 2 use this chain's own tables. "
          "Intervals contain clone resampling only.", ""]
    for d in DAYS:
        rec = pc[f"day{d}"]
        L += [f"Day {d}: " + ", ".join(f"{k} {fmt(v)}" for k, v in rec["ig"].items()) + ".", "", "| difference | calibrated IG [95%] | reading | assignment value (score.json) |", "|---|---|---|---|"]
        for k, v in rec["diff"].items():
            av = v.get("assignment_value_score_json")
            avs = f"{av['estimate']:+.3f} [{av['ci95'][0]:+.3f}, {av['ci95'][1]:+.3f}]" if av else "—"
            L.append(f"| {k} | {fmt(v)} | {v['reading']} | {avs} |")
        L.append("")
    cp = res["cospar"]
    L += [f"## CoSpar protocol ({cp['n_cells']} cells, {cp['n_clones']} clones)", "",
          "| row | R [95% cell bootstrap] | clone interval |", "|---|---|---|"]
    L += [f"| {k} | {fmt(v)} | [{v['ci95_clone'][0]:+.3f}, {v['ci95_clone'][1]:+.3f}] |" for k, v in cp["rows"].items()]
    L += ["", "| difference | [95% cells] | clone interval | reading |", "|---|---|---|---|"]
    L += [f"| {k} | {fmt(v)} | [{v['ci95_clone'][0]:+.3f}, {v['ci95_clone'][1]:+.3f}] | {v['reading']} |" for k, v in cp["diff"].items()]
    return "\n".join(L) + "\n"


def all_finite(node):
    if isinstance(node, dict):
        return all(all_finite(v) for v in node.values())
    if isinstance(node, list):
        return all(all_finite(v) for v in node)
    return not isinstance(node, float) or math.isfinite(node)


def main():
    import subprocess
    from datetime import datetime, timezone
    np.seterr(divide="ignore", over="ignore", invalid="ignore")
    OUTDIR.mkdir(parents=True, exist_ok=True)
    g = gate()
    if FATE.resolve() in EXP.resolve().parents:
        head = subprocess.run(["git", "-C", str(FATE), "log", "-1", "--format=%h", "--", str(EXP.relative_to(FATE))],
                              capture_output=True, text=True).stdout.strip()
        wt = subprocess.run(["git", "-C", str(FATE), "log", "-1", "--format=%h", "--abbrev=8", "--", str(REC.relative_to(FATE))],
                            capture_output=True, text=True).stdout.strip()
    else:                                  # the record root lies outside the readings checkout: record its path instead
        head, wt = f"(not a checkout) {EXP.resolve()}", f"(not a checkout) {REC.resolve()}"
    res = {"utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "inputs": {"fate_head": head, "record_head": wt, "score_utc": SCORE.get("utc"),
                      "rows": {P(r): LABEL[r] for r in ROWS},
                      "star_map_used": {r: P(r) for r in ROWS if P(r) != r}},
           "gate": g}
    if not g["pass"]:
        (OUTDIR / "fate-splits.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
        raise SystemExit(f"gate failed: max abs diff {g['max_abs_diff']:.3e}")
    res["by_class"] = {f"day{d}": by_class(d) for d in DAYS}
    res["terciles"] = {f"day{d}": terciles(d) for d in DAYS}
    res["dominant"] = {f"day{d}": dominant(d) for d in DAYS}
    res["larry"] = larry_protocol()
    res["cospar"] = cospar_protocol()
    res["celltag"] = celltag()
    res["generative"] = generative(res["larry"], res["cospar"])
    res["pt_chain"] = pt_chain()
    if not all_finite({k: res[k] for k in ("by_class", "terciles", "dominant", "larry", "cospar", "celltag", "generative", "pt_chain")}):
        raise SystemExit("a result is not finite")
    (OUTDIR / "fate-splits.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    (OUTDIR / "fate-splits.md").write_text(markdown(res))
    print(f"gate pass (max abs diff {g['max_abs_diff']:.1e}); wrote {OUTDIR / 'fate-splits.md'}")


if __name__ == "__main__":
    main()
