#!/usr/bin/env python3
"""The seven-gene marker score as a per-cell fate baseline on LARRY, scored with the per-cell fate scorer.

The marker score of a day-2 source is the mean z-score of four neutrophil genes (Gfi1, Mpo, Elane, Ctsg) minus the mean
z-score of three monocyte genes (Irf8, Csf1r, Ly86), with z over the day-2 training cells.  It becomes a six-class
prediction (log p = s / 2 for neutrophil, -s / 2 for monocyte, 0 for the other classes), is calibrated on the
calibration units as every scored row is (temperature and class biases), and is scored as the rows of the per-cell fate
comparison: calibrated information gain at days 6 and 4 with the paired clone bootstrap, and the neutrophil vs monocyte
AUROC and Pearson r on the 168 day-2 test sources with a clone-fate truth.  The rows of the comparison (round 2, round 0,
WOT (default), the lineage-supervised reference) are read from the distribution exports and compared with the marker
score.

    python -m experiments.fate.marker_gene_score        # CPU, seconds

Inputs (environment variable: default):
  CFMAIN_E2_INPUTS   <work>/main_chain_exports/inputs/e2-inputs.npz: the per-cell fate scorer's calibration and
                     test contexts, the seven genes' log1p(CP10k) for the validation and test sources, and two scored
                     rows' arrays for the checks
  CFMAIN_E2_EXPORTS  <work>/main_chain_exports/record/exports: the distribution exports
                     (weinreb-dist-day{6,4}.npz)
  CFMAIN_E2_SCORE    <work>/main_chain_exports/record/stage/score-partial.json: the score file of the rows
Outputs: CFMAIN_E2_OUT (default <work>/main_chain_exports/record/e2)/e2-results.json and e2-results.md.  The
scorer's own functions are imported (clone_fate_calibration.tb_fit / tb_apply / smooth; clone_fate_metrics' bootstrap,
cross entropy, AUROC, weighted Pearson).  The run stops if a check fails.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from experiments.common import paths

np.seterr(divide="ignore", over="ignore", invalid="ignore")      # spurious Accelerate matmul warnings on macOS
EXPORTS = Path(os.environ.get("CFMAIN_E2_EXPORTS", str(paths.work('main_chain_exports', "record",
                                                                  "exports"))))
SCORE = Path(os.environ.get("CFMAIN_E2_SCORE", str(paths.work('main_chain_exports', "record", "stage",
                                                              "score-partial.json"))))
E2_IN = Path(os.environ.get("CFMAIN_E2_INPUTS", str(paths.work('main_chain_exports', "inputs",
                                                               "e2-inputs.npz"))))
E2_OUT = Path(os.environ.get("CFMAIN_E2_OUT", str(paths.work('main_chain_exports', "record", "e2"))))
NEU, MONO = ("Gfi1", "Mpo", "Elane", "Ctsg"), ("Irf8", "Csf1r", "Ly86")
ROWS = {"round 2": "D1-r2-L3", "round 0": "L-e", "WOT (default)": "WOT", "lineage-supervised reference": "R11"}
TOL_CAL, TOL_AUC = 1e-6, 1e-9
TOL_R_FLOAT32 = 1e-7          # transport and regression rows: the exports store float32 fractions, so r is exact to ~1e-8

CF = importlib.import_module("experiments.fate.clone_fate_metrics")
EF = importlib.import_module("experiments.fate.clone_fate_calibration")
I_NEU, I_MO = CF.CLASSES.index("Neutrophil"), CF.CLASSES.index("Monocyte")


def marker_score(expr, mean, sd):
    """Mean z of the neutrophil genes minus mean z of the monocyte genes (z over the day-2 training cells)."""
    z = (expr - mean) / sd
    return z[:, :len(NEU)].mean(1) - z[:, len(NEU):].mean(1)


def marker_probs(s):
    """Six-class prediction: log p = s/2 (Neutrophil), -s/2 (Monocyte), 0 (other classes), normalised."""
    logp = np.zeros((len(s), len(CF.CLASSES)))
    logp[:, I_NEU], logp[:, I_MO] = s / 2.0, -s / 2.0
    logp -= logp.max(1, keepdims=True)
    p = np.exp(logp)
    return p / p.sum(1, keepdims=True)


def raw_fractions(smoothed):
    """Class fractions from an export's float32 smoothed array, (67 s - 0.5) / 64; sample rows (64 samples) are rounded
    back to their exact counts."""
    p = (67.0 * np.asarray(smoothed, dtype=np.float64) - 0.5) / 64.0
    counts = CF.K * p
    exact = bool(np.abs(counts - np.round(counts)).max() < 1e-4)
    return (np.round(counts) / CF.K if exact else p), exact


def neumo(p_raw, k=CF.K):
    """The scorer's Neu score of a row's raw class fractions: (K p_Neu + 1) / (K (p_Neu + p_Mo) + 2)."""
    return (k * p_raw[:, I_NEU] + 1.0) / (k * (p_raw[:, I_NEU] + p_raw[:, I_MO]) + 2.0)


def cell(t, extra=None):
    """A paired clone test as reported: estimate, 95 % interval, one-sided p in the observed direction."""
    est, se = t["estimate"], t["se"]
    p_obs = float(CF.normal_sf(abs(est) / se)) if se > 0 else None
    out = {"estimate": est, "ci95": t["ci95"], "se": se, "p_one_sided": p_obs,
           "reading": "above" if t["ci95"][0] > 0 else "below" if t["ci95"][1] < 0 else "not established"}
    return {**out, **(extra or {})}


def boot_cell(point, draws, null=0.0):
    """Bootstrap interval and the one-sided p in the observed direction against `null` (0.5 for an AUROC)."""
    lo, hi = (float(x) for x in np.quantile(draws, [0.025, 0.975]))
    se = float(np.std(draws, ddof=1))
    p_obs = float(CF.normal_sf(abs(point - null) / se)) if se > 0 else None
    return {"estimate": float(point), "ci95": [lo, hi], "se": se, "p_one_sided": p_obs, "null": null,
            "reading": "above" if lo > null else "below" if hi < null else "not established"}


class Gate:
    def __init__(self):
        self.worst, self.fail, self.n = {}, [], {}

    def num(self, where, a, b, tol):
        d = abs(float(a) - float(b))
        self.worst[where] = max(self.worst.get(where, 0.0), d)
        self.n[where] = self.n.get(where, 0) + 1
        if not d <= tol:
            self.fail.append(f"{where}: {a} vs {b}")

    def same(self, where, ok):
        self.n[where] = self.n.get(where, 0) + 1
        if not ok:
            self.fail.append(where)


def main():
    raw = E2_IN.read_bytes()
    z = np.load(E2_IN)
    sc = json.loads(SCORE.read_text())
    g = Gate()
    genes = [str(x) for x in z["genes"]]
    g.same("genes", genes == list(NEU + MONO))
    s_test = marker_score(z["expr_test_sources"], z["gene_mean_day2_train"], z["gene_sd_day2_train"])
    s_val = marker_score(z["expr_val_sources"], z["gene_mean_day2_train"], z["gene_sd_day2_train"])
    g.same("sources are day 2", bool(np.allclose(z["time_test_sources"], 2.0) and np.allclose(z["time_val_sources"], 2.0)))
    dist = {d: np.load(EXPORTS / f"weinreb-dist-{d}.npz") for d in ("day6", "day4")}
    res = {"utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "inputs": {"e2_inputs_sha256": hashlib.sha256(raw).hexdigest(), "cluster_runtime_head": str(z["runtime_head"]),
                      "score_json_utc": sc.get("utc"), "n_day2_training_cells": int(z["n_day2_train"]),
                      "genes": {"neutrophil": list(NEU), "monocyte": list(MONO)}},
           "endpoints": {}}
    for d, T in (("day6", 6.0), ("day4", 4.0)):
        tag = f"t{int(T)}"
        n, pos, q = int(z[f"{tag}_n"]), z[f"{tag}_pos"], z[f"{tag}_q"]
        src = z[f"{tag}_src_index"]
        W = CF.bootstrap_weights(n)
        g.same(f"{d} bootstrap weights", hashlib.sha256(np.ascontiguousarray(W).tobytes()).hexdigest() == str(z[f"{tag}_weights_sha256"]))
        prior_hat = np.repeat(z[f"{tag}_prior_hat"][None], len(src), 0)
        per = lambda v: CF.per_clone(v, pos, n)                                   # noqa: E731
        gref = per(CF.cross_entropy(q, prior_hat))
        vq, vw, vprior = z[f"{tag}_vq"], z[f"{tag}_vw"], z[f"{tag}_vprior_hat"]
        vsrc = z[f"{tag}_vsrc_index"]
        rows = sc["endpoints"][d]["rows"]
        g.num(f"{d} calibration units", int(z[f"{tag}_vn"]), rows["prior"]["calibration_units"], 0)
        g.num(f"{d} calibration sources", int(z[f"{tag}_n_val_sources"]), rows["prior"]["calibration_sources"], 0)

        def calibrate(vphat, tphat):
            tb = EF.tb_fit(np.log(vphat), vq, vw, vprior)
            pc = EF.tb_apply(tphat, tb)
            return tb, per(CF.cross_entropy(q, pc))
        # checks: the scorer's calibration of two scored rows from their own validation and test arrays
        for name, row, seed_key in (("WOT", "WOT", None), ("L-e_s0", "L-e", "0")):
            a = {k: z[f"gate_{name}_{k}"] for k in ("val_t6", "test_t6", "val_t4", "test_t4")}
            tb, loss = calibrate(EF.smooth(a[f"val_{tag}"][vsrc]), CF.smooth_probs(a[f"test_{tag}"][src], CF.K))
            ref_tb = rows[row]["tb"][0]
            g.num(f"{d} gate temperature", tb["a"], ref_tb["a"], TOL_CAL)
            for x, y in zip(tb["b"], ref_tb["b"]):
                g.num(f"{d} gate class bias", x, y, TOL_CAL)
            ig = float((gref - loss).mean())
            ref_ig = rows[row]["calibrated_ig"]["estimate"] if seed_key is None else rows[row]["per_seed_ig"][seed_key]
            g.num(f"{d} gate IG", ig, ref_ig, TOL_CAL)
        # the marker-gene row
        tb, loss_m = calibrate(marker_probs(s_val[vsrc]), marker_probs(s_test[src]))
        ep = {"marker": {"calibration": {"temperature_a": tb["a"], "class_bias_b": tb["b"], "converged": tb["converged"]},
                         "calibrated_ig": cell(CF.paired_clone_test(gref - loss_m, W))}, "differences": {}}
        # rows from the exports (calibrated with their own a, b on the same units), seed mean of per-clone losses
        losses = {}
        for label, row in ROWS.items():
            keys = sorted(k for k in dist[d].files if k.startswith(row + "|") and k.endswith("|calibrated"))
            ls = [per(CF.cross_entropy(q, dist[d][k][src])) for k in keys]
            losses[label] = np.mean(ls, 0)
            ig_row = CF.paired_clone_test(gref - losses[label], W)
            g.num(f"{d} row IG from the exports", ig_row["estimate"], rows[row]["calibrated_ig"]["estimate"], TOL_CAL)
            ep["differences"][f"{label} minus marker"] = cell(CF.paired_clone_test(loss_m - losses[label], W))
        ep["rows_ig"] = {label: float((gref - v).mean()) for label, v in losses.items()}
        if d == "day6":
            truth_all = z["clone_neu_fraction"][z["test_source_clone"][src]]
            fin = np.isfinite(truth_all)
            truth, label01 = truth_all[fin], (truth_all[fin] > 0.5).astype(int)
            g.num("168 sources", int(fin.sum()), 168, 0)
            bw = W[:, pos[fin]]
            sm = s_test[src][fin]
            auc_m = CF.auroc(label01, sm)
            auc_m_b = np.array([CF.auroc(label01, sm, bw[b]) for b in range(bw.shape[0])])
            r_m = float(CF.weighted_pearson(sm, truth, np.ones(len(sm)))[0])
            r_m_b = CF.weighted_pearson(sm, truth, bw)
            ep["marker"]["auroc"] = boot_cell(auc_m, auc_m_b, null=0.5) | {"n_sources": int(fin.sum())}
            ep["marker"]["r"] = boot_cell(r_m, r_m_b)
            for label, row in ROWS.items():
                keys = sorted(k for k in dist[d].files if k.startswith(row + "|") and k.endswith("|smoothed"))
                fr = [raw_fractions(dist[d][k]) for k in keys]
                scores = [neumo(p)[src][fin] for p, _ in fr]
                tol_r = TOL_AUC if all(e for _, e in fr) else TOL_R_FLOAT32
                a_seed = [CF.auroc(label01, x) for x in scores]
                r_seed = [float(CF.weighted_pearson(x, truth, np.ones(len(x)))[0]) for x in scores]
                nm = rows[row]["neu_mo"]
                for x, y in zip(a_seed, nm["per_seed_auroc"].values()):
                    g.num("row AUROC per seed", x, y, TOL_AUC)
                for x, y in zip(r_seed, nm["per_seed_r"].values()):
                    g.num("row r per seed", x, y, tol_r)
                a_b = np.mean([[CF.auroc(label01, x, bw[b]) for b in range(bw.shape[0])] for x in scores], 0)
                r_b = np.mean([CF.weighted_pearson(x, truth, bw) for x in scores], 0)
                ep["differences"][f"{label} minus marker"]["auroc"] = boot_cell(np.mean(a_seed) - auc_m, a_b - auc_m_b)
                ep["differences"][f"{label} minus marker"]["r"] = boot_cell(np.mean(r_seed) - r_m, r_b - r_m_b)
                ep.setdefault("rows_auroc", {})[label] = float(np.mean(a_seed))
                ep.setdefault("rows_r", {})[label] = float(np.mean(r_seed))
        res["endpoints"][d] = ep
    res["gate"] = {"pass": not g.fail, "failures": g.fail[:20], "n_checked": g.n, "max_abs_diff": g.worst}
    (E2_OUT / "e2-results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    if g.fail:
        raise SystemExit("check failed:\n" + "\n".join(g.fail[:20]))
    e6, e4 = res["endpoints"]["day6"], res["endpoints"]["day4"]

    def f(c):
        lo, hi = c["ci95"]
        return f"{c['estimate']:+.3f} [{lo:+.3f}, {hi:+.3f}], one-sided p = {c['p_one_sided']:.3g} ({c['reading']})"
    lines = ["# Marker-gene score baseline: results", "",
             f"`experiments.fate.marker_gene_score`, {res['utc']}; all checks passed ({sum(g.n.values())} items).", "",
             "| Row | Calibrated IG, day 6 | AUROC (168 sources; p against 0.5) | r |", "|---|---|---|---|",
             f"| Marker-gene score | {f(e6['marker']['calibrated_ig'])} | {f(e6['marker']['auroc'])} | {f(e6['marker']['r'])} |"]
    for label in ROWS:
        lines.append(f"| {label} (reference) | {e6['rows_ig'][label]:+.3f} | {e6['rows_auroc'][label]:.3f} | {e6['rows_r'][label]:.3f} |")
    lines += ["", "| Paired difference | IG, day 6 | IG, day 4 | AUROC | r |", "|---|---|---|---|---|"]
    for label in ROWS:
        dd = e6["differences"][f"{label} minus marker"]
        lines.append(f"| {label} − marker-gene score | {f(dd)} | {f(e4['differences'][f'{label} minus marker'])} | {f(dd['auroc'])} | {f(dd['r'])} |")
    lines += ["", f"Calibrated IG of the marker-gene score at day 4: {f(e4['marker']['calibrated_ig'])}.",
              f"Calibration temperature: day 6 {e6['marker']['calibration']['temperature_a']:.3f}, day 4 {e4['marker']['calibration']['temperature_a']:.3f}."]
    (E2_OUT / "e2-results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
