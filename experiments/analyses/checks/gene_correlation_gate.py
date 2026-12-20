#!/usr/bin/env python3
"""Gate the truth-subset rho of every tested gene for round 2, round 0 and WOT (default) before values.json registers it
(Fig. 6c and Extended Data Fig. 6h draw every gene's rho over the 331 test sources with Neu or Mo relatives).

    python -m experiments.analyses.checks.gene_correlation_gate      # writes genes-rho-truth-check.json into the checks output

The input (the published genes_rho_truth_subset.json) is the output of ``gene_correlation_extract`` (the main chain's
gene-ranking figure task, run read only up to rho_tr). Gates:
  (a) counts (939 test sources, 331 in the truth subset, 6,452 genes) and the extraction's own AUROC gate;
  (b) rho over all 939 sources: each method's top 50 (genes, order, values) and named genes (rank, rho) equal t7.json;
  (c) the clonal truth's rho_tr: its top 50 and named genes equal t7.json;
  (d) the ranking correlation of each method's rho_tr with the truth's (scipy spearmanr over genes finite in both, as
      the figure task), its all-cells variant and the two top-50 overlaps equal t7.json;
  (e) the gene list (order and names) equals the earlier extraction of the clonal truth (the gene-truth-correlation
      readings, truth-rho.json, which values.json's clonal-truth all_genes uses), its rho difference recorded; and the
      ranking correlation recomputed from values.json's registered clonal-truth all_genes equals t7.json.
Tolerance 1e-12 (the same code and inputs on the same machine).
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from experiments.analyses.fate_splits_common import where
from experiments.common import paths

T7 = paths.data("results", "per_cell_fate", "larry", "analysis", "figure_exports", "t7.json")
TRUTH_RHO = paths.data("readings", "fig6", "fig4d_truth_rho", "truth_rho.json")
VALUES = paths.data("figures", "values.json")
INP = paths.data("readings", "fig6", "checks", "cpu", "inputs", "genes_rho_truth_subset.json")
OUT = paths.work("checks")
METHODS = ("D1-r2", "L-e", "WOT")
TOL = 1e-12


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def top50(r, gnames):
    """The figure task's top50: stable order by |rho| descending."""
    ok = np.isfinite(r)
    order = np.argsort(-np.abs(np.where(ok, r, 0)), kind="stable")[:50]
    return [(str(gnames[i]), float(r[i])) for i in order]


def ranks(r):
    rank = np.empty(len(r), dtype=np.int64)
    rank[np.argsort(-np.abs(np.nan_to_num(r)), kind="stable")] = np.arange(1, len(r) + 1)
    return rank


def main():
    x = json.loads(INP.read_text())
    t7 = json.loads(T7.read_text())
    fail, worst = [], {k: 0.0 for k in "abcde"}

    def check(gate, where, a, b, tol=TOL):
        dd = abs(float(a) - float(b))
        worst[gate] = max(worst[gate], dd)
        if not dd <= tol:
            fail.append(f"({gate}) {where}: {a} vs {b}")

    if (x["n_cells"], x["n_truth_cells"], x["n_genes_tested"]) != (t7["n_cells"], t7["n_truth_cells"], t7["n_genes_tested"]):
        fail.append("(a) counts differ from t7.json")
    if not x["GT_expr"]["pass"]:
        fail.append("(a) the extraction's AUROC gate did not pass")
    gnames = np.array(x["genes"])
    gidx = {g: i for i, g in enumerate(gnames)}
    rho = {k: np.array(v, dtype=np.float64) for k, v in x["rho_all"].items()}
    rho_tr = {k: np.array(v, dtype=np.float64) for k, v in x["rho_tr"].items()}
    for name in METHODS + ("clonal truth",):
        ref = t7["rows"][name]
        r_main = rho_tr[name] if name == "clonal truth" else rho[name]
        gate = "c" if name == "clonal truth" else "b"
        mine = top50(r_main, gnames)
        if [g for g, _ in mine] != [g for g, _ in ref["top50"]]:
            fail.append(f"({gate}) {name}: top-50 genes or order differ from t7.json")
        else:
            for (g, a), (_, b) in zip(mine, ref["top50"]):
                check(gate, f"{name} top50 {g}", a, b)
        rk = ranks(r_main)
        for g, v in ref["bound_genes"].items():
            if int(rk[gidx[g]]) != v["rank_by_abs_rho"]:
                fail.append(f"({gate}) {name} {g}: rank {int(rk[gidx[g]])} vs {v['rank_by_abs_rho']}")
            check(gate, f"{name} {g} rho", r_main[gidx[g]], v["rho"])
    truth_top = {g for g, _ in top50(rho_tr["clonal truth"], gnames)}
    corr = {}
    for name in METHODS:
        ref = t7["rows"][name]
        ok = np.isfinite(rho_tr[name]) & np.isfinite(rho_tr["clonal truth"])
        rc = float(spearmanr(rho_tr[name][ok], rho_tr["clonal truth"][ok]).statistic)
        rca = float(spearmanr(rho[name][ok], rho_tr["clonal truth"][ok]).statistic)
        corr[name] = {"ranking_corr_with_truth": rc, "t7": ref["ranking_corr_with_truth"], "n_genes_used": int(ok.sum())}
        check("d", f"{name} ranking_corr_with_truth", rc, ref["ranking_corr_with_truth"])
        check("d", f"{name} ranking_corr_with_truth_all_cells_rho", rca, ref["ranking_corr_with_truth_all_cells_rho"])
        n1 = len({g for g, _ in top50(rho[name], gnames)} & truth_top)
        n2 = len({g for g, _ in top50(rho_tr[name], gnames)} & truth_top)
        if (n1, n2) != (ref["top50_overlap_with_truth_top50"], ref["top50_truth_subset_overlap_with_truth_top50"]):
            fail.append(f"(d) {name}: top-50 overlaps {n1}, {n2} differ from t7.json")
    tr = json.loads(TRUTH_RHO.read_text())
    if tr["genes"] != x["genes"]:
        fail.append("(e) the gene list differs from the earlier clonal-truth extraction")
    truth_vs_1023 = float(np.max(np.abs(np.array(tr["rho"]) - rho_tr["clonal truth"])))
    reg = dict((g, r) for g, r in json.loads(VALUES.read_text())["genes"]["rows"]["clonal truth"]["all_genes"]["value"])
    if set(reg) != set(x["genes"]):
        fail.append("(e) values.json's clonal-truth all_genes has another gene set")
    reg_truth = np.array([reg[g] for g in gnames], dtype=np.float64)
    reg_corr = {}
    for name in METHODS:
        ok = np.isfinite(rho_tr[name]) & np.isfinite(reg_truth)
        rc = float(spearmanr(rho_tr[name][ok], reg_truth[ok]).statistic)
        reg_corr[name] = rc
        check("e", f"{name} ranking corr with values.json's clonal-truth all_genes", rc, t7["rows"][name]["ranking_corr_with_truth"])
    vals = [v for k in rho_tr for v in rho_tr[k]]
    if not np.all(np.isfinite(vals)):
        fail.append("a rho is not finite")
    out = {"utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "inputs": {"extraction": {"file": where(INP), "sha256": sha(INP),
                                     "host": x.get("host"), "runtime_head": x.get("runtime_head"),
                                     "code_sha256": x.get("code_sha256"), "evalset_sha256": x.get("evalset_sha256")},
                      "t7": {"file": where(T7), "sha256": sha(T7)},
                      "truth_rho_1023": {"file": where(TRUTH_RHO), "sha256": sha(TRUTH_RHO)}},
           "gate": {"pass": not fail, "max_abs_diff": worst, "failures": fail[:20], "tolerance": TOL,
                    "rule": "(a) counts and AUROC gate; (b) methods' all-sources top 50 and named genes = t7.json; "
                            "(c) truth top 50 and named genes = t7.json; (d) ranking correlations and overlaps = t7.json; "
                            "(e) genes = earlier clonal-truth extraction, ranking correlation from values.json's clonal truth = t7.json"},
           "n_cells": x["n_cells"], "n_truth_cells": x["n_truth_cells"], "n_truth_clones": x["n_truth_clones"],
           "n_genes": x["n_genes_tested"], "ranking_corr": corr, "ranking_corr_from_registered_truth": reg_corr,
           "truth_rho_tr_vs_1023_max_abs_diff": truth_vs_1023,
           "gfi1_rho_tr": {k: float(rho_tr[k][gidx["Gfi1"]]) for k in rho_tr},
           "gfi1_rho_all": {k: float(rho[k][gidx["Gfi1"]]) for k in METHODS}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "genes-rho-truth-check.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    if fail:
        raise SystemExit("gate failed:\n" + "\n".join(fail[:20]))
    print(f"gate pass (max diff {', '.join(f'{k} {v:.1e}' for k, v in worst.items())}); truth vs earlier extraction {truth_vs_1023:.1e}")
    for name in METHODS:
        print(f"  {name:6s} ranking corr {corr[name]['ranking_corr_with_truth']:.4f} (t7 {corr[name]['t7']:.4f}); "
              f"Gfi1 rho truth subset {out['gfi1_rho_tr'][name]:+.3f}, all 939 {out['gfi1_rho_all'][name]:+.3f}")


if __name__ == "__main__":
    main()
