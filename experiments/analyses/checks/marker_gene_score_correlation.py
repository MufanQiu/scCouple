#!/usr/bin/env python3
"""The marker-gene score on the LARRY protocol's 'all' set: Pearson r of the score with the clone's Neu / (Neu + Mo) over
the 331 day-2 test sources with Neu or Mo relatives (290 clones), and round 2 and round 0 minus it, paired over the same
clone resamples.

    python -m experiments.analyses.checks.marker_gene_score_correlation      # writes marker-r331.json into the checks output

The marker score is the marker-gene baseline's (published with the main chains' record in marker_gene_score/; its
marker_score): mean z of Gfi1, Mpo, Elane, Ctsg minus mean z of Irf8, Csf1r, Ly86, z over the day-2 training cells, from
its stored inputs (inputs.npz: the 939 test sources' expression of the seven genes). As in that baseline, r is taken on
the raw score. The model rows, the cells and the resamples are the fate-split code's (larry_protocol, as
``ablation_correlations``: the Neu score (K p_Neu + 1) / (K (p_Neu + p_Mo) + 2) of each seed's day-6 class fractions, r
is the seed mean, 2,000 clone resamples, CF.bootstrap_weights); differences use the same resamples for both rows,
p_one_sided in the observed direction (fate_splits.boot_test).

Gates: (a) the baseline's test sources are the fate-split truth table's rows in the same order (rows and clones); (b) the
marker score on the baseline's 168 sources with the fate-table resamples reproduces its results.json's r and interval
(1e-12), and those resamples' sha256 equals the one the baseline recorded; (c) round 2 and round 0 reproduce the main
chain's results-cpu/fate-splits.json larry.all rows (1e-9); (d) 331 sources and 290 clones.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone

import numpy as np

from experiments.analyses.checks.ablation_correlations import REC, export_seeds, load_fs, raw
from experiments.analyses.fate_splits_common import record_file, where
from experiments.common import paths

E2 = paths.data("results", "per_cell_fate", "larry", "analysis", "marker_gene_score")   # inputs.npz, results.json
OUT = paths.work("checks")
ROWS = {"round2": "D1-r2-L3", "round0": "L-e"}
LABEL = {"round2": "round 2", "round0": "round 0"}
N_NEU = 4                                   # Gfi1, Mpo, Elane, Ctsg come first in inputs.npz 'genes'
TOL = 1e-9


def marker_score(expr, mean, sd):
    """marker_score of the marker-gene baseline."""
    z = (expr - mean) / sd
    return z[:, :N_NEU].mean(1) - z[:, N_NEU:].mean(1)


def main():
    fail, worst = [], 0.0

    def check(where, a, b, tol):
        nonlocal worst
        d = abs(float(a) - float(b))
        worst = max(worst, d)
        if not d <= tol:
            fail.append(f"{where}: {a} vs {b}")

    fs = load_fs()
    np.seterr(all="ignore")       # numpy with Apple's Accelerate warns spuriously in matmul (as fate_splits.py); outputs checked finite
    raw_npz = (E2 / "inputs.npz").read_bytes()
    e2 = json.loads((E2 / "results.json").read_text())
    if hashlib.sha256(raw_npz).hexdigest() != e2["inputs"]["e2_inputs_sha256"]:
        raise SystemExit("inputs.npz differs from the file the marker-gene baseline scored")
    z = np.load(E2 / "inputs.npz")
    genes = [str(g) for g in z["genes"]]
    if genes != e2["inputs"]["genes"]["neutrophil"] + e2["inputs"]["genes"]["monocyte"]:
        raise SystemExit(f"gene order {genes} is not neutrophil then monocyte")
    s_all = marker_score(z["expr_test_sources"], z["gene_mean_day2_train"], z["gene_sd_day2_train"])

    # (a) the same 939 sources in the same order
    meta = np.array([int(r["metadata_row"]) for r in fs.TRUTH])
    if not (np.array_equal(meta, z["test_source_rows"]) and np.array_equal(fs.CLONE, z["test_source_clone"])):
        fail.append("(a) the baseline's test sources are not the truth table's rows in order")
    share_e2 = z["clone_neu_fraction"][z["test_source_clone"]]
    if not np.array_equal(np.isfinite(share_e2), np.isfinite(fs.NEU_SHARE)):
        fail.append("(a) the sources with a clone Neu share differ")
    else:
        fin_both = np.isfinite(share_e2)
        check("(a) clone Neu share", np.max(np.abs(share_e2[fin_both] - fs.NEU_SHARE[fin_both])), 0.0, 0.0)

    # (b) the baseline's 168 sources with the fate-table resamples
    src, pos, n6 = z["t6_src_index"], z["t6_pos"], int(z["t6_n"])
    W = fs.CF.bootstrap_weights(n6)
    if hashlib.sha256(W.tobytes()).hexdigest() != str(z["t6_weights_sha256"]):
        fail.append("(b) the fate-table resamples differ from the baseline's")
    truth168 = share_e2[src]
    f168 = np.isfinite(truth168)
    sm = s_all[src][f168]
    r168 = float(fs.CF.weighted_pearson(sm, truth168[f168], np.ones(len(sm)))[0])
    b168 = fs.CF.weighted_pearson(sm, truth168[f168], W[:, pos[f168]])
    ref = e2["endpoints"]["day6"]["marker"]["r"]
    check("(b) marker r on 168", r168, ref["estimate"], 1e-12)
    for a, b in zip(np.quantile(b168, [0.025, 0.975]), ref["ci95"]):
        check("(b) marker r interval on 168", a, b, 1e-12)
    if int(f168.sum()) != 168:
        fail.append(f"(b) {int(f168.sum())} sources, not 168")

    # the 331 sources of the LARRY protocol's 'all' set
    cells = np.flatnonzero(np.isfinite(fs.NEU_SHARE))
    _, clone_pos = np.unique(fs.CLONE[cells], return_inverse=True)
    n_cl = int(clone_pos.max()) + 1
    sw = fs.CF.bootstrap_weights(n_cl)[:, clone_pos]
    truth = fs.NEU_SHARE[cells]
    est, boot, seeds = {}, {}, {}
    for key, row in ROWS.items():
        rs, bs = [], []
        seeds[key] = export_seeds(fs, row)
        for s_ in seeds[key]:
            sc = fs.neu_score(raw(fs, row, s_)[cells])
            rs.append(float(fs.CF.weighted_pearson(sc, truth, np.ones(len(sc)))[0]))
            bs.append(fs.CF.weighted_pearson(sc, truth, sw))
        est[key], boot[key] = float(np.mean(rs)), np.mean(bs, 0)
    sc_m = s_all[cells]
    est["marker"] = float(fs.CF.weighted_pearson(sc_m, truth, np.ones(len(sc_m)))[0])
    boot["marker"] = fs.CF.weighted_pearson(sc_m, truth, sw)
    rows = {k: fs.boot_test(est[k], boot[k]) for k in ("marker", *ROWS)}
    diffs = {f"{k}_minus_marker": fs.boot_test(est[k] - est["marker"], boot[k] - boot["marker"]) for k in ROWS}

    # (c) the model rows reproduce fate_splits.json, (d) counts
    fsj = json.loads(record_file(REC, "results-cpu/fate-splits.json").read_text())["larry"]["all"]
    for key in ROWS:
        a, b = rows[key], fsj["rows"][LABEL[key]]
        check(f"(c) {key} r", a["estimate"], b["estimate"], TOL)
        for x, y in zip(a["ci95"], b["ci95"]):
            check(f"(c) {key} interval", x, y, TOL)
    if (len(cells), n_cl) != (331, 290) or (len(cells), n_cl) != (fsj["n_cells"], fsj["n_clones"]):
        fail.append(f"(d) {len(cells)} sources / {n_cl} clones")
    vals = [v for t in list(rows.values()) + list(diffs.values()) for v in (t["estimate"], t["se"], *t["ci95"])]
    if not np.all(np.isfinite(vals)):
        fail.append("a value is not finite")
    out = {"utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "inputs": {"e2_inputs": where(E2 / "inputs.npz"),
                      "e2_inputs_sha256": hashlib.sha256(raw_npz).hexdigest(),
                      "code": "experiments/analyses/fate_splits.py (larry_protocol)",
                      "exports": where(record_file(REC, "exports/weinreb-dist-day6.npz"))},
           "subset": {"name": "all", "n_cells": int(len(cells)), "n_clones": n_cl,
                      "definition": "day-2 test sources with Neu or Mo relatives (the LARRY protocol's all set)"},
           "gate": {"pass": not fail, "max_abs_diff": worst, "failures": fail[:20],
                    "rule": "(a) same sources; (b) the baseline's marker r on 168 reproduced; (c) round 2, round 0 = fate-splits.json; (d) 331 / 290"},
           "seeds": seeds, "rows": rows, "differences": diffs,
           "check_168": {"r": r168, "e2_r": ref["estimate"]}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "marker-r331.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    if fail:
        raise SystemExit("gate failed:\n" + "\n".join(fail[:20]))
    print(f"gate pass (max diff {worst:.1e}); 331 sources, {n_cl} clones")
    for k, t in rows.items():
        print(f"  {k:7s} r {t['estimate']:.4f} [{t['ci95'][0]:.4f}, {t['ci95'][1]:.4f}]")
    for k, t in diffs.items():
        print(f"  {k:20s} {t['estimate']:+.4f} [{t['ci95'][0]:+.4f}, {t['ci95'][1]:+.4f}] p {t['p_one_sided']:.2g}")


if __name__ == "__main__":
    main()
