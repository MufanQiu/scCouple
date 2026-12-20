#!/usr/bin/env python3
"""Per-gene Spearman rho over the truth subset (the 331 day-2 test sources whose clones have Neu or Mo relatives) for
round 2, round 0 and WOT (default), with the clonal truth beside them: the main chain's gene-ranking figure task (t7) run
up to its rho_tr, keeping every tested gene. Read only: writes nothing (JSON to standard output, the log to standard
error).

    python -m experiments.analyses.checks.gene_correlation_extract > genes-rho-truth-subset.json

The main chain's t7.json (record/exports/fig-s2xe/t7.json, written by ``experiments.analyses.main_chain_exports``
stage_fig 't7': the fate figure module's stage_t7 with the main-chain rows patched in) keeps each row's top 50 genes by
|rho| over all 939 test sources, nine named genes, and the ranking correlation of rho_tr with the truth's rho_tr. This
repeats that set-up exactly (the fate pipeline, the main-chain rows patched in, the main chain and its lambda patch, the
partial phase in which t7 ran) and stage_t7's lines up to rho_tr: genes detected in >= 5 % of the 939 sources;
scores = Neu score of each seed's day-6 class fractions, seed mean (round 2 = D1-r2-L3 of the main chain, round 0 = L-e),
WOT's predicted distribution; rho over all 939 and rho_tr over the truth subset (rank_cols, spearman_genes of the figure
computations); stage_t7's own AUROC gate against the score file. The environment is that of the main-chain exports
(CFMAIN_CPU_ROOT, THREADS).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

from experiments.common import paths


def log(msg):
    print(msg, file=sys.stderr, flush=True)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    from experiments.analyses import main_chain_exports as C
    code = paths.repo("experiments", "analyses", "main_chain_exports.py")
    d = C.FD()
    C.patch_rows(d)                                   # FINAL off: the phase t7 ran in (record/stage/score-partial.json)
    fig_path = paths.repo("experiments", "fate", "figure_computations.py")
    from experiments.fate import figure_computations as fg
    fg.D = d

    def no_write(space):
        raise SystemExit("this extraction writes nothing")
    fg.out_dir = no_write
    base_lam, m_new = fg.lam_chain, C.new_chain()

    def lam_chain(name):                              # stage_fig's patch (partial phase)
        if name in ("D1-r1", "D1-r2"):
            return m_new, name
        if name in ("D1-r1-det",):
            raise SystemExit(f"{name} waits for the GPU worker")
        return base_lam(name)
    fg.lam_chain = lam_chain
    with fg.W_of("s2xe").limit_threads(int(os.environ.get("THREADS", "2"))):
        out = t7_rho(fg, d)
    out.update({"runtime_head": d.git_head(d.WORK), "code_sha256": {"main_chain_exports.py": sha(code),
                                                                    "figure_computations.py": sha(fig_path)},
                "host": os.uname().nodename})
    json.dump(out, sys.stdout)


def t7_rho(fg, D):
    """stage_t7 of the fate figure computations (in the shared space) up to rho_tr, unchanged."""
    fp = fg.FP()
    Aa = fp.A()
    W = fg.W_of("s2xe")
    Dm = W.D()
    c_f = Aa.cf()
    read = fg.rows_reader("s2xe")
    ev_path = c_f.OUT / "evalset.npz"
    ev = fg.npz(ev_path)
    src_rows = ev["source_rows"]
    _, xn, genes = W.weinreb_expression()
    genes = np.array(genes)
    X = xn[src_rows].toarray().astype(np.float64)
    det = (X > 0).mean(0) >= 0.05
    Xg, gnames = X[:, det], genes[det]
    scores, per_seed = {}, {}
    for name in ("D1-r2", "L-e"):
        r = read(name)
        if r is None:
            raise SystemExit(f"{name} has no labels")
        S = [Aa.neumo_scores(a["test_t6"]) for _, a in r]
        per_seed[name] = S
        scores[name] = np.mean(S, 0)
    wot = read("WOT")[0][1]
    scores["WOT"] = Aa.neumo_scores(wot["test_t6"])
    per_seed["WOT"] = [scores["WOT"]]
    if any(len(v) != len(src_rows) for v in scores.values()):
        raise SystemExit("predictions are not on the 939 test sources")
    truth = ev["clone_neu_fraction"][ev["source_clone"]]
    fin = np.isfinite(truth)
    c = Dm.weinreb_context("first", 6.0)
    sidx = c["sel"]["src_index"]
    tr = truth[sidx]
    f40 = np.isfinite(tr)
    label = (tr[f40] > 0.5).astype(int)
    rows_sc = D.read_json(D.FATE / "score" / "score.json")["endpoints"]["day6"]["rows"]
    gate = {}
    for name in ("D1-r2", "L-e", "WOT"):
        ref = list(rows_sc[fg.sc().star().get(name, name)]["neu_mo"]["per_seed_auroc"].values())
        ours = [float(c_f.auroc(label, s[sidx][f40])) for s in per_seed[name]]
        gate[name] = {"ours": ours, "reference": ref, "abs_diff": float(np.max(np.abs(np.array(ours) - np.array(ref))))}
    R_all = fp.rank_cols(Xg)
    R_tr = fp.rank_cols(Xg[fin])
    rho = {name: fp.spearman_genes(R_all, s) for name, s in scores.items()}
    rho_tr = {name: fp.spearman_genes(R_tr, s[fin]) for name, s in scores.items()}
    rho_tr["clonal truth"] = fp.spearman_genes(R_tr, truth[fin])
    log(f"{len(src_rows)} test sources, {int(fin.sum())} in the truth subset, {int(det.sum())} genes tested; "
        f"GT-expr max diff {max(v['abs_diff'] for v in gate.values()):.1e}")
    return {"what": "rho (all 939 test sources) and rho_tr (truth subset) of every tested gene, stage_t7 of the main "
                    "chain's figure run up to rho_tr",
            "evalset_sha256": hashlib.sha256(Path(ev_path).read_bytes()).hexdigest(),
            "n_cells": int(len(src_rows)), "n_truth_cells": int(fin.sum()),
            "n_truth_clones": int(len(np.unique(ev["source_clone"][fin]))),
            "n_genes_expression": int(len(genes)), "n_genes_tested": int(det.sum()), "detection_threshold": 0.05,
            "star_map": fg.sc().star(), "seeds": {k: [s for s, _ in read(k)] for k in ("D1-r2", "L-e")},
            "GT_expr": {"auroc": gate, "pass": bool(all(v["abs_diff"] <= 1e-12 for v in gate.values()))},
            "genes": [str(g) for g in gnames],
            "rho_tr": {k: [float(x) for x in v] for k, v in rho_tr.items()},
            "rho_all": {k: [float(x) for x in v] for k, v in rho.items()}}


if __name__ == "__main__":
    main()
