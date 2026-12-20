#!/usr/bin/env python3
"""Independent check of the depth test on the four encoder-corpus encoders (Extended Data Fig. 3a and 3b).

    python -m experiments.analyses.checks.encoder_depth_check [<dir>]   # writes encdepth-check.json (checks output)

The depth test's per-cell files: design_used/{W,C,M}.npz (the design the four encoders were scored on) and
depth/<encoder>/{W,C,M}.{npz,json} (per-cell measurements). By default they are read where the dataset repository
publishes them, beside the depth test's scores (results/encoder_comparison/depth_dilution/: the encoders' folders under
their published names, PUBLISHED_ENCODER); <dir> names a folder in the depth test's own layout instead (``per_cell``).
The depth test scored them into results.json, perdepth.json and four CSVs (published in the same folder). This script
checks the design sha256 against the depth test's plan.json (published there too), scores the per-cell files again
from the plan's definitions and compares every number of results.json and perdepth.json of the four encoders and every
row of panel_a.csv, panel_b.csv, contrasts.csv and perdepth.csv (at their printed four decimals). results.json and
perdepth.json also hold the bridge encoder (BRIDGE), which was measured on another design; its per-cell files are not
published, so its entries are not recomputed (the CSV rows are still compared with the JSON files).

Definitions (plan.json): for each target, replicate r and depth d, the mean of a per-cell value over the scored cells (the
task's cells of that replicate, or the replicate's thinned union for the distances; cells flagged in the used design's
'excluded' never scored); replicate mean per depth; D = mean over the six thinned depths; summaries = mean over the three
targets. Cell bootstrap: multinomial weights over the non-excluded design cells, B = 2,000, default_rng(20261002 + target
index), each resampled cell keeping all its replicates and depths; intervals 2.5-97.5 %; one-sided p = (1 + #draws <= 0) /
(B + 1) for count splitting minus the other encoder; Holm over the three P1 contrasts.
Gate (the script stops if it fails): JSON numbers within 1e-9, CSV numbers within half a unit of their last digit.
"""
from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from experiments.analyses.fate_splits_common import where
from experiments.common import paths
from experiments.common.io import npz

np.seterr(divide="ignore", over="ignore", invalid="ignore")   # spurious Accelerate matmul warnings (see fate_splits.py)
REC = paths.data("results", "encoder_comparison", "depth_dilution")   # scores, plan.json and the per-cell files
PLAN = REC / "plan.json"                                              # the depth test's plan
OUT = paths.work("checks")
TARGETS = ("W", "C", "M")
THINNED = ("3000", "1000", "300", "100", "30", "10")
DEPTHS = ("full",) + THINNED
TASKS = ("annotation", "time", "sample", "clone")
MAIN, OTHERS, BRIDGE = "s2xe", ("s1xe", "s0rxe", "mkxe"), "s2"
ENCODERS = (MAIN,) + OTHERS                  # the bridge encoder's entries of results.json and perdepth.json are skipped
B, SEED = 2000, 20261002
# the encoders' per-cell folders in the dataset repository
PUBLISHED_ENCODER = {"s2xe": "count_splitting", "s1xe": "count_vae", "s0rxe": "input_reconstruction",
                     "mkxe": "mask_reconstruction"}
JSON_TOL = 1e-9


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def per_cell(src, rel):
    """A per-cell file of the depth test by its name in the depth test's layout ('design_used/W.npz',
    'depth/s2xe/W.json', ...): the published file when src is in the dataset repository's layout (it has the folder
    depth/count_splitting/), otherwise <src>/<rel>."""
    src = Path(src)
    if not (src / "depth" / PUBLISHED_ENCODER[MAIN]).is_dir():
        return src / rel
    kind, *rest = rel.split("/")
    if kind == "depth":
        return src / "depth" / PUBLISHED_ENCODER[rest[0]] / rest[1]
    return src / rel


class Target:
    """One target's designs, bootstrap weights and per-cell files."""

    def __init__(self, src, name, index):
        self.used = npz(per_cell(src, f"design_used/{name}.npz"))
        self.n = len(self.used["rows"])
        self.excluded = self.used.get("excluded", np.zeros(0, np.int64))   # C, M: the earlier design file copied unchanged
        self.scored = np.ones(self.n, bool)
        self.scored[self.excluded] = False
        keep = np.flatnonzero(self.scored)
        rng = np.random.default_rng(SEED + index)
        self.W = np.zeros((B, self.n))
        self.W[:, keep] = rng.multinomial(len(keep), np.full(len(keep), 1.0 / len(keep)), size=B)
        self.files = {e: npz(per_cell(src, f"depth/{e}/{name}.npz")) for e in ENCODERS}
        self.meta = {e: json.loads(per_cell(src, f"depth/{e}/{name}.json").read_text()) for e in ENCODERS}
        self.missing = set()

    def has_task(self, task):
        return len(self.used[f"r0_{task}"]) > 0

    def depth_mean(self, enc, key, depth, task=None):
        """Replicate mean at one depth of the mean over scored cells, and its B bootstrap draws."""
        des = self.used
        X = np.zeros((self.n, 5))
        M = np.zeros((self.n, 5))
        for r in range(5):
            k = f"r{r}_{depth}_{key}"
            if k not in self.files[enc]:
                self.missing.add(f"{enc}|{k}")
                continue
            pos = des[f"r{r}_union"]
            if task is not None:
                pos = pos[des[f"r{r}_{task}"]]
            vals = self.files[enc][k].astype(np.float64)
            if len(vals) != len(pos):
                raise SystemExit(f"{enc} {k}: {len(vals)} values for {len(pos)} cells")
            X[pos, r], M[pos, r] = vals, 1.0
        M[~self.scored] = 0.0
        X *= M
        est = X.sum(0) / np.maximum(M.sum(0), 1.0)
        draws = (self.W @ X) / np.maximum(self.W @ M, 1e-12)
        return float(est.mean()), draws.mean(1), float(M.sum(0).mean())


def q95(x):
    return [float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))]


TIE = 1e-12          # a draw this close to 0 is a tie: its sign depends on the order of floating-point sums


def p_above(d):
    return float((1 + np.sum(d <= 0)) / (len(d) + 1))


def p_cell(d, est):
    """One-sided p as the record defines it (count splitting higher), the range that ties allow (draws within TIE of 0
    counted as <= 0 or not), and the one-sided p in the observed direction with ties counted against it (the convention
    of values.json): (1 + #draws <= TIE) / (B + 1) when the estimate is >= 0, (1 + #draws >= -TIE) / (B + 1) otherwise."""
    lo, hi = np.sum(d < -TIE), np.sum(d <= TIE)
    n1 = len(d) + 1
    obs = (1 + hi) / n1 if est >= 0 else (1 + np.sum(d >= -TIE)) / n1
    return {"p_one_sided": p_above(d), "p_range": [float((1 + lo) / n1), float((1 + hi) / n1)], "ties": int(hi - lo),
            "p_observed": float(obs)}


def reading(d):
    lo, hi = q95(d)
    return "above" if lo > 0 else "below" if hi < 0 else "not established"


def holm(ps):
    order, adj, run = np.argsort(ps), [0.0] * len(ps), 0.0
    for k, i in enumerate(order):
        run = max(run, (len(ps) - k) * ps[i])
        adj[i] = min(1.0, run)
    return adj


class Compare:
    def __init__(self):
        self.worst, self.n, self.fail, self.tie_explained = {}, {}, [], []

    def num(self, where, a, b, tol=JSON_TOL):
        d = abs(float(a) - float(b))
        self.worst[where] = max(self.worst.get(where, 0.0), d)
        self.n[where] = self.n.get(where, 0) + 1
        if not d <= tol:
            self.fail.append(f"{where}: {a} vs {b}")

    def cell(self, where, mine, ref, label=""):
        """mine and ref: {'estimate', 'ci95', optional 'p_one_sided', 'reading'}. A p is accepted inside the range that
        ties allow (mine['p_range']); the number of such cases is counted. p_holm is checked in main from the
        reference p values."""
        self.num(where, mine["estimate"], ref["estimate"])
        for a, b in zip(mine["ci95"], ref["ci95"]):
            self.num(where, a, b)
        if "p_one_sided" in ref:
            lo, hi = mine["p_range"]
            inside = lo - JSON_TOL <= ref["p_one_sided"] <= hi + JSON_TOL
            self.num(where + " p", 0.0 if inside else abs(ref["p_one_sided"] - mine["p_one_sided"]), 0.0)
            if inside and abs(ref["p_one_sided"] - mine["p_one_sided"]) > JSON_TOL:
                self.tie_explained.append(f"{label}: p {ref['p_one_sided']:.6f} (record) vs {mine['p_one_sided']:.6f}, "
                                          f"{mine['ties']} tied draw(s)")
        if "reading" in ref and mine["reading"] != ref["reading"]:
            self.fail.append(f"{where} {label}: reading {mine['reading']} vs {ref['reading']}")


def main():
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else REC
    plan = json.loads(PLAN.read_text())
    res = json.loads((REC / "results.json").read_text())
    perdepth = json.loads((REC / "perdepth.json").read_text())
    shas = {}
    for name in TARGETS:
        shas[f"design_used/{name}.npz"] = sha256(per_cell(src, f"design_used/{name}.npz"))
        if shas[f"design_used/{name}.npz"] != plan["overlap"][name]["design_used_sha256"]:
            raise SystemExit(f"design_used/{name}.npz: sha256 differs from plan.json")
        for e in ENCODERS:
            for ext in ("npz", "json"):
                shas[f"depth/{e}/{name}.{ext}"] = sha256(per_cell(src, f"depth/{e}/{name}.{ext}"))
    cmp_ = Compare()
    per = {"D": {}, "neg_loss": {}, "collapse10": {}}            # reading -> target -> encoder -> (estimate, draws)
    acc_depth = {}                                                # (encoder, depth) -> list over targets of (est, draws)
    missing = []
    for ti, name in enumerate(TARGETS):
        t = Target(src, name, ti)
        ref_cells = res["cells"][name]
        cmp_.num("cells", t.n, ref_cells["n_design_cells"])
        cmp_.num("cells", len(t.excluded), ref_cells["n_excluded"])
        cmp_.num("cells", int(t.scored.sum()), ref_cells["n_cells_used"])
        for e in ENCODERS:
            ref_c = res["curves"][name][e]
            acc = {}
            for space in ("raw", "z"):
                for task in TASKS:
                    if not t.has_task(task):
                        if f"{space}_{task}" in ref_c:
                            cmp_.fail.append(f"{name} {e}: results.json has {space}_{task}, the design has no such task")
                        continue
                    for d in DEPTHS:
                        est, draws, ncell = t.depth_mean(e, f"{space}_{task}", d, task=task)
                        ref = ref_c[f"{space}_{task}"][d]
                        cmp_.cell("curves", {"estimate": est, "ci95": q95(draws)}, ref)
                        cmp_.num("curves", ncell, ref["n_cells_per_replicate"])
                        if space == "raw" and task == "annotation":
                            acc[d] = (est, draws)
                            acc_depth.setdefault((e, d), []).append((est, draws))
            dist = {}
            for key in ("bias_rel", "bias", "disp_rel"):
                for d in DEPTHS:
                    est, draws, ncell = t.depth_mean(e, key, d)
                    cmp_.cell("curves", {"estimate": est, "ci95": q95(draws)}, ref_c[key][d])
                    cmp_.num("curves", ncell, ref_c[key][d]["n_cells_per_replicate"])
                    dist[(key, d)] = (est, draws)
            meta = t.meta[e]
            cmp_.num("curves", meta["bias_code_norm"], ref_c["empty_cell_code_norm"])
            for d in DEPTHS:
                cmp_.num("curves", np.mean([meta["summary"][f"r{r}_{d}"]["mean_total"] for r in range(5)]),
                         ref_c["mean_total_per_depth"][d])
            D = float(np.mean([acc[d][0] for d in THINNED]))
            Dd = np.mean([acc[d][1] for d in THINNED], 0)
            full, fulld = acc["full"]
            c10, c10d = dist[("bias_rel", "10")]
            per["D"].setdefault(name, {})[e] = (D, Dd)
            per["neg_loss"].setdefault(name, {})[e] = (D - full, Dd - fulld)
            per["collapse10"].setdefault(name, {})[e] = (c10, c10d)
            ref_t = res["per_target"][name][e]
            cmp_.cell("per_target", {"estimate": D, "ci95": q95(Dd)}, ref_t["D"])
            cmp_.cell("per_target", {"estimate": full, "ci95": q95(fulld)}, ref_t["full_depth_accuracy"])
            cmp_.cell("per_target", {"estimate": full - D, "ci95": q95(fulld - Dd)}, ref_t["loss_full_minus_D"])
            cmp_.cell("per_target", {"estimate": c10, "ci95": q95(c10d)}, ref_t["collapse10"])
        missing += sorted(t.missing)
        del t
    mine = {"summary": {}, "contrasts": {}}
    for rd, by_t in per.items():
        mean = {e: (float(np.mean([by_t[n][e][0] for n in TARGETS])), np.mean([by_t[n][e][1] for n in TARGETS], 0))
                for e in ENCODERS}
        mine["summary"][rd] = {e: {"estimate": v[0], "ci95": q95(v[1])} for e, v in mean.items()}
        for e in ENCODERS:
            cmp_.cell("summary", mine["summary"][rd][e], res["summary"][rd][e])
        rows = {}
        for o in OTHERS:
            for scope in TARGETS + ("mean",):
                a, b = (mean[MAIN], mean[o]) if scope == "mean" else (by_t[scope][MAIN], by_t[scope][o])
                d = a[1] - b[1]
                rows[f"{MAIN} - {o} | {scope}"] = {"estimate": a[0] - b[0], "ci95": q95(d), **p_cell(d, a[0] - b[0]),
                                                   "reading": reading(d)}
        for o, h in zip(OTHERS, holm([rows[f"{MAIN} - {o} | mean"]["p_one_sided"] for o in OTHERS])):
            rows[f"{MAIN} - {o} | mean"]["p_holm"] = h
        mine["contrasts"][rd] = rows
        if set(rows) != {k for k in res["contrasts"][rd] if not k.startswith(f"{MAIN} - {BRIDGE} |")}:
            cmp_.fail.append(f"contrasts {rd}: keys differ")
        for k, v in rows.items():
            cmp_.cell("contrasts", v, res["contrasts"][rd][k], label=f"{rd} {k}")
        ref_rows = res["contrasts"][rd]                            # Holm step from the record's own p values
        for o, h in zip(OTHERS, holm([ref_rows[f"{MAIN} - {o} | mean"]["p_one_sided"] for o in OTHERS])):
            cmp_.num("contrasts holm", h, ref_rows[f"{MAIN} - {o} | mean"]["p_holm"])
    p1 = [mine["contrasts"]["D"][f"{MAIN} - {o} | mean"]["reading"] for o in ("s0rxe", "mkxe")]
    holds = "holds" if all(r == "above" for r in p1) else "does not hold" if "below" in p1 else "not established"
    if holds != res["claim_check"]["holds"]:
        cmp_.fail.append(f"claim check {holds} vs {res['claim_check']['holds']}")
    # post hoc per-depth accuracy and contrasts (perdepth.json)
    mine["perdepth"] = {}
    for d in DEPTHS:
        m = {e: (float(np.mean([x[0] for x in acc_depth[(e, d)]])), np.mean([x[1] for x in acc_depth[(e, d)]], 0))
             for e in ENCODERS}
        for e in ENCODERS:
            cmp_.cell("perdepth", {"estimate": m[e][0], "ci95": q95(m[e][1])}, perdepth["accuracy"][d][e])
        for o in OTHERS:
            diff = m[MAIN][1] - m[o][1]
            v = {"estimate": m[MAIN][0] - m[o][0], "ci95": q95(diff), **p_cell(diff, m[MAIN][0] - m[o][0]), "reading": reading(diff)}
            cmp_.cell("perdepth", v, perdepth["contrasts"][f"{MAIN} - {o} | {d}"], label=f"perdepth {MAIN} - {o} | {d}")
            mine["perdepth"][f"{MAIN} - {o} | {d}"] = v
    # CSV rows against results.json / perdepth.json at their printed precision
    half = {4: 0.5e-4 + 1e-12, 1: 0.05 + 1e-9, 0: 0.5 + 1e-9}
    with open(REC / "panel_a.csv", newline="") as fh:
        for row in csv.DictReader(fh):
            c = res["curves"][row["target"]][row["encoder"]]
            v = c[f"{row['space']}_{row['task']}"][row["depth"]]
            for col, x, p in (("accuracy", v["estimate"], 4), ("ci_lo", v["ci95"][0], 4), ("ci_hi", v["ci95"][1], 4),
                              ("mean_umi", c["mean_total_per_depth"][row["depth"]], 1),
                              ("cells_per_replicate", v["n_cells_per_replicate"], 0)):
                cmp_.num("panel-a.csv", float(row[col]), x, half[p])
    with open(REC / "panel_b.csv", newline="") as fh:
        for row in csv.DictReader(fh):
            c = res["curves"][row["target"]][row["encoder"]]
            for cols, key in ((("rel_dist_empty", "rel_lo", "rel_hi"), "bias_rel"), (("dist_empty", "dist_lo", "dist_hi"), "bias"),
                              (("displacement_rel", "disp_lo", "disp_hi"), "disp_rel")):
                v = c[key][row["depth"]]
                for col, x in zip(cols, (v["estimate"], *v["ci95"])):
                    cmp_.num("panel-b.csv", float(row[col]), x, half[4])
            cmp_.num("panel-b.csv", float(row["empty_code_norm"]), c["empty_cell_code_norm"], half[4])
    with open(REC / "contrasts.csv", newline="") as fh:
        for row in csv.DictReader(fh):
            v = res["contrasts"][row["reading"]][f"{row['contrast']} | {row['scope']}"]
            for col, x in (("difference", v["estimate"]), ("ci_lo", v["ci95"][0]), ("ci_hi", v["ci95"][1]),
                           ("p_one_sided", v["p_one_sided"])) + ((("p_holm", v["p_holm"]),) if row["p_holm"] else ()):
                cmp_.num("contrasts.csv", float(row[col]), x, half[4])
            if row["reading_"] != v["reading"]:
                cmp_.fail.append(f"contrasts.csv {row['contrast']} {row['scope']}: reading")
    with open(REC / "perdepth.csv", newline="") as fh:
        for row in csv.DictReader(fh):
            v = perdepth["contrasts"][f"{row['contrast']} | {row['depth']}"]
            for col, x in (("difference", v["estimate"]), ("ci_lo", v["ci95"][0]), ("ci_hi", v["ci95"][1]),
                           ("p_one_sided", v["p_one_sided"])):
                cmp_.num("perdepth.csv", float(row[col]), x, half[4])
    head = subprocess.run(["git", "-C", str(REC), "log", "-1", "--format=%h", "--abbrev=8", "--", "."],
                          capture_output=True, text=True).stdout.strip()
    out = {"utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "inputs": {"record": where(REC), "record_head": head,
                      "results_utc": res["utc"], "perdepth_utc": perdepth["utc"],
                      "plan_sha256": sha256(PLAN), "plan_bound_utc": res["plan_binding"]["utc"],
                      "copied_files_sha256": shas,
                      "cluster_dir": "encoder_depth (design files and per-cell depth files)"},
           "gate": {"pass": not cmp_.fail, "failures": cmp_.fail[:20], "n_checked": cmp_.n, "max_abs_diff": cmp_.worst,
                    "json_tolerance": JSON_TOL, "csv_tolerance": "half a unit of the printed last digit",
                    "p_differences_explained_by_tied_draws": cmp_.tie_explained,
                    "tie": f"a bootstrap difference within {TIE:g} of 0; its sign depends on the order of floating-point sums"},
           "missing_keys": missing, "claim_check": holds, "recomputed": mine}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "encdepth-check.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    if cmp_.fail:
        raise SystemExit("gate failed:\n" + "\n".join(cmp_.fail[:20]))
    print(f"gate pass: {sum(cmp_.n.values())} numbers ({', '.join(f'{k} {v}' for k, v in cmp_.n.items())}); "
          f"max abs diff in JSON {max(v for k, v in cmp_.worst.items() if not k.endswith('.csv')):.1e}; "
          f"missing keys {len(missing)}; p values off by tied draws only: {len(cmp_.tie_explained)}; claim check: {holds}")
    for x in cmp_.tie_explained:
        print("  " + x)


if __name__ == "__main__":
    main()
