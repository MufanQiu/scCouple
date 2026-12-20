#!/usr/bin/env python3
"""Resolution of a constant prediction (the population prior) in the shared space with evaluation cells, for the note of
the fate table.

    python -m experiments.analyses.checks.constant_prediction_floor      # writes resolution-floor.json into the checks output

Resolution is the log-score discrimination term of the decomposition that the fate scorer reports for every row (the
per-cell scorer's decomposition_paired over decompose_seed of ``experiments.fate.clone_fate_calibration``: in-sample
temperature and class-bias recalibration, clone weights, 200 clone resamples with seed 20260925). A constant prediction
has no resolution in principle; the in-sample recalibration still gains on the test clones because their relatives' fate
mix differs from the population prior, so its value is the floor that every row's resolution is read against.

Inputs: the main chains' record (its exports and score.json), read through ``fate_splits_check``, and the clone-fate
calibration module, imported unchanged. decomposition_paired is restated below line for line.
Gate (the script stops if it fails): the resolution of every row that score.json reports and the exports hold is
reproduced, estimate and interval ends, within 1e-6 at days 6 and 4.
"""
from __future__ import annotations

import json

import numpy as np

from experiments.common import paths

# numpy 2.0 with Apple's Accelerate raises spurious floating-point warnings in matmul (see fate_splits.py)
np.seterr(divide="ignore", over="ignore", invalid="ignore")
from experiments.analyses.checks import fate_splits_check as FS  # noqa: E402  (loaded after np.seterr, as originally)
from experiments.fate import clone_fate_calibration as E  # noqa: E402

CF = FS.CF
OUT = paths.work("checks")
GATE_TOL = 1e-6


def decomposition_paired(items, pos, n_clones, q_src, prior_phat, n_boot):
    """The per-cell scorer's decomposition_paired: seed-mean point estimate and the per-resample seed means."""
    w0 = E.clone_weights(pos, n_clones)
    point = [E.decompose_seed(it, q_src, w0, prior_phat) for it in items]
    boot_w = CF.bootstrap_weights(n_clones, n_boot=n_boot, seed=E.SEED)
    boots = []
    for b in range(n_boot):
        mult = boot_w[b][pos]
        wb = w0 * mult
        wb = wb / wb.sum()
        keep = wb > 0
        sub = [{"phat": it["phat"][keep], "p": it["p"][keep]} for it in items]
        boots.append([E.decompose_seed(s, q_src[keep], wb[keep], prior_phat[keep]) for s in sub])
    est = float(np.mean([x["log"]["dsc"] for x in point]))
    values = np.array([np.mean([x["log"]["dsc"] for x in bs]) for bs in boots])
    return est, values


def seeds_of(d, row):
    """Seeds of an export row by its exact score.json name (fate_splits.seeds maps logical names through the star map)."""
    return sorted({k.split("|")[1] for k in FS.Z[d].files if k.startswith(row + "|") and k.endswith("|smoothed")})


def raw_of(d, row, seed):
    """fate_splits.raw for an exact row name: class fractions before smoothing, 64-sample counts recovered exactly."""
    sm = np.asarray(FS.Z[d][f"{row}|{seed}|smoothed"], dtype=np.float64)
    p = np.clip((67.0 * sm - 0.5) / 64.0, 0.0, None)
    counts = FS.K * p
    if np.abs(counts - np.round(counts)).max() < 1e-4:
        p = np.round(counts) / FS.K
    return p


def ci(values):
    return [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))]


def main():
    import subprocess
    from datetime import datetime, timezone
    n_boot = E.N_BOOT_DECOMP
    res = {"utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "inputs": {"record_head": subprocess.run(["git", "-C", str(FS.FATE), "log", "-1", "--format=%h", "--abbrev=8", "--",
                                                     str(FS.REC.relative_to(FS.FATE))], capture_output=True, text=True).stdout.strip(),
                      "score_utc": FS.SCORE.get("utc"), "n_boot": n_boot, "bootstrap_seed": E.SEED},
           "gate": {}, "floor": {}, "rows_minus_floor": {}}
    worst = 0.0
    for d in FS.DAYS:
        c = FS.CTX[d]
        pos, n, q_src = c["pos"], c["n"], c["q"]
        k, pseudo = CF.K, CF.PSEUDO
        prior_hat = np.tile(c["prior"], (len(pos), 1))
        prior_p = (prior_hat * (k + pseudo * prior_hat.shape[1]) - pseudo) / k
        if np.abs(CF.smooth_probs(prior_p, k) - prior_hat).max() > 1e-12:
            raise SystemExit("prior inversion failed")
        prior_phat = E.smooth(prior_p)
        rows = FS.SCORE["endpoints"][f"day{d}"]["rows"]
        names = sorted(r for r, v in rows.items() if "dsc" in v
                       and any(key.startswith(r + "|") and key.endswith("|smoothed") for key in FS.Z[d].files))
        boot = {}
        for r in names:
            items = []
            for s in seeds_of(d, r):
                p = raw_of(d, r, s)[c["idx"]]
                items.append({"phat": E.smooth(p), "p": p})
            est, values = decomposition_paired(items, pos, n, q_src, prior_phat, n_boot)
            ref = rows[r]["dsc"]
            diff = max(abs(est - ref["estimate"]), *(abs(a - b) for a, b in zip(ci(values), ref["ci95"])))
            worst = max(worst, diff)
            res["gate"][f"day{d}|{r}"] = {"estimate": est, "ci95": ci(values), "score_json": ref["estimate"],
                                          "score_json_ci95": ref["ci95"], "max_abs_diff": diff}
            boot[r] = (est, values)
        f_est, f_values = decomposition_paired([{"phat": prior_hat, "p": prior_p}], pos, n, q_src, prior_phat, n_boot)
        res["floor"][f"day{d}"] = {"estimate": f_est, "ci95": ci(f_values), "n_clones": int(n), "n_sources": int(len(pos))}
        res["rows_minus_floor"][f"day{d}"] = {r: {"estimate": e - f_est, "ci95": ci(v - f_values), "above_floor": bool(ci(v - f_values)[0] > 0)}
                                              for r, (e, v) in boot.items()}
    res["gate"] = {"rows": res["gate"], "max_abs_diff": worst, "pass": worst <= GATE_TOL, "tolerance": GATE_TOL}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "resolution-floor.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    if not res["gate"]["pass"]:
        raise SystemExit(f"gate failed: max abs diff {worst:.3e}")
    for d in FS.DAYS:
        fl = res["floor"][f"day{d}"]
        print(f"day {d}: constant prediction resolution {fl['estimate']:.4f} [{fl['ci95'][0]:.4f}, {fl['ci95'][1]:.4f}]")
    print(f"gate pass ({len(res['gate']['rows'])} row-days, max abs diff {worst:.1e}); wrote {OUT / 'resolution-floor.json'}")


if __name__ == "__main__":
    main()
