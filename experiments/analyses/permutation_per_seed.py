#!/usr/bin/env python3
"""Per-seed permutation tests of the per-cell fate rows (Extended Data Fig. 2a).

    python -m experiments.analyses.permutation_per_seed      # writes perm-seeds.json into the fate-split output directory

For every row of the fate table in the fate record's exports and every seed: the calibrated IG, and the IG after the
calibrated predictions are permuted among the scored test sources (mean and 2.5-97.5 % over 1,000 permutations), whose
difference is the assignment value. The scorer stores these only pooled over seeds and the per-seed assignment value;
this script recomputes them per seed with the same definitions and the same permutations (default_rng([20261009, day]),
1,000 permutations of the scored sources).

Inputs and the output directory are those of ``experiments.analyses.fate_splits`` (CFMAIN_RS_REC, CFMAIN_RS_OUT, ...).
Rows are read at the validation-chosen lambda (fate_splits.P). Gate (the script stops if it fails): the pooled version
reproduces score.json's assignment block (IG, permuted mean, permuted 2.5 and 97.5 %, assignment value), and every seed's
assignment value and calibrated IG equal score.json, all within 1e-6.
"""
from __future__ import annotations

import json

import numpy as np

np.seterr(divide="ignore", over="ignore", invalid="ignore")   # spurious Accelerate matmul warnings (see fate_splits.py)
from experiments.analyses import fate_splits as FS  # noqa: E402  (imported after np.seterr, as originally loaded)
CF = FS.CF
N_PERM, PERM_SEED = 1000, 20261009
TABLE1_ROWS = ("OT-CFM", "PRESCIENT", "PI-SDE", "scDiffEq", "L-e", "D1-r1", "D1-r2", "WOT", "CoSpar-SPD", "R11")
TOL = 1e-6


def perm_detail(q, plist, g, per, perms):
    """The per-cell scorer's permutation detail without the per-clone vector: observed IG, permuted IG mean and 2.5-97.5 %,
    assignment value."""
    mx = np.mean([-(q @ np.log(p).T) for p in plist], 0)
    idx = np.arange(len(q))
    s_obs = per(mx[idx, idx])
    s = np.stack([per(mx[idx, k]) for k in perms])
    vals = g.mean() - s.mean(1)
    obs = float(g.mean() - s_obs.mean())
    return {"ig": obs, "ig_permuted_mean": float(vals.mean()),
            "ig_permuted_q025_q975": [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))],
            "assignment_value": float(obs - vals.mean())}


def main():
    import subprocess
    from datetime import datetime, timezone
    res = {"utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "inputs": {"record_head": (subprocess.run(["git", "-C", str(FS.FATE), "log", "-1", "--format=%h", "--abbrev=8", "--",
                                                      str(FS.REC.relative_to(FS.FATE))], capture_output=True, text=True).stdout.strip()
                                      if FS.FATE.resolve() in FS.REC.resolve().parents
                                      else f"(not a checkout) {FS.REC.resolve()}"),     # record root outside the readings checkout
                      "score_utc": FS.SCORE.get("utc"), "n_permutations": N_PERM, "perm_seed": PERM_SEED},
           "rows": {}}
    worst, n_checked = 0.0, 0

    def close(a, b):
        nonlocal worst, n_checked
        worst, n_checked = max(worst, abs(a - b)), n_checked + 1

    for d in FS.DAYS:
        c = FS.CTX[d]
        q, pos, n = c["q"], c["pos"], c["n"]
        prior_hat = np.tile(c["prior"], (len(q), 1))
        g = CF.per_clone(CF.cross_entropy(q, prior_hat), pos, n)

        def per(v):
            return CF.per_clone(v, pos, n)
        rng = np.random.default_rng([PERM_SEED, int(d)])
        perms = [rng.permutation(len(q)) for _ in range(N_PERM)]
        ep = FS.SCORE["endpoints"][f"day{d}"]["rows"]
        out = {}
        for row in TABLE1_ROWS:
            name = FS.P(row)
            if name not in ep:
                continue
            seeds = FS.seeds(d, row)
            plist = {s: FS.calibrated(d, row, s)[c["idx"]] for s in seeds}
            pooled = perm_detail(q, list(plist.values()), g, per, perms)
            ref = ep[name]["assignment"]
            for key in ("ig", "ig_permuted_mean", "assignment_value"):
                close(pooled[key], ref[key])
            for a, b in zip(pooled["ig_permuted_q025_q975"], ref["ig_permuted_q025_q975"]):
                close(a, b)
            per_seed = {}
            for s, p in plist.items():
                r = perm_detail(q, [p], g, per, perms)
                key = "None" if s == "none" else str(s)            # single-run rows: export seed "none", score.json key "None"
                ref_av = ref.get("per_seed", {}).get(key)
                if ref_av is not None:
                    close(r["assignment_value"], ref_av)
                ref_ig = (ep[name].get("per_seed_ig") or {}).get(key)
                if ref_ig is not None:
                    close(r["ig"], ref_ig)
                per_seed[s] = r
            out[row] = {"score_row": name, "pooled": pooled, "seeds": per_seed}
        res["rows"][f"day{d}"] = out
    res["gate"] = {"max_abs_diff": worst, "n_checked": n_checked, "pass": worst <= TOL and n_checked > 0, "tolerance": TOL}
    FS.OUTDIR.mkdir(parents=True, exist_ok=True)
    (FS.OUTDIR / "perm-seeds.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    if not res["gate"]["pass"]:
        raise SystemExit(f"gate failed: {res['gate']}")
    print(f"gate pass ({n_checked} numbers, max abs diff {worst:.1e}); wrote {FS.OUTDIR / 'perm-seeds.json'}")


if __name__ == "__main__":
    main()
