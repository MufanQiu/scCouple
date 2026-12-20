#!/usr/bin/env python3
"""Check of the parameter-matched control (small model; Extended Data Fig. 3c).

    python -m experiments.analyses.checks.small_model_control_check      # writes capctl-check.json into the checks output

From the control's readings (results/readings.json): every reading C1 and C3 (energy distance and MMD^2) is recomputed from
the per-seed scores as the small model minus the other arm by seed number, mean, paired t 95 % interval (df 2) and
one-sided p in the stated direction; the means, the ratios D1, the retained gap D2 and the variance ratios D3 from the
arms' seed means, and compared with the values the readings file stores. The per-seed scores of the arms that also enter
Fig. 5a (the 41.3M from-scratch control, the five snapshot baselines; energy distance, MMD^2, W2, variance ratio) are
compared with values.json's long_horizon block (the same joint tables). The small model's parameter count written by every selection run equals the
count in configs/forecasting/small_model.json. Gate: every number within 1e-9.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
from scipy import stats

from experiments.analyses.fate_splits_common import where
from experiments.common import paths

CAPCTL = paths.data("readings", "extended_data_fig3", "small")
SMALL_MODEL = paths.repo("configs", "forecasting", "small_model.json")     # the small model's parameter count
READINGS = CAPCTL / "results" / "readings.json"
PUBLISHED_STUDY = {"weinreb": "larry"}       # the published file names of the studies' selection records
VALUES = paths.data("figures", "values.json")
OUT = paths.work("checks")
SMALL, CONTROL = "E-S-s2xe-micro", "E-S-s2xe"
FIG5A = {"E-S-s2xe": "scratch", "otcfm": "otcfm", "otmfm": "otmfm", "pisde": "pisde", "prescient": "prescient",
         "wfrmfm_reimplementation": "wfrmfm"}
TOL = 1e-9


def main():
    rd = json.loads(READINGS.read_text())
    lh = json.loads(VALUES.read_text())["long_horizon"]
    n, worst, fail = 0, 0.0, []

    def num(where, a, b):
        nonlocal n, worst
        d = abs(float(a) - float(b))
        n, worst = n + 1, max(worst, d)
        if not d <= TOL:
            fail.append(f"{where}: {a} vs {b}")
    summary = {}
    n_params = json.loads(SMALL_MODEL.read_text())["n_params"]
    lh_block = {"energy": "methods", "mmd": "methods_mmd", "w2": "methods_w2", "variance_ratio": "methods_variance_ratio"}
    for bench, b in rd["benches"].items():
        sel = json.loads((CAPCTL / "selection" / f"{PUBLISHED_STUDY.get(bench, bench)}.json").read_text())
        if sel["runs"][sel["lr"]]["n_params"] != n_params:
            fail.append(f"{bench}: the selected run's n_params differs from {n_params} ({SMALL_MODEL.name})")
        ps, mean = b["per_seed"], b["mean"]
        seeds = sorted(ps[SMALL])
        for arm in ps:
            for m in ("energy", "mmd", "w2", "variance_ratio"):
                num(f"{bench} {arm} mean", np.mean([ps[arm][s][m] for s in seeds]), mean[arm][m])
        for arm, key in FIG5A.items():
            for m, blk in lh_block.items():
                ref = lh[blk][key][bench]["per_seed"]
                for s, x in zip(seeds, ref):
                    num(f"{bench} {arm} {m} = values.json long_horizon", ps[arm][s][m], x)
        for arm, x in b["D3:variance_ratio"].items():
            num(f"{bench} D3 variance ratio", mean[arm]["variance_ratio"], x)
        out = {}
        for key, c in b.items():
            if not key.startswith(("C1:", "C3:")):
                continue
            m = key.split(":")[1]
            other = c["other"]
            d = np.array([ps[SMALL][s][m] - ps[other][s][m] for s in seeds])
            mu, sd = d.mean(), d.std(ddof=1)
            h = stats.t.ppf(0.975, len(d) - 1) * sd / np.sqrt(len(d))
            t = mu / (sd / np.sqrt(len(d)))
            p = stats.t.cdf(t, len(d) - 1) if c["direction"] == "lower" else stats.t.sf(t, len(d) - 1)
            num(f"{bench} {key}", mu, c["mean"])
            for a, bb in zip((mu - h, mu + h), c["ci95"]):
                num(f"{bench} {key} interval", a, bb)
            for a, bb in zip(d, c["per_seed"]):
                num(f"{bench} {key} per seed", a, bb)
            num(f"{bench} {key} p", p, c["p_one_sided"])
            out[key] = {"other": other, "mean": float(mu), "ci95": [float(mu - h), float(mu + h)], "p_one_sided": float(p),
                        "direction": c["direction"]}
        best = b["best_baseline"]["energy"]
        e = {arm: mean[arm]["energy"] for arm in mean}
        out["D1_best_over_small"] = e[best] / e[SMALL]
        out["D1_best_over_control"] = e[best] / e[CONTROL]
        out["D2_retained_gap"] = (e[best] - e[SMALL]) / (e[best] - e[CONTROL])
        for mine, theirs in (("D1_best_over_small", "D1:best_over_micro_energy"), ("D1_best_over_control", "D1:best_over_es_energy"),
                             ("D2_retained_gap", "D2:share_of_gap_kept")):
            num(f"{bench} {theirs}", out[mine], b[theirs])
        out["means"] = {"small": e[SMALL], "control": e[CONTROL], "best_baseline": e[best], "best_baseline_arm": best}
        summary[bench] = out
    res = {"utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "inputs": {"readings": where(READINGS), "readings_utc": rd["utc"]},
           "gate": {"pass": not fail, "failures": fail[:20], "n_checked": n, "max_abs_diff": worst}, "n_params_small": n_params,
           "summary": summary}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "capctl-check.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    if fail:
        raise SystemExit("gate failed:\n" + "\n".join(fail[:20]))
    print(f"gate pass: {n} numbers, max abs diff {worst:.1e}")
    for bench, o in summary.items():
        print(bench, {k: round(v["mean"], 4) for k, v in o.items() if isinstance(v, dict) and "mean" in v and k.startswith("C")},
              "D1", round(o["D1_best_over_small"], 1), "D2", round(o["D2_retained_gap"], 3))


if __name__ == "__main__":
    main()
