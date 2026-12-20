#!/usr/bin/env python3
"""Check of the six further time-course datasets (Watermelon, NOTCH1 wild type and knockout, EMT, RENGE, MOSTA; one test
read per dataset; Fig. 2b, Supplementary Table 3).

    python -m experiments.analyses.checks.further_time_courses_check      # writes suppds-check.json into the checks output

The published check inputs further_time_courses_<dataset>.json are copies of the joint scoring tables of the further
time courses (joint/tables/<dataset>.json; sha256 checked below); the dataset repository keeps the same tables in
results/forecasting/further_time_courses/tables/, and each copy must equal its file there. For each dataset: every row's
mean and s.d. come from its three per-seed long-horizon scores, and each mean is the average over target times of the
per-target seed means; the best baseline is the lowest three-seed mean among the five own-loss baselines per metric;
every reading is the first row minus the second by seed number, mean, paired t 95 % interval (df 2) and the one-sided p
for 'first lower'; a row the file lists as missing has no scores and no readings. Gate: every recomputed number within
1e-9.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone

import numpy as np
from scipy import stats

from experiments.analyses.fate_splits_common import where
from experiments.common import paths

INPUTS = paths.data("readings", "fig2", "checks", "cpu", "inputs")
# dataset -> the name of its files in the dataset repository
PUBLISHED = {"watermelon": "watermelon", "notch1wt": "notch1_wild_type", "notch1ko": "notch1_knockout", "emt": "emt",
             "renge": "renge", "mosta": "mosta"}
CLUSTER = "further_time_courses/joint/tables/{}.json"     # where the joint scoring step wrote each table (a label)
# dataset -> sha256 of the joint table when it was copied (one test read each)
SETS = {"watermelon": "648dbc01796ec88af0c0bac80a5f2cd334f451f2a72011e679db6d32e114591f",
        "notch1wt": "91b429e69f8e73872c112ed4b825db2a3f75197dea03cd56deb35213476be48d",
        "notch1ko": "258b1c2936b5f2da86424cf40e3e6b56376484d5078021de407e6b6e4f9eab5c",
        "emt": "94746c4af8843458d787015fb86612b5342da592dd9be704d3480415f7d44ebe",
        "renge": "dc382580a8529462762e87e5262837282b3d78248d1edbfea20ae3c4b9e03be7",
        "mosta": "c769961ea0a9db6ce0c0736e7c0cda74667473c2eb8759647a24eee6f06f1ef9"}
# the dataset repository keeps the same tables; each copy must equal its file there byte for byte
RECORD = paths.data("results", "forecasting", "further_time_courses", "tables")
# sha256 of the published copies of the same tables. They differ from the tables above in the path field "joint", which
# names the table's published file instead of the absolute path it was computed at, and in the rows of an analysis the
# paper does not show, which the release leaves out; every other number is the same. Either digest identifies the table.
SETS_PUBLISHED = {"watermelon": "48fcc5e7b9150cc6ceb80aaf8db22e4d757d8b18840492e5cb44573261296be6",
                  "notch1wt": "c69c0f50f888aa4775f804fcc978c642af4210933074a29f7116105b4b9cd026",
                  "notch1ko": "45b62dadf5ec71473bba752a58a1a6da2eb8975abc9d56541b2b10bad19572b4",
                  "emt": "0a316af6da13f42396bc60956c76b4927bcfb397d68ee79be797d691c96edd1a",
                  "renge": "a2933d6f693a9e73ad006ec557715a749c5da5f9f26f12d3d7f75e9ffc2be6a3",
                  "mosta": "664f0c5441a78acb699c498b92ab5a81d01e84201e462df74942369699fe0729"}
OUT = paths.work("checks")
BASELINES = ("otcfm", "otmfm", "pisde", "prescient", "wfrmfm_reimplementation")
TOL = 1e-9


def check(name, sha, fail, counter):
    raw = (INPUTS / f"further_time_courses_{PUBLISHED[name]}.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() not in (sha, SETS_PUBLISHED[name]):
        fail.append(f"{name}: the copy differs from the joint table it was copied from")
    rec = RECORD / f"{PUBLISHED[name]}.json"
    if not rec.exists() or rec.read_bytes() != raw:
        fail.append(f"{name}: the copy differs from the record's results/{name}.json")
    d = json.loads(raw)

    def num(where, a, b):
        diff = abs(float(a) - float(b))
        counter["n"] += 1
        counter["worst"] = max(counter["worst"], diff)
        if not diff <= TOL:
            fail.append(f"{name} {where}: {a} vs {b}")
    sm, pt = d["summary"], d["per_target"]
    for row in d.get("missing", {}):
        if row in sm:
            fail.append(f"{name}: {row} is listed as missing but has scores")
    for row, x in sm.items():
        for m in ("energy", "mmd", "w2", "variance_ratio"):
            ps = x[m]["per_seed"]
            num(f"{row} {m} mean", np.mean(ps), x[m]["mean"])
            num(f"{row} {m} sd", np.std(ps, ddof=1), x[m]["sd"])
        for m in ("energy", "mmd"):
            num(f"{row} {m} = average over target times", np.mean([pt[row][t][m] for t in pt[row]]), x[m]["mean"])
    readings = {}
    for m in ("energy", "mmd"):
        # a rescue row replaces its main row and stays outside the best-baseline pool (the design of the further time courses)
        best = min((x for x in BASELINES if x in sm), key=lambda x: sm[x][m]["mean"])
        if best != d["readings"][m]["best_baseline"]:
            fail.append(f"{name} {m}: best baseline {best} vs {d['readings'][m]['best_baseline']}")
        for cname, c in d["readings"][m]["contrasts"].items():
            diff = np.array(sm[c["first"]][m]["per_seed"]) - np.array(sm[c["second"]][m]["per_seed"])
            mu, sd = diff.mean(), diff.std(ddof=1)
            h = stats.t.ppf(0.975, 2) * sd / np.sqrt(3)
            p_lower = stats.t.cdf(mu / (sd / np.sqrt(3)), 2)
            num(f"{m} {cname}", mu, c["mean"])
            for a, b in zip((mu - h, mu + h), c["ci95"]):
                num(f"{m} {cname} interval", a, b)
            for a, b in zip(diff, c["per_seed"]):
                num(f"{m} {cname} per seed", a, b)
            num(f"{m} {cname} p", p_lower, c["p_one_sided_first_lower"])
            readings[f"{m}|{cname}"] = {"difference": float(mu), "ci95": [float(mu - h), float(mu + h)],
                                        "p_one_sided_observed": float(p_lower if mu < 0 else 1 - p_lower),
                                        "excludes_0": bool(mu - h > 0 or mu + h < 0)}
    e = {r: sm[r]["energy"] for r in sm}
    best = d["readings"]["energy"]["best_baseline"]
    res = {"prescient_row": d.get("prescient_row"), "cluster": CLUSTER.format(name), "record": where(rec),
           "sha256": sha, "read_utc": d["utc"], "title": d["title"],
           "selection": d.get("selection"), "missing": d.get("missing"),
           "rows_energy": {r: {"mean": v["mean"], "sd": v["sd"]} for r, v in e.items()},
           "best_baseline": best, "best_baseline_over_chreode": e[best]["mean"] / e["PT-SL-s2xe+"]["mean"],
           "readings": readings}
    return res


def main():
    fail, counter, out = [], {"n": 0, "worst": 0.0}, {}
    for name, sha in SETS.items():
        out[name] = check(name, sha, fail, counter)
    res = {"utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "gate": {"pass": not fail, "failures": fail[:20], "n_checked": counter["n"], "max_abs_diff": counter["worst"]},
           "datasets": out}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "suppds-check.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    if fail:
        raise SystemExit("gate failed:\n" + "\n".join(fail[:20]))
    print(f"gate pass: {counter['n']} numbers, max abs diff {counter['worst']:.1e}; "
          + "; ".join(f"{k}: best baseline / the model {v['best_baseline_over_chreode']:.1f}" for k, v in out.items()))


if __name__ == "__main__":
    main()
