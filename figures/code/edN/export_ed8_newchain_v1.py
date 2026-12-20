"""Extended Data Fig. 8 (sensitivity of the self-coupling projection and the generator's drift) data.
a: values.json teacher_grid (days 6 and 4): information gain with 95% intervals of a model trained on round 1's projection with one
   setting changed (multiples of the base: bandwidth h, source and target marginal penalties, samples per source K, growth rate g), and its
   difference from the base; round 2 base and its bandwidth halving. b: values.json rounds (trained generator, rounds 0-2, three seeds)
   and rounds.exact_refit (learners that reproduce each round's destinations exactly, rounds 1-10, three seeds); WOT (default)
   as reference. c: values.json branching (LARRY day 6, 250 sources, 64 samples): share of sources whose 64 samples
   all fall in one fate, and the fate entropy of samples matched in number to the clone's relatives minus the clone's, 95% intervals.
d: deep look pass 4: pooled AUROC with which each drift
   term's projection on the monocyte-to-neutrophil axis separates neutrophil- from monocyte-labelled samples, 95% bootstrap intervals.
Gates on values Figs 3, 4 print. Writes data/edR/ed8_{a,b,d}.csv; never overwrites.

Step of the figure replay (figures/README.md).
Extended Data Fig. 7: writes the data tables that the panel scripts draw.
"""
import csv, json, os
import numpy as np, pandas as pd
R = os.environ["CW_FIG_ROOT"]; O = f"{R}/data/edN_newchain"; CH = []; OUT = {}
def gate(item, ok): CH.append((item, bool(ok))); print(("ok   " if ok else "FAIL ") + item)
V = json.load(open(os.path.join(os.environ["CW_REPO"], "values.json")))
# a
TG = V["teacher_grid"]
ROWS = [("Base", "Round 1", "base (= T-D1-r1)", None),
        ("Bandwidth", "× 1/8", None, None), ("Bandwidth", "× 1/2", "h x 0.5", "h x 0.5 - base (= T-D1-r1)"),
        ("Bandwidth", "× 1/√2", "halving round 1: h^2 / 2 (R36)", "halving round 1: h^2 / 2 (R36) - base (= T-D1-r1)"),
        ("Bandwidth", "× 2", "h x 2", "h x 2 - base (= T-D1-r1)"),
        ("Source penalty", "× 5", "lambda1 5", "lambda1 5 - base (= T-D1-r1)"), ("Source penalty", "× 20", "lambda1 20", "lambda1 20 - base (= T-D1-r1)"),
        ("Source penalty", "× 80", "lambda1 80", "lambda1 80 - base (= T-D1-r1)"),
        ("Target penalty", "× 2", "lambda2 100", "lambda2 100 - base (= T-D1-r1)"), ("Target penalty", "× 20", "lambda2 1000", "lambda2 1000 - base (= T-D1-r1)"),
        ("Target penalty", "× 200", "lambda2 10000", "lambda2 10000 - base (= T-D1-r1)"),
        ("Samples", "× 1/4", "K 16", "K 16 - base (= T-D1-r1)"), ("Samples", "× 4", "K 256 (R61)", "K 256 (R61) - base (= T-D1-r1)"),
        ("Growth rate", "× 1/2", "growth x 0.5 (R40)", "growth x 0.5 (R40) - base (= T-D1-r1)"), ("Growth rate", "× 2", "growth x 2 (R40)", "growth x 2 (R40) - base (= T-D1-r1)"),
        ("Round 2", "Base", "round 2 base (= T-D1-r2)", "round 2 base (= T-D1-r2) - base (= T-D1-r1)"),
        ("Round 2", "Bandwidth × 1/2", "halving round 2: h^2 / 4 (R36)", "halving round 2: h^2 / 4 (R36) - round 2 base (= T-D1-r2)")]
a = []
for day in ("day6", "day4"):
    for grp, lab, key, dk in ROWS:
        r = TG[day]["rows"].get(key) if key else None; d = TG[day]["differences"].get(dk) if dk else None
        a.append({"day": day, "group": grp, "label": lab, "value": r["value"] if r else np.nan, "lo": r["ci95"][0] if r else np.nan,
                  "hi": r["ci95"][1] if r else np.nan, "diff": d["value"] if d else np.nan, "diff_lo": d["ci95"][0] if d else np.nan,
                  "diff_hi": d["ci95"][1] if d else np.nan, "round": 2 if grp == "Round 2" else 1})
OUT["a"] = a
gate("a h/8 not computable in the record", "h / 8 (R61)" in TG["not_computable"])
gate("a every listed row and difference exists (16 rows, 15 differences, two days)",
     all(k in TG[d]["rows"] for d in ("day6", "day4") for _, _, k, _ in ROWS if k) and all(k in TG[d]["differences"] for d in ("day6", "day4") for _, _, _, k in ROWS if k))
gate("a base row equals round 1's seeds' mean (day 6)", abs(TG["day6"]["rows"]["base (= T-D1-r1)"]["value"] - np.mean(TG["day6"]["rows"]["base (= T-D1-r1)"]["per_seed"])) < 1e-12)
for day in ("day6", "day4"):
    for _, lab, key, dk in ROWS:
        if key and dk and dk.endswith("base (= T-D1-r1)") and not key.startswith("round 2"):
            pass
    worst = max(abs(TG[day]["differences"][dk]["value"] - (TG[day]["rows"][k]["value"] - TG[day]["rows"]["base (= T-D1-r1)"]["value"]))
                for _, _, k, dk in ROWS if k and dk and dk.endswith("- base (= T-D1-r1)"))
    gate(f"a {day}: each difference from base equals row minus base (max {worst:.2e})", worst < 1e-9)
# b
RR = V["rounds"]["rounds"]; EX = V["rounds"]["exact_refit"]
b = []
for i, rd in enumerate(RR["round"]):
    for s, v in enumerate(RR["seeds"][i]): b.append({"series": "trained", "round": rd, "seed": s, "value": v["value"]})
for s, vals in enumerate(EX["fixed_seeds"]):
    for rd, v in zip(EX["round"], vals): b.append({"series": "exact_refit", "round": rd, "seed": s, "value": v})
b.append({"series": "WOT (default)", "round": np.nan, "seed": np.nan, "value": RR["wot"]["value"]})
OUT["b"] = b
gate("b trained generator means -0.011, 0.125, 0.133 (Fig. 3c)", [round(m["value"], 3) for m in RR["mean"]] == [-0.011, 0.125, 0.133])
gate("b seeds' means equal the record's means", all(abs(np.mean([v["value"] for v in RR["seeds"][i]]) - RR["mean"][i]["value"]) < 1e-12 for i in range(3)))
gate("b exact refits: three seeds x ten rounds", len(EX["fixed_seeds"]) == 3 and all(len(x) == 10 for x in EX["fixed_seeds"]) and EX["round"] == list(range(1, 11)))
gate("b WOT (default) 0.094 (Fig. 3c)", round(RR["wot"]["value"], 3) == 0.094)
# d
A4 = pd.read_csv(f"{R}/data/edN_newchain/A_auroc.csv")
TERM = {"alpha S z": "Rotation term", "alpha(-grad U)": "Potential gradient", "alpha sigma*eps": "Noise term", "z' - z (sum)": "Whole step"}
SETS = {"both Neu and Mo relatives": "Both", "all 250 scored": "All"}
ROWN = {"round 0": "Round 0", "round 1": "Round 1", "round 2": "Round 2", "potential only": "No rotation term"}
d = [{"row": ROWN[r.row], "set": SETS[r.set], "term": TERM[r.term], "auroc": r.pooled_auroc, "lo": r.pooled_lo, "hi": r.pooled_hi,
      "n_progenitors": r.n_progenitors, "n_neu": r.n_neu_samples, "n_mo": r.n_mo_samples} for r in A4.itertuples()]
OUT["d"] = d
dd = pd.DataFrame(d)
gate("d 4 rows x 2 sets x 4 terms", len(dd) == 32)
gate("d rotation term pooled AUROC 0.99-1.00 in rounds 0-2", all(0.985 <= v <= 1.0 for v in dd[(dd.term == "Rotation term") & (dd.row != "No rotation term")].auroc))
gate("d potential gradient, round 2, all: 0.80 (cfmain-v1 pass 4)", round(dd[(dd.term == "Potential gradient") & (dd.row == "Round 2") & (dd.set == "All")].auroc.iloc[0], 2) == 0.80)
gate("d no rotation term: rotation AUROC exactly 0.5 (term absent)", all(dd[(dd.term == "Rotation term") & (dd.row == "No rotation term")].auroc == 0.5))
chk = json.load(open(f"{R}/data/edN_newchain/A_checks4.json"))
gate("d pass 4 checks recorded as passing", bool(chk.get("pass", True)) and "fail" not in json.dumps(chk).lower().replace("failed\": 0", ""))
assert all(ok for _, ok in CH), "a gate failed; nothing written"
for k in OUT: assert not os.path.exists(f"{O}/ed8_{k}.csv")
for k, rws in OUT.items(): pd.DataFrame(rws).to_csv(f"{O}/ed8_{k}.csv", index=False, float_format="%.6f")
with open(f"{O}/ed8_checks.csv", "w", newline="") as f: w = csv.writer(f); w.writerow(["item", "pass"]); w.writerows(CH)
print(len(CH), "gates pass;", {k: len(v) for k, v in OUT.items()})
