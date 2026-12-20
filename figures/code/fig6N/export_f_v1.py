"""Step of the figure replay (figures/README.md).
Fig. 6: writes the data tables that the panel scripts draw.
"""
import csv
import json
import os

import numpy as np

R = os.environ["CW_FIG_ROOT"]; OUT = f"{R}/data/fig6N_newchain"
V = json.load(open(os.path.join(os.environ["CW_REPO"], "values.json")))
S = json.load(open(os.path.join(os.environ["CW_REPO"], "results/readings/fig6/perturbation/results/score_p2_nc.json")))
FILES = ["perturb_f.csv", "perturb_f_null.csv", "perturb_f_checks.csv"]
for f in FILES:
    assert not os.path.exists(f"{OUT}/{f}"), f"{OUT}/{f} exists; never overwrite"
GATES = []


def gate(item, got, want, tol=None):
    ok = (abs(got - want) <= tol) if tol is not None else (got == want)
    GATES.append((item, got, want, ok)); print(("ok   " if ok else "FAIL ") + f"{item}: {got} (want {want})")
    return ok


P = V["perturbation"]; PR = P["protocols"]["p2"]
BLOCKS = [("TF", [("Gfi1", 1), ("Cebpe", 1), ("Klf4", -1), ("Spi1", -1), ("Irf8", -1), ("Mafb", -1), ("Egr2", -1)]),
          ("PRES", [("Lmo4", 1), ("Dach1", 1), ("Mxd1", 1)]),
          ("marker", [("Mpo", 1), ("Elane", 1), ("Ctsg", 1), ("Csf1r", -1), ("Ly86", -1)])]
GENES = [(g, b, s) for b, gs in BLOCKS for g, s in gs]
TF10 = list(P["gene_groups"]["TF"]); MK7 = list(P["gene_groups"]["marker"])
gate("main dose of the gradient protocol is up1", P["main_dose"]["p2"], "up1")
gate("chain of the gradient protocol = record", (PR["chain"]["name"], S["chain"]["name"]), ("cyclefit-L1", "cyclefit-L1"))
gate("939 progenitors, seeds 0-2, 2,000 resamples", (PR["n_progenitors"], PR["seeds"], PR["bootstrap"]["n"]), (939, [0, 1, 2], 2000))
gate("15 genes drawn", len(GENES), 15)
gate("the ten transcription factors (gene_groups.TF) all drawn, in blocks 1 and 2", sorted(g for g, b, _ in GENES if b in ("TF", "PRES")), sorted(TF10))
gate("the marker-score genes (gene_groups.marker) all drawn (Gfi1, Irf8 in block 1)", all(any(g == x for x, _, _ in GENES) for g in MK7), True)
gate("block 3 = marker-score genes that are not transcription factors", [g for g, b, _ in GENES if b == "marker"], [g for g in MK7 if g not in TF10])
MB = V["marker_baseline"]["genes"]
gate("marker-score genes raised: +1 neutrophil side, -1 monocyte side (marker_baseline.genes)",
     [s for g, _, s in GENES if g in MK7], [1 if g in MB["neutrophil"] else -1 for g, _, _ in GENES if g in MK7])
rows = []; NQ = {}
for d in ("up1", "down1"):
    nb = PR["null"][d]["round2"]["neu"]; sb = S["null"][d]["round2"]["neu"]; e = np.array(list(nb["effects"].values()), dtype=float)
    q = nb["quantiles_5_25_50_75_95"]; NQ[d] = q
    gate(f"{d} null: 192 random genes", (nb["n"], len(e)), (192, 192))
    gate(f"{d} null quantiles from the 192 effects (largest difference)", float(np.max(np.abs(np.quantile(e, [0.05, 0.25, 0.5, 0.75, 0.95]) - np.array(q)))), 0.0, tol=1e-6)
    gate(f"{d} null = record", [nb[x] for x in ("n", "quantiles_5_25_50_75_95", "mean", "sd")], [sb[x] for x in ("n", "quantiles_5_25_50_75_95", "mean", "sd")])
for i, (g, b, s) in enumerate(GENES):
    for d in ("up1", "down1"):
        e = PR["genes"][g][d]["round2"]; ef = e["effect"]; se_ = S["genes"][g][d]["round2"]
        want = s if d == "up1" else -s
        gate(f"{g} {d}: neutrophil readout, expected sign", (e["readout"], e["expected_sign"]), ("neu", want))
        gate(f"{g} {d}: agree = effect on the expected side", e["agree"], bool(np.sign(ef["value"]) == want))
        gate(f"{g} {d}: interval around the effect", ef["ci95"][0] <= ef["value"] <= ef["ci95"][1], True)
        gate(f"{g} {d}: effect, interval, agree = record", [ef["value"], *ef["ci95"], e["agree"]],
             [se_["effect"]["value"], *se_["effect"]["ci95"], se_["agree"]])
        rows.append((i + 1, g, b, "TRUE" if g in TF10 else "FALSE", "TRUE" if g in MK7 else "FALSE", d, want, ef["value"], ef["ci95"][0],
                     ef["ci95"][1], "TRUE" if e["agree"] else "FALSE", e["null_quantile_signed"], NQ[d][0], NQ[d][4]))
# ---- counts in the expected direction (raised), against values.json summary ------------------------------------------------------------
for d in ("up1", "down1"):
    agree = {g: PR["genes"][g][d]["round2"]["agree"] for g, _, _ in GENES}
    tf_ok = [g for g in TF10 if agree[g]]; mk_ok = [g for g in MK7 if agree[g]]
    st, sm = PR["summary"][d]["TF"]["round2"], PR["summary"][d]["marker"]["round2"]
    gate(f"{d}: transcription factors in the expected direction (k of 10) = summary", (len(tf_ok), 10), (st["k"], st["n"]))
    gate(f"{d}: which factors = summary", sorted(tf_ok), sorted(st["genes_agree"]))
    gate(f"{d}: marker-score genes in the expected direction (k of 7) = summary", (len(mk_ok), 7), (sm["k"], sm["n"]))
    gate(f"{d}: which marker-score genes = summary", sorted(mk_ok), sorted(sm["genes_agree"]))
    print(f"     {d}: factors {len(tf_ok)} of 10 ({', '.join(tf_ok)}; not: {', '.join(g for g in TF10 if not agree[g])}); "
          f"marker-score genes {len(mk_ok)} of 7 ({', '.join(mk_ok)})")
up = {g: PR["genes"][g]["up1"]["round2"]["agree"] for g, _, _ in GENES}
gate("raised: 9 of 10 factors, Lmo4 not", (sum(up[g] for g in TF10), [g for g in TF10 if not up[g]]), (9, ["Lmo4"]))
gate("raised: 7 of 7 marker-score genes", sum(up[g] for g in MK7), 7)
with open(f"{OUT}/perturb_f.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["row", "gene", "block", "is_TF", "in_marker_score", "dose", "expected_sign", "effect", "lo", "hi", "agree", "null_quantile", "null_q05", "null_q95"])
    w.writerows(rows)
with open(f"{OUT}/perturb_f_null.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["dose", "q05", "q95"]); w.writerows([(d, NQ[d][0], NQ[d][4]) for d in ("up1", "down1")])
back = list(csv.DictReader(open(f"{OUT}/perturb_f.csv")))
gate("perturb_f.csv read back: every number exact", all(float(b_[c]) == r_[k] for b_, r_ in zip(back, rows) for c, k in (("effect", 7), ("lo", 8), ("hi", 9))), True)
with open(f"{OUT}/perturb_f_checks.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["item", "got", "want", "pass"]); w.writerows(GATES)
print(f"{sum(g[3] for g in GATES)} of {len(GATES)} gates pass")
assert all(g[3] for g in GATES)
