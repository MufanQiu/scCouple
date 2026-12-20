"""Step of the figure replay (figures/README.md).
Extended Data Fig. 7: writes the data tables that the panel scripts draw.
"""
import csv
import json
import os

import numpy as np

R = os.environ["CW_FIG_ROOT"]; OUT = f"{R}/data/edN_newchain"
V = json.load(open(os.path.join(os.environ["CW_REPO"], "values.json")))
REC = os.path.join(os.environ["CW_REPO"], "results/readings/fig6/perturbation/results")
FILES = ["perturb_ed7.csv", "perturb_ed7_null.csv", "perturb_ed7_checks.csv"]
for f in FILES:
    assert not os.path.exists(f"{OUT}/{f}"), f"{OUT}/{f} exists; never overwrite"
GATES = []


def gate(item, got, want, tol=None):
    ok = (abs(got - want) <= tol) if tol is not None else (got == want)
    GATES.append((item, got, want, ok)); print(("ok   " if ok else "FAIL ") + f"{item}: {got} (want {want})")
    return ok


P = V["perturbation"]
BLOCKS = [("TF", [("Gfi1", 1), ("Cebpe", 1), ("Klf4", -1), ("Spi1", -1), ("Irf8", -1), ("Mafb", -1), ("Egr2", -1)]),
          ("PRES", [("Lmo4", 1), ("Dach1", 1), ("Mxd1", 1)]),
          ("marker", [("Mpo", 1), ("Elane", 1), ("Ctsg", 1), ("Csf1r", -1), ("Ly86", -1)])]
GENES = [(g, b, s) for b, gs in BLOCKS for g, s in gs]
TF10 = list(P["gene_groups"]["TF"]); MK7 = list(P["gene_groups"]["marker"])
PANELS = [("e", "p2", "up1"), ("f", "p1", "q99")]
ROUNDS = ["round2", "round0"]
gate("15 genes drawn", len(GENES), 15)
gate("the ten transcription factors (gene_groups.TF) all drawn, in blocks 1 and 2", sorted(g for g, b, _ in GENES if b in ("TF", "PRES")), sorted(TF10))
gate("block 3 = marker-score genes that are not transcription factors", [g for g, b, _ in GENES if b == "marker"], [g for g in MK7 if g not in TF10])
MB = V["marker_baseline"]["genes"]
gate("marker-score genes raised: +1 neutrophil side, -1 monocyte side (marker_baseline.genes)",
     [s for g, _, s in GENES if g in MK7], [1 if g in MB["neutrophil"] else -1 for g, _, _ in GENES if g in MK7])
rows, nrows = [], []
for pan, prot, dose in PANELS:
    PR = P["protocols"][prot]; S = json.load(open(f"{REC}/score_{prot}_nc.json"))
    gate(f"{pan}: main dose of {prot} is {dose}", P["main_dose"][prot], dose)
    gate(f"{pan}: chain of {prot} = record (cyclefit-L1)", (PR["chain"]["name"], S["chain"]["name"]), ("cyclefit-L1", "cyclefit-L1"))
    gate(f"{pan}: 939 progenitors, seeds 0-2, 2,000 resamples", (PR["n_progenitors"], PR["seeds"], PR["bootstrap"]["n"]), (939, [0, 1, 2], 2000))
    NQ = {}
    for rd in ROUNDS:
        nb = PR["null"][dose][rd]["neu"]; sb = S["null"][dose][rd]["neu"]; e = np.array(list(nb["effects"].values()), dtype=float)
        q = nb["quantiles_5_25_50_75_95"]; NQ[rd] = q
        gate(f"{pan} {rd} null: 192 random genes", (nb["n"], len(e)), (192, 192))
        gate(f"{pan} {rd} null quantiles from the 192 effects (largest difference)",
             float(np.max(np.abs(np.quantile(e, [0.05, 0.25, 0.5, 0.75, 0.95]) - np.array(q)))), 0.0, tol=1e-6)
        gate(f"{pan} {rd} null = record", [nb[x] for x in ("n", "quantiles_5_25_50_75_95", "mean", "sd")],
             [sb[x] for x in ("n", "quantiles_5_25_50_75_95", "mean", "sd")])
        nrows.append((pan, prot, dose, rd, q[0], q[4]))
    for i, (g, b, s) in enumerate(GENES):
        for rd in ROUNDS:
            e = PR["genes"][g][dose][rd]; ef = e["effect"]; se_ = S["genes"][g][dose][rd]
            gate(f"{pan} {g} {rd}: neutrophil readout, expected sign", (e["readout"], e["expected_sign"]), ("neu", s))
            gate(f"{pan} {g} {rd}: agree = effect on the expected side", e["agree"], bool(np.sign(ef["value"]) == s))
            gate(f"{pan} {g} {rd}: interval around the effect", ef["ci95"][0] <= ef["value"] <= ef["ci95"][1], True)
            gate(f"{pan} {g} {rd}: effect, interval, agree = record", [ef["value"], *ef["ci95"], e["agree"]],
                 [se_["effect"]["value"], *se_["effect"]["ci95"], se_["agree"]])
            rows.append((pan, prot, dose, i + 1, g, b, "TRUE" if g in TF10 else "FALSE", "TRUE" if g in MK7 else "FALSE", rd, s,
                         ef["value"], ef["ci95"][0], ef["ci95"][1], "TRUE" if e["agree"] else "FALSE", e["null_quantile_signed"],
                         NQ[rd][0], NQ[rd][4]))
    for rd in ROUNDS:
        agree = {g: PR["genes"][g][dose][rd]["agree"] for g, _, _ in GENES}
        tf_ok = [g for g in TF10 if agree[g]]; mk_ok = [g for g in MK7 if agree[g]]
        st, sm = PR["summary"][dose]["TF"][rd], PR["summary"][dose]["marker"][rd]
        gate(f"{pan} {rd}: transcription factors in the expected direction (k of 10) = summary", (len(tf_ok), 10), (st["k"], st["n"]))
        gate(f"{pan} {rd}: which factors = summary", sorted(tf_ok), sorted(st["genes_agree"]))
        gate(f"{pan} {rd}: marker-score genes in the expected direction (k of 7) = summary", (len(mk_ok), 7), (sm["k"], sm["n"]))
        gate(f"{pan} {rd}: which marker-score genes = summary", sorted(mk_ok), sorted(sm["genes_agree"]))
        print(f"     {pan} {rd}: factors {len(tf_ok)} of 10 (not: {', '.join(g for g in TF10 if not agree[g]) or 'none'}); "
              f"marker-score genes {len(mk_ok)} of 7 (not: {', '.join(g for g in MK7 if not agree[g]) or 'none'})")
COLS = ["panel", "protocol", "dose", "row", "gene", "block", "is_TF", "in_marker_score", "round", "expected_sign", "effect", "lo", "hi",
        "agree", "null_quantile", "null_q05", "null_q95"]
with open(f"{OUT}/perturb_ed7.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(COLS); w.writerows(rows)
with open(f"{OUT}/perturb_ed7_null.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["panel", "protocol", "dose", "round", "q05", "q95"]); w.writerows(nrows)
back = list(csv.DictReader(open(f"{OUT}/perturb_ed7.csv")))
gate("perturb_ed7.csv read back: every number exact", all(float(b_[c]) == r_[k] for b_, r_ in zip(back, rows) for c, k in (("effect", 10), ("lo", 11), ("hi", 12))), True)
gate("60 rows (2 panels x 15 genes x 2 rounds), 4 null rows", (len(rows), len(nrows)), (60, 4))
with open(f"{OUT}/perturb_ed7_checks.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["item", "got", "want", "pass"]); w.writerows(GATES)
print(f"{sum(g[3] for g in GATES)} of {len(GATES)} gates pass")
assert all(g[3] for g in GATES)
