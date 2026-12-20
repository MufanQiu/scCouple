"""Extended Data Fig. 1 (Encoder objectives) data. Reads values.json (read only) `encoder_objectives.depth` and `encoder_objectives.fate`. Writes
  data/edR/ed1_curves.csv    per study, encoder and depth: annotation accuracy and distance to the empty-cell code (full depth = 1), 95 %
                             intervals, mean molecules per cell (a, b);
  data/edR/ed1_contrast.csv  per encoder and depth (full, 3000... 10, mean over the six thinned depths): encoder minus count splitting of
                             the accuracy averaged over the three studies, paired 95 % interval (a, right);
  data/edR/ed1_fate.csv      per setting and encoder: calibrated information gain with its interval, and encoder minus count splitting with
                             its interval (c).
values.json stores count splitting minus encoder for the depth contrasts; the panels show encoder minus count splitting, so value and interval
are negated (interval ends swapped). Asserts every section before writing; never overwrites.

Step of the figure replay (figures/README.md).
Extended Data Fig. 1: writes the data tables that the panel scripts draw.
"""
import csv, json, os
import numpy as np
R = os.environ["CW_FIG_ROOT"]; O = f"{R}/data/edR"; os.makedirs(O, exist_ok=True)
E = json.load(open(os.path.join(os.environ["CW_REPO"], "values.json")))["encoder_objectives"]
DP, FT = E["depth"], E["fate"]
ENC = ["s2xe", "s0rxe", "mkxe", "s1xe"]; TGT = ["W", "C", "M"]; DEP = ["full", "3000", "1000", "300", "100", "30", "10"]; THIN = DEP[1:]
CH = []
def gate(item, ok): CH.append((item, bool(ok))); print(("ok   " if ok else "FAIL ") + item)
# ---- section depth: names and grid
gate("encoders: s2xe count splitting, s0rxe Gaussian reconstruction, mkxe masked genes, s1xe count VAE",
     [DP["encoders"][k] for k in ENC] == ["count splitting", "Gaussian reconstruction", "masked genes", "count VAE"])
gate("fate section names the same four encoders", FT["encoders"] == DP["encoders"])
gate("targets W Weinreb, C CellTag-multi, M Watermelon", [DP["targets"][k] for k in TGT] == ["Weinreb", "CellTag-multi", "Watermelon"])
gate("depths full, 3000, 1000, 300, 100, 30, 10", DP["depths_umi"] == DEP)
gate("every study x encoder has accuracy and collapse at every depth",
     all(set(DP["curves"][t][e][m]) == set(DEP) for t in TGT for e in ENC for m in ("accuracy", "collapse")))
gate("thinned mean molecules per cell within 1 % of the nominal depth (points drawn at the nominal depth)",
     all(abs(DP["mean_umi"][t][d]["value"] / float(d) - 1) < 0.01 for t in TGT for d in THIN))
gate("full depth well above 3,000 molecules per cell in every study", all(DP["mean_umi"][t]["full"]["value"] > 5000 for t in TGT))
gate("distance to the empty-cell code is 1 at full depth (normalization)",
     all(DP["curves"][t][e]["collapse"]["full"]["value"] == 1.0 for t in TGT for e in ENC))
gate("every point estimate inside its 95 % interval", all(v["ci95"][0] - 1e-12 <= v["value"] <= v["ci95"][1] + 1e-12
     for t in TGT for e in ENC for m in ("accuracy", "collapse") for v in DP["curves"][t][e][m].values()))
# ---- section depth: the summaries the contrast plot uses agree with the curves
gate("per-study D = mean accuracy over the six thinned depths (1e-9)",
     all(abs(np.mean([DP["curves"][t][e]["accuracy"][d]["value"] for d in THIN]) - DP["per_target_D"][t][e]["value"]) < 1e-9 for t in TGT for e in ENC))
gate("summary D = mean of the three per-study D (1e-9)",
     all(abs(np.mean([DP["per_target_D"][t][e]["value"] for t in TGT]) - DP["summary_D"][e]["value"]) < 1e-9 for e in ENC))
gate("by-depth accuracy = mean over the three studies (1e-9)",
     all(abs(np.mean([DP["curves"][t][e]["accuracy"][d]["value"] for t in TGT]) - DP["by_depth"]["accuracy"][e][d]["value"]) < 1e-9 for e in ENC for d in DEP))
gate("by-depth contrasts = by-depth accuracy of count splitting minus the encoder (1e-9)",
     all(abs(DP["by_depth"]["accuracy"]["s2xe"][d]["value"] - DP["by_depth"]["accuracy"][e][d]["value"] - DP["by_depth"]["contrasts"][f"s2xe - {e}"][d]["value"]) < 1e-9
         for e in ENC[1:] for d in DEP))
gate("contrasts_D = summary D of count splitting minus the encoder (1e-9)",
     all(abs(DP["summary_D"]["s2xe"]["value"] - DP["summary_D"][e]["value"] - DP["contrasts_D"][f"s2xe - {e}"]["value"]) < 1e-9 for e in ENC[1:]))
gate("drop.full_depth_accuracy = curves at full depth", all(DP["drop"]["full_depth_accuracy"][t][e]["value"] == DP["curves"][t][e]["accuracy"]["full"]["value"] for t in TGT for e in ENC))
# ---- section fate
WOT = [("weinreb_day6", "wot", "LARRY, day 6"), ("weinreb_day4", "wot", "LARRY, day 4"), ("celltag_day21", "wot", "CellTag-multi, day 21")]
PRB = [("day6|10", "probe", "Day 6, 10% of clones"), ("day6|100", "probe", "Day 6, 100% of clones"),
       ("day4|10", "probe", "Day 4, 10% of clones"), ("day4|100", "probe", "Day 4, 100% of clones")]
gate("fate.wot holds Weinreb days 6 and 4 and CellTag-multi day 21", list(FT["wot"]) == [k for k, _, _ in WOT])
gate("fate.probe holds days 6 and 4 at 10 % and 100 % of the clones", list(FT["probe"]) == [k for k, _, _ in PRB])
fr = []
for k, g, name in WOT + PRB:
    s = FT[g][k]
    gate(f"{g} {k}: four encoder rows, three differences", list(s["rows"]) == ["s2xe", "s1xe", "s0rxe", "mkxe"] and list(s["minus_count_splitting"]) == ["s1xe", "s0rxe", "mkxe"])
    for e in ENC:
        r = s["rows"][e]; d = s["minus_count_splitting"].get(e)
        if d is not None:
            gate(f"{g} {k} {e}: difference = row minus count splitting (1e-9)", abs(r["value"] - s["rows"]["s2xe"]["value"] - d["value"]) < 1e-9)
        fr.append({"group": g, "key": k, "setting": name, "encoder": e, "ig": r["value"], "ig_lo": r["ci95"][0], "ig_hi": r["ci95"][1],
                   "diff": d["value"] if d else "", "diff_lo": d["ci95"][0] if d else "", "diff_hi": d["ci95"][1] if d else "",
                   "p_one_sided": d["p_one_sided"] if d else ""})
# ---- rows
cr = []
for t in TGT:
    for e in ENC:
        for d in DEP:
            a = DP["curves"][t][e]["accuracy"][d]; c = DP["curves"][t][e]["collapse"][d]
            cr.append({"target": t, "study": {"W": "LARRY", "C": "CellTag-multi", "M": "Watermelon"}[t], "encoder": e, "depth": d,
                       "mean_umi": DP["mean_umi"][t][d]["value"], "acc": a["value"], "acc_lo": a["ci95"][0], "acc_hi": a["ci95"][1],
                       "col": c["value"], "col_lo": c["ci95"][0], "col_hi": c["ci95"][1]})
kr = []
for e in ENC[1:]:
    for d in DEP + ["mean"]:
        v = DP["contrasts_D"][f"s2xe - {e}"] if d == "mean" else DP["by_depth"]["contrasts"][f"s2xe - {e}"][d]
        kr.append({"encoder": e, "depth": d, "diff": -v["value"], "diff_lo": -v["ci95"][1], "diff_hi": -v["ci95"][0], "reading": v["reading"],
                   "p_one_sided": v["p_one_sided"]})
gate("contrast rows: 3 encoders x 8 columns", len(kr) == 24)
gate("every contrast interval ordered after negation", all(r["diff_lo"] <= r["diff"] <= r["diff_hi"] for r in kr))
assert all(ok for _, ok in CH), "a gate failed; nothing written"
for f in ("ed1_curves.csv", "ed1_contrast.csv", "ed1_fate.csv", "ed1_checks.csv"): assert not os.path.exists(f"{O}/{f}"), f"{f} exists; never overwrite"
for f, rows in (("ed1_curves.csv", cr), ("ed1_contrast.csv", kr), ("ed1_fate.csv", fr)):
    with open(f"{O}/{f}", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
with open(f"{O}/ed1_checks.csv", "w", newline="") as f: w = csv.writer(f); w.writerow(["item", "pass"]); w.writerows(CH)
print(f"{len(CH)} gates pass; curves {len(cr)}, contrast {len(kr)}, fate {len(fr)} rows")
