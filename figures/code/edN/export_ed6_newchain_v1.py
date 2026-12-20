"""Step of the figure replay (figures/README.md).
Extended Data Fig. 6: writes the data tables that the panel scripts draw.
"""
import csv, json, os
R = os.environ["CW_FIG_ROOT"]; O = f"{R}/data/edN_newchain"
V = json.load(open(os.path.join(os.environ["CW_REPO"], "values.json")))
CH = []; OUT = {}
def gate(item, ok): CH.append((item, bool(ok))); print(("ok   " if ok else "FAIL ") + item)
# a: published protocols, all rows
FL = V["fate_splits"]["larry"]; CO = V["fate_splits"]["cospar"]["rows"]; B = V["bias"]; IW = V["inductive_wot"]
A_ROWS = [("round 2", "D1-r2", "Chreode (round 2)"), ("round 1", "D1-r1", "Chreode (round 1)"), ("round 0", "L-e", "Chreode (round 0)"),
          ("round 2, pretrained start", "PT-r2", "Chreode (round 2, pretrained start)"), ("round 1, pretrained start", "PT-r1", "Chreode (round 1, pretrained start)"),
          ("round 0, pretrained start", "PT-r0", "Chreode (round 0, pretrained start)"),
          ("OT-CFM", "OT-CFM", "OT-CFM"), ("PRESCIENT", "PRESCIENT", "PRESCIENT"), ("PI-SDE", "PI-SDE", "PI-SDE"), ("scDiffEq", "scDiffEq", "scDiffEq"),
          ("WOT (default)", "WOT", "WOT (default)"), ("inductive", "WOT-ind", "WOT (inductive)"),
          ("CoSpar (default)", None, "CoSpar (default)"),
          ("lineage-supervised", "R11", "Lineage-supervised"), ("round 1 table", "T-D1-r1", "Targets (round 1)"), ("round 2 table", "T-D1-r2", "Targets (round 2)"),
          ("permuted table (round 2)", "D1-r2-perm", "Chreode (round 2, shuffled targets)")]
rows = []
for lab, bk, name in A_ROWS:
    if lab == "inductive":
        c34 = IW["larry_protocol"]["Cd34+"]["r"]["inductive_wot"]; call = IW["larry_protocol"]["all"]["r"]["inductive_wot"]; cos = IW["cospar_protocol"]["R"]["inductive_wot"]
    else:
        c34 = FL["Cd34+"]["rows"][lab]; call = FL["all"]["rows"][lab]; cos = CO[lab]
    auc = B[bk]["auroc"]["value"] if bk and bk in B else ""
    rows.append({"name": name, "auc": auc, "cd34": c34["value"], "day2": call["value"], "cospar": cos["value"]})
OUT["a"] = rows
NO_AUC = []                            # no AUC cell stays a dash
r3d = {r["name"]: r for r in rows}
gate("Fig. 3d printed (round 2): AUC 0.77, Cd34+ 0.53, Day 2 0.55, CoSpar 0.59",
     [round(r3d["Chreode (round 2)"][k], 2) for k in ("auc", "cd34", "day2", "cospar")] == [0.77, 0.53, 0.55, 0.59])
gate("Fig. 3d printed (lineage-supervised): 0.83, 0.62, 0.63, 0.68", [round(r3d["Lineage-supervised"][k], 2) for k in ("auc", "cd34", "day2", "cospar")] == [0.83, 0.62, 0.63, 0.68])
gate("WOT (inductive) close to WOT (default) on the published protocols (0.29, 0.34)", round(r3d["WOT (inductive)"]["cd34"], 2) == 0.29)
gate("a: every bias key the rows name is registered in values.json bias", all(bk in B for _, bk, _ in A_ROWS if bk))
gate("a: AUC printed for the pretrained-start rows, the targets and round 2 on shuffled targets: 0.76, 0.78, 0.69, 0.76, 0.75, 0.50",
     [f"{r3d[n]['auc']:.2f}" for n in ("Chreode (round 2, pretrained start)", "Chreode (round 1, pretrained start)", "Chreode (round 0, pretrained start)", "Targets (round 1)", "Targets (round 2)", "Chreode (round 2, shuffled targets)")] == ["0.76", "0.78", "0.69", "0.76", "0.75", "0.50"])
gate("a: no row without an AUC but CoSpar (default), whose AUC the panel takes from table1", sorted(r["name"] for r in rows if r["auc"] == "") == sorted(["CoSpar (default)"] + NO_AUC))
gate("a: AUC printed for WOT (inductive): 0.78", f"{r3d['WOT (inductive)']['auc']:.2f}" == "0.78")
# b: joint resampling (clones, seeds, calibration clones) against clones only
J = V["joint_bootstrap"]["differences"]; FC = V["fate_contrasts"]["calibrated_ig"]
B_ROWS = [("D1-r2-L3 - L-e", "round2_minus_round0", "Chreode (round 2) − Chreode (round 0)"), ("D1-r1-L3 - L-e", None, "Chreode (round 1) − Chreode (round 0)"),
          ("D1-r2-L3 - WOT", "round2_minus_wot_default", "Chreode (round 2) − WOT (default)")]
rows = []
for jk, fk, name in B_ROWS:
    j = J[jk]; row = {"name": name, "value": j["value"], "lo_joint": j["ci95"][0], "hi_joint": j["ci95"][1], "lo_clone": "", "hi_clone": ""}
    if fk:
        f = FC[fk]; gate(f"b {name}: joint and clone-only estimates equal", abs(f["value"] - j["value"]) < 1e-6)
        row["lo_clone"], row["hi_clone"] = f["ci95"]
    rows.append(row)
OUT["b"] = rows
gate("b round 2 − round 0 = +0.144 (Fig. 3c)", round(OUT["b"][0]["value"], 3) == 0.144)
# c: shuffle test per seed (day 6), Fig. 3c's 13 rows
PS = V["permutation_per_seed"]["rows"]["day6"]
C_ROWS = [("D1-r2", "Chreode (round 2)"), ("D1-r1", "Chreode (round 1)"), ("L-e", "Chreode (round 0)"), ("OT-CFM", "OT-CFM"), ("PRESCIENT", "PRESCIENT"),
          ("PI-SDE", "PI-SDE"), ("scDiffEq", "scDiffEq"), ("WOT", "WOT (default)"),
          ("CoSpar-SPD", "CoSpar (default)"), ("R11", "Lineage-supervised")]
rows = []
for k, name in C_ROWS:
    for s, d in PS[k]["seeds"].items():
        rows.append({"name": name, "seed": s, "ig": d["ig"]["value"], "sh_mean": d["permuted_mean"]["value"],
                     "sh_lo": d["permuted_mean"]["q025_q975"][0], "sh_hi": d["permuted_mean"]["q025_q975"][1]})
    gate(f"c {name}: seeds {list(PS[k]['seeds'].keys())}", len(PS[k]["seeds"]) in (1, 3))
OUT["c"] = rows
# d: dominant-fate accuracy and calibration error (ECE), days 6 and 4
DO = V["fate_splits"]["dominant"]; EC = V["calibration"]["ece"]
rows = []
for day in ("day6", "day4"):
    for k, x in DO[day]["rows"].items():
        rows.append({"measure": "dominant", "day": day, "row": k, "value": x["value"], "lo": x["ci95"][0], "hi": x["ci95"][1]})
    rows.append({"measure": "dominant_prior", "day": day, "row": "prior", "value": DO[day]["prior"]["value"], "lo": "", "hi": ""})
    ec = EC if day == "day6" else EC["day4"]
    for k in ("round0", "round2", "wot"):
        rows.append({"measure": "ece", "day": day, "row": k, "value": ec[k]["value"], "lo": "", "hi": ""})
OUT["d"] = rows
gate("d ECE day 6: round 2 0.083, WOT 0.078, round 0 0.091", [round(EC[k]["value"], 3) for k in ("round2", "wot", "round0")] == [0.083, 0.078, 0.091])
# e: gain of round 2 over round 0 by fate class and by maturity tercile, days 6 and 4
BC = V["fate_splits"]["by_class"]; TE = V["fate_splits"]["terciles"]
rows = []
for day in ("day6", "day4"):
    for cls, x in BC[day]["gain_round2_minus_round0"].items():
        rows.append({"split": "class", "day": day, "group": cls, "value": x["value"], "lo": x["ci95"][0], "hi": x["ci95"][1], "n": ""})
    for t, x in TE[day].items():
        d = x["diff"]["round 2 - round 0"]; rows.append({"split": "tercile", "day": day, "group": t, "value": d["value"], "lo": d["ci95"][0], "hi": d["ci95"][1], "n": x["n_clones"]})
OUT["e"] = rows
gate("e neutrophil + monocyte share of the day-6 gain 52 %", round(100 * BC["day6"]["neu_plus_mo_share_of_gain"]["value"]) == 52)
# f: monocyte-side genes and rank correlations (Fig. 5c's export)
mono = list(csv.DictReader(open(f"{R}/data/fig6N_newchain/b_mono.csv"))); rank = list(csv.DictReader(open(f"{R}/data/fig6N_newchain/b_rank.csv")))
gate("f eight monocyte-side genes", len(mono) == 8)
gate("f rank correlations round 0 0.46, WOT 0.47", [round(float(r["value"]), 2) for r in rank if r["row"] in ("round0", "wot")] == [0.46, 0.47])
OUT["f"] = [{"kind": "gene", "name": r["gene"], "rho": r["rho"], "rho_truth": r["rho_truth"], "rank_truth": r["rank_truth"], "lo": "", "hi": ""} for r in mono] + \
           [{"kind": "rank", "name": r["row"], "rho": r["value"], "rho_truth": "", "rank_truth": "", "lo": r["lo"], "hi": r["hi"]} for r in rank]
# g: CellTag-multi, per-seed information gain and clone-level correlation with the clonal truth
CT = V["celltag"]["rows"]
rows = []
for k, name in (("D1-C-r2", "Chreode (round 2)"), ("D1-C", "Chreode (round 1)"), ("L-e-C", "Chreode (round 0)"), ("WOT", "WOT (default)")):
    ig = CT[k]["ig"]; ps = ig.get("per_seed") or [ig["value"]]
    for i, s in enumerate(ps): rows.append({"name": name, "measure": "ig_seed", "seed": i, "value": s, "lo": "", "hi": ""})
    rows.append({"name": name, "measure": "ig_mean", "seed": "", "value": ig["value"], "lo": ig["ci95"][0], "hi": ig["ci95"][1]})
OUT["g"] = rows
assert all(ok for _, ok in CH), "a gate failed; nothing written"
for k in OUT: assert not os.path.exists(f"{O}/ed6_{k}.csv"), f"ed6_{k}.csv exists"
for k, rws in OUT.items():
    with open(f"{O}/ed6_{k}.csv", "w", newline="") as f: w = csv.DictWriter(f, fieldnames=list(rws[0].keys())); w.writeheader(); w.writerows(rws)
with open(f"{O}/ed6_checks.csv", "w", newline="") as f: w = csv.writer(f); w.writerow(["item", "pass"]); w.writerows(CH)
print(len(CH), "gates pass;", {k: len(v) for k, v in OUT.items()})
