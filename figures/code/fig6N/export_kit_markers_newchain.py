"""Step of the figure replay (figures/README.md).
Fig. 6: writes the data tables that the panel scripts draw.
"""
import csv, json, os
import numpy as np
R = os.environ["CW_FIG_ROOT"]; OUT = f"{R}/data/fig6N_newchain"
for f in ("markers.csv", "clones.csv"): assert not os.path.exists(f"{OUT}/{f}")
M = list(csv.DictReader(open(f"{OUT}/B_class_means.csv"))); S = json.load(open(f"{OUT}/B_summary.json"))
GN = list(csv.DictReader(open(f"{OUT}/B_genes.csv")))
CL = ["Undifferentiated", "Neutrophil", "Monocyte", "Baso/Mast/Eos", "Meg/Erythroid"]
genes = [g["gene"] for g in GN if any(r["gene"] == g["gene"] for r in M)]; group = {g["gene"]: g["group"] for g in GN}
src = {"observed": "observed day-6 test cells, measured", "round2": "round 2 samples, decoded"}
val = {(k, r["gene"], r["class"]): float(r["mean_cp10k"]) for k, s in src.items() for r in M if r["source"] == s}
ok = True
def gate(item, got, want):
    global ok; good = got == want if not isinstance(want, float) else abs(got - want) < 1e-6; ok &= good
    print(("ok   " if good else "FAIL ") + f"{item}: {got} (want {want})")
gate("genes", len(genes), S["round 2 samples, decoded"]["vs observed measured"]["genes"])
o = np.array([[val[("observed", g, c)] for c in CL] for g in genes]); r = np.array([[val[("round2", g, c)] for c in CL] for g in genes])
gate("same top class for every gene", int((o.argmax(1) == r.argmax(1)).sum()), S["round 2 samples, decoded"]["vs observed measured"]["genes_with_same_top_class"])
pr = float(np.corrcoef(o.ravel(), r.ravel())[0, 1]); pl = float(np.corrcoef(np.log1p(o.ravel()), np.log1p(r.ravel()))[0, 1])
want = S["round 2 samples, decoded"]["vs observed measured"]["pearson_all_gene_class_pairs"]
print(f"Pearson raw {pr:.6f}, log1p {pl:.6f}, record {want:.6f}")
gate("Pearson over gene-class pairs = record (raw or log1p)", round(pr if abs(pr - want) < abs(pl - want) else pl, 6), round(want, 6))
scale = np.maximum(o.max(1), r.max(1))
with open(f"{OUT}/markers.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["gene", "group", "cls", "observed", "round2", "observed_scaled", "round2_scaled"])
    for i, g in enumerate(genes):
        for j, c in enumerate(CL): w.writerow([g, group[g], c, o[i, j], r[i, j], o[i, j] / scale[i], r[i, j] / scale[i]])
P = list(csv.DictReader(open(f"{OUT}/B_per_clone.csv"))); B = json.load(open(f"{OUT}/B_gain_groups.json"))
for k in ["Mo only", "neither", "Neu only", "both Neu and Mo"]:
    g = [float(p["gain"]) for p in P if p["stratum"] == k]
    gate(f"clones '{k}': mean of per-clone gains = stratum gain", round(float(np.mean(g)), 9), round(B["B_by_stratum"][k]["gain"], 9))
gate("230 clones", len(P), 230)
with open(f"{OUT}/clones.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["clone", "stratum", "gain"]); w.writerows([(p["clone_unit_day6"], p["stratum"], p["gain"]) for p in P])
assert ok
print("wrote markers.csv, clones.csv")
