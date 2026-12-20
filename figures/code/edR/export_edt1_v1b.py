"""Step of the figure replay (figures/README.md).
Extended Data Table 1: writes the data tables that the panel scripts draw.
"""
import csv, json, os, re, collections
import fitz
R = os.environ["CW_FIG_ROOT"]; D = f"{R}/data/edR"
V = json.load(open(os.path.join(os.environ["CW_REPO"], "values.json")))["ed_table1"]
PDF = os.path.join(os.environ.get("CW_DRAFTS", "drafts"), "edtable1.pdf")
OUTS = [f"{D}/edt1_v1b_{k}.csv" for k in ("pretrain", "eval", "fate", "checks")]
for f in OUTS: assert not os.path.exists(f), f"{f} exists; never overwrite"
G = []
def gate(item, got, want):
    ok = (got == want) if (DRAFT or not item.startswith("draft")) else "skipped: the earlier draft of the table is not there (CW_DRAFTS)"; G.append((item, got, want, ok)); print(("ok   " if ok else "FAIL ") + f"{item}: {got} vs {want}"); return ok
v = lambda node: node["value"]
E, Y = V["encoder_corpus"], V["dynamics_corpus"]
L = collections.defaultdict(list)
DRAFT = os.path.exists(PDF)
for w in (fitz.open(PDF)[0].get_text("words") if DRAFT else []): L[(round(w[1]), 0 if w[0] < 255 else 1)].append(w)
LINES = {k: " ".join(w[4] for w in sorted(ws, key=lambda w: w[0])) for k, ws in L.items()}
NUM = re.compile(r"^(\d[\d,]*(?:\.\d+)?)[a-f]?$")
def nums(s):
    out = []
    for t in s.split():
        if t == "–": out.append(None)
        elif NUM.match(t): out.append(int(NUM.match(t).group(1).replace(",", "")))
    return out
def draft_row(label, half_label=0, ymin=0, ymax=1e9):
    ks = sorted(k for k in LINES if k[1] == half_label and ymin <= k[0] <= ymax and (LINES[k] == label or LINES[k].startswith(label + " ")))
    if not DRAFT: return [], 0
    assert ks, f"draft row {label!r} not found"
    y = ks[0][0]
    if half_label == 0 and y < 230:                                     # corpus block: numbers on the right half, same line (+-1.5 pt)
        ws = sorted((w for k, ws in L.items() if k[1] == 1 and abs(k[0] - y) <= 1.5 for w in ws), key=lambda w: w[0])  # by x across sub-lines
        return nums(" ".join(w[4] for w in ws)), y
    return nums(LINES[ks[0]][len(label):]), y
# ---- pretraining corpora ----
SYS = {"E-MTAB-6967": "Mouse gastrulation", "GSE106340": "Mouse fibroblasts to pluripotency", "GSE115943_C1": "Mouse fibroblasts to pluripotency",
       "GSE115943_C2": "Mouse fibroblasts to pluripotency", "GSE132188": "Mouse pancreatic endocrinogenesis", "tome-mouse": "Mouse embryogenesis atlas",
       "scLTdb:Bandler_2022": "Mouse forebrain", "scLTdb:Bowling_2020": "Mouse haematopoiesis", "scLTdb:Chan_2019": "Mouse embryos",
       "scLTdb:Eyler_2020": "Human glioblastoma cells under temozolomide", "scLTdb:He_2022": "Human cerebral organoids",
       "scLTdb:Hurley_2020": "Human stem-cell-derived lung progenitors", "scLTdb:Li_2023": "Mouse haematopoiesis",
       "scLTdb:Marsolier_2022": "Human breast cancer cells under 5-fluorouracil", "scLTdb:Miller_2022": "Human dendritic cell neoplasm",
       "scLTdb:Pei_2020": "Mouse haematopoiesis", "scLTdb:Ratz_2022": "Mouse postnatal brain", "scLTdb:Rodriguez-Fraticelli_2020": "Mouse haematopoiesis",
       "scLTdb:Weng_2024": "Human haematopoiesis", "scLTdb:Xie_2023": "Mouse embryonic brain and organoids", "scLTdb:You_2023": "Human neural differentiation",
       "eval:Weinreb_2020": "Mouse haematopoietic progenitors in culture", "eval:CellTag-multi": "Mouse fibroblasts to endoderm progenitors"}
def label(k):
    if k == "tome-mouse": return "TOME"
    if k == "eval:Weinreb_2020": return "LARRY"
    return k.split(":")[-1].replace("_", " ")
def draft_label(k): return "Weinreb" if k == "eval:Weinreb_2020" else label(k)
TR = E["train_cells_per_leaf"]
TS = [k for k in TR if ":" not in k]; SCL = [k for k in TR if k.startswith("scLTdb:")]; EV = [k for k in TR if k.startswith("eval:")]
gate("23 datasets in the encoder corpus (6 time-series files, 15 scLTdb studies, 2 evaluation studies)", (len(TS), len(SCL), len(EV), len(TR)), (6, 15, 2, 23))
gate("every dataset has a system description", sorted(SYS) == sorted(TR), True)
gate("validation leaves = time-series files; held-out leaves = scLTdb studies", (sorted(E["val_cells_per_leaf"]), sorted(E["valx_cells_per_leaf"])), (sorted(TS), sorted(SCL)))
def leaf(k):
    enc_t = v(TR[k]); enc_v = v(E["val_cells_per_leaf"][k]) if k in TS else v(E["valx_cells_per_leaf"][k]) if k in SCL else None
    dy = Y["leaves"].get(k)
    if dy is None: return [enc_t, enc_v, None, None, None]
    tp = v(dy["transitions_kept_by_cap"]) if "transitions_kept_by_cap" in dy else v(dy["transitions"])
    return [enc_t, enc_v, v(dy["train"]), v(dy["val"]), tp]
gate("dynamics leaves = the six time-series files + Ratz 2022 + Marsolier 2022", sorted(Y["leaves"]), sorted(TS + ["scLTdb:Ratz_2022", "scLTdb:Marsolier_2022"]))
for k in TS: gate(f"{label(k)}: dynamics cells = encoder cells", (v(Y['leaves'][k]['train']), v(Y['leaves'][k]['val'])), (v(TR[k]), v(E['val_cells_per_leaf'][k])))
gate("Ratz 2022: dynamics cells = encoder cells", (v(Y['leaves']['scLTdb:Ratz_2022']['train']), v(Y['leaves']['scLTdb:Ratz_2022']['val'])), (v(TR['scLTdb:Ratz_2022']), v(E['valx_cells_per_leaf']['scLTdb:Ratz_2022'])))
def ssum(rows, j):
    xs = [r[j] for r in rows if r[j] is not None]; return sum(xs) if xs else None
rows = []
groups = [("Time-series files", TS, ""), ("Lineage-tracing studies, scLTdb", SCL, ""), ("Evaluation studies, unlabelled training split", EV, "b")]
allleaf = []
for title, ks, sup in groups:
    lv = [leaf(k) for k in ks]; allleaf += lv
    sub = [ssum(lv, j) for j in range(5)]
    rows.append(dict(kind="group", label=title, label_sup=sup, system="", vals=sub, sups=[""] * 5, draft=title))
    for k, x in zip(ks, lv):
        sups = [""] * 5
        if k == "scLTdb:Marsolier_2022": sups[4] = "a"
        if k == "eval:Weinreb_2020": sups[0] = "c"
        rows.append(dict(kind="item", label=label(k), label_sup="", system=SYS[k], vals=x, sups=sups, draft=draft_label(k)))
tot = [ssum(allleaf, j) for j in range(5)]
rows.append(dict(kind="total", label="Total", label_sup="", system="23 datasets", vals=tot, sups=[""] * 5, draft="Total"))
# totals against values.json's own totals
gate("time-series validation cells = val_cells", rows[0]["vals"][1], v(E["val_cells"]))
gate("scLTdb validation cells = valx_cells", rows[7]["vals"][1], v(E["valx_cells"]))
gate("scLTdb held-out cells by species sum to valx_cells", v(E["valx_cells_per_species"]["mouse"]) + v(E["valx_cells_per_species"]["human"]), v(E["valx_cells"]))
gate("total encoder training cells = train_cells (2,530,807)", tot[0], v(E["train_cells"])); gate("train_cells = 2,530,807", v(E["train_cells"]), 2530807)
gate("total encoder validation cells = 207,651 + 116,266 = 323,917", tot[1], v(E["val_cells"]) + v(E["valx_cells"])); gate("323,917", tot[1], 323917)
gate("time pairs in all = 1,835 (transitions_after_cap)", tot[4], v(Y["transitions_after_cap"]))
mar = Y["leaves"]["scLTdb:Marsolier_2022"]
gate("time pairs before the cap: time-series + Ratz + Marsolier's 15 = 1,846", rows[0]["vals"][4] + v(Y["leaves"]["scLTdb:Ratz_2022"]["transitions"]) + v(mar["transitions"]), v(Y["transitions_total"]))
gate("the cap removes 1,846 − 1,835 = 15 − 4 Marsolier pairs", v(Y["transitions_total"]) - v(Y["transitions_after_cap"]), v(mar["transitions"]) - v(mar["transitions_kept_by_cap"]))
dd = E["weinreb_deduplication"]
gate("LARRY encoder cells = 88,390 − 4,171 (deduplication)", v(dd["fit_cells_before"]) - v(dd["removed"]), v(dd["fit_cells_after"]))
gate("LARRY encoder cells = deduplicated fit cells", v(TR["eval:Weinreb_2020"]), v(dd["fit_cells_after"]))
gate("CellTag-multi encoder cells = its fit cells", v(TR["eval:CellTag-multi"]), v(V["celltag_multi"]["fit_cells"]))
for r in rows:
    got, _ = draft_row(r["draft"])
    gate(f"draft: {r['draft']} row", [x for x in got], r["vals"])
# ---- evaluation studies ----
W, C = V["weinreb"]["cells_by_day_and_split"], V["celltag_multi"]["cells_by_day_and_split"]
ev = []
def ev_block(half, title, sup, dtitle, days, fmt, cells_by, alltxt):
    ev.append(dict(half=half, kind="group", label=title, sup=sup, vals=[None] * 4, draft=dtitle))
    S = [0, 0, 0]
    for d in days:
        x = [v(cells_by[d][s]) for s in ("train", "val", "test")]; S = [a + b for a, b in zip(S, x)]
        ev.append(dict(half=half, kind="item", label=fmt(d), sup="", vals=x + [sum(x)], draft=fmt(d)))
    ev.append(dict(half=half, kind="all", label=alltxt, sup="", vals=S + [sum(S)], draft=alltxt)); return S
SW = ev_block("L", "LARRY, mouse haematopoietic progenitors in culture", "d", "Weinreb, mouse haematopoietic progenitors in culture",
              sorted(W, key=float), lambda d: f"Day {float(d):g}", W, "All days")
gate("LARRY training cells over days = its encoder-corpus cells (84,219)", SW[0], v(TR["eval:Weinreb_2020"]))
SC = ev_block("L", "CellTag-multi, mouse fibroblasts to endoderm progenitors", "", "CellTag-multi, mouse fibroblasts to endoderm progenitors",
              sorted(C, key=float), lambda d: f"Day {float(d):g}", C, "All days")
gate("CellTag-multi training cells over days = its fit cells (179,009)", SC[0], v(V["celltag_multi"]["fit_cells"]))
def ev_time(half, title, dtitle, node, fmt, alltxt):
    ev.append(dict(half=half, kind="group", label=title, sup="e", vals=[None] * 4, draft=dtitle))
    bt = node["cells_by_time"]; sp = [v(node["cells_by_split"][s]) for s in ("train", "val", "test")]
    for t in sorted(bt, key=float): ev.append(dict(half=half, kind="item", label=fmt(t), sup="", vals=[None, None, None, v(bt[t])], draft=fmt(t)))
    gate(f"{title.split(',')[0]}: cells over times = cells over splits", sum(v(bt[t]) for t in bt), sum(sp))
    ev.append(dict(half=half, kind="all", label=alltxt, sup="", vals=sp + [sum(sp)], draft=alltxt))
ev_time("R", "Veres, human stem-cell-derived islets", "Veres, human stem-cell-derived islets", V["veres"], lambda t: f"Day {float(t):g}", "All days")
ev_time("R", "ZESTA, zebrafish embryos, Stereo-seq bins", "ZESTA, zebrafish embryos, Stereo-seq bins", V["zesta"], lambda t: f"{float(t):g} hpf", "All times")
gate("ZESTA: 13,166 bins (Methods)", ev[-1]["vals"][3], 13166)
for half, hi in (("L", 0), ("R", 1)):
    seq = [LINES[k] for k in sorted(LINES) if k[1] == hi and 240 <= k[0] <= 376]
    sec = None; found = {}
    for s in seq:
        for r in ev:
            if r["half"] == half and r["kind"] == "group" and s.startswith(r["draft"]): sec = r["draft"]
        for r in ev:
            if r["half"] == half and r["kind"] != "group" and (s == r["draft"] or s.startswith(r["draft"] + " ")):
                key = (sec, r["draft"]); found.setdefault(key, nums(s[len(r["draft"]):]))
    cur = None
    for r in ev:
        if r["half"] != half: continue
        if r["kind"] == "group": cur = r["draft"]; continue
        want = [x for x in r["vals"] if x is not None]
        gate(f"draft: {cur.split(',')[0]} {r['draft']}", found.get((cur, r["draft"])), want)
# ---- fate endpoints and classes ----
WN, CM = V["weinreb"], V["celltag_multi"]
fate = [dict(label="LARRY, day 6 (primary)", draft="Weinreb, day 6 (primary)", vals=[v(WN["test_clones"]["day6"]), v(WN["test_sources"]["day6"]), v(WN["calibration_units"]["day6"])]),
        dict(label="LARRY, day 4", draft="Weinreb, day 4", vals=[v(WN["test_clones"]["day4"]), v(WN["test_sources"]["day4"]), v(WN["calibration_units"]["day4"])]),
        dict(label="CellTag-multi, day 21", draft="CellTag-multi, day 21", vals=[v(CM["test_clones_day21"]), v(CM["test_sources_day21"]), v(CM["calibration_units"])])]
for r in fate: gate(f"draft: {r['draft']}", draft_row(r["draft"], 0, 340, 370)[0], r["vals"])
gate("LARRY fate classes (values.json, six)", WN["fate_classes"], ["Undifferentiated", "Neutrophil", "Monocyte", "Baso/Mast/Eos", "Meg/Erythroid", "Lymphoid/DC"])
gate("CellTag-multi fate classes (values.json, three)", CM["fate_classes"], ["dead-end", "reprogrammed", "transition"])
# footnote numbers
gate("cap: at most 19 days", v(Y["max_transition_days"]), 19.0)
fa = " ".join(LINES[k] for k in sorted(LINES) if 414 <= k[0] <= 418); fc = " ".join(LINES[k] for k in sorted(LINES) if 426 <= k[0] <= 430)
gate("draft footnote a: 19 days, 4 of the 15 pairs, 1,835 of 1,846", [int(x.replace(",", "")) for x in re.findall(r"\d[\d,]*", fa) if x not in ("5",)],
     [19, v(mar["transitions_kept_by_cap"]), v(mar["transitions"]), 2022, v(Y["transitions_after_cap"]), v(Y["transitions_total"])])
gate("draft footnote c: 4,171 removed, 88,390 before", [int(x.replace(",", "")) for x in re.findall(r"\d[\d,]*", fc)], [v(dd["removed"]), v(dd["fit_cells_before"])])
# ---- write (only when every gate passes) ----
assert all(g[3] for g in G), "a gate failed; nothing written"
os.makedirs(D, exist_ok=True)
with open(OUTS[0], "w", newline="") as f:
    w = csv.writer(f); w.writerow(["kind", "label", "label_sup", "system", "enc_train", "enc_val", "dyn_train", "dyn_val", "time_pairs", "sup_enc_train", "sup_enc_val", "sup_dyn_train", "sup_dyn_val", "sup_time_pairs"])
    for r in rows: w.writerow([r["kind"], r["label"], r["label_sup"], r["system"]] + ["" if x is None else x for x in r["vals"]] + r["sups"])
with open(OUTS[1], "w", newline="") as f:
    w = csv.writer(f); w.writerow(["half", "kind", "label", "sup", "train", "val", "test", "total"])
    for r in ev: w.writerow([r["half"], r["kind"], r["label"], r["sup"]] + ["" if x is None else x for x in r["vals"]])
with open(OUTS[2], "w", newline="") as f:
    w = csv.writer(f); w.writerow(["label", "test_clones", "test_sources", "calibration_clones"])
    for r in fate: w.writerow([r["label"]] + r["vals"])
with open(OUTS[3], "w", newline="") as f:
    w = csv.writer(f); w.writerow(["item", "got", "want", "pass"]); w.writerows(G)
n = sum(bool(g[3]) for g in G); print(f"gates: {n} of {len(G)} pass"); assert n == len(G)
