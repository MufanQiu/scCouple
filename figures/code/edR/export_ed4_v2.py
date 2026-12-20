"""Step of the figure replay (figures/README.md).
Extended Data Fig. 4: writes the data tables that the panel scripts draw.
"""
import csv, json, os
import numpy as np
from scipy import stats

R = os.environ["CW_FIG_ROOT"]; O = f"{R}/data/edR"
V = json.load(open(os.path.join(os.environ["CW_REPO"], "values.json")))
SYS = ["weinreb", "veres", "zesta"]; NAME = {"weinreb": "LARRY", "veres": "Veres", "zesta": "ZESTA"}
CH = []; OUT = {}
def gate(item, ok, note=""):
    CH.append((item, bool(ok), note)); print(("ok   " if ok else "FAIL ") + item + (f"  ({note})" if note else ""))
def close(a, b, tol=1e-9): return bool(np.all(np.abs(np.asarray(a, float) - np.asarray(b, float)) <= tol))
tq = stats.t.ppf(0.975, 2)
def tint(d): d = np.asarray(d, float); m = d.mean(); h = tq * d.std(ddof=1) / np.sqrt(len(d)); return m, m - h, m + h
def rd(p): return list(csv.DictReader(open(f"{R}/data/fig2R/{p}")))

FD = V["frozen_detail"]
gate("frozen_detail arm names: PT-SL-s2xe+ pretrained backbone, R random backbone", FD["arm_names"] == {"PT-SL-s2xe+": "pretrained backbone", "R": "random backbone"})
# ---- a: frozen backbone -----------------------------------------------------------------------------------------------------------------
D2 = rd("d.csv"); DD = {(r["system"], r["contrast"]): r for r in rd("d_diff.csv")}
BUD = ["6000", "12000", "24000", "48000", "96000"]
ta, tb = [], []
for s in SYS:
    B = FD["benches"][s]["budgets"]
    gate(f"a {NAME[s]}: budgets 6,000-96,000 present (primary)", all(b in B and B[b]["primary"] for b in BUD))
    pt = B["6000"]["per_target_energy"]
    times = list(pt["PT-SL-s2xe+"].keys()); gate(f"a {NAME[s]}: same target times in both arms", times == list(pt["R"].keys()), ", ".join(times))
    for arm, k in [("pretrained", "PT-SL-s2xe+"), ("random", "R")]:
        m = np.mean([pt[k][t]["value"] for t in times])
        fig2 = np.mean([float(r["value"]) for r in D2 if r["system"] == NAME[s] and r["arm"] == arm])
        gate(f"a {NAME[s]} {arm}: mean over target times at 6,000 = Fig. 2d's mean (data/fig2R/d.csv)", close(m, fig2, 1e-9), f"{m:.4f}")
        gate(f"a {NAME[s]} {arm}: 6,000-step arm record = Fig. 2d's mean", close(B["6000"]["arms"][k]["energy"]["value"], fig2, 1e-9))
        ta += [{"system": NAME[s], "time": float(t), "arm": arm, "value": pt[k][t]["value"]} for t in times]
    for b in BUD:
        rec = B[b]["pretrained_minus_random"]["energy"]; m, lo, hi = tint(rec["per_seed"])
        gate(f"a {NAME[s]} {b}: paired t interval from the seeds = record", close([m, lo, hi], [rec["value"], *rec["ci95"]], 1e-9))
        pa = np.array(B[b]["arms"]["PT-SL-s2xe+"]["energy"]["per_seed"]) - np.array(B[b]["arms"]["R"]["energy"]["per_seed"])
        gate(f"a {NAME[s]} {b}: seed differences = pretrained seeds minus random seeds", close(pa, rec["per_seed"], 1e-9))
        tb.append({"system": NAME[s], "steps": int(b), "value": m, "lo": lo, "hi": hi, "s0": rec["per_seed"][0], "s1": rec["per_seed"][1], "s2": rec["per_seed"][2]})
    gate(f"a {NAME[s]} 6,000: difference = Fig. 2's frozen_minus_random (d_diff.csv)", close(tb[-5]["value"], float(DD[(NAME[s], "frozen_minus_random")]["value"]), 1e-9))
OUT["a_target"] = ta; OUT["a_budget"] = tb
gate("a every interval below 0 (pretrained backbone better at every budget)", all(r["hi"] < 0 for r in tb))
gate("a at 96,000: LARRY −0.072 [−0.101, −0.042] (record −0.10150; facts_neutral [T10] prints −0.102, a rounding slip)", [round(x, 3) for x in (tb[4]["value"], tb[4]["lo"], tb[4]["hi"])] == [-0.072, -0.101, -0.042])
gate("a [T10] at 96,000: Veres −0.324 [−0.499, −0.150], ZESTA −1.42 [−1.90, −0.94]",
     [round(x, 3) for x in (tb[9]["value"], tb[9]["lo"], tb[9]["hi"])] == [-0.324, -0.499, -0.150] and [round(x, 2) for x in (tb[14]["value"], tb[14]["lo"], tb[14]["hi"])] == [-1.42, -1.90, -0.94])
gate("a both arms positive (log axis)", min(r["value"] for r in ta) > 0)
# ---- b: pretrained minus from scratch at each target time ---------------------------------------------------------------------------
PT = V["finetune"]["per_target"]; CP = {(r["system"], r["steps"]): r for r in rd("c_paired.csv")}; C2 = rd("c.csv")
rows = []
for s in SYS:
    for b in ["250", "500", "1000", "2000"]:
        e = PT[s][b]; vals = []
        for t, rec in e.items():
            d = np.array(rec["pretrained"]) - np.array(rec["scratch"]); m, lo, hi = tint(d)
            gate(f"b {NAME[s]} {b} t={t}: seeds, paired t interval = record", close([*d, m, lo, hi], [*rec["per_seed"], rec["value"], *rec["ci95"]], 1e-4))
            rows.append({"system": NAME[s], "time": float(t), "steps": int(b), "value": rec["value"], "lo": rec["ci95"][0], "hi": rec["ci95"][1],
                         "s0": rec["per_seed"][0], "s1": rec["per_seed"][1], "s2": rec["per_seed"][2]})
            vals.append(rec["value"])
        gate(f"b {NAME[s]} {b}: mean over target times = Fig. 2c's paired value (c_paired.csv)", close(np.mean(vals), float(CP[(NAME[s], b)]["value"]), 1e-9))
        for arm in ["pretrained", "scratch"]:
            per = np.mean([np.mean(rec[arm]) for rec in e.values()])
            fig = np.mean([float(r["value"]) for r in C2 if r["system"] == NAME[s] and r["steps"] == b and r["arm"] == arm])
            gate(f"b {NAME[s]} {b} {arm}: mean over target times and seeds = Fig. 2c's mean (c.csv)", close(per, fig, 1e-9))
OUT["b"] = rows
lz = [(b, CP[("LARRY", b)]) for b in ["1000", "2000"]]
gate("legend: LARRY's 1,000- and 2,000-step intervals of Fig. 2c include 0", all(float(r["lo"]) < 0 < float(r["hi"]) for _, r in lz),
     "; ".join(f"{b}: {float(r['value']):.3f} [{float(r['lo']):.3f}, {float(r['hi']):.3f}]" for b, r in lz))
gate("b 14 target times x 4 budgets", len(rows) == 56)
# ---- c: data efficiency --------------------------------------------------------------------------------------------------------------
if "data_efficiency" in V:
    DE = V["data_efficiency"]; ROWS = DE["rows"]
    gate("c record: LARRY day 4 held out, baselines on all cells", DE["note"].startswith("Weinreb day 4 held out") and "baselines trained on all cells" in DE["note"])
    rows = []
    for arm, pat in [("pretrained", "PT-SL-s2xe+-f{:02d}"), ("scratch", "E-S-s2xe-f{:02d}")]:
        gate(f"c arm pattern {arm}", DE["arm_patterns"]["pretrained" if arm == "pretrained" else "from scratch"] == pat)
        for p in [5, 10, 25, 100]:
            rec = ROWS[pat.format(p)]; m, lo, hi = tint(rec["per_seed"])
            gate(f"c {arm} {p} %: mean, t interval from the seeds = record", close([m, lo, hi], [rec["value"], *rec["ci95"]], 1e-4))
            rows.append({"arm": arm, "pct": p, "value": rec["value"], "lo": rec["ci95"][0], "hi": rec["ci95"][1], "s0": rec["per_seed"][0], "s1": rec["per_seed"][1], "s2": rec["per_seed"][2]})
    OUT["c"] = rows
    for p in [5, 10, 25, 100]:
        rec = DE["pretrained_minus_scratch"][f"f{p:02d}"]["energy"]
        d = np.array(ROWS["PT-SL-s2xe+-f{:02d}".format(p)]["per_seed"]) - np.array(ROWS["E-S-s2xe-f{:02d}".format(p)]["per_seed"])
        gate(f"c {p} %: pretrained minus from scratch, seeds = record; interval includes 0", close(d, rec["per_seed"], 1e-9) and rec["ci95"][0] < 0 < rec["ci95"][1])
    base = []
    for r in ["prescient", "wfrmfm", "otcfm", "otmfm", "pisde"]:
        rec = ROWS[r]; gate(f"c baseline {r}: mean of seeds = record", close(np.mean(rec["per_seed"]), rec["value"], 1e-9))
        base.append({"row": r, "value": rec["value"], "lo": rec["ci95"][0], "hi": rec["ci95"][1], "s0": rec["per_seed"][0], "s1": rec["per_seed"][1], "s2": rec["per_seed"][2]})
        d = np.array(ROWS["PT-SL-s2xe+-f05"]["per_seed"]) - np.array(rec["per_seed"])
        gate(f"c pretrained at 5 % minus {r}: seeds = record", close(d, DE["pretrained_5pct_minus_baselines"][r]["energy"]["per_seed"], 1e-9))
    OUT["c_base"] = base
    gate("c levels at 100 %: from scratch 0.263, pretrained 0.296, PRESCIENT 0.208, WFR-MFM 0.286",
         [round(x, 3) for x in (rows[7]["value"], rows[3]["value"], base[0]["value"], base[1]["value"])] == [0.263, 0.296, 0.208, 0.286])
else:
    C_SKIP = "values.json has no data_efficiency (an analysis the paper does not report); ed4_c.csv and ed4_c_base.csv are not written"
    CH += [(g, "skipped", C_SKIP) for g in
           ["c record: LARRY day 4 held out, baselines on all cells"]
           + [g for arm in ("pretrained", "scratch")
              for g in [f"c arm pattern {arm}"] + [f"c {arm} {p} %: mean, t interval from the seeds = record" for p in (5, 10, 25, 100)]]
           + [f"c {p} %: pretrained minus from scratch, seeds = record; interval includes 0" for p in (5, 10, 25, 100)]
           + [g for r in ("prescient", "wfrmfm", "otcfm", "otmfm", "pisde")
              for g in (f"c baseline {r}: mean of seeds = record", f"c pretrained at 5 % minus {r}: seeds = record")]
           + ["c levels at 100 %: from scratch 0.263, pretrained 0.296, PRESCIENT 0.208, WFR-MFM 0.286"]]
    print(f"skip c: {C_SKIP}")

# ---- write -----------------------------------------------------------------------------------------------------------------------------
assert all(c[1] for c in CH), "a gate failed; nothing written"
os.makedirs(O, exist_ok=True)
for k, rr in OUT.items():
    p = f"{O}/ed4_{k}.csv"; assert not os.path.exists(p), f"{p} exists; never overwrite"
    with open(p, "w", newline="") as f: w = csv.DictWriter(f, fieldnames=list(rr[0].keys())); w.writeheader(); w.writerows(rr)
p = f"{O}/ed4_checks.csv"; assert not os.path.exists(p), f"{p} exists; never overwrite"
with open(p, "w", newline="") as f: w = csv.writer(f); w.writerow(["item", "pass", "note"]); w.writerows(CH)
print(f"{sum(c[1] is True for c in CH)} of {len(CH)} gates pass, {sum(c[1] == 'skipped' for c in CH)} skipped; wrote {', '.join('ed4_' + k for k in OUT)}")
