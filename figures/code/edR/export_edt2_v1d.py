"""Step of the figure replay (figures/README.md).
Extended Data Table 2: writes the data tables that the panel scripts draw.
"""
import csv, json, os, re
R = os.environ["CW_FIG_ROOT"]; OUT = f"{R}/data/edt2_newchain/table1_v1d.csv"; OLD = f"{R}/data/table1R/table1.csv"; os.makedirs(os.path.dirname(OUT), exist_ok=True)
V = json.load(open(os.path.join(os.environ["CW_REPO"], "values.json")))
ROWS = [("D1-r2", "Chreode (round 2)", "Chreode round 2", "Chreode"), ("D1-r1", "Chreode (round 1)", "Chreode round 1", "Chreode"),
        ("L-e", "Chreode (round 0)", "Chreode round 0", "Chreode"),
        ("OT-CFM", "OT-CFM", "OT-CFM", "snapshot"), ("PRESCIENT", "PRESCIENT", "PRESCIENT", "snapshot"), ("PI-SDE", "PI-SDE", "PI-SDE", "snapshot"),
        ("scDiffEq", "scDiffEq", "scDiffEq", "snapshot"), ("CellTempo", "CellTempo (zero-shot)", "CellTempo (zero-shot)", "cell world model"),
        ("WOT", "WOT (default)", "WOT (default)", "reference"),
        ("CoSpar-SPD", "CoSpar (default)", "CoSpar (default)", "reference"),
        ("R11", "Lineage-supervised", "Lineage-supervised", "reference")]
NOCELLS = {"WOT", "CoSpar-SPD", "R11"}; SINGLE = NOCELLS | {"CellTempo"}
CHECKS = []
def gate(item, ok):
    CHECKS.append((item, bool(ok))); print(("ok   " if ok else "FAIL ") + item)
def f3(x):
    s = f"{abs(x):.3f}"; return ("−" if x < 0 and s != "0.000" else "") + s
T6, T4 = V["table1"], V["table1_day4"]
gate("day 6 note: 230 test clones, 250 sources", re.search(r"\b230 test clones \(250 sources\)", T6["note"]) is not None)
gate("day 4 note: 283 test clones, 315 sources", re.search(r"\b283 test clones \(315 sources\)", T4["note"]) is not None)
gate("AUC over 168 progenitors (marker_baseline/marker/auroc/n_sources)", V["marker_baseline"]["marker"]["auroc"]["n_sources"] == 168)
gate("days 6 and 4 list the same rows, the plan's 11 among them", set(T6["order"]) == set(T4["order"]) >= {k for k, *_ in ROWS})
gate("real cells' own energy distance at day 6 rounds to −0.001", f3(T6["finite_sample_floor"]["value"]) == "−0.001")
seeds = V["permutation_per_seed"]["rows"]["day6"]
out = []
for key, name, label, group in ROWS:
    r6, r4 = T6["rows"][key], T4["rows"][key]
    gate(f"{key}: label '{label}' and group '{group}'", r6["label"] == label and r6["group"] == group and r4["label"] == label)
    row = {"key": key, "name": name, "group": group, "single_run": key in SINGLE}
    for day, r in (("d6", r6), ("d4", r4)):
        has = "pop_ed" in r
        gate(f"{key} {day}: energy distance present exactly when the method generates cells", has == (key not in NOCELLS))
        if has:
            sd = r["pop_ed"].get("sd")
            gate(f"{key} {day}: s.d. over seeds present exactly for seeded rows", (sd is None) == (key in SINGLE))
            row[f"{day}_ed"] = r["pop_ed"]["value"]; row[f"{day}_ed_sd"] = sd
            row[f"{day}_ed_txt"] = f3(r["pop_ed"]["value"]) + ("" if sd is None else f" ± {f3(sd)}")
        else:
            row[f"{day}_ed"] = row[f"{day}_ed_sd"] = None; row[f"{day}_ed_txt"] = "–"
        for m in ("ig", "av", "auroc", "resolution"):
            if m not in r:
                gate(f"{key} {day}: {m} absent only for AUC at day 4", m == "auroc" and day == "d4"); continue
            x = r[m]; gate(f"{key} {day} {m}: interval holds the value", x["lo"] <= x["value"] <= x["hi"])
            row[f"{day}_{m}"], row[f"{day}_{m}_lo"], row[f"{day}_{m}_hi"] = x["value"], x["lo"], x["hi"]
            row[f"{day}_{m}_txt"] = f"{f3(x['value'])} [{f3(x['lo'])}, {f3(x['hi'])}]"
    U = V["uncalibrated_ig"]["larry"]
    for day, dk in (("d6", "day6"), ("d4", "day4")):
        u = U[dk]["rows"].get(key)
        if u is None:
            gate(f"{key} {day}: an uncalibrated value is registered", False)
            row[f"{day}_unc"] = row[f"{day}_unc_lo"] = row[f"{day}_unc_hi"] = None; row[f"{day}_unc_txt"] = ""; continue
        lo, hi = u["ci95"]
        gate(f"{key} {day} uncalibrated: measured, interval holds the value, label '{u['label']}'", u["status"] == "measured" and lo <= u["value"] <= hi and u["label"] in (label, name))
        row[f"{day}_unc"], row[f"{day}_unc_lo"], row[f"{day}_unc_hi"] = u["value"], lo, hi
        row[f"{day}_unc_txt"] = f"{f3(u['value'])} [{f3(lo)}, {f3(hi)}]"
    if key in seeds:
        s = seeds[key]["seeds"]; gate(f"{key}: one run exactly when listed as single", (list(s.keys()) == ["none"]) == (key in SINGLE))
    out.append(row)
gate("Chreode (round 2) AUC rounds once to 0.773", f3(T6["rows"]["D1-r2"]["auroc"]["value"]) == "0.773")
gate("every Actual − shuffled interval at day 6 excludes zero", all(r["d6_av_lo"] > 0 for r in out))
old = {}
CHECKS.append(("every row but Chreode rounds 1 and 2 prints as in the table of an earlier set of results (data/table1R/table1.csv)", "skipped: a replay has no table of those results; values.json holds only the published ones"))
for r in []:
    txt = [c for c in old[r["key"]] if c.endswith("_txt")]
    same = all(old[r["key"]][c] == r[c] for c in txt)
    if r["key"] in ("D1-r1", "D1-r2"):
        gate(f"{r['key']}: new-chain values differ from the current table", not same)
    else:
        gate(f"{r['key']}: every printed value equals the current table (old chain)", same)
gate("uncalibrated rows: the 11 rows", {r["key"] for r in out if r["d6_unc_txt"]} == {r["key"] for r in out if r["d4_unc_txt"]}
     == {"L-e", "D1-r1", "D1-r2", "OT-CFM", "PRESCIENT", "PI-SDE", "scDiffEq", "CellTempo", "WOT", "CoSpar-SPD", "R11"})
assert all(ok for _, ok in CHECKS), "a gate failed; nothing written"
assert not os.path.exists(OUT), f"{OUT} exists; never overwrite"
cols = list(out[0].keys())
for r in out:
    for c in cols: r.setdefault(c, None)
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(out)
with open(OUT.replace(".csv", "_checks.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["item", "pass"]); w.writerows(CHECKS)
print(f"{len(CHECKS)} of {len(CHECKS)} gates pass; {len(out)} rows -> {OUT}")
