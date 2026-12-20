"""Step of the figure replay (figures/README.md).
Extended Data Fig. 4: checks drawn values against values.json.
"""
import csv, json, os, subprocess, sys
REPO = os.environ["CW_REPO"]
rev = "CW_REPO"
V = json.load(open(os.path.join(REPO, "values.json")))
P = list(csv.DictReader(open(os.path.join(os.environ["CW_FIG_ROOT"], "data/edR/ed4_b.csv"))))
KEY = {"LARRY": "weinreb", "Veres": "veres", "ZESTA": "zesta"}; PT = V["finetune"]["per_target"]
bad = 0; n = 0
for r in P:
    e = PT[KEY[r["system"]]][r["steps"]]
    rec = next(x for t, x in e.items() if abs(float(t) - float(r["time"])) < 1e-9)
    got = [float(r[k]) for k in ("value", "lo", "hi", "s0", "s1", "s2")]; want = [rec["value"], *rec["ci95"], *rec["per_seed"]]
    ok = all(abs(a - b) <= 1e-9 for a, b in zip(got, want)); bad += not ok; n += 1
    if not ok: print("FAIL", r["system"], r["time"], r["steps"], got, want)
tot = sum(len(e) for s in PT.values() for e in s.values())
print(f"values.json at {rev}: {n - bad} of {n} plotted rows equal the record (value, interval, three seeds); record holds {tot} rows")
sys.exit(1 if bad or n != tot or n != 56 else 0)
