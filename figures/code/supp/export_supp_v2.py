"""python supp/export_supp_v2.py <table>        table: 1, 2 or 3      (CW_FIG_ROOT = the root, CW_REPO = the repository)

Step of the figure replay (figures/README.md).
Supplementary Table 1: writes the data tables that the panel scripts draw.
Supplementary Table 2: writes the data tables that the panel scripts draw.
Supplementary Table 3: writes the data tables that the panel scripts draw.
"""
from __future__ import annotations

import csv
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "common"))

ROOT, REPO = Path(os.environ["CW_FIG_ROOT"]), Path(os.environ["CW_REPO"])
VALUES = REPO / "values.json"
CAPABILITY = REPO / "results/readings/supplementary_table1/survey/capability.csv"
OUT = ROOT / "data/supp"
MINUS = "−"
GATES: list[tuple] = []


def gate(item: str, got, want) -> bool:
    ok = got == want
    GATES.append((item, got, want, "pass" if ok else "FAIL"))
    if not ok:
        print(f"FAIL {item}: got {got!r}, want {want!r}")
    return ok


def f3(x: float) -> str:
    return f"{x:.3f}".replace("-", MINUS)


def f2(x: float) -> str:
    return f"{x:.2f}".replace("-", MINUS)


def thou(s: str) -> str:
    """Integer settings of four or more digits with thousands separators, as the table prints them."""
    return f"{int(s):,}" if re.fullmatch(r"\d{4,}", s) else s


def write(table: int, block: str, header: list[str], rows: list) -> None:
    p = OUT / f"supptable{table}_v2_{block}.csv"
    if p.exists():
        sys.exit(f"{p} exists; never overwrite")
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


# ---------------------------------------------------------------- Table 1
GROUPS = [("Transport and Markov chains", ["WOT", "moscot", "CellRank 1", "CellRank 2", "CoSpar (state only)", "CoSpar (with clones)", "LineageOT", "GENOT"]),
          ("Learned dynamics", ["PRESCIENT", "PI-SDE", "scDiffEq", "Dynamo", "TIGON", "MIOFlow", "TrajectoryNet", "OT-CFM", "OT-MFM", "WFR-MFM"]),
          ("This paper", ["Chreode (this paper)"])]
PRINTED = {"CoSpar (state only)": "CoSpar (state only)", "CoSpar (with clones)": "CoSpar (with clones)", "Chreode (this paper)": "Chreode"}
OURS = "Chreode (this paper)"
PROPERTIES = [("C1", "Unpaired snapshots"), ("C2", "Several outcomes"), ("C3", "Fate without lineage"), ("C4", "Per-cell fate"),
              ("C5", "Unseen cells without re-solving"), ("C6", "Cross-study pretraining"), ("C7", "Growth, death"),
              ("C8", "Lineage evaluation"), ("C9", "No velocity or labelling"), ("C10", "Public code")]
INVERTED = {"C9": "Needs extra measurements such as RNA velocity or metabolic labelling"}     # the survey asks whether extra measurements are needed; the table prints "no... needed"
FLIP = {"Y": "N", "N": "Y", "P": "P"}


def table1() -> None:
    with open(CAPABILITY, newline="", encoding="utf-8") as f:
        cap = list(csv.DictReader(f))
    methods = list(dict.fromkeys(r["method"] for r in cap))
    gate("capability.csv: columns", list(cap[0].keys())[:5], ["method", "paper", "column_id", "column_name", "value"])
    gate("every method of capability.csv is placed once in the groups", sorted(m for _, ms in GROUPS for m in ms), sorted(methods))
    gate("properties", sorted({r["column_id"] for r in cap}, key=lambda c: int(c[1:])), [c for c, _ in PROPERTIES])
    score = {}
    for r in cap:
        score.setdefault((r["method"], r["column_id"]), []).append(r["value"])
    gate("one score per method and property", sorted({len(v) for v in score.values()}), [1])
    gate("every method scored on every property", len(score), len(methods) * len(PROPERTIES))
    gate("scores are Y, P or N", {r["value"] for r in cap} <= {"N", "P", "Y"}, True)
    for c, name in INVERTED.items():
        gate(f"property {c} asks whether extra measurements are needed (printed inverted)", {r["column_name"] for r in cap if r["column_id"] == c}, {name})
    paper = {}
    for r in cap:
        paper.setdefault(r["method"], set()).add(r["paper"])
    gate("one publication per method", sorted({len(v) for v in paper.values()}), [1])
    rows = []
    for g, ms in GROUPS:
        for m in ms:
            pub = "This paper" if m == OURS else next(iter(paper[m])).split("; ")[0]      # the survey's PMC, arXiv and bioRxiv identifiers are not printed
            marks = [FLIP[score[(m, c)][0]] if c in INVERTED else score[(m, c)][0] for c, _ in PROPERTIES]
            rows.append([g, PRINTED.get(m, m), pub] + marks + [m])
    write(1, "capability", ["group", "method", "publication"] + [h for _, h in PROPERTIES] + ["capability.csv method"], rows)
    gate("rows written", len(rows), len(methods))


# ---------------------------------------------------------------- Table 2
DROP = {"benchmark", "space", "task", "train"}
ARMS = [("otcfm", "OT-CFM"), ("otmfm", "OT-MFM"), ("wfrmfm", "WFR-MFM"), ("pisde", "PI-SDE"), ("prescient", "PRESCIENT")]
SECTIONS = ["pinned", "settings_seed0", "checkpoint_reselection_energy", "prescient_zesta_learning_rate", "scdiffeq"]     # what the table reads
STUDIES = [("weinreb", "LARRY"), ("veres", "Veres"), ("zesta", "ZESTA")]


def pinned_row(m: str, e: dict) -> list:
    code, runner = e["code"], ""
    if "; runner " in code:
        code, runner = code.split("; runner ")
        runner = runner.strip("`")
    repos, commits = [], []
    for c in code.split("; "):                                                        # one source, or several ("a `..`; b `..`"), each on a line
        mm = re.fullmatch(r"(\S+) `([0-9a-f]{40})`", c)
        if mm:
            repos.append(mm.group(1))
            commits.append(mm.group(2))
        else:                                                                         # a package and its release
            gate(f"{m}: {c!r} is a package and its release", len(c.split(" ")), 2)
            repos.append(c.split(" ")[0])
            commits.append(c.split(" ")[1])
    env = e["environment"]
    if env == "the environment above":
        env = "shared with Chreode"                      # the environment above in values.json is Chreode's, which the table does not print
    elif env in ("its own environment", "their own environments"):
        env = "own environment"
    else:
        mm = re.fullmatch(r"its own: `([^`]+)` \((.+)\)", env)
        env = f"own: {mm.group(2)}; {mm.group(1)}" if mm else env
    return [m, repos + ([f"runner: {runner}"] if runner else []), commits, env]


def table2() -> None:
    import supp_table2_celltempo_v1 as CT
    values = json.loads(VALUES.read_text())
    V = values["ed_table2"]
    gate("ed_table2: the sections the table reads are there", [s for s in SECTIONS if s not in V], [])
    main, groups = [], []
    for m, e in V["pinned"].items():
        g = re.fullmatch(r"(.+) \((.+ only)\)", m)
        if g:
            names = g.group(1).split(", ")
            codes = e["code"].split("; ")
            gate(f"{m}: one code entry per method", len(codes), len(names))
            gate(f"{m}: environment", e["environment"], "their own environments")
            rows = []
            for n, c in zip(names, codes):
                repo, commit = re.fullmatch(r"(\S+) `([0-9a-f]{40})`", c).groups()
                gate(f"{m}: {n} is the repository's name", repo.split("/")[1], n)
                rows.append(["", n, [repo], [commit], "own environment", f"ed_table2.pinned[{m!r}]"])
            groups.append([g.group(2), "", [], [], "", f"ed_table2.pinned[{m!r}]"])
            groups += rows
        elif m == CT.METHOD:
            r = CT.row_of(values)
            main.append(["", r["method"], r["code"], r["commit"], r["environment"], f"ed_table2.pinned[{m!r}] (supp_table2_celltempo_v1.row_of)"])
        else:
            main.append([""] + pinned_row(m, e) + [f"ed_table2.pinned[{m!r}]"])
    pin = main + groups
    commits = [c for r in pin for c in r[3] if c]
    gate("commits printed are 40 hexadecimal characters or a release", [c for c in commits if not re.fullmatch(r"[0-9a-f]{40}|\d+(\.\w+)+", c)], [])
    write(2, "pinned", ["group", "method", "code", "commit_or_release", "environment", "values.json"],
          [[r[0], r[1], "\n".join(r[2]), "\n".join(r[3]), r[4], r[5]] for r in pin])

    # Training settings, seed 0: one line per method, the same on the three studies but PRESCIENT's learning rate on ZESTA
    S = V["settings_seed0"]
    def same(arm, studies, ignore=()):
        base = {k: v for k, v in S[arm][studies[0]].items() if k not in ignore}
        return all({k: v for k, v in S[arm][s].items() if k not in ignore} == base for s in studies[1:])
    for arm, name in ARMS[:4]:
        gate(f"{name}: the same settings on the three studies (but the benchmark's name)", same(arm, [s for s, _ in STUDIES], ("benchmark",)), True)
    w, z = S["prescient"]["weinreb"], S["prescient-lr0.0025"]["zesta"]
    gate("PRESCIENT: the same settings on LARRY and Veres", same("prescient", ["weinreb", "veres"]), True)
    gate("PRESCIENT on ZESTA differs from LARRY's only in train_lr", sorted(k for k in w if w[k] != z.get(k)), ["train_lr"])
    gate("keys left out are identifiers and arm selectors", sorted({k for a in [a for a, _ in ARMS] + ["prescient-lr0.0025"] for st in S[a].values() for k in st if k in DROP}),
         sorted(DROP))
    def line(d, zesta=None):
        return ", ".join(f"{k} {thou(v)}" + (f" (ZESTA {zesta[k]})" if zesta and zesta.get(k) != v else "") for k, v in d.items() if k not in DROP)
    sett = [[name, line(S[arm]["weinreb"], z if arm == "prescient" else None), f"ed_table2.settings_seed0.{arm}"] for arm, name in ARMS]
    write(2, "settings", ["method", "settings", "values.json"], sett)

    # Checkpoint selection: test energy distance, re-selected minus default
    C = V["checkpoint_reselection_energy"]
    ck = []
    for arm, name in (("pisde", "PI-SDE"), ("prescient", "PRESCIENT")):
        for s, _ in STUDIES:
            gate(f"checkpoint {name} {s} measured", C[s][arm]["status"], "measured")
        ck.append([name] + [f3(C[s][arm]["value"]) for s, _ in STUDIES] + [f"ed_table2.checkpoint_reselection_energy.<study>.{arm}"])
    write(2, "checkpoint", ["model"] + [n for _, n in STUDIES] + ["values.json"], ck)

    # PRESCIENT on ZESTA: the five single changes
    Z = V["prescient_zesta_learning_rate"]
    zr = []
    for k, c in Z["candidates"].items():
        (arg, new), = c["edit"].items()
        arg = arg.lstrip("-")
        v = c["mean_selected_validation"]["value"]
        zr.append([arg, w[arg], new, str(c["seeds_complete"]), "–" if v is None else f2(v), "chosen" if k == Z["chosen"] else "",
                   f"ed_table2.prescient_zesta_learning_rate.candidates.{k}"])
    full = [r for r in zr if r[3] == "3"]
    gate("the chosen change has the lowest mean cost among those whose three seeds all reach the full schedule",
         min(full, key=lambda r: float(r[4].replace(MINUS, "-")))[5], "chosen")
    gate("the chosen change is ZESTA's PRESCIENT learning rate of the settings", Z["candidates"][Z["chosen"]]["edit"], {"--train_lr": z["train_lr"]})
    write(2, "zesta", ["setting", "published", "changed_to", "seeds_reaching_full_schedule", "mean_validation_transport_cost", "note", "values.json"], zr)

    # scDiffEq
    D = V["scdiffeq"]
    pc, acc, ar = D["positive_control"], D["positive_control"]["accuracy"], D["positive_control"]["authors_released_runs"]
    m1 = re.match(r"scdiffeq \S+, the authors' Task-1 values as in v1 \((.+)\), (latent_dim .+), node-local training directory; (seeds [\d, ]+)$", D["model_and_training"])
    gate("scDiffEq: the settings string parsed", bool(m1), True)
    ch = D["changed_from_v1"]
    gate("scDiffEq: epochs and StepLR step are the authors' values", ["the authors' value" in ch["train_epochs"], "the authors' value" in ch["StepLR_step"]], [True, True])
    ep, st = ch["train_epochs"].split(" ")[0], ch["StepLR_step"].split(" ")[0]
    rl = re.fullmatch(r"one epoch is (\d+) steps on our pool \(the authors' (\d+)\), so ([\d,]+) epochs are ([\d,]+) steps \(v1: [\d,]+; the authors: ([\d,]+)\)", ch["note"])
    gate("scDiffEq: the run-length note parsed", bool(rl), True)
    gate("scDiffEq: the run length's epochs are the epochs run", rl.group(3), ep)
    gate("scDiffEq: steps = epochs x steps per epoch (ours, the authors')", [int(rl.group(4).replace(",", "")), int(rl.group(5).replace(",", ""))],
         [int(ep.replace(",", "")) * int(rl.group(1)), int(ep.replace(",", "")) * int(rl.group(2))])
    gate("scDiffEq: positive control reproduced", acc["verdict"], "reproduced")
    sc = [["Authors’ settings", m1.group(1).replace(" x ", " × ") + f", train_epochs {ep}, StepLR_step {st}", "ed_table2.scdiffeq.model_and_training, changed_from_v1"],
          ["Run length", f"one epoch is {rl.group(1)} steps on our training cells (the authors’ {rl.group(2)}), so {rl.group(3)} epochs are {rl.group(4)} steps "
                         f"(the authors’ {rl.group(5)})", "ed_table2.scdiffeq.changed_from_v1.note"],
          ["Our run", f"{m1.group(2)}, {m1.group(3)}", "ed_table2.scdiffeq.model_and_training"],
          ["Positive control", f"{f3(acc['value'])} [{f3(acc['ci95'][0])}, {f3(acc['ci95'][1])}]; seeds " + ", ".join(f3(x) for x in acc["per_seed"]),
           "ed_table2.scdiffeq.positive_control.accuracy"],
          ["Authors’ runs", f"{f3(ar['value'])} ± {f3(ar['sd'])}; mean ± s.d. of {ar['n']} runs", "ed_table2.scdiffeq.positive_control.authors_released_runs"]]
    write(2, "scdiffeq", ["item", "text", "values.json"], sc)

    # values in the fixed wording: the head of the ZESTA block and the note
    nt = re.match(r"(\w+)-class dominant-fate accuracy in the authors' (\d+)-PC representation", pc["note"])
    gate("scDiffEq: the positive control's note parsed", bool(nt), True)
    text = [["full_schedule_epochs", thou(w["train_epochs"]), "ed_table2.settings_seed0.prescient.weinreb.train_epochs"],
            ["positive_control_classes", nt.group(1), "ed_table2.scdiffeq.positive_control.note"],
            ["positive_control_components", nt.group(2), "ed_table2.scdiffeq.positive_control.note"],
            ["positive_control_cells", str(pc["n_test_cells"]), "ed_table2.scdiffeq.positive_control.n_test_cells"]]
    write(2, "text", ["key", "printed", "values.json"], text)


# ---------------------------------------------------------------- Table 3
HEADS = {"watermelon": "Watermelon", "notch1wt": "NOTCH1 wild type", "notch1ko": "NOTCH1 knockout", "emt": "EMT", "renge": "RENGE", "mosta": "MOSTA"}
ROWS3 = [("pretrained", "Chreode (pretrained)"), ("scratch", "Chreode (from scratch)"), ("pisde", "PI-SDE"), ("prescient", "PRESCIENT"),
         ("wfrmfm", "WFR-MFM"), ("otmfm", "OT-MFM"), ("otcfm", "OT-CFM")]
PUBLISHED = ["pisde", "prescient", "wfrmfm", "otmfm", "otcfm"]                  # the models the best published model is chosen from
NUMBER = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}


def table3() -> None:
    U = json.loads(VALUES.read_text())["suppds"]
    S = U["datasets"]
    gate("time courses with a column head", sorted(S), sorted(HEADS))
    for k, v in S.items():
        gate(f"{k}: the column head's words are in the time course's title", [x for x in HEADS[k].split() if x.lower() not in v["title"].lower()], [])
        gate(f"{k}: no row of the table is missing", [m for m, _ in ROWS3 if m in v["missing"] or m not in v["methods"]], [])
        gate(f"{k}: PRESCIENT is its published recipe, no seed rescued", (v["prescient_recipe"]["rescue"], v["prescient_recipe"]["rescued_seeds"]), (False, []))
        low = min(PUBLISHED, key=lambda m: v["methods"][m]["value"])
        gate(f"{k}: the best published model is the lowest mean of the five", v["readings"]["best_baseline"]["energy"], low)
        r = v["readings"]["pretrained_minus_best"]["energy"]
        gate(f"{k}: the difference is Chreode (pretrained) minus that model", (r["first"], r["second"]), ("pretrained", low))
        gate(f"{k}: seeds of every row and of the difference", sorted({len(v["methods"][m]["per_seed"]) for m, _ in ROWS3} | {len(r["per_seed"])}), [3])
    rows = [[name] + [f"{f3(S[k]['methods'][m]['value'])} ± {f3(S[k]['methods'][m]['sd'])}" for k in S] + [f"suppds.datasets.<column>.methods.{m}"]
            for m, name in ROWS3]
    write(3, "energy", ["method"] + [HEADS[k] for k in S] + ["values.json"], rows)
    names = dict(ROWS3)
    rd = lambda k: S[k]["readings"]["pretrained_minus_best"]["energy"]                                  # noqa: E731
    best = [["Best published model"] + [names[S[k]["readings"]["best_baseline"]["energy"]] for k in S] + ["suppds.datasets.<column>.readings.best_baseline.energy"],
            ["Difference"] + [f3(rd(k)["value"]) for k in S] + ["suppds.datasets.<column>.readings.pretrained_minus_best.energy.value"],
            ["95% CI"] + [f"[{f3(rd(k)['ci95'][0])}, {f3(rd(k)['ci95'][1])}]" for k in S] + ["suppds.datasets.<column>.readings.pretrained_minus_best.energy.ci95"]]
    write(3, "best", ["row"] + [HEADS[k] for k in S] + ["values.json"], best)
    n = len(rd(next(iter(S)))["per_seed"])
    text = [["time_courses", NUMBER[len(S)], "suppds.datasets (count)"], ["seeds", NUMBER[n], "suppds.datasets.<column>.methods.<row>.per_seed (count)"],
            ["degrees_of_freedom", str(n - 1), "seeds minus one (suppds.note: t 95 % intervals, df 2)"]]
    gate("the note of suppds names the intervals' degrees of freedom", f"(df {n - 1})" in U["note"], True)
    write(3, "text", ["key", "printed", "values.json"], text)


def main() -> None:
    if len(sys.argv) != 2 or sys.argv[1] not in ("1", "2", "3"):
        sys.exit(__doc__)
    t = int(sys.argv[1])
    OUT.mkdir(parents=True, exist_ok=True)
    {1: table1, 2: table2, 3: table3}[t]()
    p = OUT / f"supptable{t}_v2_gates.csv"
    if p.exists():
        sys.exit(f"{p} exists; never overwrite")
    with open(p, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([("item", "got", "want", "pass")] + GATES)
    bad = [g for g in GATES if g[3] != "pass"]
    print(f"Supplementary Table {t}: {len(GATES) - len(bad)} of {len(GATES)} gates pass -> {p.relative_to(ROOT)}")
    if bad:
        sys.exit(1)


if __name__ == "__main__":
    main()
