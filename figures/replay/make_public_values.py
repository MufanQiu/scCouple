"""Write the published values.json: every plotted and printed number of the paper, with provenance fields that name
published files.

values.json registers every plotted and printed number of the paper together with the file it was taken from, as that
file was named where the results were computed. This script writes the version that is published. Its input is the research
file without the entries of analyses that the paper does not show, which are taken out by key path before this script runs. In
the blocks it keeps, every number and every key stay as they are. It

- leaves out the top-level blocks that the paper does not use: those in DROP and every block whose `use` says that it
  is registered only;
- gives every provenance value its published name from a two-column TSV (original value, published name). Provenance
  values are the strings under keys that end in `src` (src, p_src, estimate_src, rescue_src, unit_src, ...) and under
  the path-valued keys in PATH_KEYS; an object under such a key is walked into;
- replaces a provenance value that names a file of the research records that is not published (a plan, run notes, a
  folder on the compute cluster) by a short description of what it named, which starts with 'not published: '
  (UNPUBLISHED). The key stays: no provenance field is removed;
- rewrites the notes that named the research process, internal runs or entries that are not in its input (NOTES; one entry
  rewrites the text of a rule, under the key text), keeping the words that figure scripts
  match in them (fig2N/panel_b_v3.R, fig3N/panel_c_v5.R, fig4N/panel_a_page4.R, edR/export_edt2_v1d.py,
  edN/export_table1_newchain_v1.py, supp/export_supp_v2.py).

UNPUBLISHED and NOTES identify the value they replace by the first 16 hexadecimal digits of the SHA-256 of its UTF-8
text, so that this script names none of them. A row of the TSV wins over an UNPUBLISHED entry. The script stops, writing
nothing, when a provenance value is neither in the TSV nor in UNPUBLISHED, when the TSV gives one value two names or a
name that is not a relative path, when an entry of NOTES matches no note, or when bias_map.background.src, which
code/replay/background_day2_v1.py opens under CW_REPO/results/, does not get its name from the TSV.

    python figures/replay/make_public_values.py <values.json> <map.tsv> <out.json> [--report <report.json>]

The TSV has no quoting; a first row 'src<TAB>path' is read as a header. The output has the input's indentation (values.json:
one space), ensure_ascii=False and a final newline; it is never written over an existing file. The report (JSON) gives the
counts per key and every changed value with its old text, so it names the research paths: it belongs with the research
records, not with the published files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

# Top-level blocks that the paper does not use, left out of the published file, and the reason.
DROP = {"data_efficiency": "an analysis that the paper does not report; its result files are not published"}
REGISTERED_ONLY = "registered only"              # a top-level block whose `use` starts with these words is left out too

PATH_KEYS = {"record", "source", "basis", "copy", "cluster", "joint", "fate_head", "record_head", "panel_b", "builder"}
NOT_PUBLISHED = "not published: "
BACKGROUND = ("bias_map", "background", "src")    # opened by code/replay/background_day2_v1.py under CW_REPO/results/

# Provenance values that name files which are not published: the description that replaces them, and the SHA-256
# (first 16 hexadecimal digits) of each value it replaces.
UNPUBLISHED = [
    ("not published: the score table on the compute cluster, of which copy is a published copy (sha256)",
     ["3f9199ec273d61bc", "6edd7c2b56267a38", "a13a96c8d9f3b165", "a82d08ce5cda9ff4", "c3c00cc478ed8563", "c47cea3518d87d85"]),
    ("not published: the joint-scoring output on the compute cluster (joint_sha256)",
     ["13822a31487399f2", "1b830283da1edd57", "23a398c96e982fcb", "653ee7edbb3b963b", "6aaf0e52a3b48b9f", "c9378510806d1fe3"]),
    ("not published: the result file in the research records; copy names a byte-identical published copy (sha256)",
     ["1c82f5a3d0c1948e", "28c5e8927b1417fa", "b0acb72f97d05008", "d5cf1ac1407094ac", "f28a4e56b04f586a", "f3d168562411e07c"]),
    ("not published: the first read's result file in the research records (sha256); every value in it is also in the second read's file",
     ["32b0d14c2f79ec39"]),
    ("not published: a copy of the first read's result file (sha256); every value in it is also in the second read's file",
     ["de77e4e358ec0bc3"]),
    ("not published: the run notes of the further time courses, which record the second read as a deviation",
     ["b2aecfc0e1ed06c1"]),
    ("not published: the protocol amendment for the MOSTA time course, which sets its unit (data.unit)",
     ["2ac505052e1c501b"]),
    ("not published: the submodule pins of the research repository and a check of the runs' checkouts: the runner of each of the 3 "
     "OT-MFM checkouts imports 5 files of metric-flow-matching (mfm) and 11 of conditional-flow-matching (torchcfm), all unchanged at "
     "those commits, and no other third-party file",
     ["c8f0f6a6239d2af1"]),
    ("not published: the submodule pin of the research repository and a check of the runs' checkouts: the three files at that commit, "
     "unchanged, in the checkouts of every PRESCIENT run (published recipe, ZESTA learning rate 0.0025), no import of the "
     "prescient package; gifford-lab/prescient: the environment notes of the research code and the protocol of the LARRY baselines (key "
     "classes and training function with the same syntax tree as src/train.py)",
     ["a2a578b8531fa9fb"]),
    ("not published: a read-only check of the wheel the positive control used, larry_dataset-0.1.0.dev5-py3-none-any.whl, sha256 "
     "e0f15acb327bc3a4ee2b3ef0ffcf7a78df3a66bf82696dde2ed36158c7d6a945, METADATA Name and Version, the same file on PyPI "
     "(https://pypi.org/project/LARRY-dataset/0.1.0.dev5/, uploaded 2025-05-18), the unpacked copy on sys.path equal to the wheel's "
     "RECORD (82 files); the research record of the scDiffEq runs (the wheel's sha256, bound before any score, and the packages of the "
     "addendum)",
     ["0e2816036cb37e11"]),
    ("not published: the research record of the CellTempo run (the model and environment of its plan, a uv virtual environment; the "
     "download record of the weights; the environment row of its notes)",
     ["bc2d809cad6b4ffb"]),
    ("not published: the plans of the per-cell fate runs, which fixed the rows of the branching analysis",
     ["69d1cc2be8f0246d"]),
    ("not published: the export folder of the per-cell fate scoring on the compute cluster (not a git checkout)",
     ["3c80f70062657ee6"]),
    ("not published: the record folder of the per-cell fate scoring on the compute cluster (not a git checkout)",
     ["52e17617c0166202"]),
    ("not published: the research record's table for panel b, beside the file of src",
     ["d01133f74bc6248d"]),
    ("not published: the script of the research figure repository that assembled this file",
     ["65220e6afa7eedee"]),
    ("not published: the environment notes of the research code, which gave the commit and the versions; the two paths the table "
     "prints are this code repository's experiments/baselines/wfrmfm_runner.py (its UPSTREAM_COMMIT is the commit, also listed in "
     "experiments/baselines/README.md) and environment/requirements-wfrmfm.txt (the versions)",
     ["e312405aba12eda0"]),
    ("not published: a research record of these time courses' cell counts; the same counts, per split and time, are in "
     "processed/<time course>/build.json (watermelon, notch1_wild_type, notch1_knockout)",
     ["0a11a111d8797965"]),
    ("not published: a research record of the baselines' parameter counts; every run of a baseline writes the same count as "
     "n_params in results/forecasting/<ot_cfm, ot_mfm or wfr_mfm>/<benchmark>/seed_<k>/summary.json",
     ["d68269450042efb9"]),
    ("not published: a research record of this rule; experiments/forecasting/further_time_courses.py in the code repository "
     "applies it",
     ["d1dc65a004402753"]),
]

# Notes that named the research process or internal runs: the new text, by the SHA-256 (first 16 hexadecimal digits) of
# the note it replaces.
NOTES = {
    "af555025ad17795e": (
        "Weinreb day 6, shared space with evaluation cells (s2xe), per-cell fate runs; Chreode rounds 1-2 at lambda* (chosen on "
        "validation cells; score_row names the row)."
    ),
    "4ac888f49b973fbc": (
        "rows named as in score.json (-L3: the lambda* rows, the self-coupling rounds at lambda* = 1); share_above_0 = share of joint "
        "resamples above 0."
    ),
    "ca8eab73f8a06350": (
        "budgets: post hoc check of the output-adapter reading on frozen backbones (Fig. 2f), made after that reading was "
        "seen (the Weinreb test clones were viewed many times, so these are development comparisons); 6,000 = the budget "
        "of Fig. 2f's runs, longer budgets without early stopping; Extended Data Fig. 4a draws pretrained_minus_random at "
        "each budget (paired t interval over three seeds); selected updates fall in the last tenth at every budget because "
        "the cosine schedule decays to 0, which says nothing about convergence; both arms still improve at 96,000. "
        "budget_r9_bootstrap is the 200-replicate training-cell bootstrap of Fig. 2f's runs: its mean (ZESTA -2.385) "
        "differs from the full-data point estimate (pretrained_minus_random at 6000, ZESTA -2.176). Energy distance per "
        "target time, three quantities: budgets.<key>.per_target_energy is the mean of the three head seeds' point "
        "estimates; budgets.<key>.per_target_energy_per_seed holds those three point estimates (value = that mean, with sd "
        "and per_seed; readings.json of the budget check, arms.<arm>.energy_per_target); frozen_per_target (6,000 updates, "
        "Fig. 2f's runs) is the mean and percentile interval of those runs' 200 hierarchical bootstrap replicates, not of "
        "the point estimates, so it differs from them (Weinreb day 4, pretrained backbone: 0.0327 against 0.0289)."
    ),
    "fd6b19f02fb77592": (
        "s2xe; r = (D_pretrained - D_scratch) / D_scratch per task (negative favours pretraining); the pooled test is the rule written "
        "down before the results were seen (two-sided Wilcoxon over 17 tasks, stratified bootstrap of the mean r)."
    ),
    "35939925acc60390": (
        "Training-cell reference cut of each target time scaled about its mean, x -> m + c (x - m) with c = sqrt(key): the keys of scale "
        "are c^2, so the variance ratio at key k is k times its value at key 1 (checked to 1e-5); scored against the target cut, mean "
        "over target times. The result file's own description ('what') writes the map without saying that its grid is c^2."
    ),
    "57a18d659d49520c": (
        "the marker score's own cells use day-2 gene expression only (space none); p_one_sided in the observed direction (the AUROC "
        "against 0.5); round 2 = round 2 of the self-coupling rounds (lambda* = 1), three seeds."
    ),
    "e3350fe0f6a17555": (
        "LARRY: r of the predicted neutrophil share with the clone's observed neutrophil share (clone resamples); round 2 = round 2 of "
        "the self-coupling rounds (lambda* = 1), three seeds; p_one_sided in the observed direction."
    ),
    "c954d58956a0c003": (
        "Small Chreode: the DiT at width 64, depth 3, one head (head dimension 64 as in every core size), everything else as the from-scratch model (E-S-s2xe, the 41.3M control); "
        "random initialization, each benchmark separately, 20,000 updates without early stopping, checkpoint by validation energy; "
        "learning rate chosen on seed 0 from 1e-4, 3e-4, 1e-3 by the lowest validation energy (edge true: the choice lies at the grid's "
        "edge), seeds 1 and 2 at the chosen rate; K = 8 samples per test source, scored on the fixed test targets of the s2xe "
        "forecasting runs. small: mean, s.d. and per-seed scores of the three seeds. readings: p_one_sided in the observed direction; "
        "p_thread is the one-sided p in the direction written down before the results were seen, thread_direction: lower for "
        "minus_best_baseline (the small model below the best own-loss baseline), higher for minus_control (the small model above the "
        "41.3M control, i.e. capacity helps); the intervals contain training-seed variation only. small_minus: the small model minus "
        "each arm (scratch = the 41.3M control, pretrained and the five own-loss baselines; Extended Data Fig. 3c draws the "
        "differences from the five baselines), paired by seed number as readings, p_one_sided in the observed direction. "
        "best_baseline_over_small / _over_control: ratio of the three-seed mean energy distances; retained_gap: (best baseline - small) / (best baseline - control). The comparisons and "
        "their directions were written down before the results were seen; in the Extended Data."
    ),
    "8b3bdedaab340150": (
        "Long-horizon forecasting (every later time from the earliest), joint scoring, three seeds; methods: mean, s.d. and per-seed "
        "values (energy distance; MMD^2, W2 and variance ratio in methods_mmd / _w2 / _variance_ratio); readings: paired by seed, t 95 % "
        "intervals (df 2), p_one_sided in the observed direction (p_record: the recorded p for 'first lower'), the intervals contain "
        "training-seed variation only; best_baseline is the lowest three-seed mean among the five own-loss baselines per metric. A row "
        "listed under missing has no value: write '-' for it."
    ),
    "f68a4ddc69af6a3f": (
        "the gene ranking was read on a compute node; the same code on the login node reproduced t7.json of the main self-coupling "
        "rounds exactly. Values as recorded."
    ),
    "559367cade6bb681": (
        "val: the validation split of the six time-series files; valx: one in eight cells of each scLTdb study, held out by a fixed "
        "permutation and never trained on (defined in the s2x encoder's plan); the two evaluation leaves are training cells only."
    ),
    "554621207a1416bc": (
        "cells_by_day_and_split is the view every method uses (after the protocol amendment: training and validation cells of test and "
        "excluded clones and technical-replicate partners of test cells removed); cells_by_day_and_split_original is the cell-level "
        "split before that removal."
    ),
    "929113cd9404608f": (
        "chosen on validation cells only, in the s2x space; s2xe keeps it: the original learning rate 0.005 diverged in all three seeds "
        "there too."
    ),
    "47f8474ee399ba0d": (
        "settings from the bound command lines of the time-series runs (gates/baseline-argv.json, s2xe paths), without input and output "
        "locations, seeds, device, logging and checkpoint-saving cadence."
    ),
    "e37de21328ae5c2d": (
        "computed by the branching code of the per-cell fate runs with scDiffEq added (its own sampling stream, position 8); "
        "the other rows reproduce t6.json"
    ),
    "5f3f57fdfd663549": (
        "Weinreb day 6 test sources (250), 64 samples each; clones size-matched (per-cell fate runs, branching table t6.json)."
    ),
    "218a8ff5847d543a": (
        "Weinreb day 6, calibrated IG per relative, s2xe: calibrated_ig and the other metrics from score.json of the per-cell fate runs "
        "(round 2 at lambda*, clone bootstrap 95 % intervals, p_one_sided in the observed direction); joint "
        "bootstrap from its diagnostics; dominant-fate accuracy from the fate splits of the same runs (fate_splits.py)."
    ),
    "f29d1dda6a7ae48f": (
        "Every later observed time point predicted from the earliest; energy distance, MMD^2, W2 and variance ratio, mean and s.d. of "
        "three seeds (s2xe); readings: three-seed paired differences with t intervals (df 2) from readings-s2xe.json of the time-series "
        "runs."
    ),
    "8de1f5028e8d99c1": (
        "every value here is the first read's: the later read returned all 373 entries of the earlier table unchanged "
        "(cpu/suppds_check.py)"
    ),
    "7b2aad3742e8eb65": (
        "PRESCIENT runs the accepted recipe (lr 0.005) first. If any seed diverges (training stops before its budget, or a "
        "saved checkpoint has non-finite weights), every seed is run again with ZESTA's fix, lr 0.0025 (the one of five "
        "single changes chosen on validation cells for ZESTA; no new search), and that is the PRESCIENT row; a seed that "
        "diverges at lr 0.0025 is selected by the usual validation rule among its checkpoints saved before (rescue row, "
        "outside the best-baseline pool, as in s2xe-dyn). The lr 0.005 runs are kept as a descriptive row. The decision "
        "uses training behaviour only; no test cell is read."
    ),
    "f09a19851cc17bf6": (
        "s2xe, time-series runs (fixed budgets: exports/fixed-budget-s2xe-per-seed.csv; full schedule: results/joint)."
    ),
    "43410126b4f8c041": (
        "Weinreb, s2xe, per-cell fate runs (scDiffEq retrained on the same training cells as the other rows)."
    ),
    "e1965fdb407f5e72": (
        "Weinreb day 6, 230 test clones; zero-shot CellTempo scored by the scorer of the per-cell fate runs after the protocol "
        "amendment; intervals are 95 % clone bootstrap; one draw of trajectories."
    ),
    "ae0a8f7c541db915": (
        "the 1,000 test start cells with the exact probability of fate X (x < 0 at t = 4) from 4,000 paths each; copied from the working "
        "folder of the toy runs, both files checked against the sha256 in data-build.json (cpu/toy_starts.py)"
    ),
    "d69bb1b94253967d": (
        "Toy double well, 1,000 test start cells with exact fate probabilities; calibrated IG in nats over the population prior, ceiling "
        "0.200; three seeds. The unfavourable share for Chreode is recorded here."
    ),
    "ec564b5fe7fd29c4": (
        "coarse classes of the 64 day-6 samples; the deterministic landscape and round 1 share the round-1 table, the self-coupling "
        "rounds at lambda* = 1, seed 0"
    ),
}


def sha16(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def show(path: tuple) -> str:
    return "".join(f"[{k}]" if isinstance(k, int) else (f".{k}" if i else str(k)) for i, k in enumerate(path))


def read_map(tsv: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for n, line in enumerate(tsv.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        cols = line.split("\t")
        if len(cols) != 2:
            sys.exit(f"{tsv}:{n}: expected two tab-separated columns, found {len(cols)}")
        old, new = cols
        if n == 1 and (old, new) == ("src", "path"):
            continue
        if not new or new.startswith("/") or "\\" in new or re.search(r"\s", new) or ".." in new.split("/"):
            sys.exit(f"{tsv}:{n}: the published name {new!r} is not a relative path")
        if old in out and out[old] != new:
            sys.exit(f"{tsv}:{n}: {old!r} is mapped to {out[old]!r} and to {new!r}")
        out[old] = new
    return out


def is_provenance(key) -> bool:
    return isinstance(key, str) and (key.endswith("src") or key in PATH_KEYS)


class Rewrite:
    def __init__(self, mapping: dict[str, str]):
        self.mapping = mapping
        self.unpublished = {k: d for d, ks in UNPUBLISHED for k in ks}
        self.changes: list[dict] = []
        self.unresolved: list[tuple] = []
        self.map_used: set[str] = set()
        self.unpublished_used: set[str] = set()
        self.notes_used: set[str] = set()
        self.counts: dict[str, dict[str, int]] = {}

    def count(self, key: str, how: str) -> None:
        self.counts.setdefault(key, {"published name": 0, "not published": 0})[how] += 1

    def value(self, v, path: tuple, key):
        """v under `key` (for a list element, the key of the list) at `path`."""
        if isinstance(v, dict):
            return {k: self.value(x, path + (k,), k) for k, x in v.items()}
        if isinstance(v, list):
            return [self.value(x, path + (i,), key) for i, x in enumerate(v)]
        if not isinstance(v, str):
            return v
        if is_provenance(key):
            if v in self.mapping:
                new, how = self.mapping[v], "published name"
                self.map_used.add(v)
            elif sha16(v) in self.unpublished:
                new, how = self.unpublished[sha16(v)], "not published"
                self.unpublished_used.add(sha16(v))
            else:
                self.unresolved.append((path, v))
                return v
            self.count(key, how)
            if new != v:
                self.changes.append({"path": show(path), "key": key, "how": how, "old": v, "new": new})
            return new
        if isinstance(key, str) and (key.endswith("note") or key == "text") and sha16(v) in NOTES:
            self.notes_used.add(sha16(v))
            self.changes.append({"path": show(path), "key": key, "how": "note", "old": v, "new": NOTES[sha16(v)]})
            return NOTES[sha16(v)]
        return v


def numbers(v) -> int:
    if isinstance(v, dict):
        return sum(numbers(x) for x in v.values())
    if isinstance(v, list):
        return sum(numbers(x) for x in v)
    return int(isinstance(v, (int, float)) and not isinstance(v, bool))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("values", type=Path, help="the research values.json")
    ap.add_argument("map", type=Path, help="TSV: original value, published name")
    ap.add_argument("out", type=Path, help="the published values.json to write (must not exist)")
    ap.add_argument("--report", type=Path, help="write a JSON report of every change (it names research paths)")
    a = ap.parse_args()
    if a.out.exists():
        sys.exit(f"{a.out} exists; this script does not overwrite")
    text = a.values.read_text(encoding="utf-8")
    values = json.loads(text)
    m = re.search(r"\n( +)\"", text)
    indent = len(m.group(1)) if m else None
    mapping = read_map(a.map)

    dropped = {}
    kept = {}
    for k, block in values.items():
        use = block.get("use") if isinstance(block, dict) else None
        if k in DROP or (isinstance(use, str) and use.startswith(REGISTERED_ONLY)):
            dropped[k] = {"why": DROP.get(k) or "its use says that it is registered only", "numbers": numbers(block)}
        else:
            kept[k] = block
    rw = Rewrite(mapping)
    new = rw.value(kept, (), None)

    problems = []
    if rw.unresolved:
        problems.append(f"{len(rw.unresolved)} provenance values are neither in {a.map} nor known as not published:\n  "
                        + "\n  ".join(f"{show(p)}: {v}" for p, v in rw.unresolved[:50]))
    unused_notes = sorted(set(NOTES) - rw.notes_used)
    if unused_notes:
        problems.append(f"{len(unused_notes)} entries of NOTES match no note of {a.values} (is it the file this script was written for?): "
                        + ", ".join(unused_notes))
    try:
        bg_old, bg_new = values, new
        for k in BACKGROUND:
            bg_old, bg_new = bg_old[k], bg_new[k]
    except (KeyError, TypeError):
        bg_old = None
    if bg_old is not None and mapping.get(bg_old) != bg_new:
        problems.append(f"{show(BACKGROUND)} has no published name in {a.map}; the replay opens it under CW_REPO/results/")
    if problems:
        sys.exit("\n".join(problems) + "\nnothing written")

    a.out.write_text(json.dumps(new, indent=indent, ensure_ascii=False) + "\n", encoding="utf-8")
    notes = [c for c in rw.changes if c["how"] == "note"]
    print(f"{a.out}: blocks left out: {', '.join(dropped) or 'none'}; provenance values: "
          + ", ".join(f"{k} {c['published name']} named, {c['not published']} described" for k, c in sorted(rw.counts.items()))
          + f"; {len(notes)} notes rewritten; {len(set(mapping) - rw.map_used)} rows of the map name no value of this file")
    if a.report:
        report = {
            "input": str(a.values), "input_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "map": str(a.map), "map_rows": len(mapping), "output": str(a.out),
            "output_sha256": hashlib.sha256(a.out.read_bytes()).hexdigest(),
            "blocks_left_out": dropped,
            "provenance_by_key": dict(sorted(rw.counts.items())),
            "map_rows_unused": sorted(set(mapping) - rw.map_used),
            "unpublished_entries_unused": sorted(set(rw.unpublished) - rw.unpublished_used),
            "notes_rewritten": len(notes),
            "changes": rw.changes,
        }
        a.report.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
