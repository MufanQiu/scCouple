# Reproducing the results

This guide says what can be recomputed from the files of this release, and with which commands. The release is this
repository and the two Hugging Face repositories pinned in `releases/v1.0.json`. The manifest records the dataset
and model revisions and lists each file with its size and SHA-256.

**Names.** The released files (`values.json` and the results and readings of the dataset repository) and the
identifiers in the code still use the name Chreode: Chreode in a file name, a column, a key or an identifier of this
release is scCouple, the model of the paper. The files keep this name so that their SHA-256 and the checks against them
stay valid.

The files and the code also keep the other identifiers the analyses used: names of encoder spaces (such as `s2xe`), of
models and chains (such as `E-S-s2xe`, `PT-SL-s2xe+`, `L-e`, `D1-r1`), numbered readings and rules (such as R9), and
internal study names (such as `eval-v3`). The dataset card's section "Identifiers that appear in the files" says what
each refers to, and gives the paper's numbers for the figure numbers of earlier drafts that some descriptions use.

What can be recomputed falls into three levels:

| Level | What it covers | What it needs | What was checked before the release |
|---|---|---|---|
| (a) Recompute from the released files, CPU only | The readings behind the published numbers: `experiments/analyses/fate_splits.py`, `experiments/analyses/permutation_per_seed.py` and 13 of the 15 scripts in `experiments/analyses/checks/`; the exact fates of the toy's test cells; 20 of the 21 figure and table pages (Fig. 1 is published as a page, see below) | The dataset repository, the preparation step, a CPU; for the pages also the figure environment (`figures/README.md`) | Readings: run on the released files with the code of this release; every number equals the paper's computation, or differs in the last bits (largest difference 1.4e-15). Pages: the exported figure code, replayed from the released files in a new environment (macOS, arm64), drew the 20 replayable pages with the published page size, fonts, words and printed numbers; not replayed on Linux |
| (b) Retrain from the released files, GPU | Population forecasting from the released pretrained model and from scratch: the learning-rate selection and full-budget fine-tunes on LARRY, Veres and ZESTA, the 14 held-out time-point folds, the six further time courses, the output adapter on frozen backbones, the small parameter-matched model. The model's rounds 0-2 on the toy double well | Both repositories, the preparation step, one GPU per run | The prepared inputs equal the inputs of the paper's runs. The fine-tuning entry points give the same records and weights as the code of the paper's runs (4 updates, bit for bit). The selection plans, the fold views and the further time courses' split files were written on a prepared work tree. No run was repeated in full |
| (c) Download or regenerate inputs first | The encoder; temporal pretraining; the per-cell fate chain (rounds 0-2 on LARRY and CellTag-multi, self-coupling targets, ablations, starts from pretrained weights, projection sensitivity, in silico perturbation); the baselines and references; the second lineage-traced systems; states built from counts | Third-party data and code, fetched by the scripts in `experiments/data/` and by `experiments/baselines/fetch_third_party.py`, and intermediate files that this release does not hold | The files the download scripts fetch or convert equal those the paper's runs read (MOSTA checked against the server only, scLTdb not re-run). Which missing intermediate files block which stage is listed per stage below |

## Setup

These steps are the same for every level.

1. Clone the repository and run the code from this git checkout (or unpack a release source archive). The training runs
   that go through `cellworldmodel.script.run_intermediate_eval` (fine-tuning, the per-cell fate and toy models) record
   the git commit when run inside a git checkout; for unpacked non-git archives, set `CWM_ALLOW_NON_GIT=1` (automatically
   enabled by `smoke/smoke_test.py`) to record SHA-256 digests of every active Python source file without requiring or
   initializing `.git`. A non-editable `pip install` is not supported, because the code finds `configs/`, `downloads/`
   and `work/` relative to the repository root (`environment/ENVIRONMENT.md`).

   ```sh
   git clone https://github.com/MufanQiu/scCouple
   cd scCouple
   ```

2. Install the environment of the paper's runs (`environment/ENVIRONMENT.md`). The CPU lock file is enough for level
   (a); training needs the CUDA 12.8 lock file. The release tools add `huggingface_hub`, `safetensors` and the few
   packages the download scripts need.

   ```sh
   uv venv --python 3.10 .venv
   uv pip install --python .venv/bin/python -r environment/requirements-lock-cpu.txt \
     --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cpu \
     --index-strategy unsafe-best-match
   # levels (b) and (c): requirements-lock-cu128.txt and https://download.pytorch.org/whl/cu128 instead
   uv pip install --python .venv/bin/python -r environment/requirements-release.txt
   source .venv/bin/activate
   export PYTHONPATH=$PWD/src:$PWD
   python smoke/smoke_test.py --out work/smoke   # optional: the method end to end on simulated data, a few minutes
   ```

3. Download the files and check each against the manifest (set `HF_TOKEN` if your access to the repositories needs a
   login):

   ```sh
   python scripts/download.py                     # 38.6 GB into downloads/data and downloads/weights
   python scripts/download.py --only data         # level (a) reads only the dataset repository (35.2 GB)
   ```

4. Prepare the work tree. The experiment modules read the files that the paper's runs wrote, in their formats and at
   their places; `scripts/prepare_work.py` writes them from the released files and checks every input against the
   manifest first. `scripts/download.py` does not fetch the repositories' own `MANIFEST.sha256`, so give the release
   manifest:

   ```sh
   python scripts/prepare_work.py --manifest releases/v1.0.json            # 216 files, 5.9 GB, under work/
   python scripts/prepare_work.py --manifest releases/v1.0.json --check    # verify without writing
   python scripts/prepare_work.py --manifest releases/v1.0.json --list     # what each group writes, from what
   ```

   The default groups rebuild the encoder, pretrained and per-cell fate checkpoints from the safetensors files (each
   loaded with `strict=True`) and write the representation directories of the eleven state sets, the per-cell fate
   pipeline's representation directories of every LARRY cell, of its two ablation chains and of the
   Gaussian-reconstruction encoder's LARRY space with the build records of all its directories, the earlier encoder's
   LARRY states, the files the fate modules read that no stage regenerates from released files (the LARRY cell-cycle
   score, the training-pool masks, the classifier check, the CellTag-multi WOT, the main chains' λ selection records),
   the forecasting pool view, the evaluation sets with their record, the outputs of the technical-duplicate detection
   that the code reads, the build records of the further time courses, the CellTag-multi states of the second
   lineage-traced systems, the ortholog table, the reference commands that the fate training commands start from and are
   checked against, and the toy's settings. Of these groups, level (a) reads only `toy`, for the exact fates of the
   toy's test cells (`--only toy`, no weights needed). A file that exists with other content is never overwritten.
   Before the release the step ran on the released files: the 20 prepared checkpoints are bitwise equal to the paper's
   checkpoints, the prepared state arrays and tables are bitwise equal to the paper's files, and the cleaned records
   agree with the paper's in every number.

The code finds its files under four roots, all optional: `CW_DATA` (default `downloads/data`), `CW_WEIGHTS`
(`downloads/weights`), `CW_WORK` (`work`) and `CW_THIRD_PARTY` (`third_party`). The modules' own overrides
(`S2XE_DYN`, `S2XE_FATE_ROOT`, `S2XE_FATE_VIEWS`, `CYCLEFIT_ROOT`, `CYCLEFIT_C_ROOT`, `SHAREDENC_WS`, `SUPPDS_WORK`,
`CWM_TOY_ROOT`) must stay unset or point where the preparation step wrote.

## Level (a): recompute the published numbers and pages

### Readings

```sh
python -m experiments.analyses.fate_splits
python -m experiments.analyses.permutation_per_seed
for m in ablation_correlations celltempo_paired_gain clone_group_gain_levels constant_prediction_floor \
         encoder_depth_check further_time_courses_check gene_correlation_gate \
         marker_gene_score_correlation pretrained_start_correlations small_model_control_check \
         statistical_tests wot_inductive_main_chain; do
  python -m experiments.analyses.checks.$m
done
```

The 14 readers take about 7 minutes on 8 CPU threads, most of it `constant_prediction_floor`. Before the release they
ran on the released files and a work tree written by the preparation step; their numbers were compared, at the same
place in each file, with the output of the paper's computation and with the published copy:

| Reader | Output under `work/` | Published copy (dataset repository) | Numbers compared | Result |
|---|---|---|---|---|
| `fate_splits` | `fate_splits/fate-splits.json` | `results/per_cell_fate/larry/analysis/scoring/fate_splits.json` | 2,546 | 1,820 equal, 726 differ by at most 3.5e-15 on macOS (NumPy 2.0.2, SciPy 1.14.1) |
| `permutation_per_seed` | `fate_splits/perm-seeds.json` | `results/per_cell_fate/larry/analysis/scoring/perm_seeds.json` | 345 | all equal |
| `ablation_correlations` | `checks/ablation-r.json` | `readings/fig5/checks/cpu/ablation_r.json` | 129 | 117 equal, 12 differ by at most 3.5e-18 |
| `celltempo_paired_gain` | `checks/celltempo-check.json` | not published | 24 | differ from the score files by at most 1.6e-8 |
| `clone_group_gain_levels` | `checks/clone-group-levels.json` | `readings/fig6/checks/cpu/clone_group_levels.json` | 76 | 55 equal, 21 differ by at most 5.6e-17 |
| `constant_prediction_floor` | `checks/resolution-floor.json` | `readings/shared/checks/cpu/resolution_floor.json` | 12 | 10 equal, 2 differ by at most 2.2e-16 |
| `encoder_depth_check` | `checks/encdepth-check.json` | `readings/extended_data_fig1/checks/cpu/encoder_depth_check.json` | 528 | all equal |
| `further_time_courses_check` | `checks/suppds-check.json` | not published | 248 | all equal |
| `gene_correlation_gate` | `checks/genes-rho-truth-check.json` | not published | 30 | all equal |
| `marker_gene_score_correlation` | `checks/marker-r331.json` | `readings/fig6/checks/cpu/marker_r331.json` | 35 | 32 equal, 3 differ by at most 4.3e-19 |
| `pretrained_start_correlations` | `checks/ptstart-r.json` | `readings/fig5/checks/cpu/ptstart_r.json` | 67 | 44 equal, 23 differ by at most 1.1e-15 |
| `small_model_control_check` | `checks/capctl-check.json` | `readings/extended_data_fig3/checks/cpu/small_check.json` | 69 | all equal |
| `statistical_tests` | `statistical_tests/tests.tsv` | `results/statistical_tests/tests.tsv` | 114 rows, every cell except `printed_check` | all equal |
| `wot_inductive_main_chain` | `checks/e3-newchain.json` | `readings/extended_data_fig6/checks/cpu/e3_newchain.json` | 103 | 59 equal, 44 differ by at most 1.4e-15 |

- The differences are in the last bits: the paper's numbers were computed on another machine, and the order of
  floating-point sums differs. Apart from numbers, the outputs differ from the paper's computation only in verdict
  wording, input labels and time stamps.
- The published `resolution_floor.json` holds the floor of the paper's run of `constant_prediction_floor`: the
  resolution of a constant prediction at days 6 and 4, which Extended Data Table 2 prints. That run read an earlier
  state of the per-cell record, so the rest of its output is not published. The reader also recomputes every row's
  resolution on the released record, stops if one differs from `scoring/score.json` by more than 1e-6 (largest
  difference 1.3e-9), and writes each row's resolution above the floor.
- Where entries of analyses the paper does not show were taken out of a published copy (`CLEANED_FILES.tsv`), the counts
  of checked numbers in its gate, and for `encoder_depth_check` the largest difference of the contrasts, are those of
  the entries that stay, as the code of this release computes them.
- Before computing, `fate_splits` checks that it recomputes the scorer's information gain of every row (largest
  difference 1.1e-8 against `scoring/score.json`, the limit of float32 storage) and stops otherwise.
  `permutation_per_seed` checks that its pooled permutation test reproduces the scorer's (information gain, permuted
  mean and 95% range, assignment value) and that every seed's assignment value and information gain equal
  `scoring/score.json`, all within 1e-6, and stops otherwise.
  `further_time_courses_check` and `encoder_depth_check` first check 732 and 9,291 numbers
  against the published tables, `figures/values.json` and the published depth results. `celltempo_paired_gain` checks
  the information gain of CellTempo and of round 2 against their score files and stops when one differs by more than
  1e-6.
- `checks/fate_splits_check.py` is a helper that `constant_prediction_floor` loads; it has nothing to run on its own.
- `clone_group_gain_levels`, `gene_correlation_gate`, `small_model_control_check` and
  `statistical_tests` also read `figures/values.json` of the dataset repository.
- `statistical_tests` writes the statistical tests the paper reports, one row per test: the comparison, its estimate and
  95% interval, the one-sided P in the direction fixed in Methods and the two-sided P, how and where the paper reports
  it, and the source of each number in the released files. Where a source holds no standard error, it computes it from
  the released per-source predictions with the scorer's clone bootstrap. It then compares the list with the published
  `results/statistical_tests/tests.tsv` cell by cell (numbers to 1e-12 relative, text exactly) and stops if one differs.
  The column `printed_check` holds the check against the manuscript's source (the printed P values, asterisks and
  intervals in the text); the release does not hold that source, so without `--manuscript` and `--commit` the column
  stays empty and is not compared.
- `checks/gene_correlation_extract.py` is not in the loop: it extracts every gene's correlation from the work tree of
  the self-coupling rounds (their samples and their choice of the per-source weight), which only a rerun of the rounds
  writes (level (c)). Its output is published as `readings/fig6/checks/cpu/inputs/genes_rho_truth_subset.json`, the
  input of `gene_correlation_gate`.

### Exact fates of the toy's test cells

```sh
python -m experiments.toy.test_start_fates "${CW_DATA:-downloads/data}/results/toy_double_well/data"
```

It writes `work/toy_test_start_fates/toy-test-starts.csv` (1,000 test start cells with their exact fate probability),
which was byte-identical to the published `readings/fig3/checks/cpu/toy_test_starts.csv`. It needs group `toy` of the
preparation step (the copy of the data build record).

### Figures and tables: the replay

Each figure and table page is drawn by the chain of scripts that drew the published page. The figure code and its
replay tool are the folder `figures/` of this repository.

The figure environment (R 4.4.3, Python 3.11 and tectonic 0.17 from locked conda environments; Arial font files, which
are not redistributed; headless Chromium for Fig. 1) is set up as `figures/README.md` describes, including the
PyMuPDF version for Linux and the one-time filling of the tectonic cache. The inputs are the `figures/` folder of the
dataset repository (`figures/` holding `values.json`, the panel inputs and, in `figures/pages/`, the paper's 21 pages, plus `supplementary_checks/` for Supplementary Figs. 1 and 2),
which `python scripts/download.py` already fetched; alone: `python scripts/download.py --pattern 'figures/*' --pattern 'supplementary_checks/*'`. Each
command runs the chain of an item in a new run folder and writes the page, the logs of every step and
`results/<item>.json` (exit status, files read and written, gate tables). It reads only `figures/` of this repository
and the downloaded `figures/` folder, plus the fonts and tools of the environment; `--reference` names the folder of
the pages to compare with. For example, Fig. 2, compared with the paper's page:

```sh
export CW_REPO=$PWD/downloads/data/figures
python figures/replay/replay.py fig2 --work work/figures-fig2 --reference "$CW_REPO/pages"
```

`figures/README.md` ("Running") gives the command of every item and the run of all items in one folder;
`python figures/replay/replay.py --list` lists the items and their number of steps. The pages print the model's name as
scCouple, as the paper's pages do: the code and the inputs name the model by its identifier, Chreode, and `replay.py`
hands the display name to every step (`--model-name`, default `scCouple`; `--model-name Chreode` prints the identifier). Fig. 1 is a drawing whose source is
not in this release: its page is `figures/pages/fig1.pdf` in the dataset repository, and `replay.py fig1` reports it as
not replayed.

A replayed page passes when all of the following equal the published page and the registered values:

- the page size and the embedded fonts;
- the text layer, the same words in the same order (so the text stays editable);
- every printed number, and every plotted value as registered in `values.json` (the figure scripts compare each value
  they draw or print with `values.json` and stop when one differs).

The share of pixels that differ at 300 dpi is listed for every item as a reference, with the renderer and its version.
It depends on the renderer: different rasterizers place shape edges up to one pixel apart. It is not part of the pass
criterion. PDF files are not byte-for-byte equal to the published ones, since they carry a creation time and document
identifiers that change with every run.

What was checked: the replay recorded in `figures/replay/manifest.json` covers all 21 items (the 19 main, Extended Data and supplementary-table chains plus Supplementary Figs. 1 and 2). For the original 19 chains (Fig. 1 from its drawing's source), all 19 pages had the published page size, fonts, words and printed numbers; 8 had no differing pixel and 11 differed in 46 to 21,514 pixels at 300 dpi (MuPDF 1.28.2; each item's reason is in the manifest). The exported copy in `figures/` was then replayed from the published inputs, in a new environment made from the macOS (arm64) lock file: the 18 replayable items drew pages with the published page size, fonts, words and printed numbers, and their pixel counts and input SHA-256 equal those in the manifest. Supplementary Figs. 1 and 2 (`suppfig1`, `suppfig2`) were replayed directly from the released `supplementary_checks/` JSON inputs with Python and matplotlib, matching the published pages in size, fonts, words, printed numbers, value gates and 0 differing pixels at 300 dpi (MuPDF 1.28.2). The full R/LaTeX chain has not been replayed on Linux.

## Level (b): retrain from the released files

These stages read only the released files, after the preparation step, and the outputs of earlier stages of this
level; they train on one GPU per run. The paper's runs used NVIDIA RTX PRO 6000 Blackwell (96 GB), RTX 6000 Ada (48 GB)
and A100 GPUs. Seeded GPU draws are identical only on the same GPU model, and a run that resumes refuses another GPU
type (`environment/ENVIRONMENT.md`); on other hardware a run draws other random numbers and its results differ from the
paper's, by an amount that was not measured for full runs.

| Stage | Entry point | Released inputs it reads | What was checked |
|---|---|---|---|
| Fine-tuning on LARRY, Veres and ZESTA: learning-rate selection, full-budget runs with checkpoints at 250 to 2,000 updates, for the pretrained model and the model trained from scratch | `experiments.forecasting.pipeline` stages `finetune-plan`, `finetune-job`, `finetune-select` | `dynamics/pretrained/` (model repository); `processed/forecasting_view/`, `processed/larry/fate_view/cells.tsv`, `processed/veres/`, `processed/zesta/` | The selection plans of both models were written on a prepared work tree. Training: the same per-update records and weights as the code of the paper's runs at 4 updates, for selection runs (which are also the final runs' seed 0) and for a run stopped and resumed, on a CPU; for the pretrained model's LARRY run also on one GPU |
| Held-out time points, 14 folds | stages `fold-views`, `finetune-plan --part nsfold`, `finetune-job` | as fine-tuning, and the selection records written by `finetune-select` | The 14 fold views written on a prepared work tree are byte-identical to the paper's (56 files). Training: the same records and weights at 4 updates |
| Further time courses (Watermelon, NOTCH1 wild type and knockout, EMT, RENGE, MOSTA) | `experiments.forecasting.further_time_courses` stages `split`, `plan`, `ft-job`, `select` | `processed/<study>/` of the six studies (states, cells, build and audit records); `dynamics/pretrained/`; the final fine-tuning plans of Veres and ZESTA | The split files written on a prepared work tree are byte-identical to the paper's (36 files). Training: the same records and weights at 4 updates |
| Output adapter on frozen backbones (the pretrained generator and three random ones) | `experiments.forecasting.pipeline` stages `oa-submit`, `output-adapter`; `experiments.forecasting.output_adapter_budget` | as fine-tuning, and the from-scratch model's ZESTA selection run | The adapter's construction (parameter count, initial tensors, forward pass and gradients) equals the code of the paper's runs. Training: not compared |
| Small parameter-matched model | `experiments.forecasting.small_model_control` | as fine-tuning, and the from-scratch model's selection and final plans | Not compared |
| Toy double well: the model's rounds 0, 1 and 2 | `experiments.toy.double_well data`, `experiments.toy.train_models chain` | none: the data stage simulates the snapshots; the 4,000-update cap comes from group `toy` of the preparation step | Not compared |

### Population forecasting

The two models are `PT-SL-s2xe+` (fine-tuned from the released pretrained model) and `E-S-s2xe` (the same command
trained from scratch). The learning rate is chosen with seed 0 from 1e-4, 3e-4 and 1e-3 by the lowest best validation
energy; the runs train 20,000 updates without early stopping and keep the checkpoint with the best validation energy,
and the final runs also export the checkpoints at 250, 500, 1,000 and 2,000 updates. For each model:

```sh
A=PT-SL-s2xe+                                          # then the same with A=E-S-s2xe
python -m experiments.forecasting.pipeline finetune-plan --arm $A --part select --gpu-class big
python -m experiments.forecasting.pipeline finetune-plan --arm $A --part nsselect --gpu-class big
python -m experiments.forecasting.pipeline finetune-job --arm $A --part nsselect --id select-weinreb-lr3e-4 --segment 1
#   ... one finetune-job call per job of the plan (ids below)
for b in weinreb veres zesta; do
  python -m experiments.forecasting.pipeline finetune-select --arm $A --bench $b --ns
  python -m experiments.forecasting.pipeline finetune-plan --arm $A --part nsfinal --bench $b --gpu-class big
done
python -m experiments.forecasting.pipeline finetune-job --arm $A --part nsfinal-weinreb --id table1-weinreb-s1 \
  --segment 1
#   ... and the other final jobs of each benchmark
```

- The plans are `work/forecasting/finetune/plan-<model>-<part>.json`; the job ids are the keys of their `jobs`:
  `select-<benchmark>-lr<rate>` for selection runs, `table1-<benchmark>-s<seed>` for final runs (benchmarks `weinreb`,
  `veres`, `zesta`). Seed 0 of a final plan is the selection run at the chosen rate.
- Three selection runs had reached the full budget under the earlier command with early stopping and were reused:
  `PT-SL-s2xe+` on Veres at 3e-4, and `E-S-s2xe` on Veres and on ZESTA at 1e-3. Run them as part `select`
  (`finetune-job --part select --id select-veres-lr3e-4`, for example); `finetune-select --ns` reads them there.
- A job trains for at most `--max-wall-minutes` (default 215) per call; calling it again with the next `--segment`
  resumes from its saved state, as the paper's runs did, and the call that finishes the training writes the exports.
- `--gpu-class big` is the class of every plan of the paper; `--gpu-class ada` adds activation checkpointing, which
  saves memory on 48 GB GPUs.
- Held-out time points: write the fold views, then plan and run the fold fine-tunes (job ids
  `fold-<benchmark>-t<time>-s<seed>`):

  ```sh
  F="weinreb:4 weinreb:6 zesta:24 veres:7 zesta:12 veres:4 zesta:5.25"
  F="$F veres:1 zesta:18 veres:2 zesta:10 veres:5 veres:3 veres:6"
  python -m experiments.forecasting.pipeline fold-views --folds $F
  python -m experiments.forecasting.pipeline finetune-plan --arm $A --part nsfold --folds $F --gpu-class big
  ```

- Further time courses: `python -m experiments.forecasting.further_time_courses split --datasets watermelon notch1wt
  notch1ko emt renge mosta`; after the final plans of both models for Veres and ZESTA exist, `plan --datasets <studies>
  --state <note>`, then `ft-job --id <study>-<pt|es>-lr<rate>-s<seed>`, `select --bench <study>`,
  `ft-job --final <study> <pt|es> <seed>` and `score --bench <study>`. The build stage skips the six studies, because
  the preparation step placed their build records.
- Output adapter: `python -m experiments.forecasting.pipeline oa-submit` runs the adapter's steps for each benchmark
  (feature caches, learning-rate grid, bootstrap) one after another, and `python -m experiments.forecasting.pipeline
  output-adapter collect --out <file>` writes the results. Run the adapter through these stages, which select the
  released encoder's space; `output_adapter.py` run alone defaults to an earlier space that is not released. The
  budget study is `python -m experiments.forecasting.output_adapter_budget job --bench <benchmark>`.
- Small parameter-matched model: `python -m experiments.forecasting.small_model_control plan --part select`, `train
  --ids <ids> --max-wall-minutes <minutes>`, `select --bench <benchmark>`, `plan --part final --bench <benchmark>`,
  `train` again for the final runs, `score` and `readings`.

### Toy double well

```sh
python -m experiments.toy.double_well data              # CPU: the snapshots and the exact fate of every start cell
python -m experiments.toy.train_models chain --seed 0   # GPU: rounds 0, 1 and 2 of the model; seeds 1 and 2 alike
```

The training stops at the number of updates in `work/toy_double_well/rt/CHREODE_MAX_UPDATES`, which group `toy` of the
preparation step sets to 4,000, the cap of the reported runs; without that file the code trains 20,000 updates. In the
paper's runs one chain took about 2.7 GPU hours and 66 to 70 GB of GPU memory (48 GB was too little). Scoring the toy
rows (`double_well score`) also needs the published models' samples, which need their code (level (c)).

## Level (c): stages that need inputs downloaded or regenerated first

| Stage | What is missing from this release | How to get it | What was checked |
|---|---|---|---|
| The encoder (the count-splitting encoder and the three comparison encoders) | The encoder corpus pack (the counts of its 2,530,807 cells) | Rebuild it from its sources: the time-series corpus (`fetch_pretraining_corpus`, `python -m cellworldmodel.script.run_foundation build-catalog --config configs/dynamics_pretraining.yaml`, `python -m experiments.encoder.count_splitting_codec pack-corpus`), the scLTdb studies (`fetch_scltdb`, then `experiments.encoder.expanded_corpus`), the target packs (`count_splitting_codec pack-targets`), then `python -m experiments.encoder.train_shared_encoder corpus` and `gpu`. The target-pack step also reads the states of the LARRY cells under the earlier encoder (`processed/larry/earlier_encoder/`, which group `earlier_encoder_states` of the preparation step places under `work/earlier_runs/matched_preprocessing_v1/representations/weinreb/`). The corpus pack has not been rebuilt from the released and downloadable files | The 135 time-series corpus files rebuilt byte for byte; the corpus catalog equal in every column but the paths; the 8 files of `pack-corpus` byte-identical. Training (4 updates): count splitting, count VAE and input reconstruction bit for bit; mask reconstruction not bitwise (weights up to 1.2e-6 apart) |
| Temporal pretraining | The catalog, the transition index and the latent cache of the dynamics corpus in the released encoder's space (1,752,823 cells) | `python -m experiments.forecasting.pipeline cache --arm s2xe` encodes the corpus cells with the released encoder (the time-series corpus through its catalog, and two scLTdb studies from the expanded encoder corpus of the row above) and writes the latent cache, a catalog and a transition index under `work/forecasting/space/stage2_x2/`. `pretrain-plan` then writes the paper's pretraining command with four paths replaced (that latent cache, catalog and transition index, and the output directory), and `pretrain-job` runs it (28,400 updates, batch 1,024 x 8 samples, data parallel on 2 GPUs, resumable every 2,000 updates). The whole cache chain has not been run from the released files | The cache stage's last step, run with this code on the paper's inputs, wrote a catalog and a transition index byte-identical to the ones the paper's pretraining read; the latents it encoded on another machine's CPU (29,250 cells of one scLTdb study) are within 3.4e-6 of the paper's. Training (4 updates): the same records and weights on a CPU and on one GPU; the run in two chunks wrote the same training history as the uninterrupted run; the same on a CPU from the plan that reads the cache stage's catalog and transition index |
| The per-cell fate chain: rounds 0-2 on LARRY and CellTag-multi, the self-coupling targets, the ablations, the pretrained start, projection sensitivity and exact refits, in silico perturbation, and the references that run inside it (WOT, CoSpar, scDiffEq, CellTempo, the snapshot baselines, the lineage-supervised reference) | (1) The PRESCIENT growth rates of the LARRY cells (third party). (2) The cell-cycle scores of the CellTag-multi cells, computed from its counts. (3) The WOT table of LARRY and the self-coupling target tables (next section). Everything else the chain reads is released and placed by the preparation step: the states of every LARRY cell in the fate pipeline's coordinates, the states of the two ablation chains (without day 4, count-VAE encoder) and the build records of all fate representation directories, the earlier encoder's LARRY states, the three evaluation sets, the LARRY cell-cycle score, the training-pool masks, the classifier check, the CellTag-multi WOT and the main chains' λ selection records | (1) `fetch_prescient_growth` (table below). (2) `fetch_second_lineage_systems`, then `python -m experiments.self_coupling.cycle_regressed_cost_celltag_multi cycle`. (3) `python -m experiments.fate.pipeline wot`, then the target stages | The commands of every chain pass the code's recipe checks on a prepared work tree (87 reference commands byte-identical to the paper's). On a work tree prepared from the released files, with (1) and (2) added, on a CPU: the export after a LARRY training ran; the LARRY and CellTag-multi target stages gave bitwise the arrays of the same stages run on the paper's files (small subsets); without the fate pipeline's own round-1 tables, the round-1 table stages record their sample check as skipped and continue. Training (4 updates): rounds 0-2, targets, ablations, starts and CellTag-multi bit for bit on a CPU; LARRY round 0 and rounds 1-2 also on one GPU |
| Snapshot baselines of population forecasting (OT-CFM, OT-MFM, WFR-MFM, PI-SDE, PRESCIENT), with their held-out folds and further time courses | The baselines' code; for WFR-MFM its own environment | `python -m experiments.baselines.fetch_third_party`, the pip commands and environments of `experiments/baselines/README.md`, `CW_WFRMFM_PYTHON`; then `python -m experiments.forecasting.pipeline split --arm s2xe`, `baseline-job`, `baseline-batch`, `heldout-batch`, and the further time courses' `bl-job` and `wfr-job` | The split stage wrote split files byte-identical to the paper's (18 files) once the two empty encoder fields of the LARRY manifest were filled in; the final dataset revision fills them. Training: not compared |
| The toy's published models (OT-CFM, PRESCIENT, PI-SDE, MIOFlow, TIGON, scDiffEq) | Their code and, for MIOFlow, TIGON and scDiffEq, their own environments | `fetch_third_party` (scDiffEq from PyPI); `python -m experiments.toy.train_models train --model <name> --seed <seed>`, started with the model's interpreter | Not compared |
| The second lineage-traced system CellTag-multi, in the encoder space of those analyses | Its counts | `python -m experiments.data.fetch_second_lineage_systems` (the states and the cell table are released and prepared) | The counts, cell and gene tables of the data sets the script builds rebuilt byte for byte (6 of 6 files). The task object loads on a prepared work tree without counts; with counts: not run |
| States from counts: LARRY, Veres and ZESTA; the six further time courses | ZESTA's counts; the further time courses' counts | `fetch_zesta`; the `fetch_geo` presets and `fetch_mosta`; then `python -m experiments.forecasting.pipeline reps --arm s2xe` and `further_time_courses build`. Both write into the directories that groups `states` and `time_course_records` of the preparation step fill: run them on a work tree without those groups | Re-encoding every LARRY, Veres and ZESTA cell with the released encoder on a CPU gave the released states bit for bit on the machine of the release check; on another CPU (AMD EPYC 9654, eight threads) the states of 1,000 LARRY cells differed by at most 1.5e-6 (float32 rounding), with the CPU and the CUDA builds of PyTorch alike |

### Third-party data and code

None of these files is redistributed here. Each data script checks every file against the size and SHA-256 of the copy
the paper's runs read (MOSTA: against the server) and never overwrites an existing file with other content.

| Input | Command | Download | Check before the release |
|---|---|---|---|
| Baselines' code at the commits of Supplementary Table 2 | `python -m experiments.baselines.fetch_third_party` (`--list` prints the table) | git checkouts | the script checks each checkout's commit; run for `prescient-analysis` |
| PRESCIENT KEGG growth rates of the LARRY cells, mapped onto our rows | `python -m experiments.baselines.fetch_third_party --only prescient-analysis`, then `python -m experiments.data.fetch_prescient_growth` | 1 file, 4 converted | download and converted files equal to the paper's (`inputs.json` apart from two path fields). The authors' original download location no longer exists; the file comes from two public copies that are byte-identical to the paper's. The optional identity check (`--fate-train`) needs a file that is no longer downloadable |
| CellTempo weights | `python -m experiments.data.fetch_celltempo_weights` (code: `fetch_third_party --only CellTempo`) | 5 files, 2.0 GB | all equal |
| scDiffEq's LARRY data and released runs | `python -m experiments.data.fetch_scdiffeq` | 2.9 GB and 511 small files | all equal |
| CoSpar's preprocessed LARRY data | `python -m experiments.data.fetch_cospar` | 187 MB | equal |
| GEO data sets (presets `larry`, `emt`, `renge`, `notch1`, `aissa`, `watermelon`, `veres`, `celltag_multi`) | `python -m experiments.data.fetch_geo <preset>` or `all` | `all`: 4.5 GB | all equal |
| ZESTA (STOmicsDB) | `python -m experiments.data.fetch_zesta` | 245 MB; about an hour over a slow connection to CNGB | equal |
| MOSTA sections (STOmicsDB) | `python -m experiments.data.fetch_mosta` | about 14 GB | against the server (size and 32 re-read ranges per file); not compared with the paper's copies |
| scLTdb lineage-tracing studies (encoder corpus) | `python -m experiments.data.fetch_scltdb` | 46 files, about 26 GB | md5 against Zenodo and SHA-256 against `configs/scltdb_inventory.json`; not re-run for this release |
| Time-series pretraining corpus (five studies, plus the two held-out families) | `python -m experiments.data.fetch_pretraining_corpus` (needs `rdata` from `environment/requirements-release.txt`) | 43.0 GB; conversion about 30 minutes, 44 GB of memory at peak | all 135 converted files byte-identical |
| Second lineage-traced systems | `python -m experiments.data.fetch_second_lineage_systems` | 24 files, 1.2 GB; under 20 minutes | the 6 built files byte-identical |
| BranchSBM data sets (12 unit tests) | `python -m experiments.data.fetch_branchsbm` | 343 MB | equal; the 12 tests pass (they are skipped without the data) |

### Large files to regenerate

| File | Size | Command | GPU time in the paper's runs | Same as the paper's? |
|---|---|---|---|---|
| Self-coupling target tables, LARRY (rounds 1 and 2, three seeds) | 3.2 GB per table | `python -m experiments.self_coupling.rounds_larry tables --round 1 --seed <seed>`; after round 1, `tables --round 2 --seed <seed> --lam <lambda>` | 12 to 13 minutes per round-1 table job on one RTX PRO 6000 Blackwell. The whole LARRY chain of rounds 1 and 2, 18 GPU jobs (8 table jobs and 10 training runs), used 23.5 GPU hours | Bitwise on the same GPU model: regenerating the round-0 samples reproduced the stored round-1 targets, teacher rows and criteria with zero difference, also for tables first built on another machine with that GPU. The table code of this repository and of the paper's runs gave identical arrays on a CPU (small subsets). On another GPU model the samples are not identical, so neither are the tables; the size of the difference was not measured |
| Self-coupling target tables, CellTag-multi (rounds 1 and 2, three seeds) | 5.9 GB per table | `python -m experiments.self_coupling.rounds_celltag_multi tables --round 1 --seed <seed>`; after round 1, `tables --round 2 --seed <seed> --lam <lambda>` | The CellTag-multi chain of rounds 1 and 2 (18 GPU jobs) used 22.2 GPU hours | Bitwise on the same GPU model: the regenerated samples reproduced the stored targets and teacher rows of all three seeds with zero difference. The table code gave identical arrays on a CPU (small subsets). On another GPU model: as for LARRY |
| K = 256 samples of round 0 (projection sensitivity) | 8.05 GB for three seeds; released under `results/per_cell_fate/larry/projection_sensitivity/samples_k256/` | `python -m experiments.analyses.main_chain_exports k256-gpu` | One job of 12 min 39 s for the three seeds on one RTX PRO 6000 Blackwell | The released files are the paper's samples. The paper drew these samples twice, for two analyses; projected the same way, the two draws gave rows equal within 4.8e-15 |

The six target tables of each main chain are not released: 19.5 GB for LARRY, 35.6 GB for CellTag-multi. For LARRY
the targets' teacher rows and criteria are released under `results/per_cell_fate/larry/round_1_targets/` and
`results/per_cell_fate/larry/round_2/`. The LARRY stages above read the PRESCIENT growth rates. The round-1 stages
check their samples against the fate pipeline's own round-1 table and teacher rows (`python -m
experiments.fate.pipeline tables --round 1 --seed <seed>`, for CellTag-multi `python -m experiments.fate.pipeline c
tables --round 1 --seed <seed>`); without that table the check is recorded as skipped (`gate/gt-samples-s<seed>.json`)
and the stage continues. The CellTag-multi stage also reads the cell-cycle scores that `python -m
experiments.self_coupling.cycle_regressed_cost_celltag_multi cycle` computes from the downloaded counts.

## Training code compared with the paper's runs

Before the release, the 49 entry points of this repository that train or fit something were compared with the code of
the paper's runs: each ran twice, with this repository's code (commit `ab563ba`) and with the code of the paper's runs,
the same command reduced to 4 updates (batch 64, seed 0, a small validation set), one after the other on the same CPU
node with 8 threads and the same environment, and the per-update records and the final weights were compared. All 49
were run:

| Entry points | Result |
|---|---|
| The count-splitting encoder; the count-VAE and input-reconstruction encoders; temporal pretraining; 8 fine-tuning entry points (selection runs, one of them stopped and resumed; a held-out fold; two further time courses); the output adapter and its budget study; the small model; 9 baselines trained by this repository's code (OT-CFM, OT-MFM, WFR-MFM, PI-SDE, PRESCIENT on ZESTA, PI-SDE on a further time course, PI-SDE and PRESCIENT on a held-out fold, CoSpar); the toy's model chain, OT-CFM and TIGON; on LARRY round 0, rounds 1 and 2 with their targets, the 8 ablations and the pretrained start; CellTag-multi rounds 0-2 with their targets; the lineage-supervised reference; the encoder probes | 46 entry points: every record and every tensor equal, bit for bit |
| The mask-reconstruction encoder | Not bitwise with 8 threads: values differ by 1e-8 to 1e-6, the weights by up to 4.8e-7. Each code base repeats its own result bit for bit, and the two are equal bit for bit with `MKL_CBWR=COMPATIBLE` or with one thread: the difference comes from the code path MKL picks with 8 threads, not from the code |
| scDiffEq under our protocol | Not decidable bit for bit: two runs of the paper's code differ from each other as much as from this repository's code (scDiffEq's training is not reproducible run to run on a CPU). The arguments (seed, epochs, model, fit, SWA learning rates, workers, the digest of the training cells) are equal |
| The scDiffEq positive control | Not decidable bit for bit, as above. Started by path, its runner stopped before training, because `experiments/baselines/scdiffeq.py` was imported in place of the scDiffEq package; started as a module, it trained to the end. Both scDiffEq runners now take their own folder off the import path when started by path (commit `871d20c`) |

Four main-chain entry points were also compared on one NVIDIA RTX PRO 6000 Blackwell Server Edition GPU (driver
610.43.02, PyTorch 2.11.0, CUDA 12.8): LARRY round 0, self-coupling rounds 1 and 2, temporal pretraining and the
pretrained model's LARRY fine-tune. Every record and tensor was equal, bit for bit; the GPU runs differ from the CPU
runs, as expected. Since this comparison, the code on these training paths has changed in three places:
`experiments/fate/reference_commands.py` holds the reference commands as explicit templates whose text equals the
paper's commands byte for byte; the round-1 table stages of both self-coupling round modules record their sample check
as skipped when the fate pipeline's own round-1 table is absent (with the table present they run as before); and
`pretrain-plan` points the pretraining command at the catalog and transition index that the cache stage writes. The
pretraining configuration changed in one output folder of a section the paper does not use.

## Settings that change a result

- **pyarrow 23.0.1.** The preparation step writes the encoder's gene vocabulary file with pyarrow; with the pinned
  version its bytes equal the paper's file. With another version the content is the same, the bytes differ, the step
  warns, and three digest checks refuse the file (`experiments/encoder/count_splitting_codec.py`,
  `experiments/baselines/celltempo.py`, `experiments/fate/pretrained_dynamics_adaptation.py`).
- **The toy's 4,000-update cap** is read from `work/toy_double_well/rt/CHREODE_MAX_UPDATES` (group `toy`); without it
  the model trains 20,000 updates. If `CWM_TOY_ROOT` is set, the file must be under that folder.
- **`CW_WFRMFM_PYTHON`.** The WFR-MFM runs used WFR-FM's own environment (`environment/requirements-wfrmfm.txt`: SciPy
  1.15.3, pandas 2.2.3). Without this variable the WFR-MFM command runs with the current interpreter and may give other
  numbers. The code reads no such variable for scDiffEq, CellTempo and CoSpar: start their entry points with the
  interpreters of their environments (versions in `experiments/baselines/README.md`).
- **The per-source weight λ.** The paper's choices: λ* = 1 for the LARRY main chain
  (`results/per_cell_fate/larry/selection/lambda_choice.json`), λ* = 0.3 for CellTag-multi fibroblast reprogramming
  (clean test-isolated selection in `supplementary_checks/celltag_lambda03_results.json`; the legacy λ = 3 record in
  `results/per_cell_fate/celltag_multi/selection/lambda_choice.json` is retained only for historical reference), λ* = 3 for CellTag-multi LSK haematopoiesis (`supplementary_checks/lsk_third_lineage_results.json`). The ablations (among them the chains
  without day 4 and with the count-VAE encoder) and rounds 1 and 2 of the pretrained start run at λ = 1, the main
  chain's weight: `experiments/self_coupling/ablations.py` trains them on the main chain of
  `experiments/self_coupling/rounds_larry.py`, with the reference commands of group `fate_run_commands` and their
  `--lambda-psrc`, `--psrc-targets` and `--output-dir` replaced. The λ selection stages of `rounds_larry.py` and
  `rounds_celltag_multi.py` compute their round-0 gate from the run records of round 0 (`results.json` in
  `work/fate/W/runs/L-e/seed*/` and `work/fate/C/runs/L-e-C/seed*/`, which group `per_cell_fate` places and round-0
  training writes) and check it against the two main-chain records, which group `fate_inputs` places as
  `work/fate/W/out/lam-choice-main.json` and `work/fate/C/out/lam-choice-main.json`.
- **The absolute path in `work/fate/W/pt/PT/init.json`.** Group `dynamics` registers the prepared pretrained model as
  the start of the pretrained-start chain with its absolute path. After moving the work tree, move that file aside and
  run `python scripts/prepare_work.py --manifest releases/v1.0.json --only dynamics` again.
- **`--framework`.** `experiments/baselines/snapshot_baselines_pipeline.py` stages `baseline` and `baseline-argv` stop
  without `--framework`; `python -m experiments.forecasting.pipeline baseline-argv` writes all 45 baseline commands.
- **Threads in the forecasting benchmark's joint scoring.** The MMD values of the joint scoring
  (`experiments/forecasting/joint_scoring.py`) depend on the thread count. Rescored with `OMP_NUM_THREADS=4` and
  `MKL_NUM_THREADS=4`, as in the paper's runs, LARRY's table equals the published one bit for bit. With 8 threads it has
  the same energy distances, variance ratios, ranks and flags, while 104 of its MMD values differ by up to 1.4e-6 and 11
  of its W2 values by up to 1.1e-15.
- **`configs/dynamics_pretraining.yaml`** names its data and output folders relative to the working directory, and they
  do not follow `CW_WORK`. Run `cellworldmodel.script.run_foundation` from the repository root, or pass
  `--catalog-dir` and `--output-dir` (the pretraining plan passes both).
- **The lineage-supervised reference and the encoder probes, fitted again.** Both are deterministic fits: `python -m
  experiments.fate.pipeline r11` (its reproduction check in an earlier space is skipped and logged, because the release
  does not hold that space's coordinates and fit) and `python -m experiments.fate.pipeline enc-probe --arm <arm>` for
  `s2xe`, `s1xe` and `s0rxe` (the preparation step places the three spaces). The fit depends on the machine it runs on,
  the scoring does not; this code and the code of the paper's runs give the same fit on the same machine. On an AMD EPYC
  7763 node the reference and the count-splitting probe refit to the released fits byte for byte, and the count-VAE and
  Gaussian-reconstruction probes differ in their class fractions by up to 0.013 and 0.030. On AMD EPYC 9654 and Intel
  Xeon Platinum 8368 nodes it is the other way round: the count-VAE and Gaussian-reconstruction probes equal the
  released fits, and the reference and the count-splitting probe differ by up to 0.022 and 0.043. There, the readings of
  the reference that the paper prints move by at most 0.0011 (day 4) and 0.00015 (day 6) and their interval ends by at
  most 0.0012, the 12 probe differences of Extended Data Fig. 1c by at most 0.0004 and their interval ends by at most
  0.0009, no interval crosses zero, and no statement of the paper changes. The masked-genes probe and the WOT runs in
  each encoder's space cannot be fitted again from the release, which holds neither their coordinates nor their outputs:
  their parts of Extended Data Fig. 1c are recomputed only from the released score files. The paper's numbers are read
  from the released fits.
- **The output adapter's space.** Run `experiments/forecasting/output_adapter.py` through the forecasting pipeline's
  `output-adapter` or `oa-submit` stages, which set `PROBE_SPACE=s2xe`.
- **Environment.** The CPU lock file is enough for level (a); training needs the CUDA lock file and a GPU. The code runs
  from a git checkout, not from a non-editable install.

## Analysis plans

The plans of the analyses and their bindings in the dataset repository are cleaned copies (see the dataset card). When
`CW_PLAN_DIR` is set, five modules check that a plan file has the SHA-256 recorded in its binding:
`experiments/self_coupling/rounds_larry.py`, `rounds_celltag_multi.py`, `ablations.py`, `cycle_regressed_cost.py` and
`cycle_regressed_cost_celltag_multi.py`. The bindings record the hashes of the original plan files, so these checks do
not pass on the published copies and stay off, which is the default. With the check off, a run records
`plan_sha256: null` and computes the same results.
