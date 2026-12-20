# Figures and tables: the replay

Every figure and table of the paper (6 figures, 8 Extended Data figures, 2 Extended Data tables, 2 supplementary figures, 3 supplementary tables) is
drawn here from public inputs by a chain of steps, and each page can be compared with the published one. The chains are
the scripts that drew the published pages; the replay tool runs them in a fresh run folder and records what each step read
and wrote.

| Path | Contents |
|---|---|
| `code/` | The scripts the 21 chains run, and the helpers and page specifications they read (R and Python) |
| `replay/replay.py` | The replay tool: runs the chain of an item in a run folder and compares the page with a reference page |
| `replay/items/<key>.json` | The chain of each item: its steps (script, arguments, environment, kind, panel letter), the page it writes, and notes on its gates and on the pixel comparison |
| `replay/manifest.json` | All items in one file: steps, the inputs each item reads with their SHA-256, the code it reads, the tools its steps need, and what the recorded replay found against the published page |
| `replay/make_public_values.py` | Writes the published `values.json` from the research one: provenance fields through a two-column table (original name, published name), the rest as "The values' sources" describes |
| `environment/` | The locked conda environment of the figures (`figures-env-linux-64.lock.txt`, `figures-env-osx-arm64.lock.txt`) |

The inputs are in the `figures/` folder of the dataset repository on Hugging Face:

| Path under `figures/` | Contents |
|---|---|
| `values.json` | Every plotted and printed number of the paper, with the file it was taken from (`src`) |
| `root/` | The data tables and arrays the exports read (`root/data/...`, `root/explore/...`) |
| `results/` | Result files of the experiments that some exports read, omitting entries not shown in the paper |
| `pages/` | The pages of the paper's 21 figures and tables (`fig1.pdf`, ..., `suppfig2.pdf`, `supptable3.pdf`), the references of the comparison; Fig. 1 is shipped as its page (see "Fig. 1" below) |

Supplementary Figs. 1 and 2 also read the summary JSON files under `supplementary_checks/` of the dataset repository (`lsk_third_lineage_results.json`, `larry_gene_rankings.json`, `dispersion_stratified_and_replay.json`, `lsk_s0_ablation.json`, `celltag_reprogramming_gen_baselines.json` and `larry_sde_diffusion_scale.json`).

## Environment

The figures were drawn with R 4.4.3 (ggplot2 4.0.3, svglite, ragg, systemfonts, jsonlite), Python 3.11 (PyMuPDF, cairosvg,
matplotlib, numpy, pandas, scipy, pillow, fontTools) and tectonic 0.17, all from conda-forge. The lock files pin every
package:

```bash
conda create -n sccouple-figures --file figures/environment/figures-env-linux-64.lock.txt     # or ...-osx-arm64.lock.txt
conda activate sccouple-figures
pip install lxml svgelements uharfbuzz          # Fig. 1 (panel e), not in the lock files
```

**PyMuPDF.** The pages were made with PyMuPDF 1.28.0, the version in the lock files. Steps that edit a finished page add
fonts to it, and in 1.28.0 MuPDF's own font subsetter can damage the fonts the page already embeds, depending on the memory
allocator (on macOS it works only with `MallocNanoZone=0`, which the replay sets for every step; 1.28.2 has no such
dependence). On Linux use 1.28.2 or later (`conda install -c conda-forge "pymupdf>=1.28.2"`) and check the word counts of
the three pages whose group names are set in bold on the finished page: Fig. 4 has 175 words, Fig. 6 231 and Extended Data
Fig. 7 295 (`words.new` in the run folder's `results/<key>.json`; lost words show there and in check 3 of the comparison).

**Arial.** The pages are set in Arial, which is not redistributed here. Install the Arial font files as system fonts
(fontconfig on Linux): the R panels and the LaTeX tables look Arial up by name. Set `CW_FONT_DIR` to the folder that holds
`Arial.ttf`, `Arial Bold.ttf`, `Arial Italic.ttf`, `Arial Bold Italic.ttf`, `Arial Narrow.ttf`, `Arial Narrow Italic.ttf`
and `Arial Unicode.ttf`: Fig. 1, the supplementary tables and the steps that edit a finished page read the font files from
there (default: the macOS folder `/System/Library/Fonts/Supplemental`). `ARIAL` and `ARIAL_BOLD` name single files when
the files are elsewhere.

**Headless Chromium.** Fig. 1 prints its panel e through `chrome-headless-shell`; set `CHROMIUM` to its path.

**tectonic.** The supplementary tables are compiled with tectonic 0.17 from its local cache only (`-C`), so the cache has
to be filled once with network access. Set `TECTONIC_CACHE_DIR` for both the filling and the replay:

```bash
export TECTONIC_CACHE_DIR=$PWD/work/tectonic-cache
mkdir -p work
python - <<'EOF'
import sys
sys.path.insert(0, "figures/code/supp")
import supp_tex
open("work/tectonic-fill.tex", "w").write(supp_tex.preamble(tables=True) + "x\n\\end{document}\n")
EOF
tectonic -X compile work/tectonic-fill.tex       # online, once: downloads the packages the tables use into the cache
```

When `xelatex` is on the PATH of a step (the conda environment's `bin` folder, `/usr/bin` or `/bin`), the one piece that
Supplementary Table 2 sets on its existing page is typeset with XeLaTeX; the whole tables always use tectonic first.

## Inputs

The download script reads the release manifest under `releases/` and checks every file against its SHA-256. It needs
`huggingface_hub`, which the figure environment does not have: run it in the code's environment
(`environment/ENVIRONMENT.md`), or add the package to the figure environment first.

```bash
pip install huggingface_hub==2.4.0                  # only when downloading from the figure environment
python scripts/download.py --pattern 'figures/*' --pattern 'supplementary_checks/*'   # checked against releases/v1.0.json
export CW_REPO=$PWD/downloads/data/figures          # the default when CW_REPO is not set: paths.data('figures')
```

`CW_REPO` holds `values.json`, `root/` and `results/` (and `replay.py` also stages sibling `supplementary_checks/` when present). The replay never writes there: it copies the inputs into its run
folder (`--work`, default `paths.work('figures')`, that is `work/figures`), which it makes new for every run unless
`--keep` is given, and every step runs there with `CW_FIG_ROOT` set to the run folder's `root` and `CW_REPO` set to the run
folder's copy of the inputs.

## Running

```bash
python figures/replay/replay.py --list                                   # the 21 items and their number of steps
python figures/replay/replay.py fig2 --work work/figures-fig2 --reference "$CW_REPO/pages"
```

One command per item (each in its own run folder; an item lists every step it needs, also another figure's export); add
`--reference "$CW_REPO/pages"` to compare the page with the paper's page (see "Comparing with the published pages"):

| Item | Command |
|---|---|
| Fig. 1 | see "Fig. 1" below |
| Fig. 2 | `python figures/replay/replay.py fig2 --work work/figures-fig2` |
| Fig. 3 | `python figures/replay/replay.py fig3 --work work/figures-fig3` |
| Fig. 4 | `python figures/replay/replay.py fig4 --work work/figures-fig4` |
| Fig. 5 | `python figures/replay/replay.py fig5 --work work/figures-fig5` |
| Fig. 6 | `python figures/replay/replay.py fig6 --work work/figures-fig6` |
| Extended Data Fig. 1 | `python figures/replay/replay.py edfig1 --work work/figures-edfig1` |
| Extended Data Fig. 2 | `python figures/replay/replay.py edfig2 --work work/figures-edfig2` |
| Extended Data Fig. 3 | `python figures/replay/replay.py edfig3 --work work/figures-edfig3` |
| Extended Data Fig. 4 | `python figures/replay/replay.py edfig4 --work work/figures-edfig4` |
| Extended Data Fig. 5 | `python figures/replay/replay.py edfig5 --work work/figures-edfig5` |
| Extended Data Fig. 6 | `python figures/replay/replay.py edfig6 --work work/figures-edfig6` |
| Extended Data Fig. 7 | `python figures/replay/replay.py edfig7 --work work/figures-edfig7` |
| Extended Data Fig. 8 | `python figures/replay/replay.py edfig8 --work work/figures-edfig8` |
| Extended Data Table 1 | `python figures/replay/replay.py edtable1 --work work/figures-edtable1` |
| Extended Data Table 2 | `python figures/replay/replay.py edtable2 --work work/figures-edtable2` |
| Supplementary Fig. 1 | `python figures/replay/replay.py suppfig1 --work work/figures-suppfig1` |
| Supplementary Fig. 2 | `python figures/replay/replay.py suppfig2 --work work/figures-suppfig2` |
| Supplementary Table 1 | `python figures/replay/replay.py supptable1 --work work/figures-supptable1` |
| Supplementary Table 2 | `python figures/replay/replay.py supptable2 --work work/figures-supptable2` |
| Supplementary Table 3 | `python figures/replay/replay.py supptable3 --work work/figures-supptable3` |

All items in one run folder (a step that several items share runs once; Fig. 1 is reported as not replayed while its
drawing is not published):

```bash
python figures/replay/replay.py fig1 fig2 fig3 fig4 fig5 fig6 edfig1 edfig2 edfig3 edfig4 edfig5 edfig6 edfig7 edfig8 \
    edtable1 edtable2 suppfig1 suppfig2 supptable1 supptable2 supptable3 --work work/figures-all --reference "$CW_REPO/pages"
```

Each item writes `results/<key>.json` in the run folder: the steps with their exit status, time, the files they wrote and
read, the gate tables, the inputs read with their SHA-256 (they should equal `input_sha256` of `replay/manifest.json`)
and, with `--reference`, the comparison. The logs of every step are in the run folder's `logs/`. The step that two items
share is recorded by the first. The tool records which files a step read from their access times, which needs a file
system that updates them (relatime or strictatime, not noatime).

The `recorded` results in `replay/manifest.json` come from replays with this repository's code and the inputs listed in
`input_sha256`: 17 items from one run of the command above on 2026-12-09, and Supplementary Table 1, whose input changed
afterwards, from a run of that item alone on 2026-12-10 (`recorded_from` in the manifest says the same). Fig. 1 is not
replayed from the public inputs, because the source of its drawing is not published; its `recorded` results come from the
authors' replay with that source.

## Comparing with the published pages

The pages of the paper are in the dataset repository's `figures/pages/`, which the download above places at
`$CW_REPO/pages`. `--reference <folder>` compares an item's page with `<folder>/<page>`, the page under the name in
`replay/items/<key>.json` (`fig2.pdf`, ..., `edfig4.pdf`, ..., `supptable3.pdf`), so `--reference "$CW_REPO/pages"`
compares every item with the paper's page. To compare the pages of a finished run again, with these or other reference
pages, without running any step:

```bash
python figures/replay/replay.py fig2 fig3 --work work/figures-all --compare-only --reference "$CW_REPO/pages"
```

## What counts as the same page

A replayed page passes when, against the published page,

1. the page size is the same,
2. the embedded fonts are the same,
3. the text layer has the same words in the same order (the text stays editable),
4. every printed number is the same,

and when every plotted and printed value equals `values.json`: the scripts compare each value they draw or print with
`values.json` and stop when one differs (the gate tables, check 5 of the comparison). Rows of a gate table that fail
without stopping a script are page-style measures, not values; `gate_note` of each item in `replay/manifest.json` says
what they are.

The pixels that differ at 300 dpi are recorded for every item as a reference, not as part of the criterion. The counts in
`replay/manifest.json` (`pixels_300dpi`) were made with MuPDF 1.28.2 through PyMuPDF 1.28.2 at 300 dpi (DeviceRGB, no
alpha, anti-aliasing level 8 for graphics and text; `comparison.rendering`), and each item's `why` says where the pixels
lie and why. Another renderer or version gives other counts, also where MuPDF finds none: the replayed page and the
published one are written by different runs of the tools, so their marks can differ by thousandths of a point (Extended
Data Fig. 7 has no differing pixel with MuPDF 1.28.2 and 3,388 with poppler, all within one pixel of shape edges). PDF files
are not byte for byte equal to the published ones, since they carry creation times and document identifiers.

## Names

The scripts, their inputs and `values.json` name the model by its identifier, `Chreode`, which every file of the dataset
repository and every identifier in the code keep. The pages print scCouple, the name the paper uses: `replay.py` hands the
display name to every step (`--model-name`, default `scCouple`), and `code/common/display_name.R` and
`code/common/display_name.py` write it where a label is drawn or measured. The pages in `pages/` print scCouple too, and
`--model-name Chreode` draws the pages with the identifier instead.

## Fig. 1

Fig. 1 is a drawing; one step (`code/fig1svg/page_fig1.py`) redraws its panel e from `values.json` and prints the page. Its
input, the drawing's source `root/data/fig1svg/mainfigure_v7.svg`, is not published yet, so the replay reports Fig. 1 as
not replayed. The page itself is `pages/fig1.pdf` in the dataset's `figures/` folder; its panel e can be checked against
`values.json` by reading the page. When the drawing is published under `root/data/fig1svg/`, the command
`python figures/replay/replay.py fig1 --work work/figures-fig1` replays it (it needs `CHROMIUM`,
`CW_FONT_DIR` and lxml, svgelements and uharfbuzz).

## The values' sources

Each value in `values.json` names the file it was read from: in the keys that end in `src` (`src`, `p_src`,
`estimate_src`, `rescue_src`, `unit_src`) and in the path-valued keys `record`, `source`, `basis`, `copy`, `cluster`,
`joint`, `fate_head`, `record_head`, `panel_b` and `builder`. Where the results were computed, these named files of the
research records. `replay/make_public_values.py <values.json> <map.tsv> <out.json> [--report <report.json>]` writes the
published `values.json` from that file:

- every such value gets its published name from a two-column table (original name, published name);
- a value that names a file that is not published (a plan, run notes, a folder on the compute cluster) becomes a short
  description that starts with `not published:`; the key stays;
- the top-level blocks that the paper does not use are left out: `data_efficiency`, an analysis the paper does not report,
  and every block whose `use` says that it is registered only;
- the notes that named the research process or internal runs are rewritten; the words that the scripts match in notes stay.

The numbers that stay are unchanged, and so is every key the scripts read (part c of `edR/export_ed4_v2.py` reads
`data_efficiency` only when it is there). The script stops when a value is neither in the table nor known as not
published. One step reads a `src` itself: `code/replay/background_day2_v1.py` opens `bias_map.background.src` under
`CW_REPO/results/`, so the published name of that file is its path under `results/`.

## How the code differs from the scripts that drew the pages

The scripts are those that drew the published pages, with these changes, made when they were exported:

- Locations. Paths of the machines the scripts ran on are the environment variables the replay sets: `CW_FIG_ROOT` (the
  run folder's root), `CW_REPO` (the inputs), `CW_PYTHON`, `CW_RSCRIPT`, `CW_TECTONIC`, `CW_BASE_PAGE` (the page an
  in-place step edits, written by the step before it) and `CW_FONT_DIR`. The inputs are read at the top of `CW_REPO`
  (`values.json`, `root/`, `results/`).
- Text. Comments and docstrings are in English and describe the code; the captions of the before/after pictures some steps
  draw (not part of any page) are in English, and check labels name no earlier files. In `capability.csv`, the survey
  behind Supplementary Table 1, the method names and property names are in English, and the script keys follow them; the
  printed table is unchanged.
- Gates and inputs, listed below. A replay starts from the published inputs alone, so checks that read files outside
  them (earlier versions of a page, an earlier draft of a table, the history of a repository) or that compared with
  earlier results were changed, and a few inputs that were not kept are rebuilt from `values.json`. These changes were
  in place when the recorded replays (`recorded` in `replay/manifest.json`) drew pages with the published pages' size,
  fonts, words and numbers; the export's own changes after them (the layout of `CW_REPO`, the font folder, English text,
  and running part c of `edR/export_ed4_v2.py` only when its block is there) change no drawn value.

### Changed gates and inputs

| Script | Change |
|---|---|
| `edR/gate_ed4_b_20261122.py` | Reads `values.json` from `CW_REPO` instead of a repository's history; the revision it reports is `CW_REPO` |
| `edR/export_ed4_v2.py` | Part c, which gates `data_efficiency` and writes `ed4_c.csv` and `ed4_c_base.csv` (no later step reads them), runs only when `values.json` holds that block. The published `values.json` leaves it out (an analysis the paper does not report), so its 26 gates read 'skipped' |
| `edN/panel_ed5_c_fr3.R` | Reads `values.json` instead of a separate copy of it whose toy section, the only one the script reads, is the same |
| `edR/export_edt1_v1b.py` | The gates against an earlier typeset draft of the table (`CW_DRAFTS`, not published) are recorded as skipped when the draft is absent and counted as not failed; every gate on `values.json` runs. A gate names the CellTag-multi class 'reprogrammed', as `values.json` and the printed table do |
| `edR/export_edt2_v1d.py` | Makes its output folder; the comparison with the table of an earlier set of results is recorded as skipped |
| `fig3N/page_fig3N_v4b.py` | The two comparisons with an earlier version of the page (v3, not drawn by the replay) run only when it is there and are recorded as skipped otherwise |
| `fig5N/panel_d_page2.R` | A gate that wanted round 1 and the deterministic landscape to differ from an earlier export of `data/fig4R/d_top.csv` now holds them equal to the replay's export of that file; their class counts and cells reached are still checked against `values.json` |
| `fig4N/page_fig4N_v5.py` | The check that panels a, b and the width of c kept the sizes of an earlier layout (page v3, whose panels check values the published inputs do not hold) compares page v5 with itself |
| `fig4N/panel_a_page4.R` | Reads `values.json` without the key `fate_contrasts.auroc.round2_minus_cospar_default`, which was added after this panel was drawn, so the panel draws the empty cell it had and its gate on that cell holds; panel a is replaced two steps later by `fig3R/panel_m4a_v2b.R`, which draws that value and checks it |
| `fig4N/panel_c_page4.R`, `fig4N/panel_c_page5b.R` | A gate that wanted round 2's predictions to differ between the current export and an earlier copy of `fig3a-cells.csv` now holds them equal: the published copy is the current export (same md5, which the script also checks) |
| `fig4N/page_fig4N_v6.py`, `edN/page_ed6_h_v1.py`, `edN/page_ed6_h_v2.py`, `edN/page_ed6_a_v1.py`, `edN/page_ed6_f_v2.py`, `fig6N/page_fig6N_v13.py` to `v16.py`, `common/axis_title_edit_20261125_v7.py` | The base page is the previous step's page (`CW_BASE_PAGE`); the checks that the base equalled the manuscript's page in its repository now check that the base page is there |
| `common/axis_title_edit_20261125_v7.py`, `common/group_names_pages.py` | Each edits several pages in one run; `CW_JOBS` picks the page of the replayed item, since each page has its own base |
| `common/group_names.py` | The bold font is subset with fontTools (`subset_fonts(fallback=True)`) instead of MuPDF's subsetter, which in PyMuPDF 1.28.0 can damage the page's other fonts (see PyMuPDF above); the page has the same words, fonts and pixels |
| `edN/page_ed6_h_v1.py` | Stops on one of its own checks (WOT's canvas ends 0.002 mm past the page edge, the reason for v2) and is let through on that check only; v1 is run for its two panel exports, which v2 reuses |
| `edN/page_ed6_f_v2.py` | The check against its list of in-place edits is recorded as skipped (the list already holds this step's edit); the before/after picture shows the base page in place of the page of `page_ed6_f_v1.py`, which is not replayed |
| `edN/panel_ed6_h_nc2.R`, `fig6N/panel_c_v11.R` | Read `values.json` from `CW_REPO` instead of a repository's history; the gene table of each method's rank correlation with clonal fate bias is built from `values.json` (`genes.rows.<method>.all_genes_truth_subset`, `genes.rows['clonal truth'].all_genes`), and the scripts' own gates hold it equal to the registered correlations |
| `edN/export_ed6_g_v2.py`, `edN/panel_ed6_celltag_v3.R`, `edN/page_ed6_f_v2.py` | The per-seed and mean clone-level Spearman values of the CellTag-multi rows are read from `values.json` (`celltag.rows.<row>.spearman`) instead of an analysis table that is not published and that held the same values |
| `edN/page_ed7_rowname_v1.py` | Check 0a compares the source copy with the base page it was copied from; check 2b accepts the old label's line move written as `TD` as well as `Td` (cairo 1.18.6 of the environment writes `TD`, 1.18.4 wrote `Td`; same positions, same pixels); the R label step keeps the step's environment and finds Rscript on the PATH |
| `fig6N/page_fig6N_v13.py` | Makes the export of panel d that an earlier page version made, with the same function and file, when it is not there; the before/after picture shows the base page when the previous version of the page was not drawn |
| `fig6N/page_fig6N_v13.py` to `v16.py` | Write their trial pages under `out/fig6N/work/`; the R label step of v16 uses `CW_RSCRIPT` and passes on `CW_FIG_ROOT` and `CW_PYTHON` |

### Other inputs

- `capability.csv` (Supplementary Table 1) is published with the five columns the scripts read (method, paper, property
  id, property name, score), in English.
- The result files under `results/` and some tables under `root/` had run-record fields (host names, paths of the machines
  they were computed on) set to null; no script reads them.
