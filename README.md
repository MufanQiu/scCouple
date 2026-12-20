# scCouple

Code for the paper *Learning each cell's fate from unpaired single-cell snapshots with a self-coupled generative
model*.

scCouple learns where each cell goes from unpaired single-cell snapshots. Single-cell sequencing destroys the cells it
measures, so a time course records populations, not the path of any one cell; a model that only matches later
populations can send cells to the wrong fates without any loss of fit. scCouple pairs a generator whose samples from one
cell can reach several fates in a single step with *self-coupling*, which projects the generator's own samples onto the
observed later cells and trains it on the resulting per-cell targets, without lineage labels. Predictions are scored
per cell against lineage barcodes that never enter training.

**Names.** The Python package under `src/` is named `cellworldmodel` (`import cellworldmodel`), and the released files (`values.json` and the results and readings of the dataset repository) and code identifiers keep the internal name Chreode: Chreode or `cellworldmodel` in a file name, column, key or identifier of this release is scCouple, the model of the paper. The files keep these names so that their SHA-256 digests and automated checks stay valid.

## Relation to Chreode

*Chreode: A Cell World Model for One-Step Temporal Dynamics and Perturbation Prediction* (arXiv:2605.28111, May 2026;
code at [github.com/MufanQiu/Chreode](https://github.com/MufanQiu/Chreode)) is a separate paper on population-level
prediction. scCouple is an independent, later work that builds on its population-prediction method and focuses on
per-cell fate prediction. This repository is self-contained: it holds the code, settings and commands for every figure
and table of the scCouple paper, including its population-prediction results, and does not need the Chreode
repository.

## Data and weights

- Data, splits and results: [huggingface.co/datasets/MufanQiu/scCouple](https://huggingface.co/datasets/MufanQiu/scCouple)
- Trained weights: [huggingface.co/MufanQiu/scCouple](https://huggingface.co/MufanQiu/scCouple)

`python scripts/download.py` fetches the files listed in the release manifest under `releases/` at their pinned
revisions and checks each against its SHA-256.

## Repository layout

| Path | Contents |
|---|---|
| `src/cellworldmodel/` | The model package: the count-splitting encoder, the generator, the training objectives, dynamics pretraining, fine-tuning and per-cell fate training, metrics, tests |
| `experiments/` | The analyses of the paper by topic: `encoder/`, `states/`, `pretraining/`, `forecasting/`, `baselines/`, `fate/`, `self_coupling/`, `toy/`, `analyses/`, `data/` (download scripts for data we do not redistribute); `common/` holds the path handling and small shared helpers |
| `configs/` | Training and analysis settings |
| `figures/` | The figure and table code: the scripts that drew every page of the paper, the replay tool that runs them from the released inputs and compares the pages with the paper's, and the figure environment (`figures/README.md`) |
| `reproduce/` | What can be recomputed from the released files, at three levels, with the commands: the readings and the figure and table pages (CPU), the stages that retrain from the released files (GPU), and the stages that need inputs downloaded or regenerated first |
| `releases/` | Release manifests: every released file with its size, SHA-256 and repository revision |
| `scripts/` | Download and maintenance scripts |

## System requirements

- **Operating systems.** Linux x86_64: training, evaluation, the readings and the smoke test were run there. macOS
  arm64: the CPU replay of the figure and table pages (`figures/README.md`).
- **Software.** Python 3.10.19 with PyTorch 2.11.0, NumPy 1.26.4, SciPy 1.13.1, scikit-learn 1.7.2, pandas 2.3.3,
  POT 0.9.6.post1, GeomLoss 0.2.6, anndata 0.11.4 and scanpy 1.11.5. `environment/requirements-lock-cu128.txt` pins the
  complete environment of the paper's runs (218 packages, CUDA 12.8 builds); `environment/requirements-lock-cpu.txt`
  has the same pins with the CPU build of PyTorch and without the NVIDIA runtime packages (184 packages). Details:
  `environment/ENVIRONMENT.md`.
- **Hardware.** Installation, the smoke test, recomputing the published numbers and replaying the figures need only a
  CPU; the smoke test uses about 5 GB of memory. Training as in the paper needs an NVIDIA GPU with CUDA 12.8: the
  paper's runs used RTX PRO 6000 Blackwell (96 GB), RTX 6000 Ada (48 GB) and A100 GPUs, and pretraining used two GPUs.

## Installation

```sh
git clone https://github.com/MufanQiu/scCouple.git
cd scCouple
uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python -r environment/requirements-lock-cpu.txt \
  --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
uv pip install --python .venv/bin/python -r environment/requirements-release.txt
uv pip install --python .venv/bin/python -e .
```

For GPU training, install `environment/requirements-lock-cu128.txt` from the CUDA 12.8 wheel index instead
(`environment/ENVIRONMENT.md`). On a Linux compute node (AMD EPYC 9654, eight logical CPUs, a university network) with
an empty `uv` cache, the four `uv` commands took 14 seconds in all, including the download of Python 3.10.19 by `uv`;
the CPU lock file's line took 11 of them, and its time depends mainly on the network. The clone takes about a second.

## Demo

```sh
.venv/bin/python smoke/smoke_test.py --out work/smoke
```

Run it from the repository root. The smoke test runs the whole method on a small simulated data set on a CPU: unpaired
snapshots of a two-dimensional double well at t = 0, 1, 2 and 4, a round-0 model trained on the population objective,
the self-coupling tables built from that model's own samples, and a round-1 model trained on them. It writes
`work/smoke/smoke_result.json` with, for each round, the energy distance of the predicted population to held-out cells
at t = 1, 2 and 4 and the per-cell fate information gain (nats) against the exact fate probabilities, the time of each
stage, and `"status": "pass"` when both rounds ran and gave finite samples and scores. With 40 updates per round the
numbers only show that the code path runs; they are not results of the paper. On the same node it took 174 seconds (wall
clock) with the default four threads, with a peak of 4.8 GB of memory.

## Running on your own data

The training entry point, `python -m cellworldmodel.script.run_intermediate_eval`, reads a time course as a directory
`<root>/<name>/`, given by `--dataset paper_native_<name>` and the environment variable
`CWM_PAPER_BENCH_REPRESENTATION_ROOT=<root>`. The directory holds three files:

- `representations.npz`: the cell states, one row per cell, under the key `scvi128`;
- `metadata.tsv`: one row per cell in the same order, with the columns `time` (a number) and `split` (`train`, `val`
  or `test`), and optionally `cell_type`;
- `split_manifest.json`: the encoder that made the states, as the exports of this repository record it, or
  `{"representation_is_native_space": true}` for coordinates of your own.

The smoke test builds such a directory from its simulated cells (`smoke/smoke_test.py`) and trains through this entry
point. States in the space of the released encoder come from your own expression matrix:

```sh
python scripts/download.py --only weights --pattern 'encoder/*'
python scripts/prepare_work.py --only encoder --manifest releases/v1.0.json
```

```python
from cellworldmodel.foundation.codec import build_codec
from experiments.common.weights import encoder_checkpoint, gene_vocabulary

codec = build_codec('n2nxe128', device='cpu', checkpoint=encoder_checkpoint(), gene_vocab=gene_vocabulary())
states = codec.encode(counts, genes)        # float32, one row of 128 values per cell
```

Run it from the repository root. `counts` is a cells-by-genes matrix of non-negative expression on the linear scale,
such as molecule counts, not log-transformed (a SciPy sparse matrix or a NumPy array), and `genes` its gene symbols,
mouse symbols or the human symbols of one-to-one orthologues. The encoder matches them to its vocabulary of 16,485 genes
without regard to case, sums columns that match the same gene, leaves out columns that match none, and applies its own
normalization (log1p of counts per 10,000). Write `split_manifest.json` with an `encoder` block, as `encoder_provenance`
in `experiments/states/export_representations.py` builds it. The training settings of a name come from
`src/cellworldmodel/benchmark/configs.py` (a name it does not list gets the default settings of these exports); the
commands of the paper's pretraining and fine-tuning, with all their arguments, are in
`experiments/forecasting/accepted_commands.py`, and `experiments/forecasting/further_time_courses.py` runs the whole
path for the six further time courses of Fig. 2b, from count matrices to scores.

Self-coupling, the per-cell fate method of the paper, is run by the drivers of its two lineage-traced studies,
`experiments/self_coupling/rounds_larry.py` and `rounds_celltag_multi.py`: they build the self-coupling tables with
`experiments/self_coupling/core.py` and train with the per-source term of the same entry point (`--lambda-psrc`,
`--psrc-targets`). Another data set needs a driver of the same kind.

## Reproducing the paper

`reproduce/README.md` says what can be recomputed from the released files, with the commands, at three levels: on a CPU,
the readings behind the published numbers and the figure and table pages; on GPUs, the training stages that start from
the released files; and the stages that need third-party data or code downloaded first.

## Training objective

The generator is trained on the population objective: three population-matching terms, the energy distance, a
multi-scale squared maximum mean discrepancy (MMD²) and the drifting-field loss of Deng et al. (arXiv:2602.04770),
plus a downhill regularizer with weight 0.1, which pairs each source cell with its own zero-noise one-step prediction and
does not read later cells. The four terms are weighted by learned log variances (initial value 0, clamped to [−5, 5],
optimized with the network parameters by the same AdamW optimizer). Self-coupling adds to this population objective a
per-source energy score with a fixed weight. The output adapter on the frozen backbone is trained with the three
population-matching terms only.

## Acknowledgements

The drifting-field loss follows *Generative Modeling via Drifting* (Deng et al., arXiv:2602.04770) and its official
implementation ([github.com/lambertae/drifting](https://github.com/lambertae/drifting), MIT License), adapted to cell
states: the features are standardized on the target population, the temperatures are set by the median heuristic, and
the populations are unweighted. The generator's transformer blocks follow the same reference implementation and the DiT
block of Peebles & Xie (2023). Licences of adapted code are listed in `THIRD_PARTY_NOTICES.md`. In its early
development, this work also drew on an unofficial PyTorch reproduction of the drifting model
([github.com/tyfeld/drifting-model](https://github.com/tyfeld/drifting-model)); we thank its author.

Baseline methods are not included; `experiments/baselines/README.md` lists their repositories, the commits used and
their licences.

## Licence

MIT (see `LICENSE`) for the code and the trained weights. The data files we produced are released under CC BY 4.0;
data derived from public studies remain subject to the terms of their sources (see the dataset card).

## Citation

See `CITATION.cff`.


## Identifier and provenance notes

- **Internal `Chreode` and legacy `D1-r1-L3` / `D1-r2-L3` keys:** Some internal package identifiers, released JSON keys (`values.json`), and legacy score-file tags retain the earlier development name `Chreode` or legacy label `D1-r1-L3` / `D1-r2-L3` for the main LARRY chain whose selected weight is `lambda = 1` (the earlier unregressed `lambda = 3` chain is documented separately in `configs/perturbation_chain_original.json` and `experiments/self_coupling/rounds_larry.py`).
- **Unused perturbation panel definitions:** `experiments/analyses/in_silico_perturbation.py` defines an exploratory basophil/mast/eosinophil transcription factor (`Gata2`) and a four-TF `ENSEMBLE` alongside the pre-specified neutrophil–monocyte 10-TF and 7-marker panels; only the pre-specified neutrophil–monocyte panels are reported in the paper.
