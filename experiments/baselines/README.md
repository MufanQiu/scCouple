# Baselines

This package runs the baselines of the paper in the same encoder space as the model and scores them with the same
evaluators. The baselines' own code is third-party and is not copied into this repository: the table below names each
repository or package with the commit or release pinned in Supplementary Table 2, its licence, and the directory under
`$CW_THIRD_PARTY` (default `third_party/`, see `experiments/common/paths.py`) where the modules here expect it.

## Third-party code

| Method | Code | Pinned commit or release | Licence | Where it goes | Used by |
|---|---|---|---|---|---|
| OT-CFM | [atong01/conditional-flow-matching](https://github.com/atong01/conditional-flow-matching) | `7c653857de4c25b979a740ef8b6a5d5ddb09b6c1` | MIT | `third_party/OTCFM` | `otcfm_runner.py`, `otmfm_runner.py` (`torchcfm`) |
| OT-MFM | [kkapusniak/metric-flow-matching](https://github.com/kkapusniak/metric-flow-matching), and `torchcfm` from [atong01/conditional-flow-matching](https://github.com/atong01/conditional-flow-matching) (see OT-CFM) | `e44e03ec6207d2b111c1d51a03dcc53a98f87b95`; `torchcfm` at `7c653857de4c25b979a740ef8b6a5d5ddb09b6c1` | MIT; MIT | `third_party/metric-flow-matching`, `third_party/OTCFM` | `otmfm_runner.py` (`mfm`, `torchcfm`) |
| WFR-MFM | [QiangweiPeng/WFR-FM](https://github.com/QiangweiPeng/WFR-FM) | `11c7ae99746ab023f4065f4bfea74484ce651d87` | none stated in the repository | `third_party/WFR-FM` | `wfrmfm_runner.py` (our reimplementation on WFR-FM's `src/utils.py` and `src/models.py`) |
| PI-SDE | [QiJiang-QJ/PI-SDE](https://github.com/QiJiang-QJ/PI-SDE) | `c61b3220f4df85957585561bd6b22a92c43cdc3f` | none stated in the repository | `third_party/PI-SDE` | `pisde_runner.py`, `sde_baseline_common.py` |
| PRESCIENT | [gifford-lab/prescient-analysis](https://github.com/gifford-lab/prescient-analysis) (the scripts the runs used: `src/weinreb.py`, `src/veres.py`, `src/train.py`) | `6696054f863ab72bd1984ca91cd4bf85cb8e7b27` | none stated in the repository | `third_party/prescient-analysis` | the accepted PRESCIENT commands, `prescient_runner.py`, `sde_baseline_wrapper.py`, `sde_baseline_common.py` |
| PRESCIENT (package) | [gifford-lab/prescient](https://github.com/gifford-lab/prescient) | `50971c7d495e8763eaa60f83af91f51555ed7ece` | MIT | `third_party/prescient` | listed in Supplementary Table 2; the modules here import the analysis repository above |
| CellTempo | [EperLuo/CellTempo](https://github.com/EperLuo/CellTempo) | `e1c3267a236ea818e0d36f648f213bb9da36d81f` | MIT | `third_party/CellTempo` | `celltempo.py` |
| CellTempo weights | [Hugging Face dataset EperLuo/scBaseTraj](https://huggingface.co/datasets/EperLuo/scBaseTraj) | revision `9c90fa9116d202eea2a30293a63309888c8f2584` | MIT | `third_party/scBaseTraj` (the five files the loaders read, `python -m experiments.data.fetch_celltempo_weights`) | `celltempo.py` (backbone and VQ-VAE checkpoints under `model_ckpt/`) |
| scDiffEq | [scDiffEq/scDiffEq](https://github.com/scDiffEq/scDiffEq), PyPI `scdiffeq` | release `0.1.10rc0` (tag `v0.1.10rc0`, `759ee4f13961a38d3643c419cc4ca1bb1a1ee6f4`) | AGPL-3.0 | its own environment (pip) | `scdiffeq_runner.py`, `scdiffeq_positive_control*.py` |
| LARRY-dataset (scDiffEq's scoring of the positive control) | [pinellolab/LARRY-dataset](https://github.com/pinellolab/LARRY-dataset), PyPI `larry-dataset` | release `0.1.0.dev5` | MIT | `third_party/LARRY-dataset/` (the wheel and its unpacked sources in `larry-src/`) | `scdiffeq_positive_control*.py` |
| CoSpar | [ShouWenWang-Lab/cospar](https://github.com/ShouWenWang-Lab/cospar), PyPI `cospar` | release `0.5.0` | MIT | its own environment (pip) | `cospar_runner.py` |
| MIOFlow | [KrishnaswamyLab/MIOFlow](https://github.com/KrishnaswamyLab/MIOFlow) | `ec4b8ba06784aeba0f6e2be6c6204a8e806e1c77` | Yale non-commercial licence (see the repository's `LICENSE`) | `third_party/MIOFlow` | the toy double well (Extended Data Fig. 5), `experiments/toy/` |
| TIGON | [yutongo/TIGON](https://github.com/yutongo/TIGON) | `1ed92cfcc250415fc01b4d344a308b0680cc9635` | MIT | `third_party/TIGON` | the toy double well (Extended Data Fig. 5), `experiments/toy/` |

`fetch_third_party.py` clones every git repository of the table at its pinned commit (`--list` prints the table,
`--only NAME ...` restricts it). The CellTempo weights are not cloned (their repository also holds about 3.8 TB of
training data): `python -m experiments.data.fetch_celltempo_weights` downloads the five files the loaders read and checks
them by SHA-256. Python packages are installed with pip:

```
# PI-SDE needs two small packages; the accepted commands put this directory on PYTHONPATH
pip install --target "$CW_THIRD_PARTY/baseline-dependencies" boltons==23.0.0 trampoline==0.1.2
# scDiffEq's scoring of the positive control: the wheel and its unpacked sources
pip download --no-deps larry-dataset==0.1.0.dev5 -d "$CW_THIRD_PARTY/LARRY-dataset"
python -m zipfile -e "$CW_THIRD_PARTY"/LARRY-dataset/larry_dataset-0.1.0.dev5-py3-none-any.whl "$CW_THIRD_PARTY/LARRY-dataset/larry-src"
```

The baselines' data files from their authors are downloaded by the scripts in `experiments/data/` and checked by SHA-256
against the copies the runs read: the PRESCIENT authors' KEGG growth rates of the LARRY cells and their mapping onto our
rows (`python -m experiments.data.fetch_prescient_growth`, after `fetch_third_party --only prescient-analysis`),
scDiffEq's Task-1 AnnData and released runs (`python -m experiments.data.fetch_scdiffeq`), CoSpar's preprocessed LARRY
data (`python -m experiments.data.fetch_cospar`) and the LARRY GEO files (`python -m experiments.data.fetch_geo larry`).

## Environments

Most baselines run in the project environment (Python 3.10, PyTorch 2.11, NumPy 1.26.4, SciPy 1.13.1, scikit-learn
1.7.2, POT 0.9.6). Four run in their own environment; their entry points are started with that environment's
interpreter, and every command, as everywhere in this repository, runs with `PYTHONPATH=<checkout>/src:<checkout>`
because the modules import `experiments.common.paths`:

| Environment variable | Environment | Started with it |
|---|---|---|
| `CW_WFRMFM_PYTHON` | WFR-FM: Python 3.10.19, PyTorch 2.11.0, SciPy 1.15.3, pandas 2.2.3, POT (`environment/requirements-wfrmfm.txt`) | the accepted WFR-MFM commands (`accepted_commands.wfrmfm`) |
| `CW_SCDIFFEQ_PYTHON` | scDiffEq 0.1.10rc0: Python 3.11.12, PyTorch 2.10.0, Lightning 2.6.6, GeomLoss 0.3.1 (`environment/requirements-scdiffeq.txt`) | `scdiffeq_runner.py`, `scdiffeq_positive_control.py`, `scdiffeq_positive_control_runner.py` |
| `CW_CELLTEMPO_PYTHON` | CellTempo: Python 3.10.19, PyTorch 2.7.1+cu128, Transformers 4.47.0, Diffusers 0.30.1, NumPy 1.26.4 | the CellTempo stages of `celltempo.py` that call the authors' code |
| `CW_COSPAR_PYTHON` | CoSpar 0.5.0 (`environment/requirements-cospar.txt`) | `cospar_runner.py` |

`accepted_commands.wfrmfm` reads `CW_WFRMFM_PYTHON` (the current interpreter when it is not set). No code reads the other three: they name the interpreter of each environment, and the listed entry points are started with it (for example `$CW_SCDIFFEQ_PYTHON -m experiments.baselines.scdiffeq_runner ...`). `PRESCIENT_ANALYSIS_SRC` (the `src/` directory of
prescient-analysis) is set by the callers from `paths.third_party('prescient-analysis', 'src')`. The WFR-MFM runner
checks that `third_party/WFR-FM` is a git checkout at its pinned commit.

## The snapshot baselines of the forecasting comparison

OT-CFM (adjacent time pairing), OT-MFM, WFR-MFM, PI-SDE and PRESCIENT were each run with one fixed command per study
and seed. `accepted_commands.py` lists these commands explicitly; in every encoder space only the representation, the
split data and the output directory are replaced (`snapshot_baselines_pipeline.py`), and PRESCIENT on ZESTA uses the
learning rate 0.0025 instead of 0.005 (applied by the forecasting driver). `python -m experiments.forecasting.pipeline
baseline-argv` writes all 45 commands of the shared space without training anything.

| Module | What it does |
|---|---|
| `accepted_commands.py` | the accepted commands of the snapshot baselines |
| `snapshot_baselines_pipeline.py` | split data, the accepted commands in a given space, OT-CFM / OT-MFM / WFR-MFM runs and their joint scoring |
| `sde_baselines.py` | PI-SDE and PRESCIENT runs, checkpoint selection, held-out and fate exports |
| `otcfm_runner.py`, `otmfm_runner.py`, `wfrmfm_runner.py`, `pisde_runner.py`, `prescient_runner.py` | the runners the accepted commands call |
| `sde_baseline_common.py`, `select_sde_checkpoint.py`, `select_checkpoint_by_energy.py`, `held_out_export.py`, `sde_baseline_wrapper.py`, `sde_diffusion_calibration.py` | loading, checkpoint selection and prediction export of PI-SDE and PRESCIENT |
| `split_data_export.py` | the split data (train, validation, test tensors and statistics) the SDE baselines read |
| `prescient_clonal_fate_inputs.py` | the clonal-fate arrays that PRESCIENT's analysis code expects for LARRY |
| `celltempo.py` | CellTempo zero-shot predictions and their scoring |
| `scdiffeq.py`, `scdiffeq_runner.py`, `scdiffeq_long_training.py`, `scdiffeq_positive_control.py`, `scdiffeq_positive_control_runner.py` | scDiffEq under our protocol, with the authors' training length, and the positive control in the authors' representation |
| `cospar_runner.py`, `cospar_scoring.py` | CoSpar maps and their scoring |
| `fetch_third_party.py` | checks out the third-party repositories above |
