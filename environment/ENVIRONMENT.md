# Environment

## The runs of the paper

- Python 3.10.19 (CPython built by uv), Linux x86_64.
- PyTorch 2.11.0 with CUDA 12.8 wheels; NumPy 1.26.4, SciPy 1.13.1, scikit-learn 1.7.2, pandas 2.3.3, POT 0.9.6.post1,
  GeomLoss 0.2.6, anndata 0.11.4, scanpy 1.11.5, torchdyn 1.0.6, torchsde 0.2.6, torchcfm 1.0.7.
- `requirements-lock-cu128.txt` is the complete `uv pip freeze` of that environment (218 packages).
  `requirements-lock-cpu.txt` has the same pins with the CPU builds of `torch` and `torchvision` and without the NVIDIA
  runtime packages; it is enough for the smoke test, the unit tests and the commands that recompute the published
  numbers from the released predictions.
- `requirements-release.txt` adds the three packages of the release tools (downloads, safetensors weights, Source Data
  workbooks) with their dependencies; the model and training code do not import them. It moves two pins of the lock
  files, click (8.3.2 to 8.5.1) and idna (3.11 to 3.20), which no computation uses.
- Baselines that need their own environment (scDiffEq, WFR-MFM, CellTempo, CoSpar, MIOFlow, TIGON) are listed with
  their versions in `experiments/baselines/README.md`. The package lists of four of these environments are in this
  folder: `requirements-wfrmfm.txt` (the requirements file the WFR-MFM runs were installed from) and
  `requirements-cospar.txt`, `requirements-scdiffeq.txt` and `requirements-tigon.txt` (`pip freeze` of the environments
  the runs used). No package list was recorded for the CellTempo and MIOFlow environments.
- GPUs: NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB), NVIDIA RTX 6000 Ada Generation (48 GB) and NVIDIA A100.
  A run's segments stay on one GPU type: seeded GPU draws are identical only on the same GPU model, and a resumed
  segment refuses another type. Pretraining used data-parallel training on two GPUs.
- Deterministic settings: `CUBLAS_WORKSPACE_CONFIG=:4096:8`, fixed seeds per run (recorded in each run's
  `results.json`), `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` for checkpoints written by this code.
- Experiment tracking is off (`WANDB_MODE=disabled`).

## Install

```sh
uv venv --python 3.10 .venv
# CPU (smoke test, unit tests, recomputing the published numbers):
uv pip install --python .venv/bin/python -r environment/requirements-lock-cpu.txt \
  --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
# GPU (training as in the paper; CUDA 12.8 wheels):
uv pip install --python .venv/bin/python -r environment/requirements-lock-cu128.txt \
  --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match
uv pip install --python .venv/bin/python -r environment/requirements-release.txt
export PYTHONPATH=$PWD/src:$PWD
```

Run the code from this checkout, with `PYTHONPATH` as above or after `uv pip install -e .` (editable install). A
non-editable install is not supported: the code finds `configs/` and its default `downloads/` and `work/` folders
relative to the checkout (`experiments/common/paths.py`).

## Figures and tables

The figure and table scripts run in a separate CPU environment (R, Python 3.11 and Tectonic), described with the
figure commands in `reproduce/`.
