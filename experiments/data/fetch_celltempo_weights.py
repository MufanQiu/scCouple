#!/usr/bin/env python3
"""Download the released CellTempo weights that experiments/baselines/celltempo.py loads and check them.

What: CellTempo (Luo et al., bioRxiv 10.64898/2026.02.08.704720) runs zero-shot in the fate comparison with its public
weights: the backbone trained on scBaseTraj (checkpoint-10000) and the VQ-VAE trained on scBaseCount
(checkpoint-700000).  celltempo.py loads them with ``CellTempo_backbone.from_pretrained(BACKBONE)`` and
``VQModel.from_pretrained(VQ_DIR)`` from ``<third_party>/scBaseTraj/model_ckpt/...``.

From where: the Hugging Face dataset EperLuo/scBaseTraj at revision 9c90fa91 (the revision celltempo.py pins as
HF_REVISION; card licence MIT).  That repository also holds the scBaseTraj training data (about 3.8 TB) and optimizer
states, so a git clone is not practical; this script downloads only the five files the two loaders read, from
``https://huggingface.co/datasets/EperLuo/scBaseTraj/resolve/<revision>/<path>``.

Why the checks: every file is compared with the SHA-256 and size of the copy the study downloaded (for the two weight
files these equal the git-lfs object ids of the revision); a file with other content is not put in place.  The authors'
code (github.com/EperLuo/CellTempo at e1c3267a, MIT; it holds the gene list and token vocabulary celltempo.py reads) is
checked out by ``python -m experiments.baselines.fetch_third_party --only CellTempo``.

  python -m experiments.data.fetch_celltempo_weights          # about 2.0 GB into <third_party>/scBaseTraj/
"""
from __future__ import annotations

import argparse

from experiments.baselines.celltempo import BACKBONE, HF_REVISION, VQ_DIR
from experiments.common import paths
from experiments.data.fetching import Log, fetch, write_sha256_list

REPO = 'EperLuo/scBaseTraj'
ROOT = paths.third_party('scBaseTraj')
# path in the repository -> (local file, size, SHA-256 of the copy the study used)
FILES = {
    'model_ckpt/celltempo_backbone_train_on_scbasetraj/checkpoint-10000/config.json':
        (BACKBONE / 'config.json', 799, '6ff09c298a4c047db1c485ab0c7d500e45e0a2df768c733334ba95b64aae4e79'),
    'model_ckpt/celltempo_backbone_train_on_scbasetraj/checkpoint-10000/generation_config.json':
        (BACKBONE / 'generation_config.json', 69, 'ad79472abcca9058b5cab97382fb8302d44d06c01a925ad256f4ac36c737d93b'),
    'model_ckpt/celltempo_backbone_train_on_scbasetraj/checkpoint-10000/model.safetensors':
        (BACKBONE / 'model.safetensors', 1_717_841_656,
         '7a51db6535f8dda5ab5b5ce29e2f9a6e7a43c13399e7d7e04c623a3d3ed9d912'),
    'model_ckpt/vqvae_train_on_scbasecount/checkpoint-700000/vqmodel/config.json':
        (VQ_DIR / 'config.json', 791, 'e96008224bcf2eb020c27d6375ab016e39e16d3d748d7fb13b35ca62c2313d01'),
    'model_ckpt/vqvae_train_on_scbasecount/checkpoint-700000/vqmodel/diffusion_pytorch_model.bin':
        (VQ_DIR / 'diffusion_pytorch_model.bin', 267_792_768,
         '50f0c02ce1f6d2898bb70481cd6f3c1331eb2c092c7723894dfcbb2d712857d1'),
}


def main():
    argparse.ArgumentParser(description=__doc__.split('\n')[0]).parse_args()
    log = Log(ROOT)
    log(f'{REPO} at revision {HF_REVISION}: {len(FILES)} files')
    for rel, (target, size, sha) in FILES.items():
        url = f'https://huggingface.co/datasets/{REPO}/resolve/{HF_REVISION}/{rel}'
        fetch(url, target, sha, log, size=size)
    write_sha256_list(ROOT, [target for target, _, _ in FILES.values()])
    log('done: the CellTempo weights are in place and checked')


if __name__ == '__main__':
    main()
