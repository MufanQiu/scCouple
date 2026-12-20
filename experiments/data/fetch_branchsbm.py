#!/usr/bin/env python3
"""Download the BranchSBM data files that the core package's BranchSBM adapter and its tests read, and check them.

What: ``cellworldmodel.benchmark.branchsbm_adapter`` loads four data sets as the BranchSBM authors prepared them
(github.com/sophtang/BranchSBM, MIT): the mouse hematopoiesis toy data, the clonidine and trametinib perturbation data
(PCA coordinates with Leiden labels) and the Veres et al. time course.  The adapter reads them from
``DEFAULT_DATA_ROOT`` = ``<repository>/3rdparty/BranchSBM/data`` (note: ``3rdparty/``, not ``paths.third_party()``);
``src/cellworldmodel/tests/test_branchsbm_adapter.py`` is skipped when that folder is absent.

From where: the repository at commit 249d34e9 (the version THIRD_PARTY_NOTICES.md names) keeps these files in git LFS;
the script downloads the four the adapter reads from GitHub's LFS media URL of that commit and checks each against the
size and SHA-256 of the copy the study used (equal to the LFS object ids at that commit).

  python -m experiments.data.fetch_branchsbm [--dest DIR]       # 343 MB

These files are not redistributed with this repository.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from experiments.common import paths
from experiments.data.fetching import Log, fetch, write_sha256_list

COMMIT = '249d34e9942bf0682c3dd3119b0ae6a886e53d26'
BASE = f'https://media.githubusercontent.com/media/sophtang/BranchSBM/{COMMIT}/data/'
DEST = paths.repo('3rdparty', 'BranchSBM', 'data')                  # branchsbm_adapter.DEFAULT_DATA_ROOT
FILES = {   # file -> (size, SHA-256 of the copy the study used)
    'mouse_hematopoiesis.csv': (475_201, 'be4360cd67e76205501de63124379be5c82506748e018197a3fdb4dbb1c7ca2f'),
    'pca_and_leiden_labels.csv': (271_796_108, 'd63d8d2732d227be59d1106e456a9caad4b016972492e08e73f29a9d7226e805'),
    'Trametinib_5.0uM_pca_and_leidenumap_labels.csv':
        (40_651_087, '1c8cda9ec3b589e99db0d7b48a8d004d6dff159a2c5c253e604e93eb95e0f723'),
    'Veres_alltime.csv': (29_912_496, 'bee561b9fd561eae6cddbf1b5aa7803a4a4049bd72bd373cbc27ec08403e9fb1'),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--dest', type=Path, default=DEST, help=f'target folder (default {DEST}, where the adapter reads)')
    args = ap.parse_args()
    log = Log(args.dest)
    log(f'sophtang/BranchSBM at {COMMIT}: {len(FILES)} files')
    for name, (size, sha) in FILES.items():
        fetch(BASE + name, args.dest / name, sha, log, size=size)
    write_sha256_list(args.dest, [args.dest / name for name in FILES])
    log('done: the BranchSBM data files are in place and checked')


if __name__ == '__main__':
    main()
