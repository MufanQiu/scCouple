#!/usr/bin/env python3
"""Download the scDiffEq authors' files that the scDiffEq baseline reads and check them (standard library only).

What and why: scDiffEq (Vinyard et al., Nat. Mach. Intell. 7:1969, 2025) is a baseline of the fate comparison.  Two of
its stages read files the authors published:

  task1     their Task-1 AnnData of the LARRY in vitro data, read by the positive control
            (experiments/baselines/scdiffeq_positive_control.py, stage prep), with the download record PROVENANCE.json
            next to it.  From figshare: article 23699991 ("LARRY LT-scRNA-seq dataset formatted for fate prediction",
            doi:10.6084/m9.figshare.23699991.v1), file 41591139, adata.Weinreb2020.in_vitro.task_02.fate_prediction.h5ad
            (2.9 GB), checked against figshare's md5 and the SHA-256 of the copy the study used (AUTHORS_SHA).  The
            URL that the authors' loader uses (figshare.com/ndownloader/...) answers automated clients with an empty
            HTTP 202 page; the figshare API's download URL of the same file id (ndownloader.figshare.com) is used.
  released  their released LARRY fate-prediction runs, read by experiments/baselines/scdiffeq.py (stage released, post
            hoc and descriptive) and by the positive control's scoring: hparams.yaml and every accuracy.csv of the 64
            runs, and metrics.csv of the five runs with velocity-ratio target 2.5, from
            github.com/scDiffEq/scdiffeq-analyses at commit 0c630b3d (the version the paper cites; MIT), folder
            manuscript/models/LARRY.fate_prediction.  The 511 files are stored under $SCDIFFEQ_ROOT/released with the
            names the readers expect (files/<version>__<path with "/" replaced by "__">, metrics-v<n>.csv); their
            sources, sizes and SHA-256 are listed in configs/baselines/scdiffeq_released_files.tsv, whose own SHA-256
            is recorded here.

The PRESCIENT growth file these stages also read comes from experiments.data.fetch_prescient_growth, the LARRY GEO clone
matrix from experiments.data.fetch_geo larry, and the LARRY-dataset wheel as baselines/README.md describes.

  python -m experiments.data.fetch_scdiffeq [task1] [released]        # default: both

The figshare record states no licence; cite scDiffEq (Vinyard et al. 2025) and the LARRY data (Weinreb et al. 2020).
These files are not redistributed with this repository.
"""
from __future__ import annotations

import argparse
import csv
import json
import time

from experiments.baselines.scdiffeq import RELEASED, RELEASED_COMMIT
from experiments.baselines.scdiffeq_positive_control import AUTHORS_H5AD, AUTHORS_MD5, AUTHORS_SHA
from experiments.common import paths
from experiments.data.fetching import Log, digest, fetch, write_sha256_list

TASK1_ARTICLE, TASK1_FILE, TASK1_SIZE = 23699991, 41591139, 2_911_857_333
TASK1_URL = f'https://ndownloader.figshare.com/files/{TASK1_FILE}'
RELEASED_TABLE = paths.repo('configs', 'baselines', 'scdiffeq_released_files.tsv')
RELEASED_TABLE_SHA = 'eea0bd6e06f0b445ef346309fe3cba8e22a7175c2c26772979e80728e8de112d'
RELEASED_BASE = (f'https://raw.githubusercontent.com/scDiffEq/scdiffeq-analyses/{RELEASED_COMMIT}/'
                 'manuscript/models/LARRY.fate_prediction/')


def task1():
    folder = AUTHORS_H5AD.parent
    log = Log(folder)
    started = time.time()
    present = AUTHORS_H5AD.is_file()
    fetch(TASK1_URL, AUTHORS_H5AD, AUTHORS_SHA, log, size=TASK1_SIZE, md5=AUTHORS_MD5)
    record = {'url': TASK1_URL, 'figshare_article': TASK1_ARTICLE, 'doi': f'10.6084/m9.figshare.{TASK1_ARTICLE}.v1',
              'file': AUTHORS_H5AD.name, 'bytes': TASK1_SIZE, 'md5': AUTHORS_MD5, 'sha256': AUTHORS_SHA,
              'size_ok': True, 'md5_ok': True, 'sha256_ok': True,
              'downloaded_utc': None if present else time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
              'seconds': None if present else round(time.time() - started, 1),
              'loader': 'experiments.data.fetch_scdiffeq task1'
                        + (' (file already present, checked)' if present else '')}
    (folder / 'PROVENANCE.json').write_text(json.dumps(record, indent=1) + '\n')
    write_sha256_list(folder, [AUTHORS_H5AD])
    log('task1: done')


def released():
    log = Log(RELEASED)
    if digest(RELEASED_TABLE) != RELEASED_TABLE_SHA:
        log.stop(f'{RELEASED_TABLE} has changed (SHA-256 {RELEASED_TABLE_SHA} expected)')
    with open(RELEASED_TABLE, newline='') as f:
        rows = list(csv.DictReader(f, delimiter='\t'))
    log(f'released: {len(rows)} files of scDiffEq/scdiffeq-analyses@{RELEASED_COMMIT}')
    targets = []
    for i, row in enumerate(rows, 1):
        target = RELEASED / row['file']
        fetch(RELEASED_BASE + row['source'], target, row['sha256'], log, size=int(row['bytes']), quiet=True)
        targets.append(target)
        if i % 100 == 0:
            log(f'released: {i} of {len(rows)} files in place and checked')
    write_sha256_list(RELEASED, targets)
    log(f'released: done, {len(rows)} files in place and checked')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('parts', nargs='*', metavar='part', help='task1 and/or released (default: both)')
    args = ap.parse_args()
    steps = {'task1': task1, 'released': released}
    unknown = sorted(set(args.parts) - set(steps))
    if unknown:
        ap.error(f'unknown parts {unknown}; choose from {sorted(steps)}')
    for part in dict.fromkeys(args.parts or steps):
        steps[part]()


if __name__ == '__main__':
    main()
