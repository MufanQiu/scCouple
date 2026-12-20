#!/usr/bin/env python3
"""Download CoSpar's preprocessed LARRY data that experiments/baselines/cospar_runner.py reads and check it.

What: CoSpar (Wang et al., Nat. Biotechnol. 40:1066, 2022) ships its own preprocessed AnnData of the LARRY in vitro data
(LARRY_adata_preprocessed.h5ad, 49,116 clonally labelled cells), which ``cs.datasets.hematopoiesis()`` loads.  The
runner's reproduction of CoSpar on its own data (stages repro, repro-score, repro-ceiling-posthoc) and its alignment of
CoSpar's cells to ours (truth-ours) read it from ``$COSPAR_ROOT/data/cospar_data/`` (cospar_runner.LARRY).

From where: the Klein lab server, at the URL the CoSpar loader used up to CoSpar commit 61ee3a2647 (2024-06-12)
(cospar_runner.LARRY_URL); the loader of the pinned package (cospar 0.5.0) points to a server that refused the download.
The runner downloads the file itself when it is missing, without checking it; this script downloads it ahead and checks
its size and SHA-256 against the copy the study used, so that the runner finds a checked file.

  python -m experiments.data.fetch_cospar          # 187 MB into $COSPAR_ROOT/data/cospar_data/ (default <work>/cospar)

The server states no licence for the file (the CoSpar package is MIT); cite CoSpar (Wang et al. 2022) and the LARRY data
(Weinreb et al. 2020).  It is not redistributed with this repository.
"""
from __future__ import annotations

import argparse

from experiments.baselines.cospar_runner import LARRY, LARRY_URL
from experiments.data.fetching import Log, fetch, write_sha256_list

SIZE, SHA256 = 186_750_814, '16607046cd2550dbcdb33c24c58e5b8852c5558f7b52a437e0ae20b0137ef881'


def main():
    argparse.ArgumentParser(description=__doc__.split('\n')[0]).parse_args()
    log = Log(LARRY.parent)
    fetch(LARRY_URL, LARRY, SHA256, log, size=SIZE)
    write_sha256_list(LARRY.parent, [LARRY])
    log('done: CoSpar LARRY data in place and checked')


if __name__ == '__main__':
    main()
