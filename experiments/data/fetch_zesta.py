#!/usr/bin/env python3
"""Download the ZESTA spatial time course from STOmicsDB and check that it is the file the study used.

ZESTA (Liu et al., Dev Cell 57(10), 2022; doi:10.1016/j.devcel.2022.04.009) is STOmicsDB dataset
STDS0000057 (raw data: CNGB Sequence Archive CNP0002220). The study used the dataset's six-time-point
Stereo-seq file `spatial_sixtime_slice_stereoseq.h5ad` exactly as STOmicsDB serves it: 13,166 bins by
26,628 genes, integer-valued counts in `layers["counts"]`, the time point in `obs["time"]`. Nothing else is
done to the file before encoding; the encoder reads `layers["counts"]` through the same input transform
as every other study (gene vocabulary mapping, then log1p of counts per 10,000). The cell-level split of
the 13,166 bins is published with the data (`splits/zesta/cells.tsv`).

This script downloads the file (resuming a partial download), then checks its size and SHA-256 against
the copy the study read. Only the Python standard library is needed.

    python -m experiments.data.fetch_zesta                  # into the data folder, where the encoding step reads it
    python -m experiments.data.fetch_zesta --out <folder>

Over a slow connection to CNGB (about 60 kB/s from abroad) the download takes about an hour; an interrupted run
resumes where it stopped.

Cite STOmicsDB and the original paper when using the data (STOmicsDB Data Sharing Policy, Art. 16).
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

URL = "https://ftp.cngb.org/pub/SciRAID/stomics/STDS0000057/stomics/spatial_sixtime_slice_stereoseq.h5ad"
NAME = "spatial_sixtime_slice_stereoseq.h5ad"
SIZE = 244_954_044
SHA256 = "ca3ba6e74f18f123aad33cb7218dc8604869aa95b402227019a7b7af895926c8"
CHUNK = 1 << 20


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def download(part: Path, retries: int, timeout: float) -> None:
    for attempt in range(1, retries + 1):
        have = part.stat().st_size if part.exists() else 0
        if have == SIZE:
            return
        if have > SIZE:
            part.unlink()
            have = 0
        request = urllib.request.Request(URL, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response, part.open("ab" if have else "wb") as f:
                if have and response.status != 206:
                    raise urllib.error.URLError("the server ignored the range request")
                for block in iter(lambda: response.read(CHUNK), b""):
                    f.write(block)
        except (urllib.error.URLError, OSError) as err:
            wait = min(300, 15 * attempt)
            print(f"attempt {attempt}: {err}; {part.stat().st_size if part.exists() else 0:,} of {SIZE:,} bytes; "
                  f"retrying in {wait} s", file=sys.stderr, flush=True)
            time.sleep(wait)
    if not part.exists() or part.stat().st_size != SIZE:
        raise SystemExit(f"download incomplete after {retries} attempts")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=None,
                        help="folder to write the file into (default: external/zesta/ in the local copy of the dataset "
                             "repository, which is where the encoding step reads it)")
    parser.add_argument("--retries", type=int, default=50)
    parser.add_argument("--timeout", type=float, default=120.0, help="seconds without data before a retry")
    args = parser.parse_args()
    if args.out is None:
        from experiments.common import paths
        folder = paths.data("external", "zesta")
    else:
        folder = Path(args.out)
    folder.mkdir(parents=True, exist_ok=True)
    final, part = folder / NAME, folder / (NAME + ".part")
    if final.exists() and final.stat().st_size == SIZE and sha256_file(final) == SHA256:
        print(f"{final}: present, SHA-256 {SHA256}")
        return 0
    download(part, args.retries, args.timeout)
    digest = sha256_file(part)
    if digest != SHA256:
        print(f"SHA-256 {digest} differs from the file the study used ({SHA256}); the server copy has changed. "
              f"The partial file is kept at {part}.", file=sys.stderr)
        return 1
    os.replace(part, final)
    print(f"{final}: {SIZE:,} bytes, SHA-256 {SHA256} (the file the study used)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
