#!/usr/bin/env python3
"""Download and check the MOSTA sections the paper uses (standard library only).

MOSTA (Chen et al. 2022, Cell; STOmicsDB STDS0000058): bin50 sections, one per stage, the smallest file of each stage
of E10.5-E16.5 plus the E9.5 section E9.5_E2S1 (about 14 GB in all), from the CNGB FTP server.  CNGB publishes no
checksum for these files, so each file is checked by (1) its size against the server's Content-Length, (2) 32 random
1 MiB ranges re-read from the server and compared byte for byte, and (3) its sha256, written to sha256.txt.  One
connection per file (no parallel ranges: concurrent range reads of one file have returned wrong bytes on other
servers); the seven sections of E10.5-E16.5 download at the same time, one connection each (a single connection can run
at about 94 KB/s).

  python -m experiments.data.fetch_mosta [--e95-copy PATH]
      files into $SUPPDS_WORK/data/mosta/raw/ (default $CW_WORK/further_time_courses/data/mosta/raw/)
      --e95-copy: an existing local copy of E9.5_E2S1.MOSTA.h5ad to check against the server instead of downloading it

STOmicsDB's data-sharing terms apply to these files; they are not redistributed with this repository.
"""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import random
import threading
import time
import urllib.error
import urllib.request

from experiments.common import paths

W = Path(os.environ.get('SUPPDS_WORK', str(paths.work('further_time_courses'))))
D = W / 'data' / 'mosta' / 'raw'
U = 'https://ftp.cngb.org/pub/SciRAID/stomics/STDS0000058/stomics'
SECTIONS = ('E10.5_E2S1', 'E11.5_E1S3', 'E12.5_E2S1', 'E13.5_E1S4', 'E14.5_E1S3', 'E15.5_E2S1', 'E16.5_E2S1')
E95 = 'E9.5_E2S1'
MIB = 1048576
_LOG = threading.Lock()


def log(msg):
    line = f'[{time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}] {msg}'
    with _LOG:
        print(line, flush=True)
        with open(D / 'fetch.log', 'a') as f:
            f.write(line + '\n')


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _head_length(url):
    """Content-Length of one HEAD request (no redirect followed, 60 s timeout), or None."""
    opener = urllib.request.build_opener(_NoRedirect)
    try:
        with opener.open(urllib.request.Request(url, method='HEAD'), timeout=60) as r:
            v = r.headers.get('Content-Length')
    except urllib.error.HTTPError as e:                      # a redirect or an error: its own Content-Length, if any
        v = e.headers.get('Content-Length') if e.headers else None
    except (urllib.error.URLError, OSError):
        v = None
    return v.strip() if v else None


def remote_size(name):
    """The server can refuse connections for a while after many HEAD requests: wait and retry (120 x 60 s)."""
    for _ in range(120):
        v = _head_length(f'{U}/{name}')
        if v:
            return v
        time.sleep(60)
    return None


def _get(url, headers, timeout, retries, delay, sink):
    """GET url and pass the body to sink(response); connection errors, timeouts and HTTP 408, 429 and 5xx are retried
    `retries` times `delay` seconds apart; other HTTP errors fail."""
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers()), timeout=timeout) as r:
                return sink(r)
        except urllib.error.HTTPError as e:
            if e.code not in {408, 429, 500, 502, 503, 504} or attempt == retries:
                raise
        except (urllib.error.URLError, OSError):
            if attempt == retries:
                raise
        time.sleep(delay)


def spot_check(name, path, size):
    """Number of 32 random 1 MiB ranges whose bytes on the server differ from the local file (a failed read counts)."""
    bad = 0
    for _ in range(32):
        off = ((random.randrange(32768) * 32768 + random.randrange(32768)) * 1024) % (size - MIB)
        try:
            remote = _get(f'{U}/{name}', lambda: {'Range': f'bytes={off}-{off + MIB - 1}'}, 120, 10, 30,
                          lambda r: r.read())
        except Exception:                                    # noqa: BLE001  (curl -s: a failed read is a mismatch)
            remote = b''
        with open(path, 'rb') as f:
            f.seek(off)
            local = f.read(MIB)
        bad += remote != local
    return bad


def fetch_one(name, failed):
    want = remote_size(name)
    if not want:
        log(f'{name}: no Content-Length')
        failed.append(name)
        return
    path = D / name
    if path.is_file() and str(path.stat().st_size) == want:
        return
    log(f'{name}: downloading {want} bytes')
    t0 = time.time()
    part = D / f'{name}.part'

    def sink(r):
        have = part.stat().st_size if part.exists() else 0
        with open(part, 'ab' if have and r.status == 206 else 'wb') as f:   # a server that ignores the range sends all
            while True:
                block = r.read(1 << 20)
                if not block:
                    break
                f.write(block)

    try:
        _get(f'{U}/{name}', lambda: ({'Range': f'bytes={part.stat().st_size}-'}
                                     if part.exists() and part.stat().st_size else {}), 300, 20, 60, sink)
    except Exception:                                        # noqa: BLE001
        log(f'{name}: download failed')
        failed.append(name)
        return
    got = str(part.stat().st_size)
    if got != want:
        log(f'{name}: size {got} != {want}')
        failed.append(name)
        return
    part.replace(path)
    log(f'{name}: downloaded in {int(time.time() - t0)} s')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--e95-copy', type=Path, default=None,
                    help='an existing local copy of E9.5_E2S1.MOSTA.h5ad, checked against the server instead of downloaded')
    args = ap.parse_args()
    D.mkdir(parents=True, exist_ok=True)
    downloads = list(SECTIONS) + ([] if args.e95_copy else [E95])
    failed, threads = [], []
    for s in downloads:                                      # one connection per file, started 5 s apart
        t = threading.Thread(target=fetch_one, args=(f'{s}.MOSTA.h5ad', failed))
        t.start()
        threads.append(t)
        time.sleep(5)
    for t in threads:
        t.join()
    if failed:
        log('a download failed')
        raise SystemExit(1)
    for s in SECTIONS + (E95,):
        name = f'{s}.MOSTA.h5ad'
        want = remote_size(name)
        path = args.e95_copy if (s == E95 and args.e95_copy) else D / name
        got = str(path.stat().st_size) if path.is_file() else ''
        if got != want:
            log(f'{name}: local {got} != server {want}')
            raise SystemExit(1)
        bad = spot_check(name, path, int(want))
        if bad:
            log(f'{name}: {bad} of 32 spot ranges differ from the server')
            raise SystemExit(1)
        h = hashlib.sha256()
        with open(path, 'rb') as f:
            for block in iter(lambda: f.read(1 << 22), b''):
                h.update(block)
        with open(D / 'sha256.txt', 'a') as f:
            f.write(f'{h.hexdigest()}  {name}  {want}  {path}\n')
        log(f'{name}: size ok, 32/32 spot ranges equal, sha256 {h.hexdigest()}')
    log('all sections fetched and checked')
    (D / 'FETCH_DONE').touch()


if __name__ == '__main__':
    main()
