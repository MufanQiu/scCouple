#!/usr/bin/env python3
"""Download the scLTdb files that the expanded encoder corpus reads and check them (standard library only).

scLTdb (Zenodo record 12176634) publishes h5ad files and zip archives of h5ad files.  The file list, sizes and md5
checksums come from the Zenodo API; every downloaded file is checked against its size and md5.  The h5ad files that
configs/scltdb_inventory.json lists are placed where experiments/encoder/expanded_corpus.py reads them, under
paths.data('external/scltdb'): top-level files as <file>.h5ad, files inside an archive <archive>.zip as
unzipped/<archive>/<file>.h5ad (the archive is kept next to them).  Every placed h5ad is then compared with the sha256
the inventory records; sha256.txt, fetch.log and FETCH_DONE are written in the same directory.  An interrupted download
resumes from its .part file; a file already present with the right size and md5 is not downloaded again.

  python -m experiments.data.fetch_scltdb [--plan PATH]
      every file the inventory lists (46 Zenodo files, about 26 GB)
      --plan: only the files of the rows that the expanded corpus plan ($S2X_ROOT/plan.json, written by
              `python -m experiments.encoder.expanded_corpus plan`, which reads only the inventory) marks as
              candidates; pack-file reads no other file
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time
import urllib.error
import urllib.request
import zipfile

from experiments.common import paths

RECORD = 'https://zenodo.org/api/records/12176634'
ROOT = paths.data('external', 'scltdb')
INVENTORY = paths.repo('configs', 'scltdb_inventory.json')
RETRIES, RETRY_DELAY = 10, 30                              # download attempts after the first, seconds between them
TRANSIENT_HTTP = {408, 429, 500, 502, 503, 504}


def log(msg):
    line = f'[{time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}] {msg}'
    print(line, flush=True)
    with open(ROOT / 'fetch.log', 'a') as f:
        f.write(line + '\n')


def stop(msg):
    log(msg)
    raise SystemExit(1)


def _get(url, headers=None, timeout=300):
    """urlopen with retries: connection errors, timeouts and HTTP 408, 429, 5xx are retried RETRIES times RETRY_DELAY
    seconds apart; other HTTP errors fail.  Returns the open response (the caller closes it)."""
    for attempt in range(RETRIES + 1):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=headers or {}), timeout=timeout)
        except urllib.error.HTTPError as e:
            if e.code not in TRANSIENT_HTTP or attempt == RETRIES:
                raise
        except (urllib.error.URLError, OSError):
            if attempt == RETRIES:
                raise
        time.sleep(RETRY_DELAY)


def digest(path, algorithm):
    h = hashlib.new(algorithm)
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def needed_rows(plan_path):
    """Inventory rows to place: all of them, or with --plan the rows whose plan entry is a candidate."""
    rows = json.loads(INVENTORY.read_text())['rows']
    if plan_path is None:
        return rows
    plan = json.loads(Path(plan_path).read_text())
    candidates = {f['label'] for f in plan['files'].values() if f['a_priori'] == 'candidate'}
    return [r for r in rows if r['label'] in candidates]


def download(entry):
    """One Zenodo file into ROOT/<key>, checked against the record's size and md5."""
    key, size = entry['key'], int(entry['size'])
    algo, _, want = entry['checksum'].partition(':')
    if algo != 'md5':
        stop(f'{key}: unexpected checksum {entry["checksum"]}')
    path = ROOT / key
    if path.is_file() and path.stat().st_size == size and digest(path, 'md5') == want:
        log(f'{key}: present, size and md5 match the record')
        return path
    part = ROOT / f'{key}.part'
    t0 = time.time()
    log(f'{key}: downloading {size} bytes')
    for attempt in range(RETRIES + 1):
        have = part.stat().st_size if part.exists() else 0
        if have == size:
            break
        try:
            with _get(entry['links']['self'], {'Range': f'bytes={have}-'} if have else None) as r:
                with open(part, 'ab' if have and r.status == 206 else 'wb') as f:   # a server ignoring the range: anew
                    shutil.copyfileobj(r, f, 1 << 22)
        except (urllib.error.URLError, OSError) as e:         # a dropped connection: resume from the part file
            if attempt == RETRIES:
                stop(f'{key}: download failed: {e}')
            time.sleep(RETRY_DELAY)
    got = part.stat().st_size
    if got != size:
        stop(f'{key}: size {got} != {size} recorded by Zenodo')
    if digest(part, 'md5') != want:
        stop(f'{key}: md5 differs from the Zenodo record; delete {part} and run again')
    part.replace(path)
    log(f'{key}: downloaded in {int(time.time() - t0)} s, size and md5 match the record')
    return path


def extract(archive, members):
    """members: {file name inside the archive: target path}; each target is written from the archive member with that
    file name (wherever it sits in the archive)."""
    with zipfile.ZipFile(archive) as z:
        by_name = {}
        for info in z.infolist():
            if not info.is_dir():
                by_name.setdefault(Path(info.filename).name, []).append(info)
        for name, target in members.items():
            found = by_name.get(name, [])
            if len(found) != 1:
                stop(f'{archive.name}: {len(found)} members named {name}')
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_name(target.name + '.part')
            with z.open(found[0]) as src, open(tmp, 'wb') as dst:
                shutil.copyfileobj(src, dst, 1 << 22)
            tmp.replace(target)
            log(f'{archive.name}: {found[0].filename} -> {target.relative_to(ROOT)}')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--plan', default=None, help='expanded-corpus plan.json: only its candidate files')
    args = ap.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    rows = needed_rows(args.plan)
    with _get(RECORD, timeout=60) as r:
        record = json.loads(r.read())
    files = {f['key']: f for f in record['files']}
    log(f'Zenodo record {record.get("id")}, revision {record.get("revision")}: {len(files)} files; '
        f'{len(rows)} inventory rows to place')
    # Zenodo file -> the inventory rows it provides (a top-level h5ad itself, or the members of an archive)
    plan = {}
    for row in rows:
        key, _, member = row['label'].partition('::')
        if key not in files:
            stop(f'{key} is not in the Zenodo record')
        plan.setdefault(key, []).append((member, ROOT.joinpath(*row['path'].split('/')), row['file_sha256']))
    for key, items in plan.items():
        path = download(files[key])
        todo = {m: target for m, target, sha in items
                if m and not (target.is_file() and digest(target, 'sha256') == sha)}
        if todo:
            extract(path, todo)
    mismatches = []
    with open(ROOT / 'sha256.txt', 'a') as f:
        for items in plan.values():
            for _, target, sha in items:
                got = digest(target, 'sha256')
                f.write(f'{got}  {target.relative_to(ROOT)}  {target.stat().st_size}\n')
                if got != sha:
                    mismatches.append(str(target.relative_to(ROOT)))
    if mismatches:
        stop(f'{len(mismatches)} files differ from the sha256 in configs/scltdb_inventory.json (the files the corpus '
             f'was built from): {mismatches}')
    (ROOT / 'FETCH_DONE').touch()
    log(f'done: {sum(len(v) for v in plan.values())} h5ad files placed and checked')


if __name__ == '__main__':
    main()
