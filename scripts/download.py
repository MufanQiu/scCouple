#!/usr/bin/env python3
"""Download the released data and weights from Hugging Face and check every file against the release manifest.

  python scripts/download.py                       # everything listed in the newest manifest under releases/
  python scripts/download.py --only weights        # one repository of the manifest (its key, e.g. data or weights)
  python scripts/download.py --pattern 'splits/*'  # files whose path matches a glob
  python scripts/download.py --check               # only check files already downloaded

Files are downloaded at the repository revision pinned in the manifest and placed under --dest/<repository key>/ with
their repository paths. Each file is checked against the manifest's SHA-256; a mismatch stops with a non-zero exit code.
Set HF_TOKEN while the repositories are private.
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def newest_manifest() -> Path:
    found = sorted((ROOT / 'releases').glob('*.json'))
    if not found:
        raise SystemExit('no manifest under releases/')
    return found[-1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--manifest', type=Path, default=None, help='default: the newest file under releases/')
    ap.add_argument('--dest', type=Path, default=ROOT / 'downloads')
    ap.add_argument('--only', action='append', default=[], metavar='KEY', help='repository key of the manifest')
    ap.add_argument('--pattern', action='append', default=[], metavar='GLOB', help='repository paths to fetch')
    ap.add_argument('--check', action='store_true', help='check files already downloaded, fetch nothing')
    args = ap.parse_args()

    manifest = json.loads((args.manifest or newest_manifest()).read_text())
    repos, files = manifest['repositories'], manifest['files']
    selected = {p: f for p, f in files.items()
                if (not args.only or f['repository'] in args.only)
                and (not args.pattern or any(fnmatch.fnmatch(p, g) for g in args.pattern))}
    if not selected:
        raise SystemExit('no file of the manifest matches the selection')
    if not args.check:
        from huggingface_hub import hf_hub_download

    bad, total = [], 0
    for path, f in sorted(selected.items()):
        repo = repos[f['repository']]
        local = args.dest / f['repository'] / path
        if not args.check:
            hf_hub_download(repo['repo_id'], path, repo_type=repo['repo_type'], revision=repo['revision'],
                            local_dir=args.dest / f['repository'])
        if not local.is_file():
            bad.append(f'{path}: missing')
            continue
        got = sha256(local)
        total += f['size_bytes']
        if got != f['sha256'] or local.stat().st_size != f['size_bytes']:
            bad.append(f'{path}: sha256 {got} (expected {f["sha256"]})')
    print(f'{len(selected) - len(bad)} of {len(selected)} files match the manifest ({total / 1e9:.2f} GB) under {args.dest}')
    for b in bad:
        print('  MISMATCH', b)
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
