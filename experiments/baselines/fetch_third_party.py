#!/usr/bin/env python3
"""Check out the third-party code of the baselines at the commits pinned in Supplementary Table 2.

Each repository is cloned into ``paths.third_party('<name>')`` (``$CW_THIRD_PARTY/<name>``, default ``third_party/`` in
this repository) and its working tree is set to the pinned commit (detached HEAD). A checkout that already exists is
left as it is when it is a git checkout at the pinned commit; otherwise the script stops with a message and changes
nothing. Only the Python standard library and ``git`` are used. The CellTempo weights are downloaded by
``python -m experiments.data.fetch_celltempo_weights`` (only the files the loaders read, checked by SHA-256; their
Hugging Face repository also holds about 3.8 TB of training data, so it is not cloned). Python packages (scDiffEq,
CoSpar, LARRY-dataset and the two small PI-SDE dependencies) are installed with pip as described in ``README.md`` and
are not handled here.

  python -m experiments.baselines.fetch_third_party            # every repository
  python -m experiments.baselines.fetch_third_party --list     # print the table only
  python -m experiments.baselines.fetch_third_party --only PI-SDE prescient-analysis
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys

from experiments.common import paths

# directory name under paths.third_party(), clone URL, pinned commit, what uses it
REPOSITORIES = [
    ('OTCFM', 'https://github.com/atong01/conditional-flow-matching.git',
     '7c653857de4c25b979a740ef8b6a5d5ddb09b6c1', 'OT-CFM and OT-MFM runners (torchcfm)'),
    ('metric-flow-matching', 'https://github.com/kkapusniak/metric-flow-matching.git',
     'e44e03ec6207d2b111c1d51a03dcc53a98f87b95', 'OT-MFM runner (mfm)'),
    ('WFR-FM', 'https://github.com/QiangweiPeng/WFR-FM.git',
     '11c7ae99746ab023f4065f4bfea74484ce651d87', 'WFR-MFM runner (src/utils.py, src/models.py)'),
    ('PI-SDE', 'https://github.com/QiJiang-QJ/PI-SDE.git',
     'c61b3220f4df85957585561bd6b22a92c43cdc3f', 'PI-SDE runner and prediction helpers (src/)'),
    ('prescient-analysis', 'https://github.com/gifford-lab/prescient-analysis.git',
     '6696054f863ab72bd1984ca91cd4bf85cb8e7b27', 'PRESCIENT training scripts and model (src/)'),
    ('prescient', 'https://github.com/gifford-lab/prescient.git',
     '50971c7d495e8763eaa60f83af91f51555ed7ece', 'PRESCIENT package as listed in Supplementary Table 2'),
    ('CellTempo', 'https://github.com/EperLuo/CellTempo.git',
     'e1c3267a236ea818e0d36f648f213bb9da36d81f', 'CellTempo zero-shot predictions'),
    ('MIOFlow', 'https://github.com/KrishnaswamyLab/MIOFlow.git',
     'ec4b8ba06784aeba0f6e2be6c6204a8e806e1c77', 'toy double well (Extended Data Fig. 5)'),
    ('TIGON', 'https://github.com/yutongo/TIGON.git',
     '1ed92cfcc250415fc01b4d344a308b0680cc9635', 'toy double well (Extended Data Fig. 5)'),
]


def git(*args, cwd=None):
    return subprocess.run(['git', *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def head(path):
    r = subprocess.run(['git', '-C', str(path), 'rev-parse', 'HEAD'], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def fetch(name, url, commit):
    dest = paths.third_party(name)
    if dest.exists():
        got = head(dest)
        if got == commit:
            print(f'{name}: {dest} is at {commit[:10]}')
            return True
        print(f'{name}: {dest} exists but is {"not a git checkout" if got is None else "at " + got[:10]}; '
              f'expected {commit[:10]}. Move it aside and run again.', file=sys.stderr)
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f'{name}: cloning {url} into {dest}')
    git('clone', '--no-checkout', url, str(dest))
    try:
        git('-C', str(dest), 'checkout', '--detach', commit)
    except subprocess.CalledProcessError:              # the commit is not on a branch the clone fetched
        git('-C', str(dest), 'fetch', 'origin', commit)
        git('-C', str(dest), 'checkout', '--detach', commit)
    got = head(dest)
    if got != commit:
        print(f'{name}: checked out {got}, expected {commit}', file=sys.stderr)
        return False
    print(f'{name}: at {commit[:10]}')
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--only', nargs='+', metavar='NAME', help='fetch only these repositories (names as in --list)')
    ap.add_argument('--list', action='store_true', help='print the repositories and their pinned commits, then stop')
    args = ap.parse_args()
    names = [r[0] for r in REPOSITORIES]
    if args.only:
        unknown = sorted(set(args.only) - set(names))
        if unknown:
            raise SystemExit(f'unknown repositories {unknown}; known: {names}')
    if args.list:
        for name, url, commit, use in REPOSITORIES:
            print(f'{name:22s} {commit}  {url}  ({use})')
        return
    if shutil.which('git') is None:
        raise SystemExit('git is not on PATH')
    ok = True
    for name, url, commit, _ in REPOSITORIES:
        if args.only and name not in args.only:
            continue
        ok = fetch(name, url, commit) and ok
    if not ok:
        raise SystemExit('some repositories were not checked out at their pinned commits (see above)')


if __name__ == '__main__':
    main()
