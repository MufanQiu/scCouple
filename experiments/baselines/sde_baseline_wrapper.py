#!/usr/bin/env python
"""Entry point of the PI-SDE / PRESCIENT variants: runs an accepted runner unchanged inside this process after at most
one patch, opt-in and recorded in <output>/wrap.json.

  --train-all-later  PRESCIENT weinreb.py (held-out LARRY views) and veres.py (held-out Veres views): train_t = every
                     snapshot after the source, read off the data, test_t = [].  The accepted weinreb.py hard-codes
                     train_t = [1, 2] for LARRY's three snapshots and veres.py [1 .. 7] for Veres's eight (= every
                     snapshot after the source); a held-out view has one fewer.  The accepted prescient_runner.py
                     applies the same rule to veres.py for ZESTA.

  python sde_baseline_wrapper.py --framework pisde --output-dir <dir> -- <pisde_runner.py> <its args>
  PRESCIENT_ANALYSIS_SRC=<third-party root>/prescient-analysis/src \
  python sde_baseline_wrapper.py --framework prescient [--train-all-later] --output-dir <dir> -- \
      <weinreb.py | prescient_runner.py> <its args>
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import runpy
import sys


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--framework', choices=['pisde', 'prescient'], required=True)
    ap.add_argument('--train-all-later', action='store_true')
    ap.add_argument('--output-dir', type=Path, required=True, help='the run output directory (wrap.json goes there)')
    ap.add_argument('runner', type=Path)
    ap.add_argument('runner_args', nargs=argparse.REMAINDER)
    args = ap.parse_args()
    runner_args = args.runner_args[1:] if args.runner_args[:1] == ['--'] else args.runner_args
    record = {'utc': datetime.now(timezone.utc).isoformat(), 'framework': args.framework,
              'train_all_later': args.train_all_later, 'runner': str(args.runner), 'runner_sha256': sha(args.runner),
              'runner_args': runner_args, 'script_sha256': sha(__file__)}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / 'wrap.json'
    sys.argv = [str(args.runner), *runner_args]
    if args.framework == 'pisde':
        if args.train_all_later:
            raise SystemExit('--train-all-later is a PRESCIENT option (PI-SDE takes a generic --benchmark name)')
        spec = importlib.util.spec_from_file_location(args.runner.stem, args.runner)
        runner = importlib.util.module_from_spec(spec)
        sys.modules[args.runner.stem] = runner
        spec.loader.exec_module(runner)                      # puts the PI-SDE checkout on sys.path
        import src.train as pisde_train
        record['train_module'] = pisde_train.__file__
        out.write_text(json.dumps(record, indent=1, default=str) + '\n')
        runner.main()
    else:
        src = Path(os.environ['PRESCIENT_ANALYSIS_SRC'])
        sys.path.insert(0, str(src))
        import train as prescient_train
        record['train_module'] = prescient_train.__file__
        if args.runner.name in ('weinreb.py', 'veres.py'):
            weinreb = __import__(args.runner.stem)              # the author's driver module (weinreb or veres)
            if Path(weinreb.__file__).resolve() != args.runner.resolve():
                raise SystemExit(f'{weinreb.__file__} is not {args.runner}')
            if args.train_all_later:
                original = weinreb.train_fate

                def train_fate_all_later(a):
                    x, y, w, config = original(a)
                    config.train_t = list(range(1, len(x)))
                    config.test_t = []
                    print(f'[sde wrapper] {len(x)} snapshots -> start_t={config.start_t}, train_t={config.train_t}',
                          flush=True)
                    return x, y, w, config

                weinreb.train_fate = train_fate_all_later
            out.write_text(json.dumps(record, indent=1, default=str) + '\n')
            weinreb.main()
        else:
            if args.train_all_later:
                raise SystemExit('--train-all-later applies to weinreb.py; the generic driver already trains on all later')
            out.write_text(json.dumps(record, indent=1, default=str) + '\n')
            runpy.run_path(str(args.runner), run_name='__main__')
    record['finished_utc'] = datetime.now(timezone.utc).isoformat()
    out.write_text(json.dumps(record, indent=1, default=str) + '\n')


if __name__ == '__main__':
    main()
