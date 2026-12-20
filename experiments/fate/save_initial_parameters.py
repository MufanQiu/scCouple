#!/usr/bin/env python3
"""The parameters a fine-tune starts from, before its first update.

Runs the core ``run_intermediate_eval`` main() with the command line of an executed fine-tuning run (its output directory
replaced), with ``train_method`` replaced by a function that saves the model it receives and stops; nothing is trained.
The saved file holds the state dict, the method, the state dimension, the epoch count, the seed and the configuration.
``experiments.fate.reference_checks e4-gpu`` runs this module as a child process.

  python -m experiments.fate.save_initial_parameters <out.pt> <run_intermediate_eval arguments>
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import torch

import cellworldmodel.script.run_intermediate_eval as rie


class Stop(Exception):
    pass


def main():
    out, argv = Path(sys.argv[1]), sys.argv[2:]

    def stub(method, adapter, model, device, cfg, epochs, seed, **kwargs):
        state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        torch.save({'model_state_dict': state, 'method': method, 'dim': int(adapter.dim), 'epochs': int(epochs),
                    'seed': int(seed), 'cfg_json': json.dumps(cfg, default=str, sort_keys=True),
                    'note': 'parameters passed to train_method, before the first update'}, out)
        print(f'saved the parameters before update 1 -> {out}', flush=True)
        raise Stop()

    rie.train_method = stub
    sys.argv = ['run_intermediate_eval', *argv]
    try:
        rie.main()
    except Stop:
        return
    raise SystemExit('train_method was not called')


if __name__ == '__main__':
    main()
