#!/usr/bin/env python3
"""Joint scoring of the forecasting table: every method and seed of one study scored by one run of the unified
evaluator (``unified_evaluator.py``), so that every method faces the same target pool and the same cut size.

The methods are the two fine-tuned generators (the pretrained model and the model trained from scratch, K = 8 samples
per source cell), the snapshot baselines (one prediction per source cell; for ZESTA the PRESCIENT runs with learning
rate 0.0025), the checkpoints of PRESCIENT and PI-SDE chosen by validation energy, and the real-cell reference (the
training cells of each target time). All of them live in the shared encoder space (the encoder trained with the
evaluation studies' unlabelled non-test cells). No common-support manifest is used: the cut is the smallest cloud of the
run.

  reference --bench B   the real-cell reference: every training-split cell at each target time
  inputs --bench B      links to the prediction directory of every method whose three seeds exist, under
                        <joint root>/inputs/<B>, and sources.json with the SHA-256 of every prediction file
  joint --bench B       the evaluator run (CPU), with the energy distance
  table --bench B       per-seed and three-seed values, the best baseline per metric, paired three-seed t intervals
                        against it and between the generators, ranks; <joint root>/tables/<B>.json and .md

The joint root is ``$S2XE_DYN/joint``; S2XE_DYN defaults to ``paths.work('forecasting')``.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from experiments.common import paths
from experiments.forecasting import joint_scoring_inputs as A2M

# The forecasting work directory (written by experiments.forecasting.pipeline): the representation root of the shared
# space (LARRY = its pool view), the fine-tune exports and the snapshot-baseline predictions.
S2XE_DYN = Path(os.environ.get('S2XE_DYN', str(paths.work('forecasting'))))
S2XE_REPS = S2XE_DYN / 'space/tier1ws/reps/n2nxe128'
S2XE_FT = S2XE_DYN / 'finetune'
S2XE_BL = S2XE_DYN / 'space/encv2/p2/baselines/s2xe'
SEEDS = (0, 1, 2)
BENCHES = ('weinreb', 'veres', 'zesta')
REP = {'weinreb': 'weinreb', 'veres': 'veres', 'zesta': 'zestaspatial'}
EXTERNAL = ('otcfm', 'otmfm', 'pisde', 'prescient', 'wfrmfm_reimplementation')
RESCUE_ROWS = ('pisde-rescue', 'prescient-rescue', 'pisde@E-rescue', 'prescient@E-rescue')
ORDER = ('PT-SL-s2xe+', 'E-S-s2xe', *EXTERNAL, 'pisde@E', 'prescient@E', *RESCUE_ROWS, 'real_cells')
NAMES = {'PT-SL-s2xe+': 'pretrained model (shared space, energy fine-tuning)',
         'E-S-s2xe': 'model trained from scratch (shared space, stochastic landscape, energy fine-tuning)',
         'pisde@E': 'PI-SDE, checkpoint by validation energy instead of Sinkhorn (not a baseline row)',
         'prescient@E': 'PRESCIENT, checkpoint by validation energy instead of Sinkhorn (not a baseline row)',
         'otcfm': 'OT-CFM (adjacent)', 'otmfm': 'OT-MFM',
         'pisde': 'PI-SDE', 'prescient': 'PRESCIENT (uniform)', 'wfrmfm_reimplementation': 'WFR-MFM',
         'real_cells': 'real cells (train split of the space, same time)',
         **{r: (r[:-len('-rescue')] + ' with the rescue rule (secondary row): a seed whose later checkpoints are '
                'nonfinite is selected over the earlier ones, the other seeds as in the main row')
            for r in RESCUE_ROWS}}
METRICS = A2M.METRICS


SPACE = 's2xe'        # set by main() from --space


def a3_root():
    """The joint root: inputs, joint scores, tables, the real-cell reference and the rescue link trees."""
    return S2XE_DYN / 'joint'


def reps_root():
    """The representation root of the shared space."""
    return S2XE_REPS


def patterns_s2xe(bench):
    """Prediction directory pattern ({seed}) of every method: the two fine-tuned generators (export layout
    <arm>/exports/table1/<study>/temporal/seed<k>), the five snapshot baselines (baseline layout
    <framework>/<study>/seed<k>; for ZESTA the PRESCIENT runs with learning rate 0.0025, the setting of the paper), the
    energy-selected checkpoints, and the real-cell reference written by `reference`."""
    b = S2XE_BL
    zp = 'prescient-lr0.0025' if bench == 'zesta' else 'prescient'
    out = {'PT-SL-s2xe+': str(S2XE_FT / 'PT-SL-s2xe+/exports/table1' / bench / 'temporal' / 'seed{seed}'),
            'E-S-s2xe': str(S2XE_FT / 'E-S-s2xe/exports/table1' / bench / 'temporal' / 'seed{seed}'),
            'otcfm': str(b / 'otcfm-adj' / bench / 'seed{seed}'),
            'otmfm': str(b / 'otmfm' / bench / 'seed{seed}'),
            'pisde': str(b / 'pisde' / bench / 'seed{seed}' / 'evaluation'),
            'prescient': str(b / zp / bench / 'seed{seed}' / 'evaluation'),
            'wfrmfm_reimplementation': str(b / 'wfrmfm' / bench / 'seed{seed}'),
            'pisde@E': str(b / 'pisde' / bench / 'seed{seed}' / 'evaluation-energy'),
            'prescient@E': str(b / zp / bench / 'seed{seed}' / 'evaluation-energy'),
            'real_cells': str(a3_root() / 'reference' / bench)}
    return rescue_rows_s2xe(bench, out)


def rescue_rows_s2xe(bench, out):
    """Secondary rescue rows (written by the pipeline's rescue-baseline step): when a seed of a PI-SDE / PRESCIENT row
    was selected over its finite checkpoints only (<run>/evaluation[-energy]-partial), the main row lacks that seed and
    is replaced by <row>-rescue, a per-seed link tree (the rescued seed's partial selection, the other seeds' regular
    one); rescue rows stay outside the best-baseline pool."""
    zp = 'prescient-lr0.0025' if bench == 'zesta' else 'prescient'
    spec = {'pisde': ('pisde', 'evaluation'), 'prescient': (zp, 'evaluation'), 'pisde@E': ('pisde', 'evaluation-energy'),
            'prescient@E': (zp, 'evaluation-energy')}
    for row, (fw, sub) in spec.items():
        runs = {s: S2XE_BL / fw / bench / f'seed{s}' for s in SEEDS}
        partial = {s: d / f'{sub}-partial' for s, d in runs.items() if (d / f'{sub}-partial' / 'predictions.npz').exists()}
        if not partial:
            continue
        tree = a3_root() / 'rescue' / f'{row}-rescue' / bench
        for s, d in runs.items():
            link, src = tree / f'seed{s}', partial.get(s, d / sub)
            if link.is_symlink() and Path(os.readlink(link)) != src:
                raise SystemExit(f'{link} points elsewhere')
            if not link.exists():
                link.parent.mkdir(parents=True, exist_ok=True)
                link.symlink_to(src, target_is_directory=True)
        out.pop(row, None)
        out[f'{row}-rescue'] = str(tree / 'seed{seed}')
    return out


def patterns(bench):
    """Every method's prediction directory pattern ({seed})."""
    return patterns_s2xe(bench)


def cmd_inputs(args):
    bench = args.bench
    out = a3_root() / 'inputs' / bench
    record = {'bench': bench, 'space': SPACE, 'utc': A2M.now(), 'representation': str(reps_root() / REP[bench]),
              'arms': {}, 'missing': {}}
    for name, pattern in patterns(bench).items():
        dirs = {s: Path(pattern.format(seed=s)) for s in SEEDS}
        absent = [s for s, d in dirs.items() if not (d / 'predictions.npz').is_file()]
        if absent:
            record['missing'][name] = {s: str(dirs[s]) for s in absent}
            continue
        arm = {'pattern': str(out / name / 'seed{seed}'), 'seeds': {}}
        for s, d in dirs.items():
            A2M.link(out / name / f'seed{s}', d)
            arm['seeds'][s] = {'target': str(d), 'file_sha256': A2M.sha(d / 'predictions.npz')}
        record['arms'][name] = arm
    A2M.write_json(out / 'sources.json', record)
    print(json.dumps({'bench': bench, 'arms': list(record['arms']), 'missing': sorted(record['missing'])}))


def cmd_joint(args):
    bench = args.bench
    sources = A2M.read_json(a3_root() / 'inputs' / bench / 'sources.json')
    if sources['missing'] and not args.allow_missing:
        raise SystemExit(f'arms without three exports: {sorted(sources["missing"])} (--allow-missing scores the rest)')
    rep = reps_root() / REP[bench]
    tag = f'{bench}{"-" + args.tag if args.tag else ""}'
    out = a3_root() / 'joint' / f'{tag}.json'
    if out.exists():
        raise SystemExit(f'{out} exists')
    argv = [sys.executable, str(paths.repo('experiments', 'forecasting', 'unified_evaluator.py')),
            '--representations', str(rep / 'representations.npz'),
            '--metadata', str(rep / 'metadata.tsv'), '--seeds', '0', '1', '2', '--k-samples', '8', '--max-target',
            '20000', '--energy-distance', '--device', 'cpu', '--out', str(out)]
    arms = [a for a in ORDER if a in sources['arms'] and (not args.only or a in args.only)]
    for name in arms:
        argv += ['--baseline', f'{name}={sources["arms"][name]["pattern"]}']
    out.parent.mkdir(parents=True, exist_ok=True)
    A2M.write_json(out.with_suffix('.launch.json'), {'utc': A2M.now(), 'argv': argv, 'arms': arms,
                                                     'sources_sha256': A2M.sha(a3_root() / 'inputs' / bench / 'sources.json'),
                                                     'host': os.uname().nodename,
                                                     'slurm_job': os.environ.get('SLURM_JOB_ID')})
    with out.with_suffix('.log').open('w') as log:
        r = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''})
    if r.returncode:
        raise SystemExit(f'scorer failed ({r.returncode}); see {out.with_suffix(".log")}')
    print(out)


def cmd_table(args):
    bench = args.bench
    tag = f'{bench}{"-" + args.tag if args.tag else ""}'
    res = A2M.read_json(a3_root() / 'joint' / f'{tag}.json')
    sources = A2M.read_json(a3_root() / 'inputs' / bench / 'sources.json')
    rows = res['rows']
    arms = [a for a in ORDER if any(r['arm'] == a for r in rows)]
    per_seed = {a: {s: {m: float(np.mean([r[m] for r in rows if r['arm'] == a and int(r['seed']) == s]))
                        for m in METRICS} for s in SEEDS} for a in arms}
    summary = {a: {m: {'mean': float(np.mean([per_seed[a][s][m] for s in SEEDS])),
                       'sd': float(np.std([per_seed[a][s][m] for s in SEEDS], ddof=1)),
                       'per_seed': [per_seed[a][s][m] for s in SEEDS]} for m in METRICS} for a in arms}
    verify = {}                    # the table keeps its verification field; there is no earlier scoring to compare
    present = [b for b in EXTERNAL if b in arms]
    best = {m: min(present, key=lambda b: A2M.loss(m, summary[b][m]['mean'])) for m in METRICS}
    contrasts = {}
    for a in arms:
        if a in present or a == 'real_cells':
            continue
        contrasts[a] = {m: {'best_baseline': best[m],
                            **A2M.t_interval([A2M.loss(m, per_seed[a][s][m]) - A2M.loss(m, per_seed[best[m]][s][m])
                                              for s in SEEDS])} for m in METRICS}
    new_vs = {}
    # paired differences of the generators against each other
    pairs = [('PT-SL-s2xe+', 'E-S-s2xe')]
    for new, other in pairs:
        if new in arms and other in arms:
            key = f'{new} - {other}'
            new_vs[key] = {m: A2M.t_interval([A2M.loss(m, per_seed[new][s][m]) -
                                              A2M.loss(m, per_seed[other][s][m]) for s in SEEDS]) for m in METRICS}
    ranks = {m: {a: i + 1 for i, a in enumerate(sorted([x for x in arms if x != 'real_cells'],
                                                         key=lambda x: A2M.loss(m, summary[x][m]['mean'])))}
             for m in METRICS}
    real = summary.get('real_cells')
    contracted = {a: bool(real and summary[a]['w2']['mean'] < real['w2']['mean'] and
                          summary[a]['variance_ratio']['mean'] < 1.0) for a in arms if a != 'real_cells'}
    n_scored = sorted({(float(r['target_time']), int(r['n_scored'])) for r in rows})
    table = {'schema': 'a3-joint-table-v1', 'utc': A2M.now(), 'bench': bench,
             'space': {'s2xe': 'shared space'}[SPACE],
             'joint_score': str(a3_root() / 'joint' / f'{tag}.json'),
             'joint_score_sha256': A2M.sha(a3_root() / 'joint' / f'{tag}.json'),
             'arms': arms, 'names': {a: NAMES[a] for a in arms}, 'n_scored_per_target': n_scored,
             'per_seed': per_seed, 'summary': summary, 'verification': verify, 'best_baseline': best,
             'contrasts_vs_best_baseline': contrasts, 'ptsl_s2_contrasts': new_vs, 'ranks': ranks,
             'w2_below_real_cells_with_vr_below_1': contracted, 'missing_arms': sources['missing'],
             'rules': 'lower is better for energy, MMD^2, W2 and |1 - VR|; paired per-seed differences, t 95% interval '
                      '(2 df); established = interval excludes 0 and the three seeds agree in sign'}
    A2M.write_json(a3_root() / 'tables' / f'{tag}.json', table)
    (a3_root() / 'tables' / f'{tag}.md').write_text(markdown(table) + '\n')
    print(markdown(table))


def markdown(t):
    d = {'energy': 4, 'mmd': 5, 'variance_ratio': 3, 'w2': 3}
    L = [f'### {A2M.TITLE[t["bench"]]} ({t["space"]}): joint forecasting table, three seeds; mean ± SD; [Δ vs best baseline, t 95% CI; * = established]',
         '', '| arm | energy | MMD² | VR | W2 | ranks E / M / V / W |', '|---|---|---|---|---|---|']
    for a in t['arms']:
        cells = []
        for m in METRICS:
            s = t['summary'][a][m]
            cell = f'{s["mean"]:.{d[m]}f} ± {s["sd"]:.{d[m]}f}'
            c = t['contrasts_vs_best_baseline'].get(a, {}).get(m)
            if c:
                cell += (f' [{c["mean"]:+.{d[m]}f}, {c["ci95"][0]:+.{d[m]}f}..{c["ci95"][1]:+.{d[m]}f}'
                         f'{"*" if c["established"] else ""}]')
            elif t['best_baseline'][m] == a:
                cell += ' (best baseline)'
            cells.append(cell)
        rk = ' / '.join(str(t['ranks'][m].get(a, '—')) for m in METRICS) if a != 'real_cells' else 'reference'
        L.append(f'| {t["names"][a]} | ' + ' | '.join(cells) + f' | {rk} |')
    if t['ptsl_s2_contrasts']:
        L += ['', '| generator − other (paired, t 95% CI) | energy | MMD² | \\|1−VR\\| | W2 |', '|---|---|---|---|---|']
        for other, c in t['ptsl_s2_contrasts'].items():
            L.append(f'| {other.replace(" - ", " − ") if " - " in other else "− " + other} | ' + ' | '.join(
                f'{c[m]["mean"]:+.{d[m]}f} [{c[m]["ci95"][0]:+.{d[m]}f}, {c[m]["ci95"][1]:+.{d[m]}f}]{"*" if c[m]["established"] else ""}'
                for m in METRICS) + ' |')
    L += ['', 'Best baseline per metric: ' + ', '.join(f'{m} {t["best_baseline"][m]}' for m in METRICS) + '.',
          'Verification against an earlier scoring: ' + ('; '.join(f'{a} {v["status"]}' for a, v in
                                                                         t['verification'].items()) or 'none') + '.']
    if t['missing_arms']:
        L.append('Missing (not all three seeds exported): ' + ', '.join(sorted(t['missing_arms'])) + '.')
    flagged = [a for a, v in t['w2_below_real_cells_with_vr_below_1'].items() if v]
    if flagged:
        L.append('W2 below the real-cell reference with VR < 1 (contracted): ' + ', '.join(flagged) + '.')
    return '\n'.join(L)


def cmd_reference(args):
    """Real-cell reference of the space: every training-split cell at each target time (raw coordinates); the evaluator
    cuts one draw per seed with the tag real_cells|<seed>|<time>, which gives the finite-sample floor of each
    metric."""
    import pandas as pd
    bench = args.bench
    rep = reps_root() / REP[bench]
    z = np.load(rep / 'representations.npz')['scvi128'].astype(np.float32)
    meta = pd.read_csv(rep / 'metadata.tsv', sep='\t')
    times = sorted(float(t) for t in meta['time'].astype(float).unique())
    split, tvec = meta['split'].astype(str).to_numpy(), meta['time'].astype(float).to_numpy()
    arrays = {str(t): z[np.where(np.isclose(tvec, t) & (split == 'train'))[0]] for t in times[1:]}
    out = a3_root() / 'reference' / bench
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / 'predictions.npz', **arrays)
    A2M.write_json(out / 'record.json', {'utc': A2M.now(), 'representation': str(rep / 'representations.npz'),
                                         'representation_sha256': A2M.sha(rep / 'representations.npz'),
                                         'counts': {k: int(v.shape[0]) for k, v in arrays.items()},
                                         'file_sha256': A2M.sha(out / 'predictions.npz'),
                                         'rule': 'training-split cells at each target time; three draws cut by the scorer'})
    print({k: int(v.shape[0]) for k, v in arrays.items()})


def main():
    global SPACE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--space', default='s2xe', choices=['s2xe'],
                    help='representation space; only the shared space (s2xe) is scored here')
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('reference')
    p.add_argument('--bench', required=True, choices=BENCHES)
    p.set_defaults(func=cmd_reference)
    p = sub.add_parser('inputs')
    p.add_argument('--bench', required=True, choices=BENCHES)
    p.set_defaults(func=cmd_inputs)
    p = sub.add_parser('joint')
    p.add_argument('--bench', required=True, choices=BENCHES)
    p.add_argument('--tag', default='')
    p.add_argument('--only', nargs='*', default=None)
    p.add_argument('--allow-missing', action='store_true')
    p.set_defaults(func=cmd_joint)
    p = sub.add_parser('table')
    p.add_argument('--bench', required=True, choices=BENCHES)
    p.add_argument('--tag', default='')
    p.set_defaults(func=cmd_table)
    args = ap.parse_args()
    SPACE = args.space
    args.func(args)


if __name__ == '__main__':
    main()
