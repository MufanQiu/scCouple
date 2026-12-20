#!/usr/bin/env python3
"""The scDiffEq baseline under our protocol rerun with the authors' training length.

The first run (``experiments.baselines.scdiffeq``) trained 1,000 epochs with StepLR step 600.  This rerun changes only
the training length, to the authors' 2,500 epochs with StepLR step 1,500.  Training, sampling and every scoring stage
are the same code: ``experiments.baselines.scdiffeq_runner`` (scDiffEq's environment, one GPU) and
``experiments.baselines.scdiffeq`` (project environment, CPU), both run with SCDIFFEQ_ROOT=work/scdiffeq/a2.  This
module adds only what the first run had no code for:

  setup      the rerun's tree: inputs/ and venv-freeze.txt link to the first run's files; one timing root per timing
             run
  run-gates  after training: every seed trained 2,500 epochs with StepLR 1,500, and the checkpoints are consistent
  compare    every reading of the first run against the rerun, the numbers side by side and descriptive diagnostics
  figure     validation loss, information gain and 10-class accuracy of both runs
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np

from experiments.common import paths
from experiments.common.io import now, read_json, sha

J = paths.work('scdiffeq')        # the first run's root (read only here)
A2 = J / 'a2'
TIMING = A2 / 'timing'
TAGS = ('T1', 'S0', 'S1', 'S2', 'M0', 'M1', 'M2')
EPOCHS, LR_STEP = 2500, 1500
SEEDS = (0, 1, 2)
COMPARE = ('D1-r2', 'WOT', 'L-e', 'PRESCIENT', 'OT-CFM', 'PI-SDE', 'D1-r2-X')
# The calibrated population prior's own calibrated IG on the same test units (reported beside 0 as a second reference);
# from the fate protocol's constant row (day 6 and day 4).
PRIOR_CAL = {'day6': (-0.026, (-0.054, 0.001)), 'day4': (-0.008, (-0.034, 0.018))}
LABEL = {'D1-r2': 'round 2', 'WOT': 'WOT (default)', 'L-e': 'round 0', 'PRESCIENT': 'PRESCIENT', 'OT-CFM': 'OT-CFM',
         'PI-SDE': 'PI-SDE', 'D1-r2-X': 'round 2 (same training pool as scDiffEq)'}


def log(msg):
    print(f'[scdiffeq-a2 {time.strftime("%H:%M:%S")}] {msg}', flush=True)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f'.tmp{os.getpid()}')
    tmp.write_text(json.dumps(value, indent=1, default=str) + '\n')
    os.replace(tmp, path)


def link(dst, src):
    dst = Path(dst)
    if dst.is_symlink() or dst.exists():
        if not (dst.is_symlink() and os.readlink(dst) == str(src)):
            raise SystemExit(f'{dst} exists and is not the link to {src}')
        return
    dst.symlink_to(src)


def stage_setup():
    for d in (A2, A2 / 'logs', A2 / 'plans', TIMING):
        d.mkdir(parents=True, exist_ok=True)
    link(A2 / 'inputs', J / 'inputs')
    link(A2 / 'venv-freeze.txt', J / 'venv-freeze.txt')
    for tag in TAGS:
        (TIMING / tag).mkdir(parents=True, exist_ok=True)
        link(TIMING / tag / 'inputs', J / 'inputs')
    rec = {'utc': now(), 'root': str(A2), 'links': {'inputs': str(J / 'inputs'), 'venv-freeze.txt': str(J / 'venv-freeze.txt')},
           'inputs_sha256': {p.name: sha(p) for p in sorted((J / 'inputs').iterdir())},
           'timing_roots': [str(TIMING / t) for t in TAGS]}
    write_json(A2 / 'plans' / 'setup.json', rec)
    log(f'setup: {A2} (inputs linked to the first run, {len(TAGS)} timing roots)')


def stage_run_gates():
    """GT-runs (scDiffEq's environment, after training): every seed trained 2,500 epochs with StepLR 1,500; every
    candidate checkpoint has global_step = s x (epoch + 1) (swa, saved after training: s x epoch) with one constant s."""
    import torch
    out, steps = {}, set()
    for s in SEEDS:
        r = read_json(A2 / 'runs' / f'seed{s}' / 'train.json')
        c_out = {}
        for name, c in r['candidates'].items():
            ck = torch.load(c['path'], map_location='cpu', weights_only=False)
            e, g = int(ck['epoch']), int(ck['global_step'])
            per = g / (e if name == 'swa' else e + 1)
            steps.add(per)
            c_out[name] = {'epoch': e, 'global_step': g, 'steps_per_epoch': per, 'sha256_ok': sha(c['path']) == c['sha256']}
        out[str(s)] = {'epochs': r['epochs'], 'train_step_size': r['model']['train_step_size'], 'candidates': c_out}
    gates = {'GT-runs-length': all(v['epochs'] == EPOCHS and v['train_step_size'] == LR_STEP for v in out.values()),
             'GT-runs-steps': len(steps) == 1 and float(next(iter(steps))).is_integer(),
             'GT-runs-ckpt-sha': all(c['sha256_ok'] for v in out.values() for c in v['candidates'].values())}
    write_json(A2 / 'plans' / 'gates-runs.json', {'utc': now(), 'gates': gates, 'steps_per_epoch': sorted(steps), 'seeds': out})
    log(f'run gates: {gates}, steps per epoch {sorted(steps)}')
    if not all(gates.values()):
        raise SystemExit('run gates failed')


# ------------------------------------------------------------------------------------------------ compare

def flat(d, pre=''):
    out = {}
    for k, v in d.items():
        key = f'{pre}{k}'
        if isinstance(v, dict):
            out.update(flat(v, key + ' / '))
        else:
            out[key] = v
    return out


def numbers(root):
    out_d = root / 'out'
    sc, pop, t3, sel = (read_json(out_d / f'{n}.json') for n in ('score', 'population', 't3', 'select'))
    res = {'select': {}}
    for end, key in (('day6', 'day6'), ('day4', 'day4')):
        e = sc['endpoints'][key]
        r = e['rows']['scDiffEq']
        row = {'calibrated_ig': r['calibrated_ig'], 'per_seed_ig': r['per_seed_ig'],
               'assignment_value': {'estimate': r['assignment']['assignment_value'], 'ci95': r['assignment']['interval']['ci95'],
                                    'p': r['assignment']['p_informative']}, 'dsc': r['dsc']}
        if 'neu_mo' in r:
            row['neu_mo'] = {k: r['neu_mo'].get(k) for k in ('auroc', 'auroc_ci95', 'r', 'r_ci95')}
        cmp_ = {}
        for Y in COMPARE:
            c = e['comparisons'][f'scDiffEq - {Y}']
            cmp_[Y] = {m: {k: c[m].get(k) for k in ('difference', 'ci95', 'reading', 'per_seed')} for m in c
                       if isinstance(c[m], dict) and 'reading' in c[m]}
        res[end] = {'row': row, 'comparisons': cmp_}
    for T in ('6.0', '4.0'):
        res[f'energy_{T}'] = pop['summary'].get(f'scDiffEq|{T}', {}).get('energy')
    res['t3'] = {k: {'n_cells': v['n_cells'], 'rows': v['rows'], 'comparisons': v['comparisons']} for k, v in t3['sets'].items()}
    res['t3']['reading_R3_repro'] = t3['reading_R3_repro']
    for s, v in sel['seeds'].items():
        res['select'][s] = {'primary': v['primary'], 'secondary': v['secondary'],
                            'primary_epoch': v['candidates'][v['primary']]['epoch'],
                            'primary_val_loss': v['candidates'][v['primary']]['epoch_validation_loss'],
                            'loss_curve_50': v['loss_curve_50']}
    res['secondary_differs'] = sel.get('secondary_differs')
    diag = {}
    for s in SEEDS:
        f = out_d / 'fate' / f'best-s{s}-fate.npz'
        if f.exists():
            z = np.load(f)
            diag[str(s)] = {'undiff_share_test_t6': float(z['test_t6'][:, 0].mean()),
                            'single_class_sources_test_t6': float((z['test_t6'].max(1) >= 1 - 1e-9).mean()),
                            'undiff_share_test_t4': float(z['test_t4'][:, 0].mean())}
    res['diagnostics'] = diag
    res['vs_prior'] = {}
    for end in ('day6', 'day4'):
        lo, hi = res[end]['row']['calibrated_ig']['ci95']
        v, (plo, phi) = PRIOR_CAL[end]
        res['vs_prior'][end] = {
            'vs_zero': 'above 0' if lo > 0 else ('below 0' if hi < 0 else 'interval includes 0'),
            'vs_calibrated_prior': ('above the calibrated prior' if lo > v else
                                    ('below the calibrated prior' if hi < v else 'calibrated prior value inside the interval')),
            'calibrated_prior': {'value': v, 'ci95': [plo, phi]}}
    return res


def stage_compare():
    v1r, a2r = read_json(J / 'out' / 'results.json'), read_json(A2 / 'out' / 'results.json')
    fv, fa = flat(v1r['readings']), flat(a2r['readings'])
    keys = list(dict.fromkeys(list(fv) + list(fa)))
    readings = [{'reading': k, 'v1': fv.get(k), 'a2': fa.get(k), 'changed': fv.get(k) != fa.get(k)} for k in keys]
    nv, na = numbers(J), numbers(A2)
    out = {'utc': now(),
           'a2_gates': a2r['gates'], 'readings': readings, 'n_readings': len(readings),
           'n_changed': sum(r['changed'] for r in readings), 'v1': nv, 'a2': na,
           'decision': read_json(A2 / 'decision.json') if (A2 / 'decision.json').exists() else None}
    write_json(A2 / 'out' / 'compare.json', out)
    f3 = lambda x: 'n/a' if x is None else f'{x:+.3f}'                                     # noqa: E731
    iv = lambda c: 'n/a' if not c or c[0] is None else f'[{c[0]:+.3f}, {c[1]:+.3f}]'          # noqa: E731
    L = ['# scDiffEq with the authors\' training length against the first run (generated by '
         'experiments.baselines.scdiffeq_long_training compare)', '',
         f'{out["n_changed"]} of {out["n_readings"]} readings changed.', '',
         '| reading | first run (1,000 epochs) | rerun (2,500 epochs) | changed |', '|---|---|---|---|']
    for r in readings:
        L.append(f'| {r["reading"]} | {r["v1"]} | {r["a2"]} | {"**yes**" if r["changed"] else "no"} |')
    L += ['', '| quantity | first run | rerun |', '|---|---|---|']
    for end in ('day6', 'day4'):
        a, b = nv[end]['row'], na[end]['row']
        L.append(f'| {end} calibrated IG | {f3(a["calibrated_ig"]["estimate"])} {iv(a["calibrated_ig"]["ci95"])} | '
                 f'{f3(b["calibrated_ig"]["estimate"])} {iv(b["calibrated_ig"]["ci95"])} |')
        L.append(f'| {end} IG per seed | ' + ' / '.join(f3(x) for x in a['per_seed_ig'].values()) + ' | '
                 + ' / '.join(f3(x) for x in b['per_seed_ig'].values()) + ' |')
        L.append(f'| {end} assignment value | {f3(a["assignment_value"]["estimate"])} {iv(a["assignment_value"]["ci95"])} | '
                 f'{f3(b["assignment_value"]["estimate"])} {iv(b["assignment_value"]["ci95"])} |')
        L.append(f'| {end} resolution | {f3(a["dsc"]["estimate"])} {iv(a["dsc"]["ci95"])} | {f3(b["dsc"]["estimate"])} {iv(b["dsc"]["ci95"])} |')
        if 'neu_mo' in a:
            L.append(f'| {end} Neu/Mo AUROC | {f3(a["neu_mo"]["auroc"])} {iv(a["neu_mo"]["auroc_ci95"])} | '
                     f'{f3(b["neu_mo"]["auroc"])} {iv(b["neu_mo"]["auroc_ci95"])} |')
            L.append(f'| {end} Neu/Mo r | {f3(a["neu_mo"]["r"])} {iv(a["neu_mo"]["r_ci95"])} | {f3(b["neu_mo"]["r"])} {iv(b["neu_mo"]["r_ci95"])} |')
        for Y in COMPARE:
            ca, cb = nv[end]['comparisons'][Y]['calibrated_ig'], na[end]['comparisons'][Y]['calibrated_ig']
            L.append(f'| {end} IG: scDiffEq - {LABEL[Y]} | {f3(ca["difference"])} {iv(ca["ci95"])} {ca["reading"]} | '
                     f'{f3(cb["difference"])} {iv(cb["ci95"])} {cb["reading"]} |')
    for end in ('day6', 'day4'):
        a, b = nv['vs_prior'][end], na['vs_prior'][end]
        L.append(f'| {end} IG vs 0 | {a["vs_zero"]} | {b["vs_zero"]} |')
        L.append(f'| {end} IG vs the calibrated population prior ({a["calibrated_prior"]["value"]:+.3f}) | '
                 f'{a["vs_calibrated_prior"]} | {b["vs_calibrated_prior"]} |')
    for T in ('6.0', '4.0'):
        a, b = nv[f'energy_{T}'], na[f'energy_{T}']
        L.append(f'| day {T[0]} population energy distance | {a["mean"]:.3f} +/- {a["sd"]:.3f} | {b["mean"]:.3f} +/- {b["sd"]:.3f} |')
    for k in ('overlap', 'all859'):
        a, b = nv['t3'][k]['rows']['scDiffEq'], na['t3'][k]['rows']['scDiffEq']
        L.append(f'| 10-class accuracy, {k} (n = {nv["t3"][k]["n_cells"]}) | {a["accuracy"]:.3f} {iv(a["ci95"])} | '
                 f'{b["accuracy"]:.3f} {iv(b["ci95"])} |')
    for s in map(str, SEEDS):
        a, b = nv['select'][s], na['select'][s]
        L.append(f'| seed {s}: primary checkpoint epoch (val loss) | {a["primary_epoch"]} ({a["primary_val_loss"]:.2f}) | '
                 f'{b["primary_epoch"]} ({b["primary_val_loss"]:.2f}) |')
        if s in nv['diagnostics'] and s in na['diagnostics']:
            a, b = nv['diagnostics'][s], na['diagnostics'][s]
            L.append(f'| seed {s}: day-6 samples undifferentiated / single-class sources | '
                     f'{a["undiff_share_test_t6"]:.3f} / {a["single_class_sources_test_t6"]:.3f} | '
                     f'{b["undiff_share_test_t6"]:.3f} / {b["single_class_sources_test_t6"]:.3f} |')
    (A2 / 'out' / 'compare.md').write_text('\n'.join(L) + '\n')
    log(f'compare: {out["n_changed"]} / {out["n_readings"]} readings changed')


def stage_figure():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    c = read_json(A2 / 'out' / 'compare.json')
    nv, na = c['v1'], c['a2']
    colors = {'0': '#2a6fbb', '1': '#d1772b', '2': '#3b9b5a'}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), gridspec_kw={'width_ratios': [1.5, 1, 1]})
    ax = axes[0]
    for s in map(str, SEEDS):
        for run, ls, lab in ((nv, '--', '1,000 epochs'), (na, '-', '2,500 epochs')):
            cur = run['select'][s]['loss_curve_50']
            x = [(r['epochs'][0] + r['epochs'][1]) / 2 for r in cur if r['val_median'] is not None]
            y = [r['val_median'] for r in cur if r['val_median'] is not None]
            ax.plot(x, y, ls, color=colors[s], lw=1.6 if ls == '-' else 1.2, label=f'seed {s}, {lab}')
            ax.plot([run['select'][s]['primary_epoch']], [run['select'][s]['primary_val_loss']], 'o' if ls == '-' else 's',
                    color=colors[s], ms=6, mec='white', mew=1.2)
    ax.axvline(1500, color='#bbbbbb', lw=1, ls=':')
    ax.text(1500, ax.get_ylim()[1], ' StepLR (2,500-epoch run)', fontsize=7, color='#777777', va='top')
    ax.set_xlabel('epoch')
    ax.set_ylabel('validation loss (median per 50 epochs)')
    ax.set_title('A  validation loss; markers = selected checkpoint', loc='left', fontsize=10)
    ax.legend(frameon=False, fontsize=6.5, ncol=2)
    ax = axes[1]
    for i, (run, lab) in enumerate(((nv, 'first run'), (na, 'rerun'))):
        for end_i, end in enumerate(('day6', 'day4')):
            r = run[end]['row']['calibrated_ig']
            xpos = end_i * 2.5 + i
            ax.errorbar([xpos], [r['estimate']], yerr=[[r['estimate'] - r['ci95'][0]], [r['ci95'][1] - r['estimate']]],
                        fmt='o', color='#333333' if i else '#999999', ms=7, capsize=3)
            for s, v in run[end]['row']['per_seed_ig'].items():
                ax.plot([xpos + 0.18], [v], '.', color=colors[str(s)], ms=6)
    ax.axhline(0, color='#bbbbbb', lw=1)
    for end_i, end in enumerate(('day6', 'day4')):
        v = PRIOR_CAL[end][0]
        ax.plot([end_i * 2.5 - 0.35, end_i * 2.5 + 1.35], [v, v], '--', color='#c0392b', lw=1.2)
        ax.text(end_i * 2.5 + 1.38, v, f'{v:+.3f}', fontsize=7, color='#c0392b', va='center')
    ax.set_xticks([0, 1, 2.5, 3.5])
    ax.set_xticklabels(['1,000 ep.\nday 6', '2,500 ep.\nday 6', '1,000 ep.\nday 4', '2,500 ep.\nday 4'], fontsize=8)
    ax.set_ylabel('calibrated information gain (nats)')
    ax.set_title('B  scDiffEq IG; grey 0 = population prior,\n    red dashes = calibrated population prior', loc='left', fontsize=9)
    ax = axes[2]
    for i, (run, lab) in enumerate(((nv, 'first run'), (na, 'rerun'))):
        for k_i, k in enumerate(('overlap', 'all859')):
            r = run['t3'][k]['rows']['scDiffEq']
            xpos = k_i * 2.5 + i
            ax.errorbar([xpos], [r['accuracy']], yerr=[[r['accuracy'] - r['ci95'][0]], [r['ci95'][1] - r['accuracy']]],
                        fmt='o', color='#333333' if i else '#999999', ms=7, capsize=3)
    for k_i, k in enumerate(('overlap', 'all859')):
        rows = nv['t3'][k]['rows']
        for lab, ls in (('const-Neutrophil', '--'), ('const-Monocyte', ':')):
            y = rows[lab]['accuracy']
            ax.plot([k_i * 2.5 - 0.35, k_i * 2.5 + 1.35], [y, y], ls, color='#999999', lw=1.1)
            ax.text(k_i * 2.5 + 1.38, y, f'{lab[6:9]} {y:.3f}', fontsize=6.5, color='#777777', va='center')
    ax.set_xticks([0, 1, 2.5, 3.5])
    ax.set_xticklabels(['1,000 ep.\n159 cells', '2,500 ep.\n159 cells', '1,000 ep.\n859 cells', '2,500 ep.\n859 cells'],
                       fontsize=8)
    ax.set_ylabel('10-class accuracy')
    ax.set_title('C  10-class accuracy; grey = constant predictions', loc='left', fontsize=9)
    for ax in axes:
        ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    for ext in ('png', 'svg'):
        fig.savefig(A2 / 'out' / f'fig-scdiffeq-a2.{ext}', dpi=160)
    log('figure written')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=['setup', 'run-gates', 'compare', 'figure'])
    args = ap.parse_args()
    {'setup': stage_setup, 'run-gates': stage_run_gates, 'compare': stage_compare,
     'figure': stage_figure}[args.stage]()


if __name__ == '__main__':
    main()
