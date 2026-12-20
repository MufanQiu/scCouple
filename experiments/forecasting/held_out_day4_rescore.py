#!/usr/bin/env python
"""Rescoring of the LARRY day-4 data-amount rows (the fine-tuned models trained on 5 / 10 / 25 % of the training cells)
with the protocol of the LARRY day-4 held-out time-point fold, so that the data-amount comparison and the held-out fold
use one scoring: every cloud and the day-4 test cells standardized with the training cells of the fold view (days 2
and 6), every cloud and the target cut to the smallest cloud with the unified evaluator's CRC32 tags, the same metrics
and the same table builder as the fold scoring of the forecasting pipeline (``experiments.forecasting.pipeline``
fold-score, through the SDE-baseline driver's stage_joint).  The six data-amount arms (the from-scratch control and
the pretrained model at 5 / 10 / 25 %) join the fold's arms as method arms; 100 % is the fold's own two arms.

The scoring code is the pipeline's and the SDE-baseline driver's, imported unchanged.  Outputs go to a new tree (--out,
default $S2XE_DYN/r22-foldscore); the fold tree, the data-amount scores and their readings are only read.  With
--check-recorded-inputs every stage that reads them first checks that they are the files of the published results
(sha256 below).

Stages
  inputs       sha256 of the 18 data-amount prediction files against the data-amount scoring's provenance, their
               sources (the fold view's day-2 test cells), K x n_sources finite rows under '4.0'; the two 100 % arms'
               files against the fold joint's inputs; writes <out>/evalv3/weinreb-t4/method-arms.json and links the
               fold's refs file
  probe        a few existing fold rows recomputed in this environment exactly as stage_joint does, compared for
               equality
  joint        the SDE-baseline driver's stage_joint and stage_table in the new tree (file tag 'r22', the label of the
               data-amount rows)
  gate         the rows and table entries of the fold's 11 arms equal the fold table and its joint file bit for bit
  gate-accept  records a last-bit difference confined to fields the readings do not use (W2) as accepted
  readings     the data-amount readings on the new rows: the pretrained model minus the from-scratch control at 5 / 10 /
               25 / 100 % (energy, MMD^2) and the pretrained 5 % run minus each baseline trained on all cells (energy);
               the pipeline's paired rule (three seeds paired by seed index, t 95 % interval with 2 df, one-sided p for
               'pretrained lower'); the earlier data-amount values beside
  ncheck       n of the OT midpoint (min(n_prev, n_next, 10,000)) in every fold's refs record, and the day-4 array
               itself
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

DYN = Path(os.environ.get('S2XE_DYN', str(paths.work('forecasting'))))
FOLD_TREE = DYN / 'folds' / 'evalv3' / 'weinreb-t4'
OLD_JOINT = FOLD_TREE / 'joint' / 'weinreb.json'
OLD_TABLE = FOLD_TREE / 'tables' / 'weinreb.json'
OLD_ARMS = FOLD_TREE / 'method-arms.json'
REFS = FOLD_TREE / 'refs' / 'weinreb.npz'
R22_SCORE = DYN / 'heldout-scoring' / 'scores' / 'weinreb-d4.json'
R22_LINES = DYN / 'heldout-scoring' / 'scores' / 'weinreb-d4-lines.json'
OLD_READINGS = DYN / 'heldout-scoring' / 'readings-wave2.json'
EXPECTED_SHA = {   # the files the published fold table and data-amount readings were computed from
    OLD_JOINT: '406269f586b86d3491430f38ece0da77c932e770a2c572786a9bd5e4a88f0657',
    OLD_TABLE: '86689c6d72b51fa61758e773aa2cc0339f19ea800a144e6d594fdc81a443423e',
    OLD_ARMS: '7ae387fa4582e37dcb680e2242466d1cb881b735d4eba554fb98b86260ace23c',
    REFS: '3ca31981a9e5941d41f14e7dc53a4cc814d3515c1fb5e3fecd0668c9ad86b915',
    R22_SCORE: 'c18dc0780cb9dbf8715d37cafdc73d796725b3d72d3fef9311d6aa842b959936',
    R22_LINES: 'fd74e0c888dfc49b5e0f59e4d453bd801377956b3d08f4fb06aed13f2a388a03',
    OLD_READINGS: '07e7caae32f60c0aaf2e2ba82a70d8be5a2fc3b6f72feb9784f643a25975c3cb',
}
BENCH, T_H = 'weinreb', 4.0
TAG = 'r22'
PT, ES = 'PT-SL-s2xe+', 'E-S-s2xe'
PCTS = ('f05', 'f10', 'f25')
FOLD_ARMS = (ES, PT)                                               # the fold's own two arms of the model = 100 %
R22_ARMS = tuple(f'{a}-{p}' for a in (ES, PT) for p in PCTS)
BASELINES = ('otcfm', 'otmfm', 'pisde', 'prescient', 'wfrmfm')
REF_ARMS = ('ot_midpoint', 'replay_prev', 'replay_next', 'real_cells')
METRICS = ('energy', 'mmd', 'variance_ratio', 'w2')
SEEDS = (0, 1, 2)


def log(msg):
    print(f'[day4-rescore {time.strftime("%H:%M:%S")}] {msg}', flush=True)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=1, default=str) + '\n')
    tmp.replace(path)


def check_files():
    bad = {str(p): sha(p) for p, want in EXPECTED_SHA.items() if sha(p) != want}
    if bad:
        raise SystemExit(f'input files differ from the recorded sha256: {bad}')


def modules():
    """The forecasting pipeline and the SDE-baseline driver, set up exactly as the pipeline's fold-score stage does for
    weinreb:4, plus one table pair per data-amount fraction (pretrained minus from-scratch)."""
    from experiments.forecasting import pipeline as S
    E = S.heldout_modules(BENCH, T_H)
    E.FOLD, E.FOLD_BENCH, E.FOLD_TIME = f'{BENCH}:{T_H:g}', BENCH, T_H
    E.use('h')
    E.R8SEL_PAIRS = list(E.R8SEL_PAIRS) + [(PT, ES)] + [(f'{PT}-{p}', f'{ES}-{p}') for p in PCTS]
    if E.H != FOLD_TREE:
        raise SystemExit(f'SDE-baseline driver from {E.__file__}, H {E.H}')
    return S, E


def new_tree(out):
    return Path(out) / 'evalv3' / 'weinreb-t4'


# ------------------------------------------------------------------------------------------------------------ inputs

def stage_inputs(args):
    if args.check_recorded_inputs:
        check_files()
    S, E = modules()
    H2 = new_tree(args.out)
    prov = read_json(R22_SCORE)['provenance']['input_files']
    old_joint = read_json(OLD_JOINT)
    old_arms = read_json(OLD_ARMS)[BENCH]
    vrows, prows = E.source_rows(BENCH)                      # the fold view's day-2 test cells
    arms, checks = {a: dict(old_arms[a]) for a in FOLD_ARMS}, []
    for a in FOLD_ARMS:                                      # the 100 % rows: the fold's files, also the f100 rows
        for s in SEEDS:
            p = arms[a][str(s)]
            got = sha(p)
            checks.append({'arm': a, 'seed': s, 'file': p, 'sha256': got,
                           'equals_fold_joint_input': got == old_joint['inputs'][a][str(s)]['sha256'],
                           'equals_r22_score_f100': got == prov[f'{a}-f100|seed{s}|predictions']['sha256']})
    for a in R22_ARMS:
        arm, pct = a.rsplit('-', 1)
        arms[a] = {}
        for s in SEEDS:
            p = S.FT / arm / 'r22' / 'predictions' / BENCH / pct / f'seed{s}' / 'predictions.npz'
            rec = prov[f'{a}|seed{s}|predictions']
            got = sha(p)
            summ = read_json(p.parent / 'summary.json')
            k = int(summ.get('k_samples', 8))
            with np.load(p) as arc:
                cloud = arc[str(T_H)] if str(T_H) in arc.files else None
            checks.append({'arm': a, 'seed': s, 'file': str(p), 'sha256': got,
                           'path_equals_r22_score': rec['path'] == str(p), 'equals_r22_score': got == rec['sha256'],
                           'sources_are_fold_view_day2_test_cells': summ.get('source_parent_rows') == prows.tolist(),
                           'k_samples': k, 'rows': None if cloud is None else int(cloud.shape[0]),
                           'rows_equal_k_times_sources': cloud is not None and cloud.shape[0] == k * len(prows),
                           'finite': bool(cloud is not None and np.isfinite(cloud).all())})
            arms[a][str(s)] = str(p)
    flags = [v for c in checks for k_, v in c.items() if isinstance(v, bool)]
    if not all(flags):
        write_json(Path(args.out) / 'inputs-FAILED.json', checks)
        raise SystemExit('input check failed; see inputs-FAILED.json')
    H2.mkdir(parents=True, exist_ok=True)
    link = H2 / 'refs' / f'{BENCH}.npz'
    if not link.exists():
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(REFS)
    if args.check_recorded_inputs and sha(link) != EXPECTED_SHA[REFS]:
        raise SystemExit(f'{link}: sha256 differs')
    write_json(H2 / 'method-arms.json', {BENCH: arms, '_record': {
        'utc': now(), 'fold': f'{BENCH}:{T_H:g}', 'n_sources': int(len(prows)),
        'source': 'the fold method arms (the pipeline\'s fold exports) and the six data-amount arms (both arms at '
                  '5 / 10 / 25 %), each file checked against the fold joint inputs / the data-amount score provenance',
        'r22_score': str(R22_SCORE), 'r22_score_sha256': sha(R22_SCORE), 'checks': checks}})
    write_json(Path(args.out) / 'inputs.json', {'utc': now(), 'checks': checks, 'all_pass': True,
                                                'refs_link': {'path': str(link), 'target': str(REFS), 'sha256': sha(link)},
                                                'expected_sha256': {str(p): v for p, v in EXPECTED_SHA.items()}})
    log(f'inputs: {len(checks)} files checked, all pass; method arms {list(arms)}')


# ------------------------------------------------------------------------------------------------------------- probe

def stage_probe(args):
    """Recompute a few rows of the fold joint in this environment exactly as the SDE-baseline driver's stage_joint
    computes them (same view statistics, target cut, CRC32 cut tags, _row_metrics) and compare with the stored rows for
    equality."""
    if args.check_recorded_inputs:
        check_files()
    import pandas as pd
    S, E = modules()
    from experiments.forecasting.unified_evaluator import subsample
    old = read_json(OLD_JOINT)
    rows = {(r['arm'], int(r['seed'])): r for r in old['rows']}
    view = E.views_dir() / E.REP_NAME[BENCH]
    z = np.load(view / 'representations.npz')['scvi128'].astype(np.float32)
    meta = pd.read_csv(view / 'metadata.tsv', sep='\t')
    mu, sd = E.train_statistics(z, meta)
    std = lambda a: ((a - mu) / sd).astype(np.float32)               # noqa: E731
    t = E.HOLDOUT[BENCH]
    with np.load(E.targets_path(BENCH)) as arc:
        target = std(arc['test'].astype(np.float32))
    n_cut = int(old['n_scored'])
    target_cut = subsample(target, n_cut, f'target|{t}')
    res = {'utc': now(), 'host': os.uname().nodename, 'threads': {k: os.environ.get(k) for k in
                                                                    ('OMP_NUM_THREADS', 'MKL_NUM_THREADS')},
           'target_cut_equal': E.array_sha(target_cut) == old['target']['cut_sha256'], 'rows': []}
    refs = np.load(REFS)
    for item in args.rows:
        a, s = item.split('|')
        s = int(s)
        if a in REF_ARMS:
            cloud = std(refs[a].astype(np.float32))
        else:
            p = E.heldout_prediction(BENCH, a, s) if a in E.KINDS else Path(read_json(OLD_ARMS)[BENCH][a][str(s)])
            with np.load(p) as arc:
                cloud = std(arc[str(float(t))].astype(np.float32))
        cut = subsample(cloud, n_cut, f'{a}|{s}|{t}')
        started = time.time()
        if args.full:
            m = E._row_metrics(cut, target_cut, s)
        else:
            from cellworldmodel.benchmark.common_metrics import energy_distance_unbiased
            m = {'energy': float(energy_distance_unbiased(cut, target_cut))}
        m['variance_ratio'] = float(cut.var(axis=0).sum() / float(target_cut.var(axis=0).sum()))
        o = rows[(a, s)]
        res['rows'].append({'row': item, 'seconds': round(time.time() - started, 1),
                            **{k: {'new': v, 'old': o[k], 'equal': v == o[k]} for k, v in m.items()}})
        log(f'probe {item}: ' + ', '.join(f'{k} {"equal" if v == o[k] else f"diff {v - o[k]:.3e}"}' for k, v in m.items()))
    res['all_equal'] = bool(res['target_cut_equal'] and all(v['equal'] for r in res['rows'] for k, v in r.items()
                                                            if isinstance(v, dict)))
    write_json(Path(args.out) / f'probe-{time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())}.json', res)
    log(f'probe: all equal {res["all_equal"]}')


# ------------------------------------------------------------------------------------------------------------- joint

def stage_joint(args):
    if args.check_recorded_inputs:
        check_files()
    S, E = modules()
    H2 = new_tree(args.out)
    if not (H2 / 'method-arms.json').exists():
        raise SystemExit('run the inputs stage first')
    E.H = H2
    E.stage_joint(BENCH, tag=TAG, workers=args.workers)
    E.stage_table(BENCH, tag=TAG)


# -------------------------------------------------------------------------------------------------------------- gate

def stage_gate(args):
    """Bit-for-bit gate: every row of the fold joint (11 arms x 3 seeds) has an identical row in the new joint (all
    stored fields), the same n scored, target file and target cut; in the table, every entry about the fold's arms
    (per-seed values, summaries, best baseline, contrasts against it and against the references, the PT - ES pair, the
    contraction flag) is identical.  Ranks change by construction (six more arms); the order of the fold's arms within
    them is compared."""
    if args.check_recorded_inputs:
        check_files()
    H2 = new_tree(args.out)
    new_j, old_j = read_json(H2 / 'joint' / f'{BENCH}-{TAG}.json'), read_json(OLD_JOINT)
    new_t, old_t = read_json(H2 / 'tables' / f'{BENCH}-{TAG}.json'), read_json(OLD_TABLE)
    nrows = {(r['arm'], int(r['seed'])): r for r in new_j['rows']}
    row_diffs = []
    for r in old_j['rows']:
        n = nrows.get((r['arm'], int(r['seed'])))
        if n is None or n != r:
            row_diffs.append({'row': f'{r["arm"]}|{r["seed"]}', 'old': r, 'new': n})
    old_arms = old_j['arms']
    checks = {
        'rows_identical': not row_diffs, 'n_rows_compared': len(old_j['rows']),
        'n_scored_equal': new_j['n_scored'] == old_j['n_scored'],
        'target_equal': new_j['target'] == old_j['target'],
        'inputs_equal': all(new_j['inputs'][a] == old_j['inputs'][a] for a in old_arms if a not in REF_ARMS),
        'refs_sha_equal': all(new_j['inputs'][a]['sha256'] == old_j['inputs'][a]['sha256'] for a in old_arms if a in REF_ARMS),
        'arms': {'old': old_arms, 'new': new_j['arms'], 'added': [a for a in new_j['arms'] if a not in old_arms],
                 'old_all_present': all(a in new_j['arms'] for a in old_arms)},
        'missing_empty': new_j['missing'] == [] and old_j['missing'] == [],
    }
    table = {}
    for key in ('per_seed', 'summary', 'contrasts_vs_references', 'w2_below_real_cells_with_vr_below_1',
                'contrasts_vs_best_baseline'):
        table[key] = all(new_t[key].get(a) == old_t[key].get(a) for a in old_arms)
    table['best_baseline'] = new_t['best_baseline'] == old_t['best_baseline']
    table['pair_PT_minus_ES'] = new_t['pairs'][f'{PT} - {ES}'] == old_t['pairs'][f'{PT} - {ES}']
    table['metrics'] = new_t['metrics'] == old_t['metrics']
    table['rank_order_of_fold_arms'] = all(
        sorted(old_t['ranks'][m], key=lambda a: old_t['ranks'][m][a]) ==
        sorted([a for a in new_t['ranks'][m] if a in old_t['ranks'][m]], key=lambda a: new_t['ranks'][m][a])
        for m in old_t['metrics'])
    checks['table'] = table
    ok = bool(checks['rows_identical'] and checks['n_scored_equal'] and checks['target_equal'] and checks['inputs_equal']
              and checks['refs_sha_equal'] and checks['arms']['old_all_present'] and checks['missing_empty']
              and all(v for v in table.values()))
    res = {'utc': now(), 'rule': stage_gate.__doc__, 'pass': ok, 'checks': checks, 'row_diffs': row_diffs,
           'new_joint': str(H2 / 'joint' / f'{BENCH}-{TAG}.json'), 'new_joint_sha256': sha(H2 / 'joint' / f'{BENCH}-{TAG}.json'),
           'new_table': str(H2 / 'tables' / f'{BENCH}-{TAG}.json'), 'new_table_sha256': sha(H2 / 'tables' / f'{BENCH}-{TAG}.json'),
           'old_joint': str(OLD_JOINT), 'old_joint_sha256': sha(OLD_JOINT), 'old_table': str(OLD_TABLE),
           'old_table_sha256': sha(OLD_TABLE)}
    write_json(Path(args.out) / 'gate.json', res)
    log(f'gate: {"PASS" if ok else "FAIL"} ({len(old_j["rows"])} rows, {len(row_diffs)} differ; table {table})')
    if not ok:
        raise SystemExit('gate failed: the fold rows were not reproduced bit for bit')


# ---------------------------------------------------------------------------------------------------------- readings

def _fmt(x):
    return f'{x:+.4f}' if abs(x) >= 0.001 else f'{x:+.5f}'


READ_METRICS = ('energy', 'mmd')                                    # the only metrics the data-amount readings use


def last_bit_only(gate):
    """(ok, details): every row the gate found different differs only in fields the readings do not use, each by at
    most one unit in the last place of the larger value, and the gate's other checks pass."""
    details, ok = [], True
    for d in gate['row_diffs']:
        old, new = d['old'], d['new'] or {}
        for k in old:
            if old[k] == new.get(k):
                continue
            a, b = old[k], new.get(k)
            ulp = float(np.spacing(max(abs(a), abs(b)))) if isinstance(a, float) and isinstance(b, float) else None
            within = ulp is not None and abs(b - a) <= ulp
            details.append({'row': d['row'], 'field': k, 'old': a, 'new': b,
                            'difference': None if ulp is None else b - a, 'ulp': ulp, 'within_one_ulp': within,
                            'used_by_readings': k in READ_METRICS})
            ok = ok and within and k not in READ_METRICS
    c = gate['checks']
    other = (c['n_scored_equal'] and c['target_equal'] and c['inputs_equal'] and c['refs_sha_equal']
             and c['arms']['old_all_present'] and c['missing_empty'])
    return bool(ok and other), details


def stage_gate_accept(args):
    """Records a gate that failed only by last-bit differences as accepted: a difference in the last bit of a
    floating-point value is recorded, not treated as a failed gate, when it is confined to fields the readings do not
    use.  Checked here from gate.json; written to gate-accept.json (gate.json stays as it is)."""
    gpath = Path(args.out) / 'gate.json'
    gate = read_json(gpath)
    ok, details = last_bit_only(gate)
    if not ok:
        raise SystemExit(f'not a last-bit difference in unused fields only: {details}')
    write_json(Path(args.out) / 'gate-accept.json', {
        'utc': now(), 'gate': str(gpath), 'gate_sha256': sha(gpath), 'gate_pass': gate['pass'], 'accepted': True,
        'decision': 'proceed to the readings: a last-bit difference of a floating-point value, confined to fields '
                    'the readings do not use, is recorded, not a failed gate',
        'differences': details, 'readings_use': list(READ_METRICS),
        'energy_mmd_variance_ratio_equal_in_all_fold_rows': all(
            dd['field'] not in ('energy', 'mmd', 'variance_ratio') for dd in details),
        'likely_cause': 'a different CPU than the run that wrote the fold rows (in the published run, the row '
                        'recomputed with 4 and with 2 BLAS threads per process gave the same new value)'})
    log(f'gate accepted with recorded last-bit differences: {details}')


def stage_readings(args):
    S, _ = modules()
    gate = read_json(Path(args.out) / 'gate.json')
    if not gate['pass']:
        acc_path = Path(args.out) / 'gate-accept.json'
        acc = read_json(acc_path) if acc_path.exists() else {}
        if not (acc.get('accepted') and acc.get('gate_sha256') == sha(Path(args.out) / 'gate.json')
                and last_bit_only(gate)[0]):
            raise SystemExit('the gate did not pass and no matching gate-accept.json')
    H2 = new_tree(args.out)
    jpath = H2 / 'joint' / f'{BENCH}-{TAG}.json'
    rows = {(r['arm'], int(r['seed'])): r for r in read_json(jpath)['rows']}
    name = lambda arm, pct: arm if pct == 'f100' else f'{arm}-{pct}'          # noqa: E731
    per_seed = lambda n, m: [rows[(n, s)][m] for s in SEEDS]                   # noqa: E731
    old = read_json(OLD_READINGS)['R10']
    lines = read_json(R22_LINES)['rows']
    old_seed = lambda n, m: [lines[f'{n}|{s}'][m] for s in SEEDS]              # noqa: E731
    r10 = {'protocol': 'held-out time-point fold scoring of weinreb:4 (fold view training cells standardize; n scored '
                       '= the smallest cloud)', 'source': str(jpath), 'source_sha256': sha(jpath),
           'n_cut': int(next(iter(rows.values()))['n_scored']), 'rule': S.ESTABLISHED_RULE,
           'fractions': {}, 'pt5_minus_baselines': {}, 'means': {}, 'old_r22_view': {}}
    for pct in (*PCTS, 'f100'):
        r10['fractions'][pct] = {m: S.paired([a - b for a, b in zip(per_seed(name(PT, pct), m), per_seed(name(ES, pct), m))])
                                 for m in ('energy', 'mmd')}
    for fw in BASELINES:
        r10['pt5_minus_baselines'][fw] = S.paired([a - b for a, b in zip(per_seed(f'{PT}-f05', 'energy'),
                                                                         per_seed(fw, 'energy'))])
    for arm in (PT, ES):
        for pct in (*PCTS, 'f100'):
            n = name(arm, pct)
            r10['means'][f'{arm}-{pct}'] = {m: {'mean': float(np.mean(per_seed(n, m))),
                                                'sd': float(np.std(per_seed(n, m), ddof=1)), 'per_seed': per_seed(n, m)}
                                            for m in ('energy', 'mmd')}
            r10['old_r22_view'][f'{arm}-{pct}'] = {m: {'mean': float(np.mean(old_seed(f'{arm}-{pct}', m))),
                                                       'sd': float(np.std(old_seed(f'{arm}-{pct}', m), ddof=1)),
                                                       'per_seed': old_seed(f'{arm}-{pct}', m)} for m in ('energy', 'mmd')}
    for n in (*BASELINES, *REF_ARMS):
        r10['means'][n] = {m: {'mean': float(np.mean(per_seed(n, m))), 'sd': float(np.std(per_seed(n, m), ddof=1)),
                               'per_seed': per_seed(n, m)} for m in ('energy', 'mmd')}
        if f'{n}|0' in lines:
            r10['old_r22_view'][n] = {m: {'mean': float(np.mean(old_seed(n, m))), 'sd': float(np.std(old_seed(n, m), ddof=1)),
                                          'per_seed': old_seed(n, m)} for m in ('energy', 'mmd')}
    r10['old_readings'] = {'source': str(OLD_READINGS), 'source_sha256': sha(OLD_READINGS),
                           'fractions': old['fractions'], 'pt5_minus_baselines': old['pt5_minus_baselines'],
                           'n_cut': old['n_cut']}
    write_json(Path(args.out) / 'readings.json', {'utc': now(), 'R10_fold_protocol': r10})
    md = ['# Data-amount rows on the day-4 fold protocol (energy distance; MMD^2 beside)', '',
          f'n scored {r10["n_cut"]} (earlier data-amount view: {old["n_cut"]}); three seeds paired by seed index, t 95 % '
          'interval (2 df), one-sided p for "pretrained lower".', '',
          '| row | new energy (mean ± SD) | earlier energy | new MMD² | earlier MMD² |', '|---|---|---|---|---|']
    for k, v in r10['means'].items():
        o = r10['old_r22_view'].get(k)
        md.append(f'| {k} | {v["energy"]["mean"]:.4f} ± {v["energy"]["sd"]:.4f} | '
                  f'{(o["energy"]["mean"] if o else float("nan")):.4f} ± {(o["energy"]["sd"] if o else float("nan")):.4f} | '
                  f'{v["mmd"]["mean"]:.5f} ± {v["mmd"]["sd"]:.5f} | '
                  f'{(o["mmd"]["mean"] if o else float("nan")):.5f} ± {(o["mmd"]["sd"] if o else float("nan")):.5f} |')
    md += ['', '| contrast | metric | new: diff [95 % CI], one-sided p | earlier view |', '|---|---|---|---|']
    for pct, ent in r10['fractions'].items():
        for m, p in ent.items():
            o = old['fractions'][pct].get(m)
            md.append(f'| PT - ES at {pct} | {m} | {_fmt(p["mean"])} [{_fmt(p["ci95"][0])}, {_fmt(p["ci95"][1])}], '
                      f'p {p["p_one_sided"]:.3f} | ' + (f'{_fmt(o["mean"])} [{_fmt(o["ci95"][0])}, {_fmt(o["ci95"][1])}], '
                                                        f'p {o["p_one_sided"]:.3f}' if o else '') + ' |')
    for fw, p in r10['pt5_minus_baselines'].items():
        o = old['pt5_minus_baselines'][fw]
        md.append(f'| PT f05 - {fw} | energy | {_fmt(p["mean"])} [{_fmt(p["ci95"][0])}, {_fmt(p["ci95"][1])}], '
                  f'p {p["p_one_sided"]:.3f} | {_fmt(o["mean"])} [{_fmt(o["ci95"][0])}, {_fmt(o["ci95"][1])}], '
                  f'p {o["p_one_sided"]:.3f} |')
    (Path(args.out) / 'readings.md').write_text('\n'.join(md) + '\n')
    log('readings written')


# ------------------------------------------------------------------------------------------------------------ ncheck

def stage_ncheck(args):
    out = {'utc': now(), 'rule': 'the SDE-baseline driver\'s stage_refs: n = min(n_prev, n_next, OT_CAP = 10,000) '
                                 'training cells of the fold view at the previous and next observed time', 'folds': {}}
    for rec_path in sorted((DYN / 'folds' / 'evalv3').glob('*/refs/*.json')):
        r = read_json(rec_path)
        ot = r.get('ot_midpoint')
        out['folds'][rec_path.parent.parent.name] = {
            'bench': r['bench'], 'holdout_time': r['holdout_time'], 'n_prev': r['replay_prev']['n'],
            'n_next': (r.get('replay_next') or {}).get('n'), 'ot_midpoint_n': None if ot is None else ot['subsample_n'],
            'below_cap': None if ot is None else ot['subsample_n'] < ot['cap'], 'record': str(rec_path),
            'record_sha256': sha(rec_path)}
    with np.load(REFS) as arc:
        out['weinreb-t4_array_rows'] = {k: int(arc[k].shape[0]) for k in ('ot_midpoint', 'replay_prev', 'replay_next',
                                                                          'real_cells')}
    write_json(Path(args.out) / 'ot-midpoint-n.json', out)
    log(json.dumps({k: v['ot_midpoint_n'] for k, v in out['folds'].items()}))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=str(DYN / 'r22-foldscore'), help='output tree')
    ap.add_argument('--check-recorded-inputs', action='store_true',
                    help='check that the fold tree and data-amount files read are the files of the published results '
                         '(sha256)')
    sub = ap.add_subparsers(dest='stage', required=True)
    sub.add_parser('inputs', help='check and collect the input prediction files').set_defaults(func=stage_inputs)
    p = sub.add_parser('probe', help='recompute a few stored fold rows and compare')
    p.add_argument('--rows', nargs='+', default=['prescient|0', 'E-S-s2xe|0', 'ot_midpoint|0'], help='<arm>|<seed>')
    p.add_argument('--full', action='store_true', help='every metric (default: energy distance and variance ratio)')
    p.set_defaults(func=stage_probe)
    p = sub.add_parser('joint', help='joint scoring and table in the new tree')
    p.add_argument('--workers', type=int, default=2)
    p.set_defaults(func=stage_joint)
    sub.add_parser('gate', help='the fold rows reproduced bit for bit').set_defaults(func=stage_gate)
    sub.add_parser('gate-accept', help='accept last-bit differences in unused fields').set_defaults(
        func=stage_gate_accept)
    sub.add_parser('readings', help='the data-amount readings on the fold protocol').set_defaults(func=stage_readings)
    sub.add_parser('ncheck', help='n of the OT midpoint reference in every fold').set_defaults(func=stage_ncheck)
    args = ap.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    args.func(args)


if __name__ == '__main__':
    main()
