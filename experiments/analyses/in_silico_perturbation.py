#!/usr/bin/env python3
"""In silico gene perturbation of the model on LARRY in vitro, inference only.  When a gene known to steer neutrophil
versus monocyte fate is raised or set to zero in the day-2 test progenitors, does the predicted day-6 fate move in the
direction the literature gives, and does round 2 (self-coupling) move it more correctly than round 0?

Protocol 1 (set a value on the counts), per condition (gene, dose) and model (row, seed):
  counts of the 939 day-2 test progenitors (the codec's W pack, the encoder's own input)
  -> gene g set to a level (or to zero), every other gene unchanged
  -> frozen count-splitting encoder (the checkpoint that encoded the shared space)
  -> frozen generator of the chain (64 day-6 samples per progenitor, unified_evaluator.predict, prediction seed = the
     model's training seed, so control and perturbed arms share every noise draw)
  -> the fate pipeline's 20-nearest-neighbour classifier (atlas_main without the partner cells)
  -> per progenitor the 6-class fractions and the neutrophil score (K p_Neu + 1) / (K (p_Neu + p_Mo) + 2).
The control arm is the same pipeline with the counts unchanged (re-encoded on the CPU).  Clone labels are never read.
Protocol 2 (move along the decoder gradient) replaces the perturbed encoding by z0 +/- (0.5 | 1 | 2) x the median
day-2 nearest-neighbour distance x the unit direction of the gradient of the decoded log mean of the gene at z0.

The chain is a parameter (--chain, a JSON file; default configs/perturbation_chain_original.json).  Its row patterns
('run', 'export', 'labels', with {s} = seed) are resolved against the work root when they are relative paths.  A chain
may also give 'label_dirs' (the label directory of a row on the GPU), 'output_tag' (suffix of the score and report files)
and 'run_rows' (the rows the workers run).

Every write lies under PERTURB_ROOT (checked at each write).

Stages (python -m experiments.analyses.in_silico_perturbation <stage>):
  probe         throughput and reproduction checks on unperturbed inputs (no perturbation result)
  prep          progenitor counts, gene statistics, dose levels, the null genes -> prep/ (no perturbation result)
  enccheck      the encoder check (embedding shift, decoded change) of protocol 1 -> out/enccheck.json
  smoke         predict_rows against unified_evaluator.predict on the control
  pack          the worker pack (classifier reference set, class maps, stored progenitor coordinates) -> prep/
  compactcheck  packed evaluation of a subset against the control labels
  run           --worker w: sampled labels of every (condition, model) -> labels*/ (any number of workers)
  p2dirs        protocol 2's unit directions -> p2/directions.npz;  p2smoke, p2check: their checks and descriptions
  score         the tables -> out/score.json (protocol 2: out/score-p2.json)
  report        out/results.md from score.json and enccheck.json (protocol 2: results-p2.md)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np

from experiments.common import paths
from experiments.common.io import array_sha, git_head, now, read_json

ROOT = Path(os.environ.get('PERTURB_ROOT', str(paths.work('in_silico_perturbation'))))
FATE = paths.work('fate')                                 # the fate pipeline's workspace (read only)
CODEC_ROOT = paths.work('encoder/base_codec')            # the W pack (read only)
ENCODER_CKPT = paths.work('encoder/shared', 'codec', 'ckpt', 's2xe.pt')   # the count-splitting encoder of the shared space
ENCODER_SHA = '48667e6b8a1729ef18711c507812a29b7d86c353ed7624276277f3eb1aa74877'
K = 64
DELTA = 4.0                                               # day 2 -> day 6
_M = {}


def log(msg):
    print(f'[perturb {time.strftime("%H:%M:%S")}] {msg}', flush=True)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 24), b''):
            h.update(chunk)
    return h.hexdigest()


def clean(v):
    if isinstance(v, dict):
        return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, np.ndarray):
        return clean(v.tolist())
    if isinstance(v, np.floating):
        return float(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, Path):
        return str(v)
    return v


def guard(path):
    """Every write of this study lies under ROOT, never in another study's workspace."""
    p = Path(path).resolve()
    if ROOT.resolve() not in p.parents:
        raise SystemExit(f'{p} lies outside {ROOT}')
    return Path(path)


def write_json(path, value):
    path = guard(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.tmp{os.getpid()}')
    tmp.write_text(json.dumps(clean(value), indent=1, ensure_ascii=False) + '\n')
    tmp.replace(path)


def save_npz(path, **arrays):
    path = guard(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.tmp{os.getpid()}.npz')
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)
    return sha(path)


def runtime():
    return {'utc': now(), 'host': os.uname().nodename, 'slurm_job': os.environ.get('SLURM_JOB_ID'),
            'slurm_restart': os.environ.get('SLURM_RESTART_COUNT'), 'modules_from': str(paths.repo('experiments')),
            'modules_head': git_head(paths.repo()), 'core_head': git_head(paths.repo('src', 'cellworldmodel')),
            'script_sha256': sha(Path(__file__).resolve()), 'threads': os.environ.get('OMP_NUM_THREADS')}


def limit_threads(threads):
    import torch
    torch.set_num_threads(threads)


# ------------------------------------------------------------------------------------------------ chain and setup


def chain_cfg(path=None):
    """The chain: rows -> run / export / label patterns ({s} = seed), seeds, space.  Default:
    configs/perturbation_chain_original.json.  Relative patterns are resolved against the work root (an absolute pattern
    stays as it is)."""
    path = Path(path) if path else paths.repo('configs', 'perturbation_chain_original.json')
    cfg = read_json(path)
    cfg['_path'], cfg['_sha256'] = str(path), sha(path)
    for r in cfg['rows'].values():
        for k in ('run', 'export', 'labels'):
            r[k] = str(paths.work(r[k]))
    _M['label_dirs'] = cfg.get('label_dirs', {})          # GPU label directory per row (a later chain reuses round 0's)
    _M['output_tag'] = cfg.get('output_tag', '')
    return cfg


def out_name(name):
    """score.json -> score-<tag>.json for a chain with an output tag."""
    t = _M.get('output_tag', '')
    if not t:
        return name
    stem, ext = name.rsplit('.', 1)
    return f'{stem}-{t}.{ext}'


def FD():
    """The fate pipeline module (read only); its workspace must be the one this module reads."""
    from experiments.fate import pipeline as d
    if Path(d.FATE) != FATE:
        raise SystemExit(f'the fate pipeline reads {d.FATE}, expected {FATE}')
    return d


def setup(space='s2xeX'):
    if 'S' in _M:
        return _M['S']
    d = FD()
    m = d.CH(space)
    meta = m.metadata()
    test_rows, _ = m.fate_sources()
    S = SimpleNamespace(d=d, m=m, ET=m.evaluator(), Xr=m.rep_array(), meta=meta, test_rows=test_rows,
                        cf=m.M()['cf'], split=meta['split'].astype(str).to_numpy(),
                        t=meta['time'].astype(float).to_numpy())
    _M['S'] = S
    return S


def classifier(threads):
    if 'clf' not in _M:
        S = setup()
        _M['clf'] = S.d.dedup_classifier(S.m)(threads)
    return _M['clf']


def model_of(run_dir):
    """(wrapped generator, checkpoint, sha256) of a run (the export's construction: ScaledNoiseGenerator(1, chunk 8))."""
    import torch
    from cellworldmodel.evaluation.prediction import ScaledNoiseGenerator
    S = setup()
    run_dir = Path(run_dir)
    ckpt = S.ET.selected_checkpoint(run_dir)
    model, _ = S.ET.load_our_model(run_dir, S.Xr.shape[1], torch.device('cpu'), checkpoint_path=ckpt)
    return ScaledNoiseGenerator(model, 1.0, source_chunk=S.m.SOURCE_CHUNK).eval(), ckpt, sha(ckpt)


def sample_labels(wrapped, z, seed, threads):
    """64 day-6 samples per row of z (prediction seed = the model's training seed), labelled by the 20-NN classifier:
    (fine labels (n, K) int8, samples (n K, d) float32)."""
    import torch
    S = setup()
    p = S.ET.predict(wrapped, np.ascontiguousarray(z, dtype=np.float32), DELTA, K, torch.device('cpu'), int(seed))
    if not np.isfinite(p).all():
        raise SystemExit('non-finite predictions')
    lab = classifier(threads).labels(p).reshape(len(z), K)
    return lab, p


def counts6(lab):
    return setup().m.P2.counts6(lab, K)


def neumo(c6):
    """The neutrophil score of the self-coupling diagnostics (neumo_scores) on 6-class counts:
    (n_Neu + 1) / (n_Neu + n_Mo + 2)."""
    cl = list(setup().cf.CLASSES)
    neu, mono = c6[:, cl.index('Neutrophil')], c6[:, cl.index('Monocyte')]
    return (neu + 1.0) / (neu + mono + 2.0)


def codec():
    """The encoder of the shared space, loaded on the CPU by load_arm of the alternative-objectives encoder module (the
    loading path that encoded the shared space), and the codec module (enc_input, encode_csr, proportions)."""
    if 'codec' in _M:
        return _M['codec']
    import torch
    from experiments.common.weights import same_weights
    if not same_weights(ENCODER_CKPT, ENCODER_SHA):
        raise SystemExit('the encoder checkpoint differs from the one that encoded the shared space')
    os.environ['ENCV2_ROOT'] = str(ROOT / 'encv2-unused')      # the module writes nothing here; its root must not be another study's
    from experiments.encoder import alternative_objectives as ev
    model, kind, ck = ev.load_arm(ENCODER_CKPT, torch.device('cpu'))
    _M['codec'] = (ev.C1, model.eval(), kind)
    return _M['codec']


def w_pack():
    """The codec's W target pack (vocabulary counts of every Weinreb cell, benchmark row order) and its mask."""
    if 'W' in _M:
        return _M['W']
    import scipy.sparse as sp
    pack = read_json(CODEC_ROOT / 'data' / 'targets' / 'pack.json')
    path = CODEC_ROOT / 'data' / 'targets' / 'W.npz'
    if sha(path) != pack['targets']['W']['npz_sha256']:
        raise SystemExit('the W pack differs from pack.json')
    with np.load(path) as z:
        W = sp.csr_matrix((z['data'], z['indices'], z['indptr']), shape=tuple(z['shape']))
        mask = z['mask'].astype(bool)
    _M['W'] = (W, mask)
    return _M['W']


def encode_dense(X):
    """Encoder latents of dense vocabulary count rows (codec encode_csr's computation, chunks of 4,096)."""
    import torch
    C1, model, _ = codec()
    out = []
    with torch.no_grad():
        for a in range(0, len(X), 4096):
            x = torch.as_tensor(np.ascontiguousarray(X[a:a + 4096], dtype=np.float32))
            mu, _ = model.encode(C1.enc_input(x), None)
            out.append(mu.float().numpy())
    return np.concatenate(out)


def decode_cp10k(Z, slots=None):
    """Decoded expected CP10k (softmax of the null-batch logits x 1e4) of latents, all slots or the given ones."""
    import torch
    C1, model, kind = codec()
    out = []
    with torch.no_grad():
        for a in range(0, len(Z), 2048):
            p = C1.proportions(model, kind, torch.from_numpy(np.ascontiguousarray(Z[a:a + 2048], dtype=np.float32)))
            p = p if slots is None else p[:, slots]
            out.append(1e4 * p.double().numpy())
    return np.concatenate(out)


# ------------------------------------------------------------------------------------------------ probe


def stage_probe(threads, chain, n_time=None):
    """Unperturbed inputs only: the 939 test rows against the stored exports, the CPU re-encoding against the stored
    coordinates, the sampling and labelling throughput of one model, and the CPU control against the stored labels
    (descriptive; CPU noise differs from CUDA noise)."""
    limit_threads(threads)
    cfg = chain_cfg(chain)
    S = setup(cfg['space'])
    out = {'chain': {k: v for k, v in cfg.items()}, 'runtime': runtime()}
    with np.load(S.m.P2.CF_EVALSET) as ev:
        out['evalset_source_rows_equal_fate_sources'] = bool(np.array_equal(ev['source_rows'], S.test_rows))
    out['n_test_rows'] = int(len(S.test_rows))
    out['test_rows_day2_test_split'] = bool(np.all(np.isclose(S.t[S.test_rows], 2.0)) and np.all(S.split[S.test_rows] == 'test'))
    # encoder: the W pack rows of the test progenitors, re-encoded on the CPU, against the stored coordinates
    t0 = time.time()
    W, mask = w_pack()
    out['w_pack'] = {'shape': list(W.shape), 'measured_slots': int(mask.sum()), 'load_seconds': time.time() - t0}
    if W.shape[0] != len(S.meta):
        raise SystemExit('W pack rows differ from the metadata')
    Xc = W[S.test_rows].toarray().astype(np.float64)
    t0 = time.time()
    Z0 = encode_dense(Xc)
    out['encode_939_seconds'] = time.time() - t0
    diff = np.abs(Z0 - S.Xr[S.test_rows])
    out['cpu_encoding_vs_stored'] = {'max_abs': float(diff.max()), 'mean_abs': float(diff.mean()),
                                     'stored_sd': float(S.Xr[S.test_rows].std())}
    t0 = time.time()
    clf = classifier(threads)
    out['classifier_build_seconds'] = time.time() - t0
    out['classifier_atlas'] = clf.n_atlas
    rows = cfg['rows']
    res = {}
    for name in ('round2', 'round0'):
        r = rows[name]
        seed = cfg['seeds'][0]
        run = Path(r['run'].format(s=seed))
        wrapped, ckpt, ck_sha = model_of(run)
        exp = Path(r['export'].format(s=seed))
        summ = read_json(exp / 'summary.json')
        with np.load(exp / 'fate64.npz') as z:
            same_rows = bool(np.array_equal(z['test_rows'], S.test_rows))
            stored6 = z['test_t6']
        lab_rec = read_json(Path(r['labels'].format(s=seed)).with_suffix('.json'))
        with np.load(r['labels'].format(s=seed)) as z:
            lab_stored = z['test_t6']
        n = len(S.test_rows) if n_time is None else int(n_time)
        t0 = time.time()
        p = S.ET.predict(wrapped, np.ascontiguousarray(S.Xr[S.test_rows[:n]], dtype=np.float32), DELTA, K,
                         __import__('torch').device('cpu'), int(seed))
        t_pred = time.time() - t0
        t0 = time.time()
        lab = clf.labels(p).reshape(n, K)
        t_lab = time.time() - t0
        c_cpu, c_st = counts6(lab), counts6(lab_stored[:n])
        s_cpu, s_st = neumo(c_cpu), neumo(c_st)
        # the stored samples relabelled by this code reproduce the stored labels (classifier gate)
        t0 = time.time()
        lab_re = clf.labels(stored6[:n * K]).reshape(n, K)
        res[name] = {'run': str(run), 'checkpoint': str(ckpt), 'checkpoint_sha256': ck_sha,
                     'export_checkpoint_sha256': summ.get('checkpoint_sha256'),
                     'checkpoint_equals_export': ck_sha == summ.get('checkpoint_sha256'),
                     'export_test_rows_equal': same_rows, 'labels_record_export_sha256': lab_rec.get('export_sha256'),
                     'n_sources_timed': n, 'predict_seconds': t_pred, 'label_seconds': t_lab,
                     'samples_per_second_predict': n * K / t_pred, 'relabel_stored_equal': bool(np.array_equal(lab_re, lab_stored[:n])),
                     'relabel_seconds': time.time() - t0,
                     'cpu_vs_stored_neu_score_pearson': float(np.corrcoef(s_cpu, s_st)[0, 1]),
                     'cpu_vs_stored_neu_score_mean_abs': float(np.abs(s_cpu - s_st).mean()),
                     'cpu_class_fractions': (c_cpu.sum(0) / c_cpu.sum()).tolist(),
                     'stored_class_fractions': (c_st.sum(0) / c_st.sum()).tolist()}
        log(f'probe {name}: {json.dumps(clean({k: v for k, v in res[name].items() if "seconds" in k or "pearson" in k or "equal" in k}))}')
    out['models'] = res
    out['classes'] = list(S.cf.CLASSES)
    write_json(ROOT / 'out' / f'probe-t{threads}.json', out)
    log(json.dumps(clean({k: v for k, v in out.items() if k not in ('chain', 'runtime', 'models')})))




# ------------------------------------------------------------------------------------------------ the design

ORTHOLOG = paths.data('processed', 'larry', 'counts.h5ad')     # LARRY counts: the W pack's genes
SCDIFFEQ = ('scDiffEq preprint v2 (bioRxiv 10.1101/2023.12.06.570508v2) Task 3 and Fig. 3c-g; scdiffeq-analyses '
            'v0.1.0rc0 (commit 0c630b3d) manuscript/figure_3/notebooks/Figure3CD.ipynb and Figure3EFG.v2.ipynb')
GENES = {   # gene: (group, readout, expected direction when raised, sources)
    'Cebpe': ('TF', 'neu', +1, ['scDiffEq ensemble of neutrophil TFs (' + SCDIFFEQ + ')',
                                'Yamanaka et al. 1997 PNAS: C/EBPepsilon-null mice fail to generate functional neutrophils',
                                'Halene et al. 2009 Exp Hematol: C/EBPepsilon directs granulocytic-vs-monocytic lineage determination']),
    'Lmo4': ('TF', 'neu', +1, ['scDiffEq ensemble of neutrophil TFs (' + SCDIFFEQ + '); no primary source checked here']),
    'Dach1': ('TF', 'neu', +1, ['scDiffEq ensemble of neutrophil TFs (' + SCDIFFEQ + '); no primary source checked here']),
    'Mxd1': ('TF', 'neu', +1, ['scDiffEq ensemble of neutrophil TFs in the code of Fig. 3c,d (Figure3CD.ipynb genes); the '
                               'preprint text names Klf4 in its place; no primary source checked here']),
    'Gfi1': ('TF', 'neu', +1, ['scDiffEq Fig. 3e,f text: Gfi1 overexpression enriches neutrophil-fated cells at the cost of '
                               'monocyte-fated cells', 'Hock et al. 2003 Immunity: Gfi-1 promotes neutrophil differentiation '
                               'and antagonizes the monocyte/macrophage program', 'Karsunky et al. 2002 Nat Genet',
                               'Laslo et al. 2006 Cell', 'also a gene of the marker-gene score (neutrophil)']),
    'Klf4': ('TF', 'neu', -1, ['Feinberg et al. 2007 EMBO J: forced KLF4 in CMPs or HSCs gives exclusive monocyte '
                               'differentiation, KLF4 deficiency inhibits monocyte and increases granulocyte differentiation',
                               'Alder et al. 2008 J Immunol', 'the scDiffEq preprint text lists Klf4 among its neutrophil '
                               'ensemble, its code does not perturb it; the primary sources set the direction']),
    'Spi1': ('TF', 'neu', -1, ['Dahl et al. 2003 Nat Immunol: higher PU.1 is needed for macrophage than for neutrophil '
                               'development', 'Laslo et al. 2006 Cell: increased PU.1 promotes macrophage differentiation',
                               'scDiffEq perturbed SPI1 only in human haematopoiesis (monocyte dose response, Fig. 3j)']),
    'Irf8': ('TF', 'neu', -1, ['Kurotaki et al. 2013 Blood: IRF8 stimulates monocyte/macrophage differentiation',
                               'Yanez et al. 2015 Blood: IRF8-deficient mice have more neutrophils and defective monocytes',
                               'also a gene of the marker-gene score (monocyte)']),
    'Mafb': ('TF', 'neu', -1, ['Kelly et al. 2000 EMBO J: MafB is an inducer of monocytic differentiation',
                               'Gemelli et al. 2006 Cell Death Differ: MafB transduction induces monocyte commitment']),
    'Egr2': ('TF', 'neu', -1, ['Laslo et al. 2006 Cell: Egr-1 and Egr-2 activate macrophage genes and repress the '
                               'neutrophil program']),
    'Gata2': ('TF-other', 'bme', +1, ['scDiffEq Fig. 3f,g text: Gata2 overexpression gives the largest basophil build-up and '
                                      'depletes monocytes', 'Iwasaki et al. 2006 Genes Dev: GATA-2 expression in GMPs directs '
                                      'eosinophil, basophil and mast-cell lineage commitment']),
    'Mpo': ('marker', 'neu', +1, ['marker-gene score (neutrophil), fixed before scoring']),
    'Elane': ('marker', 'neu', +1, ['marker-gene score (neutrophil)']),
    'Ctsg': ('marker', 'neu', +1, ['marker-gene score (neutrophil)']),
    'Csf1r': ('marker', 'neu', -1, ['marker-gene score (monocyte)']),
    'Ly86': ('marker', 'neu', -1, ['marker-gene score (monocyte)']),
}
MARKERS = ('Gfi1', 'Mpo', 'Elane', 'Ctsg', 'Irf8', 'Csf1r', 'Ly86')          # the marker-gene direction check (Gfi1, Irf8 are TFs too)
TFS = tuple(g for g, v in GENES.items() if v[0] == 'TF')                      # the neutrophil-share TF summary
ENSEMBLE = {'ens4': (('Cebpe', 'Dach1', 'Lmo4', 'Mxd1'), 'neu', +1,
                     ['scDiffEq Fig. 3c,d: the four genes raised together (Figure3CD.ipynb), neutrophil share up, monocyte '
                      'share down'])}
DOSES = ('q50', 'q90', 'q99', 'zero')            # raise to the 50th / 90th / 99th percentile of CP10k among the detecting
MAIN_DOSES = ('q99', 'zero')                     # training-split cells, or set to zero; q99 and zero are the main doses
QUANT = {'q50': 0.50, 'q90': 0.90, 'q99': 0.99}
NULL_PER_GENE, NULL_POOL, NULL_SEED = 12, 50, 20261110
MIN_DETECT_TRAIN = 20                            # a gene needs >= 20 detecting training-split cells for its dose levels
STOP_SHIFT = 0.25                                # encoder check: stop if every listed gene's median relative shift < this
N_BOOT, BOOT_SEED = 2000, 20261111
FOLD2 = 1.0                                      # |log2 fold change| >= 1 of decoded CP10k (pseudocount 1) = "changed"


def readout_classes():
    cl = list(setup().cf.CLASSES)
    return {'neu': None, 'bme': cl.index('Baso/Mast/Eos')}


# ------------------------------------------------------------------------------------------------ prep (no perturbation)


def vocab_slots():
    """Weinreb gene -> vocabulary slot by the pack's rule (upper-case symbol on build_gene_to_id); the slot mask must
    equal the W pack's measured mask."""
    import h5py
    from cellworldmodel.foundation.gene_space import build_gene_to_id
    C1, _, _ = codec()
    g2i = build_gene_to_id(C1.vocab_table())
    with h5py.File(ORTHOLOG, 'r') as f:
        genes = [x.decode() if isinstance(x, bytes) else str(x) for x in f['var']['_index'][:]]
    slot = np.array([g2i.get(g.upper(), -1) for g in genes], dtype=np.int64)
    return genes, slot


def stage_prep(threads):
    """Counts of the 939 test progenitors; per measured gene the day-2 progenitor statistics and the dose levels from the
    training-split cells; the median nearest-neighbour distance among day-2 cells; the null genes.  No perturbation, no
    sample, no clone label."""
    import scipy.sparse as sp
    from sklearn.neighbors import NearestNeighbors
    limit_threads(threads)
    S = setup()
    W, mask = w_pack()
    genes, slot = vocab_slots()
    hit = np.zeros(W.shape[1], dtype=bool)
    hit[slot[slot >= 0]] = True
    n_per_slot = np.bincount(slot[slot >= 0], minlength=W.shape[1])
    out = {'runtime': runtime(), 'n_h5ad_genes': len(genes), 'n_mapped': int((slot >= 0).sum()),
           'mask_equals_pack': bool(np.array_equal(hit, mask)), 'slots_with_several_genes': int((n_per_slot > 1).sum())}
    if not out['mask_equals_pack']:
        raise SystemExit('the slot mapping differs from the pack mask')
    name_of = {}
    for g, s in zip(genes, slot):
        if s >= 0 and n_per_slot[s] == 1:
            name_of[int(s)] = g
    # progenitor counts
    Xc = W[S.test_rows].toarray()
    N = Xc.sum(1)
    cp = 1e4 * Xc / N[:, None]
    det2 = (Xc > 0).mean(0)
    mean2 = cp.mean(0)
    # dose levels: CP10k quantiles among the detecting training-split cells (all days)
    tr = np.where(S.split == 'train')[0]
    Wt = W[tr]
    Nt = np.asarray(Wt.sum(1)).ravel()
    Wt = sp.csr_matrix(Wt.multiply(1e4 / Nt[:, None]))
    Wc = Wt.tocsc()
    lev = np.full((W.shape[1], 3), np.nan)
    ndet = np.diff(Wc.indptr)
    for j in np.flatnonzero(mask & (ndet >= MIN_DETECT_TRAIN)):
        v = Wc.data[Wc.indptr[j]:Wc.indptr[j + 1]]
        lev[j] = np.quantile(v, [QUANT['q50'], QUANT['q90'], QUANT['q99']])
    # listed genes
    listed = {}
    for g in list(GENES) + sorted({x for v in ENSEMBLE.values() for x in v[0]} - set(GENES)):
        s = [int(x) for x, n in zip(slot, genes) if n == g]
        if len(s) != 1 or s[0] < 0 or n_per_slot[s[0]] != 1:
            raise SystemExit(f'{g}: no unique vocabulary slot')
        j = s[0]
        if not np.isfinite(lev[j]).all():
            raise SystemExit(f'{g}: fewer than {MIN_DETECT_TRAIN} detecting training cells')
        listed[g] = {'slot': j, 'detect_939': float(det2[j]), 'mean_cp10k_939': float(mean2[j]),
                     'train_detecting_cells': int(ndet[j]), 'levels_cp10k': dict(zip(('q50', 'q90', 'q99'), lev[j].tolist()))}
    # null genes: for each listed gene (in list order), 12 drawn at random from its 50 nearest candidates on
    # (log10 mean CP10k + 0.01, detection rate) over the 939 progenitors, each standardized over the candidate pool
    cand = np.array(sorted(j for j in name_of if np.isfinite(lev[j]).all() and det2[j] > 0
                           and name_of[j] not in listed), dtype=np.int64)
    f = np.stack([np.log10(mean2[cand] + 0.01), det2[cand]], 1)
    f = (f - f.mean(0)) / f.std(0)
    rng = np.random.default_rng(NULL_SEED)
    taken, nulls = set(), {}
    for g in GENES:
        j = listed[g]['slot']
        q = np.array([(np.log10(mean2[j] + 0.01) - np.log10(mean2[cand] + 0.01).mean()) / np.log10(mean2[cand] + 0.01).std(),
                      (det2[j] - det2[cand].mean()) / det2[cand].std()])
        d = ((f - q) ** 2).sum(1)
        order = [int(cand[i]) for i in np.argsort(d, kind='stable') if int(cand[i]) not in taken][:NULL_POOL]
        pick = rng.choice(len(order), NULL_PER_GENE, replace=False)
        for i in sorted(pick):
            h = order[i]
            taken.add(h)
            nulls[name_of[h]] = {'slot': h, 'matched_to': g, 'detect_939': float(det2[h]), 'mean_cp10k_939': float(mean2[h]),
                                 'train_detecting_cells': int(ndet[h]),
                                 'levels_cp10k': dict(zip(('q50', 'q90', 'q99'), lev[h].tolist()))}
    # support check against the ortholog h5ad (939 rows): the pack column has the same nonzero cells as the h5ad column
    import h5py
    with h5py.File(ORTHOLOG, 'r') as fh:
        g_ = fh['X']
        indptr = g_['indptr'][:]
        col = {n: i for i, n in enumerate(genes)}
        need = {name: col[name] for name in list(listed) + list(nulls)}
        sup = {name: np.zeros(len(S.test_rows), dtype=bool) for name in need}
        inv = {c: n for n, c in need.items()}
        for k, r in enumerate(S.test_rows):
            idx = g_['indices'][indptr[r]:indptr[r + 1]]
            for c in np.intersect1d(idx, np.fromiter(inv, dtype=np.int64)):
                sup[inv[int(c)]][k] = True
    bad = [n for n in need if not np.array_equal(sup[n], Xc[:, (listed.get(n) or nulls[n])['slot']] > 0)]
    out['support_check_failures'] = bad
    if bad:
        raise SystemExit(f'slot support differs from the h5ad: {bad}')
    # median nearest-neighbour distance among day-2 cells (raw coordinates of the shared space, every split)
    d2 = np.where(np.isclose(S.t, 2.0))[0]
    nn = NearestNeighbors(n_neighbors=2).fit(S.Xr[d2])
    dist, _ = nn.kneighbors(S.Xr[d2])
    out.update({'n_listed': len(listed), 'n_null': len(nulls), 'n_candidates': int(len(cand)), 'n_day2_cells': int(len(d2)),
                'day2_nn_distance_median': float(np.median(dist[:, 1])), 'day2_nn_distance_q10_q90':
                    np.quantile(dist[:, 1], [0.1, 0.9]).tolist(), 'progenitor_molecules_median': float(np.median(N)),
                'n_train_cells': int(len(tr)), 'listed': listed, 'null': nulls})
    sha_c = save_npz(ROOT / 'prep' / 'progenitors.npz', counts=Xc.astype(np.int32), test_rows=S.test_rows)
    out['progenitors_npz_sha256'] = sha_c
    out['test_rows_sha256'] = array_sha(S.test_rows.astype(np.int64))
    write_json(ROOT / 'prep' / 'prep.json', out)
    log(f'prep: {len(listed)} listed, {len(nulls)} null genes; day-2 NN median {out["day2_nn_distance_median"]:.4f}; '
        f'molecules median {out["progenitor_molecules_median"]:.0f}')


def prep():
    if 'prep' not in _M:
        rec = read_json(ROOT / 'prep' / 'prep.json')
        with np.load(ROOT / 'prep' / 'progenitors.npz') as z:
            if sha(ROOT / 'prep' / 'progenitors.npz') != rec['progenitors_npz_sha256']:
                raise SystemExit('progenitors.npz changed')
            X = z['counts'].astype(np.float64)
            rows = z['test_rows']
        _M['prep'] = (rec, X, rows)
    return _M['prep']


# ------------------------------------------------------------------------------------------------ conditions


def conditions():
    """Every (condition, genes, dose) of the plan in priority order: control; listed genes and the ensemble at the main
    doses; null genes at the main doses; listed genes and the ensemble at q50, q90 (dose response)."""
    rec, _, _ = prep()
    listed = list(GENES) + list(ENSEMBLE)
    out = [('control', (), 'none')]
    gl = lambda g: ENSEMBLE[g][0] if g in ENSEMBLE else (g,)     # noqa: E731
    for d in MAIN_DOSES:
        out += [(f'{g}|{d}', gl(g), d) for g in listed]
    for d in MAIN_DOSES:
        out += [(f'null:{h}|{d}', (h,), d) for h in rec['null']]
    for d in ('q50', 'q90'):
        out += [(f'{g}|{d}', gl(g), d) for g in listed]
    return out


def slot_of(g):
    rec, _, _ = prep()
    return (rec['listed'].get(g) or rec['null'][g])['slot']


def level_of(g, dose):
    rec, _, _ = prep()
    return (rec['listed'].get(g) or rec['null'][g])['levels_cp10k'][dose]


def perturbed_counts(genes, dose):
    """The 939 progenitors' counts with the genes set: zero, or the dose's CP10k level c_j of each gene after
    renormalization, x_j = round(c_j N_rest / (1e4 - sum c)), at least 1 molecule (N_rest = the other genes' molecules)."""
    _, X, _ = prep()
    Xp = X.copy()
    if dose == 'none':
        return Xp
    js = [slot_of(g) for g in genes]
    if dose == 'zero':
        Xp[:, js] = 0.0
        return Xp
    c = np.array([level_of(g, dose) for g in genes])
    rest = X.sum(1) - X[:, js].sum(1)
    Xp[:, js] = np.maximum(np.rint(c[None, :] * rest[:, None] / (1e4 - c.sum())), 1.0)
    return Xp


def safe_name(cond):
    return cond.replace(':', '_').replace('|', '__')


def task_path(cond, row, seed):
    """labels/ for CPU workers, labels-cuda/ for GPU workers (the two devices draw different noise and are never mixed)."""
    d = os.environ.get('PERTURB_DEVICE', 'cpu').split(':')[0]
    base = 'labels' if d == 'cpu' else _M.get('label_dirs', {}).get(row, f'labels-{d}')
    return ROOT / base / f'{row}-s{seed}' / f'{safe_name(cond)}.npz'


# ------------------------------------------------------------------------------------------------ encoder check


def stage_enccheck(threads):
    """For the listed genes and the ensemble at every dose: embedding shift relative to the day-2 median NN distance;
    decoded CP10k of the perturbed genes and the number of other measured genes whose decoded CP10k changes >= 2-fold;
    the stop rule.  No sample is drawn."""
    limit_threads(threads)
    rec, X, _ = prep()
    S = setup()
    W, mask = w_pack()
    genes, slot = vocab_slots()
    name = {int(s): g for g, s in zip(genes, slot) if s >= 0}
    scale = rec['day2_nn_distance_median']
    Z0 = encode_dense(X)
    if np.abs(Z0 - S.Xr[S.test_rows]).max() != 0.0:
        raise SystemExit('control encoding differs from the stored coordinates')
    D0 = decode_cp10k(Z0)
    meas = np.flatnonzero(mask)
    out = {'runtime': runtime(), 'scale_day2_nn_median': scale, 'conditions': {}}
    for g in list(GENES) + list(ENSEMBLE):
        gl = ENSEMBLE[g][0] if g in ENSEMBLE else (g,)
        js = [slot_of(x) for x in gl]
        for dose in DOSES:
            Xp = perturbed_counts(gl, dose)
            changed = np.any(Xp != X, 1)
            Zp = encode_dense(Xp)
            sh = np.linalg.norm(Zp - Z0, axis=1) / scale
            Dp = decode_cp10k(Zp)
            lf = np.log2((Dp[:, meas] + 1.0) / (D0[:, meas] + 1.0))
            own = np.isin(meas, js)
            n_other = (np.abs(lf[:, ~own]) >= FOLD2).sum(1)
            mlf = lf[:, ~own].mean(0)
            top_up = [(name.get(int(meas[~own][i]), str(meas[~own][i])), float(mlf[i])) for i in np.argsort(-mlf)[:10]]
            top_dn = [(name.get(int(meas[~own][i]), str(meas[~own][i])), float(mlf[i])) for i in np.argsort(mlf)[:10]]
            inp = 1e4 * Xp[:, js] / Xp.sum(1, keepdims=True)
            inp0 = 1e4 * X[:, js] / X.sum(1, keepdims=True)
            out['conditions'][f'{g}|{dose}'] = {
                'genes': list(gl), 'cells_changed': int(changed.sum()),
                'relative_shift': {'median': float(np.median(sh)), 'q10': float(np.quantile(sh, 0.1)),
                                   'q90': float(np.quantile(sh, 0.9)), 'mean': float(sh.mean()),
                                   'median_changed_cells': float(np.median(sh[changed])) if changed.any() else 0.0},
                'input_cp10k_median': {x: float(np.median(inp[:, i])) for i, x in enumerate(gl)},
                'input_cp10k_control_median': {x: float(np.median(inp0[:, i])) for i, x in enumerate(gl)},
                'decoded_cp10k_median': {x: float(np.median(Dp[:, j])) for x, j in zip(gl, js)},
                'decoded_cp10k_control_median': {x: float(np.median(D0[:, j])) for x, j in zip(gl, js)},
                'decoded_log2fc_median': {x: float(np.median(np.log2((Dp[:, j] + 1) / (D0[:, j] + 1)))) for x, j in zip(gl, js)},
                'decoded_up_share': {x: float((Dp[:, j] > D0[:, j]).mean()) for x, j in zip(gl, js)},
                'other_genes_2fold': {'median': float(np.median(n_other)), 'mean': float(n_other.mean()),
                                      'q90': float(np.quantile(n_other, 0.9)), 'measured_genes': int((~own).sum())},
                'top_other_up': top_up, 'top_other_down': top_dn}
            log(f'enccheck {g}|{dose}: shift median {np.median(sh):.3f}; decoded {out["conditions"][f"{g}|{dose}"]["decoded_log2fc_median"]}; '
                f'other 2-fold median {np.median(n_other):.0f}')
    main = {g: out['conditions'][f'{g}|q99']['relative_shift']['median'] for g in list(GENES) + list(ENSEMBLE)}
    out['stop_rule'] = {'threshold': STOP_SHIFT, 'main_dose': 'q99', 'median_shift_main_dose': main,
                        'genes_at_or_above': [g for g, v in main.items() if v >= STOP_SHIFT],
                        'stop': bool(all(v < STOP_SHIFT for v in main.values()))}
    write_json(ROOT / 'out' / 'enccheck.json', out)
    log(f'stop rule: {out["stop_rule"]}')


# ------------------------------------------------------------------------------------------------ protocol 2 (decoder-gradient move)

P2_DOSES = ('up0.5', 'up1', 'up2', 'down0.5', 'down1', 'down2')   # +/- the unit direction, 0.5 / 1 / 2 day-2 NN medians
P2_MAIN = ('up1', 'down1')
P2_DIR = ROOT / 'p2' / 'directions.npz'


def dose_sign(dose):
    """+1 when the dose raises the gene (q50/q90/q99, up*), -1 when it lowers it (zero, down*)."""
    return -1 if dose == 'zero' or dose.startswith('down') else 1


def p2_targets():
    """Direction targets in a fixed order: the listed genes, ens4, the null genes."""
    rec, _, _ = prep()
    return list(GENES) + list(ENSEMBLE) + list(rec['null'])


def stage_p2dirs(threads):
    """Unit directions u = d / |d|, d = grad_z log mu_g(z) at the stored coordinates z of the 939 progenitors, mu_g the
    decoder's mean (softmax of the null-batch logits); for ens4 the sum of the four genes' log means.  CPU, float32.
    Geometry only: no sample, no fate."""
    import torch
    limit_threads(threads)
    rec, X, _ = prep()
    P = slim(threads)
    C1, model, kind = codec()
    z0 = np.asarray(P['xr_test'], dtype=np.float32)
    targets = p2_targets()
    U = np.empty((len(targets), len(z0), z0.shape[1]), np.float32)
    norms = np.empty((len(targets), len(z0)), np.float64)
    for t, g in enumerate(targets):
        gl = ENSEMBLE[g][0] if g in ENSEMBLE else (g,)
        js = [slot_of(x) for x in gl]
        z = torch.from_numpy(z0.copy()).requires_grad_(True)
        logp = torch.log_softmax(model.decode(z, None), 1)
        logp[:, js].sum().backward()            # rows are independent: the gradient of the sum is each row's gradient
        d = z.grad.detach().double().numpy()
        n = np.linalg.norm(d, axis=1)
        norms[t] = n
        U[t] = (d / n[:, None]).astype(np.float32)
    if kind == 'gauss':
        raise SystemExit('the encoder is a count codec; proportions are the softmax of its logits')
    digest = save_npz(P2_DIR, units=U, norms=norms, targets=np.array(targets), z0=z0)
    out = {'targets': len(targets), 'sources': len(z0), 'directions_sha256': digest,
           'norm_min': float(norms.min()), 'norm_median': float(np.median(norms)), 'finite': bool(np.isfinite(U).all()),
           'unit_norm_max_dev': float(np.abs(np.linalg.norm(U.astype(np.float64), axis=2) - 1).max()), 'runtime': runtime()}
    write_json(ROOT / 'p2' / 'directions.json', out)
    log(f'p2 directions {out}')


def p2_units():
    if 'p2u' not in _M:
        rec = read_json(ROOT / 'p2' / 'directions.json')
        if sha(P2_DIR) != rec['directions_sha256']:
            raise SystemExit('directions.npz changed')
        with np.load(P2_DIR) as z:
            _M['p2u'] = ({str(g): i for i, g in enumerate(z['targets'])}, z['units'], z['z0'])
    return _M['p2u']


def p2_latent(target, dose, scale):
    """z0 + sign * (0.5 | 1 | 2) * scale * u_target (the 939 progenitors)."""
    idx, U, z0 = p2_units()
    dist = float(dose.replace('up', '').replace('down', ''))
    return (z0 + dose_sign(dose) * dist * scale * U[idx[target]]).astype(np.float32)


def p2_conditions():
    """Protocol 2 in priority order: control (shared with protocol 1); listed genes and ens4 at up1, down1; the null genes
    at up1, down1; the listed genes and ens4 at the other four doses."""
    rec, _, _ = prep()
    listed = list(GENES) + list(ENSEMBLE)
    gl = lambda g: ENSEMBLE[g][0] if g in ENSEMBLE else (g,)     # noqa: E731
    out = [('control', (), 'none')]
    for d in P2_MAIN:
        out += [(f'p2:{g}|{d}', gl(g), d) for g in listed]
    for d in P2_MAIN:
        out += [(f'p2:null:{h}|{d}', (h,), d) for h in rec['null']]
    for d in P2_DOSES:
        if d not in P2_MAIN:
            out += [(f'p2:{g}|{d}', gl(g), d) for g in listed]
    return out


def p2_target_of(cond):
    return cond.split('|')[0].replace('p2:null:', '').replace('p2:', '')


def stage_p2smoke(threads):
    """Geometry check: for every target and dose, the shift length equals dose x scale on every progenitor, and the
    directions are finite and nonzero.  No sample, no decoding, no fate."""
    rec, _, _ = prep()
    scale = rec['day2_nn_distance_median']
    idx, U, z0 = p2_units()
    worst, n = 0.0, 0
    for g in p2_targets():
        for d in P2_DOSES:
            zp = p2_latent(g, d, scale)
            L = np.linalg.norm(zp.astype(np.float64) - z0, axis=1)
            want = float(d.replace('up', '').replace('down', '')) * scale
            worst = max(worst, float(np.abs(L - want).max() / want))
            n += 1
    out = {'conditions_checked': n, 'shift_length_max_relative_error': worst,
           'directions': read_json(ROOT / 'p2' / 'directions.json'), 'pass': bool(worst < 1e-5)}
    write_json(ROOT / 'p2' / 'smoke.json', out)
    log(f'p2 smoke {out}')


def stage_p2check(threads):
    """The protocol-2 descriptions: per listed gene / ens4 at every dose and per null gene at up1 and down1, the decoded fold change of the target gene(s) and the number of other measured genes whose decoded CP10k
    changes >= 2-fold (pseudocount 1), median over the progenitors; the decoded change of the target with no pseudocount."""
    limit_threads(threads)
    rec, X, _ = prep()
    W, mask = w_pack()
    genes, slot = vocab_slots()
    name = {int(s): g for g, s in zip(genes, slot) if s >= 0}
    scale = rec['day2_nn_distance_median']
    idx, U, z0 = p2_units()
    D0 = decode_cp10k(z0)
    meas = np.flatnonzero(mask)
    out = {'runtime': runtime(), 'scale': scale, 'conditions': {}}
    for cond, gl, d in p2_conditions():
        if cond == 'control':
            continue
        g = p2_target_of(cond)
        js = [slot_of(x) for x in gl]
        Dp = decode_cp10k(p2_latent(g, d, scale))
        lf = np.log2((Dp[:, meas] + 1.0) / (D0[:, meas] + 1.0))
        own = np.isin(meas, js)
        n_other = (np.abs(lf[:, ~own]) >= FOLD2).sum(1)
        cell = {'genes': list(gl),
                'decoded_log2fc_median': {x: float(np.median(np.log2(Dp[:, j] / D0[:, j]))) for x, j in zip(gl, js)},
                'decoded_log2fc_pc1_median': {x: float(np.median(np.log2((Dp[:, j] + 1) / (D0[:, j] + 1)))) for x, j in zip(gl, js)},
                'decoded_cp10k_median': {x: float(np.median(Dp[:, j])) for x, j in zip(gl, js)},
                'decoded_cp10k_control_median': {x: float(np.median(D0[:, j])) for x, j in zip(gl, js)},
                'other_genes_2fold': {'median': float(np.median(n_other)), 'mean': float(n_other.mean()),
                                      'q90': float(np.quantile(n_other, 0.9)), 'measured_genes': int((~own).sum())}}
        if not cond.startswith('p2:null:'):
            mlf = lf[:, ~own].mean(0)
            cell['top_other_up'] = [(name.get(int(meas[~own][i]), str(meas[~own][i])), float(mlf[i])) for i in np.argsort(-mlf)[:10]]
            cell['top_other_down'] = [(name.get(int(meas[~own][i]), str(meas[~own][i])), float(mlf[i])) for i in np.argsort(mlf)[:10]]
        out['conditions'][cond] = cell
    write_json(ROOT / 'out' / 'p2check.json', out)
    log(f'p2check: {len(out["conditions"])} conditions')


# ------------------------------------------------------------------------------------------------ sampling workers


def device():
    import torch
    return torch.device(os.environ.get('PERTURB_DEVICE', 'cpu'))


def eps_full(n, d, seed):
    """The noise unified_evaluator.predict draws for n sources (batches of 512, one generator seeded once) on the
    worker's device (PERTURB_DEVICE, default cpu)."""
    import torch
    dev = device()
    gen = torch.Generator(device=dev)
    gen.manual_seed(int(seed))
    return torch.cat([torch.randn(min(512, n - i), K, d, device=dev, generator=gen) for i in range(0, n, 512)])


def predict_rows(wrapped, z, seed, need=None, base=None):
    """predict's samples (n K, d) for the sources z with predict's noise array.  need=None: every source, in
    ScaledNoiseGenerator's chunks of 8 aligned as in predict (bitwise equal to predict, smoke).  need given: only the
    needed sources, packed consecutively into chunks of 8 (each source keeps its own noise; the generator treats rows
    independently, so only floating-point rounding can differ from predict's chunks); the other rows come from base."""
    import torch
    n, d = z.shape
    eps = eps_full(n, d, seed)
    out = np.empty((n, K, d), np.float32) if base is None else base.reshape(n, K, d).copy()
    ch = wrapped.source_chunk
    order = np.arange(n) if need is None else np.flatnonzero(need)
    with torch.no_grad():
        for a in range(0, len(order), ch):
            idx = order[a:a + ch]
            zb = torch.from_numpy(np.ascontiguousarray(z[idx], dtype=np.float32)).to(eps.device)
            db = torch.full((zb.shape[0],), DELTA, dtype=zb.dtype, device=eps.device)
            out[idx] = wrapped.generator(zb, db, eps[torch.from_numpy(idx).to(eps.device)]).reshape(len(idx), K, d).cpu().numpy()
    return out.reshape(n * K, d)


PACK = ROOT / 'prep' / 'worker-pack.npz'


def stage_pack(threads, chain):
    """The worker pack: the fate pipeline's classifier reference set (train-standardized coordinates of atlas_main without
    the partner cells, fine names), its standardization, the class maps, the stored coordinates of the 939 progenitors.
    Checks: a classifier rebuilt from the pack labels the stored samples of each chain row (seed 0, 128 sources) exactly as
    the stored labels and as dedup_classifier; the pack's class counts equal P2.counts6."""
    limit_threads(threads)
    cfg = chain_cfg(chain)
    S = setup(cfg['space'])
    clf = classifier(threads)
    partner = S.d.pool_masks()['partner']
    with np.load(S.m.P2.CF_EVALSET) as ev:
        rows = ev['atlas_main']
    rows = rows[~partner[rows]]
    names = S.meta['cell_type'].astype(str).to_numpy()
    zs = ((S.Xr - clf.mu) / clf.sd).astype(np.float32)
    arrays = {'zs_ref': zs[rows], 'names_ref': names[rows].astype(str), 'mu': clf.mu, 'sd': clf.sd,
              'celltypes': np.array(S.cf.CELLTYPES), 'fine_to_coarse': np.asarray(S.cf.FINE_TO_COARSE, dtype=np.int64),
              'classes': np.array(S.cf.CLASSES), 'n_neighbors': np.array(S.cf.N_CLASSIFIER),
              'source_chunk': np.array(S.m.SOURCE_CHUNK), 'xr_test': S.Xr[S.test_rows], 'test_rows': S.test_rows}
    if len(rows) != clf.n_atlas:
        raise SystemExit('reference set size differs from dedup_classifier')
    digest = save_npz(PACK, **arrays)
    write_json(ROOT / 'prep' / 'worker-pack.json', {'pack_sha256': digest, 'gates': None})
    _M.pop('slim', None)
    gates = {}
    for name in cfg['rows']:
        r = cfg['rows'][name]
        with np.load(Path(r['export'].format(s=cfg['seeds'][0])) / 'fate64.npz') as z:
            smp = z['test_t6'][:128 * K]
        with np.load(r['labels'].format(s=cfg['seeds'][0])) as z:
            lab_st = z['test_t6'][:128]
        a = slim_labels(smp, threads).reshape(128, K)
        b = clf.labels(smp).reshape(128, K)
        gates[name] = {'slim_equals_stored': bool(np.array_equal(a, lab_st)), 'slim_equals_dedup': bool(np.array_equal(a, b)),
                       'counts_equal_P2': bool(np.array_equal(slim_counts6(a), S.m.P2.counts6(a, K)))}
    out = {'pack_sha256': digest, 'n_ref': int(len(rows)), 'gates': gates, 'runtime': runtime()}
    write_json(ROOT / 'prep' / 'worker-pack.json', out)
    log(f'pack {out}')
    if not all(all(v.values()) for v in gates.values()):
        raise SystemExit('the pack checks failed')


def slim(threads=8):
    """The worker's resources from the pack only (no fate pipeline, no metadata)."""
    if 'slim' not in _M:
        from sklearn.neighbors import KNeighborsClassifier
        rec = read_json(ROOT / 'prep' / 'worker-pack.json')
        if sha(PACK) != rec['pack_sha256']:
            raise SystemExit('worker-pack.npz changed')
        with np.load(PACK) as z:
            P = {k: z[k] for k in z.files}
        P['knn'] = KNeighborsClassifier(n_neighbors=int(P['n_neighbors']), n_jobs=threads).fit(P['zs_ref'], P['names_ref'])
        P['index'] = {str(n): i for i, n in enumerate(P['celltypes'])}
        del P['zs_ref']
        _M['slim'] = P
    return _M['slim']


def slim_labels(raw, threads=8):
    """Classifier.labels of the per-source objective module, with the packed reference set."""
    P = slim(threads)
    standardized = ((raw - P['mu']) / P['sd']).astype(np.float32)
    out = np.empty(len(standardized), dtype=np.int8)
    for i in range(0, len(standardized), 200_000):
        predicted = P['knn'].predict(standardized[i:i + 200_000])
        out[i:i + 200_000] = [P['index'][str(name)] for name in predicted]
    return out


def slim_counts6(lab):
    """counts_of of the clone-fate calibration module, with the packed class map."""
    P = slim()
    coarse = P['fine_to_coarse'][np.asarray(lab[:, :K], dtype=np.int64)]
    return np.stack([(coarse == c).sum(1) for c in range(len(P['classes']))], 1).astype(np.float64)


def slim_model_of(run_dir):
    """model_of without the fate pipeline: the unified evaluator (the module the per-source objective's evaluator()
    loads)."""
    import torch
    from cellworldmodel.evaluation.prediction import ScaledNoiseGenerator
    from experiments.forecasting import unified_evaluator as ET
    run_dir = Path(run_dir)
    ckpt = ET.selected_checkpoint(run_dir)
    model, _ = ET.load_our_model(run_dir, int(slim()['xr_test'].shape[1]), device(), checkpoint_path=ckpt)
    return ScaledNoiseGenerator(model, 1.0, source_chunk=int(slim()['source_chunk'])).eval(), ckpt, sha(ckpt)


def stage_compactcheck(threads, chain):
    """Packed evaluation of a subset against the control's labels: every control model, a random 25% of the sources
    (default_rng(20261112)) predicted in packed chunks of 8 and relabelled; the share of samples whose label differs from
    the control task's label (0 if packing changes nothing but rounding that never crosses a decision)."""
    limit_threads(threads)
    cfg = chain_cfg(chain)
    P = slim(threads)
    _, X, _ = prep()
    z0 = encode_dense(X)
    rng = np.random.default_rng(20261112)
    need = rng.random(len(X)) < 0.25
    sub = np.flatnonzero(need)
    out = {'n_sources': int(need.sum()), 'models': {}, 'runtime': runtime()}
    for row in ('round2', 'round0'):
        seed = cfg['seeds'][0]
        cp = task_path('control', row, seed)
        with np.load(cp) as zc:
            lab_c = zc['labels']
        wrapped, _, _ = slim_model_of(cfg['rows'][row]['run'].format(s=seed))
        pz = predict_rows(wrapped, z0, seed, need=need, base=np.zeros((len(X) * K, z0.shape[1]), np.float32))
        pl = slim_labels(pz.reshape(len(X), K, -1)[sub].reshape(-1, z0.shape[1]), threads).reshape(len(sub), K)
        out['models'][f'{row}-s{seed}'] = {'samples': int(pl.size), 'labels_differ': int((pl != lab_c[sub]).sum()),
                                           'share_differ': float((pl != lab_c[sub]).mean())}
    write_json(ROOT / 'out' / out_name('compactcheck.json'), out)
    log(f'compactcheck {out}')


def stage_smoke(threads, chain):
    """predict_rows equals unified_evaluator.predict on the control (all chunks), and copying chunks from the control
    gives the same samples for unchanged sources (first 64 sources, round 0 seed 0)."""
    import torch
    limit_threads(threads)
    cfg = chain_cfg(chain)
    S = setup(cfg['space'])
    wrapped, _, _ = model_of(cfg['rows']['round0']['run'].format(s=cfg['seeds'][0]))
    z = np.ascontiguousarray(S.Xr[S.test_rows[:64]], dtype=np.float32)
    a = S.ET.predict(wrapped, z, DELTA, K, torch.device('cpu'), cfg['seeds'][0])
    b = predict_rows(wrapped, z, cfg['seeds'][0])
    need = np.zeros(64, bool)
    need[[3, 20]] = True
    c = predict_rows(wrapped, z, cfg['seeds'][0], need=need, base=b)
    out = {'predict_rows_equals_predict': bool(np.array_equal(a, b)), 'max_abs': float(np.abs(a - b).max()),
           'partial_equals_full': bool(np.array_equal(b, c)), 'runtime': runtime()}
    write_json(ROOT / 'out' / 'smoke.json', out)
    log(f'smoke {out}')
    if not (out['predict_rows_equals_predict'] and out['partial_equals_full']):
        raise SystemExit('smoke failed')


def run_id():
    return f"{os.environ.get('SLURM_JOB_ID', 'login')}.{os.environ.get('SLURM_RESTART_COUNT', '0')}"


def claim(path, job, stale=2400):
    """A task (or an encoding) is claimed by creating <path>.claim exclusively.  A claim is stale when it is older than
    `stale` seconds without output, or when it was written by an earlier run of the same Slurm job (a requeue)."""
    c = path.with_suffix('.claim')
    c.parent.mkdir(parents=True, exist_ok=True)
    if c.exists() and not path.exists():
        try:
            owner = c.read_text().split()[0]
            old = time.time() - c.stat().st_mtime > stale
            jid, rc = owner.rsplit('.', 1) if '.' in owner else (owner, '0')
            requeued = jid == os.environ.get('SLURM_JOB_ID') and owner != run_id()
            if old or requeued:
                c.unlink()
        except (FileNotFoundError, IndexError, ValueError):
            pass
    try:
        fd = os.open(guard(c), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(fd, f'{run_id()} {os.uname().nodename} {os.getpid()} {now()}\n'.encode())
    os.close(fd)
    return True


def encoding(cond, genes, dose, job):
    """The encoder latents of a condition's perturbed counts (CPU, the encoding path of the shared space), cached
    in enc/ and shared by every worker; None when another worker is encoding it right now."""
    path = ROOT / 'enc' / f'{safe_name(cond)}.npy'
    if path.exists():
        return np.load(path)
    if not claim(path, job, stale=900):
        return None
    z = encode_dense(perturbed_counts(genes, dose))
    tmp = path.with_name(path.name + f'.tmp{os.getpid()}.npy')
    np.save(guard(tmp), z)
    tmp.replace(path)
    return z


def stage_run(threads, chain, worker, only_control=False, protocol='p1'):
    """Worker loop over every (condition, model) in priority order.  Worker w serves model w mod (number of models)
    (round 2 seeds 0-2, round 0 seeds 0-2), so it loads one generator; every task is claimed exclusively by the first
    free worker of that model (any number of workers in any number of jobs).  The controls first; perturbed conditions
    only once out/enccheck.json exists and does not stop.  Each output file: the 939 x 64 fine labels, the per-progenitor
    embedding shift and the changed-source mask.  Resources come from the worker pack (slim), not the fate pipeline."""
    limit_threads(threads)
    cfg = chain_cfg(chain)
    P = slim(threads)
    prec, X, rows = prep()
    if not np.array_equal(rows, P['test_rows']):
        raise SystemExit('progenitor rows differ')
    models = [(r, s) for r in cfg.get('run_rows', ('round2', 'round0')) for s in cfg['seeds']]
    row, seed = models[worker % len(models)]
    if protocol == 'p2':
        conds = p2_conditions()
    else:
        conds = conditions()
    job = os.environ.get('SLURM_JOB_ID', 'login')
    wrapped, ckpt, ck_sha = slim_model_of(cfg['rows'][row]['run'].format(s=seed))
    z0 = encode_dense(X)
    if np.abs(z0 - P['xr_test']).max() != 0.0:
        raise SystemExit('control encoding differs from the stored coordinates')
    scale = prec['day2_nn_distance_median']
    ctrl = None
    done = 0
    log(f'worker {worker}: model {row} seed {seed} ({ckpt})')
    pending = list(conds)
    while pending:
      deferred = []
      for cond, genes, dose in pending:
        if cond != 'control':
            if only_control:
                break
            ec = ROOT / 'out' / 'enccheck.json'
            while not ec.exists():
                time.sleep(30)
            if read_json(ec)['stop_rule']['stop']:
                log('the encoder check stops the study')
                return
        path = task_path(cond, row, seed)
        if path.exists():
            continue
        if cond == 'control':
            zp = z0
        elif protocol == 'p2':
            zp = p2_latent(p2_target_of(cond), dose, scale)
        else:
            zp = encoding(cond, genes, dose, job)
        if zp is None:                          # another worker is encoding it: come back to it later
            deferred.append((cond, genes, dose))
            continue
        if not claim(path, job):
            continue
        t0 = time.time()
        if protocol == 'p2':
            need = np.any(zp != z0, 1)
        else:
            Xp = perturbed_counts(genes, dose)
            need = np.any(Xp != X, 1)
        if dose == 'zero':
            if ctrl is None:
                cp = task_path('control', row, seed)
                while not cp.exists():
                    time.sleep(20)
                with np.load(cp) as zc:
                    ctrl = zc['labels']
            lab = ctrl.copy()                   # unchanged sources keep the control's labels exactly
            if need.any():
                sub = np.flatnonzero(need)
                pz = predict_rows(wrapped, zp, seed, need=need, base=np.zeros((len(X) * K, zp.shape[1]), np.float32))
                pl = slim_labels(pz.reshape(len(X), K, -1)[sub].reshape(-1, zp.shape[1]), threads)
                lab[sub] = pl.reshape(len(sub), K)
            n_eval = int(need.sum())
        else:
            p = predict_rows(wrapped, zp, seed)
            lab = slim_labels(p, threads).reshape(len(X), K)
            n_eval = len(X)
            if cond == 'control' and device().type == 'cuda':      # check: the stored export of this model, same device
                with np.load(Path(cfg['rows'][row]['export'].format(s=seed)) / 'fate64.npz') as zf:
                    st = zf['test_t6']
                with np.load(cfg['rows'][row]['labels'].format(s=seed)) as zl:
                    stl = zl['test_t6']
                write_json(path.with_name('control-gate.json'), {'samples_max_abs_vs_export': float(np.abs(p - st).max()),
                                                                 'labels_equal_stored': bool(np.array_equal(lab, stl)),
                                                                 'labels_share_differ': float((lab != stl).mean()),
                                                                 'gpu': __import__('torch').cuda.get_device_name()})
        shift = (np.linalg.norm(zp - z0, axis=1) / scale).astype(np.float32)
        save_npz(path, labels=lab.astype(np.int8), shift=shift, changed=need)
        write_json(path.with_suffix('.json'), {'cond': cond, 'genes': list(genes), 'dose': dose, 'row': row, 'seed': seed,
                                               'checkpoint_sha256': ck_sha, 'sources_evaluated': n_eval,
                                               'seconds': time.time() - t0, 'job': job, 'worker': worker,
                                               'host': os.uname().nodename, 'utc': now()})
        done += 1
        log(f'w{worker} {cond} {row} s{seed}: {n_eval} sources, {time.time() - t0:.0f} s ({done} done)')
      if deferred:
        time.sleep(5)
      pending = deferred
    log(f'worker {worker} finished ({done} tasks)')

# ------------------------------------------------------------------------------------------------ score and report


def boot_matrix(n):
    """Resample counts of the progenitors (N_BOOT x n), one fixed stream shared by every reading."""
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, n, size=(N_BOOT, n))
    W = np.zeros((N_BOOT, n))
    for b in range(N_BOOT):
        W[b] = np.bincount(idx[b], minlength=n)
    return W / n


def summ(v, Wb):
    """Mean over progenitors, 95% percentile interval over progenitor resamples, one-sided p (normal approximation of the
    bootstrap standard error, in the direction of the estimate) of a per-progenitor vector."""
    from scipy.stats import norm
    est = float(v.mean())
    b = Wb @ v
    lo, hi = np.quantile(b, [0.025, 0.975])
    se = float(b.std(ddof=1))
    p = float(norm.sf(abs(est) / se)) if se > 0 else (0.0 if est != 0 else 0.5)
    return {'value': est, 'ci95': [float(lo), float(hi)], 'half_width': float((hi - lo) / 2), 'se': se, 'p_one_sided': p}


def stage_score(threads, chain, protocol='p1'):
    """The readings from the label files: per condition and row the paired effect on the neutrophil score and on each
    class share (seed mean per progenitor, then mean over progenitors), progenitor bootstrap, null quantiles, the per-row
    summaries and round 2 - round 0."""
    from scipy.stats import binomtest
    limit_threads(threads)
    pre = 'p2:' if protocol == 'p2' else ''
    doses, mains = (P2_DOSES, P2_MAIN) if protocol == 'p2' else (DOSES, MAIN_DOSES)
    cfg = chain_cfg(chain)
    out_chain = None
    S = setup(cfg['space'])
    prec, X, _ = prep()
    n = len(X)
    cl = list(S.cf.CLASSES)
    ib = cl.index('Baso/Mast/Eos')
    conds = p2_conditions() if protocol == 'p2' else conditions()
    rows = ('round2', 'round0')
    seeds = cfg['seeds']
    Wb = boot_matrix(n)
    missing, per = [], {}

    def load(cond, row, seed):
        path = task_path(cond, row, seed)
        if not path.exists():
            return None
        with np.load(path) as z:
            c6 = counts6(z['labels'].astype(np.int64))
            return {'neu': neumo(c6), 'frac': c6 / K, 'shift': z['shift'], 'changed': z['changed']}

    ctrl = {(r, s): load('control', r, s) for r in rows for s in seeds}
    if any(v is None for v in ctrl.values()):
        raise SystemExit('a control is missing')
    for cond, genes, dose in conds:
        if cond == 'control':
            continue
        for r in rows:
            arm = [load(cond, r, s) for s in seeds]
            if any(a is None for a in arm):
                missing.append(f'{cond} {r}')
                continue
            dn = np.mean([a['neu'] - ctrl[(r, s)]['neu'] for a, s in zip(arm, seeds)], 0)
            df = np.mean([a['frac'] - ctrl[(r, s)]['frac'] for a, s in zip(arm, seeds)], 0)
            per[(cond, r)] = {'dn': dn, 'df': df, 'neu_pert': np.mean([a['neu'] for a in arm], 0),
                              'per_seed_neu': [float((a['neu'] - ctrl[(r, s)]['neu']).mean()) for a, s in zip(arm, seeds)],
                              'shift': arm[0]['shift'], 'changed': int(arm[0]['changed'].sum())}
    neu_ctrl = {r: np.mean([ctrl[(r, s)]['neu'] for s in seeds], 0) for r in rows}
    frac_ctrl = {r: np.mean([ctrl[(r, s)]['frac'] for s in seeds], 0) for r in rows}
    out = {'runtime': runtime(), 'plan_sha256': None, 'n_progenitors': n, 'seeds': seeds,
           'classes': cl, 'missing': missing, 'bootstrap': {'n': N_BOOT, 'seed': BOOT_SEED, 'unit': 'progenitor'},
           'control': {r: {'neu_score': summ(neu_ctrl[r], Wb),
                           'class_shares': {c: summ(frac_ctrl[r][:, i], Wb) for i, c in enumerate(cl)}} for r in rows},
           'genes': {}, 'null': {}, 'summary': {}, 'round2_minus_round0': {}}

    def readout(g):
        if g in ENSEMBLE:
            return ENSEMBLE[g][1], ENSEMBLE[g][2]
        return GENES[g][1], GENES[g][2]

    def vec(cond, r, ro):
        e = per[(cond, r)]
        return e['dn'] if ro == 'neu' else e['df'][:, ib]

    # null distributions at the main doses
    nulls = list(prec['null'])
    for d in mains:
        for r in rows:
            for ro in ('neu', 'bme'):
                ok = [h for h in nulls if (f'{pre}null:{h}|{d}', r) in per]
                v = np.array([vec(f'{pre}null:{h}|{d}', r, ro).mean() for h in ok])
                out['null'].setdefault(d, {}).setdefault(r, {})[ro] = {
                    'n': len(ok), 'mean': float(v.mean()) if len(v) else None, 'sd': float(v.std(ddof=1)) if len(v) > 1 else None,
                    'quantiles_5_25_50_75_95': np.quantile(v, [0.05, 0.25, 0.5, 0.75, 0.95]).tolist() if len(v) else None,
                    'share_positive': float((v > 0).mean()) if len(v) else None, 'effects': dict(zip(ok, v.tolist()))}
    # listed genes and the ensemble
    for g in list(GENES) + list(ENSEMBLE):
        ro, dr = readout(g)
        for d in doses:
            cond = f'{pre}{g}|{d}'
            exp = dr * dose_sign(d)
            for r in rows:
                if (cond, r) not in per:
                    continue
                e = per[(cond, r)]
                v = vec(cond, r, ro)
                eff = summ(v, Wb)
                cell = {'readout': ro, 'expected_sign': exp, 'effect': eff,
                        'agree': bool(np.sign(eff['value']) == exp) if eff['value'] != 0 else None,
                        'neu_score_control': summ(neu_ctrl[r], Wb), 'neu_score_perturbed': summ(e['neu_pert'], Wb),
                        'neu_score_effect_per_seed': e['per_seed_neu'],
                        'class_share_effects': {c: summ(e['df'][:, i], Wb) for i, c in enumerate(cl)},
                        'cells_changed': e['changed'], 'relative_shift_median': float(np.median(e['shift']))}
                if d in mains:
                    nv = np.array(list(out['null'][d][r][ro]['effects'].values()))
                    if len(nv):
                        q = float(((nv < eff['value']).sum() + 0.5 * (nv == eff['value']).sum()) / len(nv))
                        cell['null_quantile'] = q
                        cell['null_quantile_signed'] = q if exp > 0 else 1.0 - q
                        cell['null_n'] = int(len(nv))
                out['genes'].setdefault(g, {}).setdefault(d, {})[r] = cell
    # summaries per row and dose: TFs (neutrophil share) and markers
    for d in doses:
        for grp, members in (('TF', TFS), ('marker', MARKERS)):
            for r in rows:
                cells = [out['genes'][g][d][r] for g in members if r in out['genes'].get(g, {}).get(d, {})]
                if len(cells) != len(members):
                    continue
                k = sum(1 for c in cells if c['agree'])
                sv = np.mean([np.sign(c['expected_sign']) * vec(f'{pre}{g}|{d}', r, 'neu') for g, c in zip(members, cells)], 0)
                rowsum = {'k': k, 'n': len(members), 'binomial_p_one_sided': float(binomtest(k, len(members), 0.5,
                                                                                               alternative='greater').pvalue),
                          'mean_signed_effect': summ(sv, Wb), 'genes_agree': [g for g, c in zip(members, cells) if c['agree']]}
                if d in mains:
                    rowsum['mean_signed_null_quantile'] = float(np.mean([c['null_quantile_signed'] for c in cells]))
                out['summary'].setdefault(d, {}).setdefault(grp, {})[r] = rowsum
            if all(r in out['summary'].get(d, {}).get(grp, {}) for r in rows):
                sv2 = np.mean([GENES[g][2] * dose_sign(d) * vec(f'{pre}{g}|{d}', 'round2', 'neu') for g in members], 0)
                sv0 = np.mean([GENES[g][2] * dose_sign(d) * vec(f'{pre}{g}|{d}', 'round0', 'neu') for g in members], 0)
                out['round2_minus_round0'].setdefault(d, {})[grp] = {
                    'mean_signed_effect_difference': summ(sv2 - sv0, Wb),
                    'k_round2': out['summary'][d][grp]['round2']['k'], 'k_round0': out['summary'][d][grp]['round0']['k'],
                    'n': len(members)}
    # per gene round 2 - round 0 (signed by the expected direction)
    for g in list(GENES) + list(ENSEMBLE):
        ro, dr = readout(g)
        for d in doses:
            cond = f'{pre}{g}|{d}'
            if all((cond, r) in per for r in rows):
                exp = dr * dose_sign(d)
                out['round2_minus_round0'].setdefault(d, {}).setdefault('genes', {})[g] = summ(
                    exp * (vec(cond, 'round2', ro) - vec(cond, 'round0', ro)), Wb)
    for d in out['null']:
        for r in out['null'][d]:
            for ro in out['null'][d][r]:
                out['null'][d][r][ro]['effects'] = {h: round(v, 6) for h, v in out['null'][d][r][ro]['effects'].items()}
    out['protocol'] = protocol
    out['chain'] = {'name': cfg.get('name'), 'sha256': cfg['_sha256'], 'bound_by': out_chain, 'label_dirs': cfg.get('label_dirs', {})}
    write_json(ROOT / 'out' / out_name('score.json' if protocol == 'p1' else 'score-p2.json'), out)
    log(f'score: {len(per)} condition-rows, missing {len(missing)}')



def f3(v, plus=True):
    return ('+' if plus and v > 0 else '') + f'{v:.4f}'.replace('-', '−')


def ci(e):
    return f"{f3(e['value'])} [{f3(e['ci95'][0])}, {f3(e['ci95'][1])}]"


def pm(e):
    return f"{e['value']:.4f} (±{e['half_width']:.4f})"


def pstr(p):
    return f'{p:.2g}' if p >= 1e-4 else f'{p:.1e}'


def stage_report(protocol='p1', chain=None):
    """results.md (results-p2.md) from score.json and enccheck.json (score-p2.json and p2check.json); tables only."""
    p2 = protocol == 'p2'
    chain_cfg(chain)
    sc = read_json(ROOT / 'out' / out_name('score-p2.json' if p2 else 'score.json'))
    ec = read_json(ROOT / 'out' / ('p2check.json' if p2 else 'enccheck.json'))
    doses, mains = (P2_DOSES, P2_MAIN) if p2 else (DOSES, MAIN_DOSES)
    L = []
    name = {'round2': 'round 2', 'round0': 'round 0'}
    dname = {'q99': 'raised to q99', 'zero': 'set to zero', 'q90': 'raised to q90', 'q50': 'raised to q50',
             **{f'{w}{x}': ('along +d, ' if w == 'up' else 'along −d, ') + x + ' nearest-neighbour distances' for w in ('up', 'down') for x in ('0.5', '1', '2')}}
    if p2:
        L += ['## Decoded description (protocol 2, listed genes and ens4)', '',
              '| gene | dose | decoded log2 fold change of the target, median (no pseudocount) | decoded CP10k, median (control) | other genes with a decoded change ≥ 2-fold (median / mean) |',
              '|---|---|---|---|---|']
        for key, c in ec['conditions'].items():
            if key.startswith('p2:null:'):
                continue
            g, d = key.replace('p2:', '').split('|')
            if d not in mains:
                continue
            gl = c['genes']
            L.append(f"| {g} | {dname[d]} | " + '; '.join(f"{c['decoded_log2fc_median'][x]:+.2f}" for x in gl) + ' | '
                     + '; '.join(f"{c['decoded_cp10k_median'][x]:.2f} ({c['decoded_cp10k_control_median'][x]:.2f})" for x in gl)
                     + f" | {c['other_genes_2fold']['median']:.0f} / {c['other_genes_2fold']['mean']:.1f} |")
        nl = [c for k, c in ec['conditions'].items() if k.startswith('p2:null:') and k.endswith('|up1')]
        if nl:
            L += ['', f"Random genes (up1, {len(nl)} genes): median over genes of the number of other genes changing ≥ 2-fold "
                  f"(cell median per gene) {np.median([c['other_genes_2fold']['median'] for c in nl]):.0f}; median over genes of "
                  f"the target's decoded log2 fold change {np.median([list(c['decoded_log2fc_median'].values())[0] for c in nl]):+.2f}.", '']
    else:
        L += ['## Encoder check (main doses q99 and zero)', '',
              '| gene | dose | cells changed | embedding shift, median (q10–q90), in units of the median day-2 nearest-neighbour distance | input CP10k, median (control) | decoded CP10k, median (control) | decoded log2 fold change, median | share of cells whose decoded value rises | other genes with a decoded change ≥ 2-fold (median / mean) |',
              '|---|---|---|---|---|---|---|---|---|']
        for key, c in ec['conditions'].items():
            g, d = key.split('|')
            if d not in MAIN_DOSES:
                continue
            rs = c['relative_shift']
            gl = c['genes']
            L.append(f"| {g} | {dname[d]} | {c['cells_changed']} | {rs['median']:.3f} ({rs['q10']:.3f}–{rs['q90']:.3f}) | "
                     + '; '.join(f"{x} {c['input_cp10k_median'][x]:.1f} ({c['input_cp10k_control_median'][x]:.1f})" for x in gl) + ' | '
                     + '; '.join(f"{x} {c['decoded_cp10k_median'][x]:.2f} ({c['decoded_cp10k_control_median'][x]:.2f})" for x in gl) + ' | '
                     + '; '.join(f"{c['decoded_log2fc_median'][x]:+.3f}" for x in gl) + ' | '
                     + '; '.join(f"{c['decoded_up_share'][x]:.2f}" for x in gl) + ' | '
                     + f"{c['other_genes_2fold']['median']:.0f} / {c['other_genes_2fold']['mean']:.1f} |")
        st = ec['stop_rule']
        L += ['', f"Stop rule: {len(st['genes_at_or_above'])} genes with a median embedding shift ≥ {st['threshold']} at the "
              f"main dose q99 ({', '.join(st['genes_at_or_above'])}); stop = {st['stop']}.", '']
    for d in doses:
        if d not in sc['summary']:
            continue
        L += [f'## Summary: {dname[d]}', '', '| model | gene group | agreeing k / n | binomial one-sided p | mean effect signed by the expected direction [95% interval] | one-sided p | mean signed null quantile |',
              '|---|---|---|---|---|---|---|']
        for grp in ('TF', 'marker'):
            for r in ('round2', 'round0'):
                if r not in sc['summary'][d].get(grp, {}):
                    continue
                x = sc['summary'][d][grp][r]
                q = x.get('mean_signed_null_quantile')
                L.append(f"| {name[r]} | {'10 transcription factors' if grp == 'TF' else '7 marker genes'} | {x['k']} / {x['n']} | {pstr(x['binomial_p_one_sided'])} | "
                         f"{ci(x['mean_signed_effect'])} | {pstr(x['mean_signed_effect']['p_one_sided'])} | {'' if q is None else f'{q:.2f}'} |")
        rr = sc['round2_minus_round0'].get(d, {})
        for grp in ('TF', 'marker'):
            if grp in rr:
                x = rr[grp]
                L.append(f"| round 2 − round 0 | {'10 transcription factors' if grp == 'TF' else '7 marker genes'} | {x['k_round2']} − {x['k_round0']} | | "
                         f"{ci(x['mean_signed_effect_difference'])} | {pstr(x['mean_signed_effect_difference']['p_one_sided'])} | |")
        L.append('')
    for d in mains:
        L += [f'## Per gene: {dname[d]}', '',
              '| gene | expected | model | control neutrophil score | perturbed | effect [95% interval] | one-sided p | agrees | null quantile (signed) | neutrophil Δ | monocyte Δ | Baso/Mast/Eos Δ | undifferentiated Δ |',
              '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
        for g in list(GENES) + list(ENSEMBLE):
            for r in ('round2', 'round0'):
                c = sc['genes'].get(g, {}).get(d, {}).get(r)
                if c is None:
                    continue
                ex = ('↑' if c['expected_sign'] > 0 else '↓') + (' (neutrophil score)' if c['readout'] == 'neu' else ' (Baso/Mast/Eos)')
                cs = c['class_share_effects']
                ag = {True: 'yes', False: 'no', None: 'unchanged'}[c['agree']]
                q = c.get('null_quantile_signed')
                L.append(f"| {g} | {ex} | {name[r]} | {pm(c['neu_score_control'])} | {pm(c['neu_score_perturbed'])} | {ci(c['effect'])} | "
                         f"{pstr(c['effect']['p_one_sided'])} | {ag} | {'' if q is None else f'{q:.2f}'} | {f3(cs['Neutrophil']['value'])} | "
                         f"{f3(cs['Monocyte']['value'])} | {f3(cs['Baso/Mast/Eos']['value'])} | {f3(cs['Undifferentiated']['value'])} |")
        L.append('')
        rr = sc['round2_minus_round0'].get(d, {}).get('genes', {})
        if rr:
            L += [f'### round 2 − round 0 (signed by the expected direction), {dname[d]}', '', '| gene | difference [95% interval] | one-sided p |', '|---|---|---|']
            L += [f"| {g} | {ci(e)} | {pstr(e['p_one_sided'])} |" for g, e in rr.items()]
            L.append('')
    L += ['## Dose response (effect, descriptive)', '', '| gene | model | ' + ' | '.join(dname[d] for d in doses) + ' |', '|---|---|' + '---|' * len(doses)]
    for g in list(GENES) + list(ENSEMBLE):
        for r in ('round2', 'round0'):
            cells = [sc['genes'].get(g, {}).get(d, {}).get(r) for d in doses]
            L.append(f"| {g} | {name[r]} | " + ' | '.join('' if c is None else ci(c['effect']) for c in cells) + ' |')
    L += ['', '## Null distribution (192 random genes, main doses, effect on the neutrophil score)', '', '| dose | model | n | mean | SD | 5% / 25% / 50% / 75% / 95% | share positive |', '|---|---|---|---|---|---|---|']
    for d in mains:
        for r in ('round2', 'round0'):
            x = sc['null'][d][r]['neu']
            if x['n']:
                L.append(f"| {dname[d]} | {name[r]} | {x['n']} | {f3(x['mean'])} | {x['sd']:.3f} | "
                         + ' / '.join(f3(v) for v in x['quantiles_5_25_50_75_95']) + f" | {x['share_positive']:.2f} |")
    L += ['', f"Control (smoothed neutrophil score, mean of three seeds): round 2 {pm(sc['control']['round2']['neu_score'])}, round 0 {pm(sc['control']['round0']['neu_score'])}. "
          f"Intervals: {sc['bootstrap']['n']} progenitor resamples, cell sampling only. Missing tasks: {len(sc['missing'])}.", '']
    text = '\n'.join(L)
    p = ROOT / 'out' / out_name('results-p2.md' if p2 else 'results.md')
    guard(p).write_text(text)
    log(f'report written ({len(L)} lines)')


def main():
    ap = argparse.ArgumentParser(description='In silico gene perturbation of the model on LARRY (inference only).')
    ap.add_argument('stage', choices=('probe', 'prep', 'enccheck', 'smoke', 'pack', 'compactcheck', 'run', 'score',
                                      'report', 'p2dirs', 'p2smoke', 'p2check'))
    ap.add_argument('--threads', type=int, default=8, help='CPU threads per process')
    ap.add_argument('--chain', default=None, help='chain JSON (default configs/perturbation_chain_original.json)')
    ap.add_argument('--n-time', type=int, default=None, help='probe: number of sources to time')
    ap.add_argument('--worker', type=int, default=0, help='run: worker index (serves model index mod number of models)')
    ap.add_argument('--only-control', action='store_true', help='run: the control conditions only')
    ap.add_argument('--protocol', default='p1', choices=('p1', 'p2'), help='p1: set a value on the counts; '
                    'p2: move along the decoder gradient')
    a = ap.parse_args()
    if a.stage == 'probe':
        stage_probe(a.threads, a.chain, a.n_time)
    elif a.stage == 'prep':
        stage_prep(a.threads)
    elif a.stage == 'enccheck':
        stage_enccheck(a.threads)
    elif a.stage == 'smoke':
        stage_smoke(a.threads, a.chain)
    elif a.stage == 'pack':
        stage_pack(a.threads, a.chain)
    elif a.stage == 'compactcheck':
        stage_compactcheck(a.threads, a.chain)
    elif a.stage == 'run':
        stage_run(a.threads, a.chain, a.worker, a.only_control, a.protocol)
    elif a.stage == 'p2dirs':
        stage_p2dirs(a.threads)
    elif a.stage == 'p2smoke':
        stage_p2smoke(a.threads)
    elif a.stage == 'p2check':
        stage_p2check(a.threads)
    elif a.stage == 'score':
        stage_score(a.threads, a.chain, a.protocol)
    elif a.stage == 'report':
        stage_report(a.protocol, a.chain)


if __name__ == '__main__':
    main()
