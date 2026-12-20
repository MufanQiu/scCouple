#!/usr/bin/env python3
"""CellTempo applied zero-shot to per-cell fate prediction on LARRY, and its scoring.

CellTempo (Luo et al., bioRxiv 10.64898/2026.02.08.704720 v2; code github.com/EperLuo/CellTempo at e1c3267a, MIT;
weights huggingface.co/datasets/EperLuo/scBaseTraj at 9c90fa91, MIT) runs zero-shot: its public VQ-VAE and backbone and
its released inference code, no training, no lineage information.  The sets, seeds, step grid and scored rows below were
fixed before any CellTempo output was scored.

Route:
  input     LARRY counts = the count-splitting codec's W pack (integer counts on the encoder's gene vocabulary: 16,485
            mouse genes with a one-to-one human ortholog, mygene / homologene) -> CellTempo's 18,791 human genes through
            the vocabulary's human_symbol (exact match; the pinned ortholog table); CellTempo genes without a measured
            ortholog are 0, as the authors' h5ad loader zero-pads missing genes
  tokens    the authors' h5ad loader unchanged (utils.dataset.h5ad_data_vq: VQ encode, quantize, the prompt
            [traj_0 <S> 26 codes <E> traj_1 <S>]) and collate_fn_infer_traj_vq
  generate  the released CellTempo_backbone.generate_debug (KV cache, non-code tokens masked) with top_k=None: every code
            drawn from the model's next-code distribution (mode 'sample', primary); top_k=1 is the authors' default point
            forecast (mode 'greedy', sensitivity)
  decode    the authors' notebook recipe (evaluation_h5ad_data.ipynb cell 19): codebook vectors -> VQ decoder -> softmax x
            L -> NegativeBinomial(mu, exp(theta)).sample_ori(); L = the source cell's total count over its mapped genes
            (the VQ-VAE's training likelihood uses the input's total)
  route E   counts on the 18,791 genes -> the vocabulary slots measured in LARRY (others 0, as in every LARRY cell)
            -> the count-split encoder of the shared space (load_arm and encode_csr of
            experiments/encoder/alternative_objectives.py, on the CPU)
  route N   the authors' landscape mapping (generated counts and the target day's observed training cells in the VQ
            encoder's latent, PCA fitted on the real cells; nearest real cell), whose coordinates in the shared space stand
            in for the generated cell; route N with sampling is the primary row (ROWS)

Work directory $CT_ROOT (default <work>/celltempo); the authors' repository at e1c3267a is read from
<third_party>/CellTempo and the released weights from <third_party>/scBaseTraj (both read only):
  inputs/   CellTempo input matrices per set           gen/<set>-<mode>/  generated codes
  dec/      decoded counts and VQ latents              enc/               coordinates in the shared space
  out/      checks, step choice, exports, scores
Stages ('ct' = CellTempo's Python environment, 'cwm' = the project environment; CPU unless marked GPU):
  genes      ct   the ortholog mapping and its coverage
  inputs     ct   CellTempo input matrices of the source sets (sel, fate, pop) and the real-cell sets (rt4, rt6, real)
  tokens     ct   the authors' h5ad loader on the source sets -> prompts
  smoke      ct   load, tokenize, generate two cells for four sources on the CPU; KV-cache probe; timing
  gen        ct   GPU: generation of one set in one mode
  decode     ct   codes -> NB counts on the vocabulary (CSR) per step, and their VQ latents
  vqlat      ct   VQ latents of the real-cell sets (route N, round trip)
  srclat     ct   VQ latents of the fate sources' own counts (post hoc rows)
  encode     cwm  vocabulary counts -> coordinates in the shared space (check G-enc first)
  steps      cwm  energy distance per step to the target day's training cells -> k* per day and route
  export     cwm  fate64.npz and population clouds at k*
  classify   cwm  the fate pipeline's classifier -> class fractions
  roundtrip  cwm  the route's cost without dynamics (descriptive)
  poolcheck  cwm  check G-poolN: route N's real pool holds no test-split cell, test-clone cell or duplicate partner
  score      cwm  the fate pipeline's scorer with the CellTempo rows and the reference rows (test clones read once)
  score-late cwm  the reference rows that were not complete at the first score
  posthoc    cwm  two descriptive no-movement rows next to CellTempo
  report     cwm  out/results-<system>.md
CT_SYSTEM=C ran the same route on CellTag-multi (day-3 sources, day-21 targets), an analysis the paper does not report.
Its code paths are kept as they ran, but CT_SYSTEM=C stops at the start in this release: its score stage calls the
CellTag-multi chain's population summary, which the chain module of this release does not have.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from experiments.common import paths
from experiments.common.io import now, read_json

WORK = paths.repo()
SYSTEM = os.environ.get('CT_SYSTEM', 'W')                  # W = LARRY (Weinreb et al.), C = CellTag-multi
if SYSTEM == 'C':
    raise SystemExit('CT_SYSTEM=C (CellTempo on CellTag-multi) is not reported in the paper and does not run from this '
                     'release: its score stage calls the CellTag-multi chain\'s population summary, which the chain '
                     'module of this release does not have')
if SYSTEM != 'W':
    raise SystemExit(f'CT_SYSTEM must be W, not {SYSTEM}')
BASE = Path(os.environ.get('CT_ROOT', str(paths.work('celltempo'))))
ROOT = BASE if SYSTEM == 'W' else BASE / 'C'                # the system's inputs, gen, dec, enc, out
FATE = paths.work('fate')                                   # the fate pipeline's work directory, read only

# CellTempo: the authors' repository and their released weights (read only)
CT_SRC = paths.third_party('CellTempo')
CT_COMMIT = 'e1c3267a236ea818e0d36f648f213bb9da36d81f'
HF_REVISION = '9c90fa9116d202eea2a30293a63309888c8f2584'
BACKBONE = paths.third_party('scBaseTraj', 'model_ckpt', 'celltempo_backbone_train_on_scbasetraj', 'checkpoint-10000')
VQ_DIR = paths.third_party('scBaseTraj', 'model_ckpt', 'vqvae_train_on_scbasecount', 'checkpoint-700000', 'vqmodel')
CT_GENES = CT_SRC / 'src' / 'utils' / 'OS_scRNA_gene_index.18791.tsv'
META_INFO = 'mix_meta_info_vq_traj.json'
# the authors' inference settings for an h5ad input (configs/generate_traj_h5ad_file.yaml)
CT_MODEL = {'block_size': 2000, 'n_embd': 1120, 'n_layer': 24, 'n_head': 20, 'dropout': 0.0, 'bias': False,
            'train_mode': 'pretrain', 'cell_pos_num': 21, 'use_flash': False, 'drug_emb_dim': 0}
NUM_CODE = 26
CELL_BLOCK = NUM_CODE + 3                                  # a generated cell: 26 codes, <E>, traj_k, <S>
PROMPT_LEN = 31                                            # [traj_0 <S> 26 codes <E> traj_1 <S>]

# project inputs (read only)
VOCAB = paths.work('foundation_corpus', 'catalog', 'gene_vocab.parquet')
VOCAB_SHA = 'a7fef68d0b07030b110e839a8d6b9861e48f5e2eda9b7f3bf9432fb435819d26'
W_PACK = paths.work('encoder/base_codec', 'data', 'targets', 'W.npz')
W_PACK_SHA = '478a3d44da9a9aef518e0e67c8c16d06dcfe31d0efc3b247a4987f7371db0262'
S2XE_CKPT = paths.work('encoder/shared', 'codec', 'ckpt', 's2xe.pt')   # the shared-space encoder
S2XE_SHA = '48667e6b8a1729ef18711c507812a29b7d86c353ed7624276277f3eb1aa74877'
FULL = FATE / 'W' / 'reps' / 'weinrebs2xe'                 # every LARRY cell in the shared space (W pack order)
VIEW = FATE / 'W' / 'reps' / 'weinrebs2xex'                # the fate pipeline's training view
FATE_ROWS = FATE / 'bl' / 'fate-rows.npz'                  # the 939 test and 342 validation fate sources
C_PACK = paths.work('encoder/base_codec', 'data', 'targets', 'C.npz')  # CellTag-multi counts, export order
C_PACK_SHA = 'f6549fbc9657c342841460a2e22ec6699830fccd432aa5d83f7f1a78a65177e5'
C_REP = FATE / 'C' / 'reps' / 'celltags2xe'                # every CellTag-multi cell in the shared space (export order)
C_SOURCES = FATE / 'C' / 'out' / 'c-sources.npz'           # 1,239 evaluation (test D3), 350 calibration, 5,000 population
PACK, PACK_SHA = (W_PACK, W_PACK_SHA) if SYSTEM == 'W' else (C_PACK, C_PACK_SHA)
REP_DIR = FULL if SYSTEM == 'W' else C_REP

# settings fixed before any CellTempo output was scored
SEL_N, SEL_SEED = 4000, 20261016                           # step choice: non-test day-2 sources
RT_N, RT_SEED = 4000, 20261017                             # round trip: target-day training cells per day
K_GRID = tuple(range(1, 15))                               # steps 1..14 (scBaseTraj trajectories hold at most 15 cells)
GEN_SEED, DEC_SEED = 20261019, 20261018
BATCH = 256
K_FATE = 64
PCA_N = 50
ENDS = (6.0, 4.0) if SYSTEM == 'W' else (21.0,)
T_SOURCE = 2.0 if SYSTEM == 'W' else 3.0
RT_SETS = ('rt4', 'rt6') if SYSTEM == 'W' else ('rt21',)
SETS = ('sel', 'fate', 'pop', 'rt4', 'rt6', 'real') if SYSTEM == 'W' else ('sel', 'fate', 'pop', 'rt21', 'real')
MODES = ('sample', 'greedy')
_M = {}


def log(msg):
    print(f'[{time.strftime("%H:%M:%S", time.gmtime())}Z] {msg}', flush=True)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 24), b''):
            h.update(block)
    return h.hexdigest()


def clean(v):
    if isinstance(v, dict):
        return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, np.ndarray):
        return clean(v.tolist())
    if isinstance(v, Path):
        return str(v)
    return v


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(clean(value), indent=1, ensure_ascii=False) + '\n')
    tmp.replace(path)


def git_head(path):
    try:
        return subprocess.run(['git', '-C', str(path), 'rev-parse', 'HEAD'], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return None


def env():
    import platform
    out = {'python': platform.python_version(), 'host': platform.node(), 'numpy': np.__version__, 'utc': now(),
           'slurm_job': os.environ.get('SLURM_JOB_ID'), 'runtime_head': git_head(WORK)}
    for name in ('torch', 'transformers', 'diffusers', 'scipy', 'pandas', 'sklearn'):
        if name in sys.modules:
            out[name] = getattr(sys.modules[name], '__version__', None)
    if 'torch' in sys.modules:
        import torch
        out['cuda'] = torch.version.cuda
        out['gpu'] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    return out


# ------------------------------------------------------------------------------------------------ data (read only)


def metadata():
    import pandas as pd
    if 'meta' not in _M:
        if SYSTEM == 'W':
            _M['meta'] = pd.read_csv(FULL / 'metadata.tsv', sep='\t')
        else:
            _M['meta'] = pd.read_csv(C_REP / 'metadata.tsv', sep='\t', keep_default_na=False, dtype={'clone': str})
    return _M['meta']


def w_pack():
    """The count-splitting codec's pack of the system (W: every LARRY cell in benchmark order; C: every CellTag-multi
    cell in the second system's export order): CSR integer counts on the encoder vocabulary, and the measured-slot
    mask."""
    import scipy.sparse as sp
    if 'w' not in _M:
        with np.load(PACK) as z:
            K = sp.csr_matrix((z['data'], z['indices'], z['indptr']), shape=tuple(z['shape']))
            mask = z['mask'].astype(bool)
        _M['w'] = (K, mask)
    return _M['w']


def source_sets():
    """Metadata rows of every set (no lineage information: rows, times and splits only)."""
    if SYSTEM == 'C':
        return c_source_sets()
    meta = metadata()
    t = meta['time'].astype(float).to_numpy()
    split = meta['split'].astype(str).to_numpy()
    kept = np.load(VIEW / 'kept_rows.npy')
    out = {}
    pool2 = kept[(split[kept] == 'train') & np.isclose(t[kept], 2.0)]
    rng = np.random.default_rng(SEL_SEED)
    out['sel'] = np.sort(rng.choice(pool2, SEL_N, replace=False))
    with np.load(FATE_ROWS) as z:
        out['fate'] = np.concatenate([z['test_rows'], z['val_rows']]).astype(np.int64)
        n_test = int(len(z['test_rows']))
    out['pop'] = np.where(np.isclose(t, 2.0) & (split == 'test'))[0]
    rng = np.random.default_rng(RT_SEED)
    for T in (4.0, 6.0):
        pool = kept[(split[kept] == 'train') & np.isclose(t[kept], T)]
        out[f'rt{int(T)}'] = np.sort(rng.choice(pool, RT_N, replace=False))
    out['real'] = np.sort(kept[split[kept] == 'train'])          # route N's pool: every training cell of the view
    return out, n_test


def c_source_sets():
    """CellTag-multi: sel = 4,000 day-3 training-split cells (default_rng(SEL_SEED)), fate = the fate pipeline's 1,239
    evaluation sources then its 350 calibration sources, pop = its 5,000 population sources, rt21 = 4,000 day-21
    training-split cells (default_rng(RT_SEED)), real = every training-split cell (the C chain's training pool)."""
    meta = metadata()
    t = meta['time'].astype(float).to_numpy()
    split = meta['split'].astype(str).to_numpy()
    out = {}
    pool3 = np.where((split == 'train') & np.isclose(t, 3.0))[0]
    out['sel'] = np.sort(np.random.default_rng(SEL_SEED).choice(pool3, SEL_N, replace=False))
    with np.load(C_SOURCES) as z:
        out['fate'] = np.concatenate([z['eval_rows'], z['cal_rows']]).astype(np.int64)
        n_test = int(len(z['eval_rows']))
        out['pop'] = z['pop_rows'].astype(np.int64)
    pool21 = np.where((split == 'train') & np.isclose(t, 21.0))[0]
    out['rt21'] = np.sort(np.random.default_rng(RT_SEED).choice(pool21, RT_N, replace=False))
    out['real'] = np.where(split == 'train')[0]
    return out, n_test


def gene_map():
    """CellTempo index of every vocabulary slot (-1: no CellTempo gene), from genes.npz."""
    with np.load(ROOT / 'out' / 'genes.npz') as z:
        return z['ct_of_vocab'].astype(np.int64), z['use'].astype(bool)


# ------------------------------------------------------------------------------------------------ genes


def stage_genes():
    """The pinned ortholog mapping: the encoder vocabulary (one-to-one mouse-human orthologs, human_symbol) ->
    CellTempo's 18,791 reference genes by exact symbol; the slots that carry LARRY counts are the measured ones (pack
    mask).  Coverage in genes and in counts; the authors' own route (upper-cased mouse symbols, h5ad_data_vq) on the same
    measured genes for comparison."""
    import pandas as pd
    if sha(VOCAB) != VOCAB_SHA:
        raise SystemExit('the gene vocabulary changed')
    vocab = pd.read_parquet(VOCAB)
    ref = pd.read_csv(CT_GENES, sep='\t')['gene_name'].astype(str).to_numpy()
    if len(ref) != 18791 or len(set(ref)) != len(ref):
        raise SystemExit('unexpected CellTempo gene index')
    idx = {g: i for i, g in enumerate(ref)}
    hs = vocab['human_symbol'].astype(str).to_numpy()
    ct_of_vocab = np.array([idx.get(h, -1) for h in hs], dtype=np.int64)
    upper = {g.upper(): i for i, g in enumerate(ref)}
    ct_ci = np.array([upper.get(h.upper(), -1) for h in hs], dtype=np.int64)
    if sha(PACK) != PACK_SHA:
        raise SystemExit(f'{PACK} changed')
    K, mask = w_pack()
    use = mask & (ct_of_vocab >= 0)
    tot = np.asarray(K.sum(1)).ravel()
    tot_use = np.asarray(K[:, np.where(use)[0]].sum(1)).ravel()
    ms = vocab['mouse_symbol'].astype(str).to_numpy()
    authors = np.array([idx.get(s.upper(), -1) for s in ms], dtype=np.int64)    # h5ad_data_vq: var_names.str.upper()
    am = mask & (authors >= 0)
    rec = {
        'utc': now(), 'environment': env(), 'system': SYSTEM,
        'inputs': {'vocabulary': str(VOCAB), 'vocabulary_sha256': VOCAB_SHA, 'celltempo_genes': str(CT_GENES),
                   'celltempo_genes_sha256': sha(CT_GENES), 'pack': str(PACK), 'pack_sha256': PACK_SHA},
        'table': ('the encoder gene vocabulary gene_vocab.parquet: 16,485 mouse genes with a one-to-one human ortholog '
                  '(orthology_type one2one, source mygene_homologene; mouse and human Ensembl ids)'),
        'celltempo_genes': int(len(ref)),
        'celltempo_genes_with_vocab_ortholog': int((ct_of_vocab >= 0).sum()),
        'celltempo_genes_with_vocab_ortholog_case_insensitive': int((ct_ci >= 0).sum()),
        'vocabulary_slots_measured_in_weinreb': int(mask.sum()),
        'celltempo_genes_receiving_weinreb_counts': int(use.sum()),
        'share_of_celltempo_genes_receiving_counts': float(use.sum() / len(ref)),
        'share_of_measured_slots_mapped': float(use.sum() / mask.sum()),
        'weinreb_count_share_mapped': {'total': float(tot_use.sum() / tot.sum()),
                                       'per_cell_median': float(np.median(tot_use / np.maximum(tot, 1))),
                                       'per_cell_q01': float(np.quantile(tot_use / np.maximum(tot, 1), 0.01))},
        'weinreb_total_counts_per_cell': {'median': float(np.median(tot)), 'q01': float(np.quantile(tot, 0.01)),
                                          'q99': float(np.quantile(tot, 0.99))},
        'mapped_counts_per_cell': {'median': float(np.median(tot_use)), 'q01': float(np.quantile(tot_use, 0.01))},
        'authors_route_on_measured_genes': {
            'rule': 'upper-cased mouse symbol matched to the CellTempo gene names (utils.dataset.h5ad_data_vq)',
            'celltempo_genes_receiving_counts': int(am.sum()),
            'same_gene_as_pinned_table': int((am & use & (authors == ct_of_vocab)).sum()),
            'only_authors_route': int((am & ~use).sum()), 'only_pinned_table': int((use & ~am).sum()),
            'different_gene': int((am & use & (authors != ct_of_vocab)).sum())},
        'vocabulary_slots_without_celltempo_gene': int((ct_of_vocab < 0).sum()),
        'measured_slots_without_celltempo_gene': int((mask & (ct_of_vocab < 0)).sum()),
    }
    (ROOT / 'out').mkdir(parents=True, exist_ok=True)
    np.savez(ROOT / 'out' / 'genes.npz', ct_of_vocab=ct_of_vocab, use=use, mask=mask, authors=authors)
    rec['genes_npz_sha256'] = sha(ROOT / 'out' / 'genes.npz')
    write_json(ROOT / 'out' / 'genes.json', rec)
    log(f'genes: {rec["celltempo_genes_with_vocab_ortholog"]} CellTempo genes with an ortholog, '
        f'{rec["celltempo_genes_receiving_weinreb_counts"]} receive Weinreb counts; count share '
        f'{rec["weinreb_count_share_mapped"]}')


# ------------------------------------------------------------------------------------------------ inputs


def to_celltempo(K_rows, ct_of_vocab, use):
    """Vocabulary CSR rows -> CellTempo CSR (18,791 columns): the slots in `use` moved to their CellTempo index."""
    import scipy.sparse as sp
    cols = np.where(use)[0]
    sub = K_rows[:, cols].tocoo()
    out = sp.csr_matrix((sub.data.astype(np.float32), (sub.row, ct_of_vocab[cols][sub.col])),
                        shape=(K_rows.shape[0], 18791))
    out.sum_duplicates()
    out.sort_indices()
    return out


def save_csr(path, X, **extra):
    np.savez(path, data=X.data, indices=X.indices, indptr=X.indptr, shape=np.array(X.shape), **extra)


def load_csr(path):
    import scipy.sparse as sp
    with np.load(path) as z:
        X = sp.csr_matrix((z['data'], z['indices'], z['indptr']), shape=tuple(z['shape']))
        extra = {k: z[k] for k in z.files if k not in ('data', 'indices', 'indptr', 'shape')}
    return X, extra


def stage_inputs():
    """CellTempo inputs (raw counts on the 18,791 genes) of every set; each set's rows and library sizes L (total over
    the mapped genes)."""
    ct_of_vocab, use = gene_map()
    K, _ = w_pack()
    sets, n_test = source_sets()
    d = ROOT / 'inputs'
    d.mkdir(parents=True, exist_ok=True)
    rec = {'utc': now(), 'environment': env(), 'sets': {}, 'n_test_fate_sources': n_test}
    for name, rows in sets.items():
        X = to_celltempo(K[rows], ct_of_vocab, use)
        L = np.asarray(X.sum(1)).ravel().astype(np.float64)
        if (L <= 0).any():
            raise SystemExit(f'{name}: a cell without mapped counts')
        save_csr(d / f'{name}.npz', X, rows=rows, L=L)
        rec['sets'][name] = {'n': int(len(rows)), 'sha256': sha(d / f'{name}.npz'), 'L_median': float(np.median(L)),
                             'rows_sha256': hashlib.sha256(np.ascontiguousarray(rows).tobytes()).hexdigest()}
        log(f'input {name}: {len(rows)} cells, median L {np.median(L):.0f}')
    write_json(d / 'inputs.json', rec)


# ------------------------------------------------------------------------------------------------ CellTempo (authors' code)


def ct():
    """The authors' modules at the pinned commit (their src/ on sys.path, as their scripts run from src/)."""
    if 'ct' in _M:
        return _M['ct']
    if git_head(CT_SRC) != CT_COMMIT:
        raise SystemExit(f'{CT_SRC} is not at {CT_COMMIT}')
    if subprocess.run(['git', '-C', str(CT_SRC), 'status', '--porcelain'], capture_output=True, text=True).stdout.strip():
        raise SystemExit(f'{CT_SRC} has local changes')
    src = str(CT_SRC / 'src')
    if src not in sys.path:
        sys.path.insert(0, src)
    from model.CellTempo_backbone import CellTempoConfig, CellTempo_backbone
    from model.CellTempo_VQVAE.model import VQModel
    from utils.dataset import collate_fn_infer_traj_vq, h5ad_data_vq
    from utils.distribution import NegativeBinomial
    from utils.tokenizer import mixMulanTokenizer
    for name in ('utils.tokenizer', 'utils.dataset', 'model.CellTempo_backbone'):
        if not Path(sys.modules[name].__file__).resolve().is_relative_to(CT_SRC.resolve()):
            raise SystemExit(f'{name} was not loaded from {CT_SRC}')
    meta = read_json(CT_SRC / 'data' / META_INFO)
    chars = meta['token_set']
    _M['ct'] = {'CellTempoConfig': CellTempoConfig, 'CellTempo_backbone': CellTempo_backbone, 'VQModel': VQModel,
                'collate': collate_fn_infer_traj_vq, 'h5ad_data_vq': h5ad_data_vq, 'NB': NegativeBinomial,
                'tokenizer': mixMulanTokenizer(chars), 'chars': chars,
                # infer_on_device: every token whose string does not start with a digit is masked during generation
                'ignore': [i for i, c in enumerate(chars) if c[0] not in [str(d) for d in range(10)]],
                'code_of_id': np.array([int(c) if c.isdigit() else -1 for c in chars], dtype=np.int64)}
    return _M['ct']


def load_vq(device='cpu'):
    """The VQ-VAE as the authors' loaders build it (VQModel.from_pretrained(..., cvq_distance='cos',
    cvq_anchor='probrandom'); from_pretrained returns it in eval mode, so the quantiser never updates its codebook)."""
    m = ct()
    vq = m['VQModel'].from_pretrained(str(VQ_DIR), cvq_distance='cos', cvq_anchor='probrandom')
    vq.eval()
    if vq.training or vq.quantize.training:
        raise SystemExit('VQ model not in eval mode')
    return vq.to(device)


def load_backbone(device='cpu'):
    """generate_traj.py's model construction (get_model_config_from_yaml with the h5ad inference config, then
    CellTempo_backbone.from_pretrained(ckpt_path, config=...)), eval mode."""
    m = ct()
    cfg = m['CellTempoConfig'](vocab_size=len(m['chars']), vq_vae_path=str(VQ_DIR), data_folders=[str(CT_SRC / 'data')],
                               meta_info_name=META_INFO, **CT_MODEL)
    model = m['CellTempo_backbone'].from_pretrained(str(BACKBONE), config=cfg)
    model.eval()
    return model.to(device)


def stage_tokens():
    """The authors' h5ad loader on every source set: h5ad_data_vq.__getitem__ (VQ encode and quantize one cell on the
    CPU, then concat_and_trunc_cell) with the set's CellTempo input as its global_dataset; tokens and cell positions of
    the 31-token prompt per source -> inputs/<set>-tokens.npz."""
    import torch
    m = ct()
    torch.set_num_threads(int(os.environ.get('CT_THREADS', '8')))
    vq = load_vq('cpu')
    rec = {'utc': now(), 'environment': env(), 'sets': {}}
    for name in ('sel', 'fate', 'pop'):
        X, extra = load_csr(ROOT / 'inputs' / f'{name}.npz')
        ds = m['h5ad_data_vq'].__new__(m['h5ad_data_vq'])
        ds.tokenizer, ds.vq_model, ds.crop_train_length = m['tokenizer'], vq, CT_MODEL['block_size']
        toks, pos = [], []
        with torch.no_grad():
            for a in range(0, X.shape[0], 1024):
                ds.global_dataset = X[a:a + 1024].toarray().astype(np.float32)
                for i in range(ds.global_dataset.shape[0]):
                    item = ds[i]
                    if len(item['tokens']) != PROMPT_LEN or item['c2_start'] != CELL_BLOCK:
                        raise SystemExit(f'{name}: unexpected prompt {len(item["tokens"])} / {item["c2_start"]}')
                    toks.append(item['tokens'])
                    pos.append(item['cell_pos'])
        toks, pos = np.asarray(toks, dtype=np.int64), np.asarray(pos, dtype=np.int64)
        codes = m['code_of_id'][toks[:, 2:2 + NUM_CODE]]
        if (codes < 0).any():
            raise SystemExit(f'{name}: a non-code token among the prompt codes')
        np.savez(ROOT / 'inputs' / f'{name}-tokens.npz', tokens=toks, cell_pos=pos, rows=extra['rows'])
        rec['sets'][name] = {'n': int(len(toks)), 'sha256': sha(ROOT / 'inputs' / f'{name}-tokens.npz'),
                             'distinct_code_sequences': int(len({tuple(c) for c in codes})),
                             'codes_used': int(len(np.unique(codes)))}
        log(f'tokens {name}: {rec["sets"][name]}')
    write_json(ROOT / 'inputs' / 'tokens.json', rec)


def generate(model, input_ids, cell_pos, attention_mask, n_cells, top_k):
    """The released generation (CellTempo_backbone.generate_debug as infer_on_device calls it, except top_k): returns
    the codes [B, n_cells, 26] of the generated cells and their certainty exp(-mean token entropy) [B, n_cells]."""
    m = ct()
    import torch
    ids, certainty, _ = model.generate_debug(input_ids=input_ids, ignore_Idx=m['ignore'], cell_pos=cell_pos,
                                              max_new_tokens=NUM_CODE * n_cells, top_k=top_k, use_cache=True,
                                              debug=False, attention_mask=attention_mask, drug_emb=None)
    gen = ids[:, PROMPT_LEN:].cpu().numpy()
    if gen.shape[1] != CELL_BLOCK * n_cells:
        raise SystemExit(f'unexpected generated length {gen.shape[1]}')
    blocks = gen.reshape(gen.shape[0], n_cells, CELL_BLOCK)
    codes = m['code_of_id'][blocks[:, :, :NUM_CODE]]
    if (codes < 0).any():
        raise SystemExit('a non-code token among the generated codes')
    return codes.astype(np.int16), certainty.float().cpu().numpy().astype(np.float32)


def batch_inputs(tokens, cell_pos, device):
    """collate_fn_infer_traj_vq on prompts of one length (no padding: attention mask all ones)."""
    import torch
    m = ct()
    items = [{'tokens': t.tolist(), 'cell_pos': p.tolist(), 'c1_len': CELL_BLOCK, 'c2_start': CELL_BLOCK, 'idx': i}
             for i, (t, p) in enumerate(zip(tokens, cell_pos))]
    b = m['collate'](items)
    if int(b['pad_lens'].max()) != 0:
        raise SystemExit('unexpected padding')
    return b['input_ids'].to(device), b['cell_pos'].to(device), b['attention_mask'].to(device)


def manual_generate(model, input_ids, cell_pos, attention_mask, n_cells, top_k, fullctx):
    """generate_debug's loop written out, for the smoke gates only.  fullctx=False is the released loop (with the KV
    cache only the last appended token is fed, so each generated cell's 26th code and the <E> / traj_k tokens never reach
    the cache); fullctx=True feeds them one by one, in the training format (traj index = the next cell's index in the
    trajectory, position 1), before <S>.  Returns the codes and the masked logits of the first code of every cell after
    the first."""
    import torch
    import torch.nn.functional as F
    m = ct()
    B = input_ids.size(0)
    ids, pos, mask = input_ids, cell_pos, attention_mask
    feed_ids, feed_pos, past = ids, pos, None
    codes, first_logits = [], []

    def fwd(t_ids, t_pos):
        out = model(input_ids=t_ids, cell_pos=t_pos, past_key_values=past, attention_mask=mask, use_cache=True,
                    return_dict=True)
        return out.logits[:, -1, :].clone(), out.past_key_values

    for cell in range(n_cells):
        row = []
        for t in range(NUM_CODE):
            logits, past = fwd(feed_ids, feed_pos)
            logits[:, m['ignore']] = float('-inf')
            if t == 0 and cell > 0:
                first_logits.append(logits.clone())
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float('-inf')
            nxt = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
            ids = torch.cat([ids, nxt], dim=1)
            mask = torch.cat([mask, torch.ones((B, 1), dtype=mask.dtype, device=mask.device)], dim=1)
            p_new = torch.full((B, 1), pos.max(), dtype=pos.dtype, device=pos.device)
            pos = torch.cat([pos, p_new], dim=1)
            feed_ids, feed_pos = nxt, p_new
            row.append(nxt)
        codes.append(torch.cat(row, dim=1))
        pmax = int(pos.max().item())
        if not fullctx:
            inter = torch.tensor(m['tokenizer'].encode(['<E>', f'traj_{pmax}', '<S>']), device=ids.device).repeat(B, 1)
            ipos = torch.tensor([pmax, 1, pmax + 1], device=ids.device).repeat(B, 1)
            ids, pos = torch.cat([ids, inter], dim=1), torch.cat([pos, ipos], dim=1)
            feed_ids, feed_pos = ids[:, -1:], pos[:, -1:]
        else:
            logits, past = fwd(feed_ids, feed_pos)                       # the 26th code
            for tok, tp in (('<E>', pmax), (f'traj_{cell + 2}', 1)):
                t_ids = torch.tensor(m['tokenizer'].encode([tok]), device=ids.device).repeat(B, 1)
                t_pos = torch.full((B, 1), tp, dtype=pos.dtype, device=pos.device)
                ids, pos = torch.cat([ids, t_ids], dim=1), torch.cat([pos, t_pos], dim=1)
                mask = torch.cat([mask, torch.ones((B, 1), dtype=mask.dtype, device=mask.device)], dim=1)
                logits, past = fwd(t_ids, t_pos)
            t_ids = torch.tensor(m['tokenizer'].encode(['<S>']), device=ids.device).repeat(B, 1)
            t_pos = torch.full((B, 1), pmax + 1, dtype=pos.dtype, device=pos.device)
            ids, pos = torch.cat([ids, t_ids], dim=1), torch.cat([pos, t_pos], dim=1)
            mask = torch.cat([mask, torch.ones((B, 1), dtype=mask.dtype, device=mask.device)], dim=1)
            feed_ids, feed_pos = t_ids, t_pos
    code_arr = m['code_of_id'][torch.stack(codes, 1).cpu().numpy()]
    return code_arr, first_logits, (ids, pos, mask)


def tv(la, lb):
    import torch
    pa, pb = torch.softmax(la, -1), torch.softmax(lb, -1)
    return (0.5 * (pa - pb).abs().sum(-1)).cpu().numpy(), (pa.argmax(-1) == pb.argmax(-1)).cpu().numpy()


def stage_smoke(n_src=4, n_cells=3):
    """CPU: load both models; VQ weights inside the backbone against the separate VQ checkpoint; the released
    generate_debug against manual_generate (same seed -> same codes: check G-loop); KV-cache probe (released against
    full-context first-code distributions, and full context with the cache against a full forward without it); decode
    and NB sampling of the generated cells; timing."""
    import torch
    m = ct()
    torch.set_num_threads(int(os.environ.get('CT_THREADS', '8')))
    t0 = time.time()
    vq = load_vq('cpu')
    model = load_backbone('cpu')
    rec = {'utc': now(), 'environment': env(), 'load_seconds': time.time() - t0,
           'n_parameters_backbone_without_vq': int(sum(p.numel() for n, p in model.named_parameters()
                                                       if not n.startswith('vq_model.'))),
           'hf_config': read_json(BACKBONE / 'config.json')}
    sd_b = {k[len('vq_model.'):]: v for k, v in model.state_dict().items() if k.startswith('vq_model.')}
    sd_v = vq.state_dict()
    rec['vq_inside_backbone'] = {'keys_equal': sorted(sd_b) == sorted(sd_v),
                                 'max_abs': max(float((sd_b[k].float() - sd_v[k].float()).abs().max()) for k in sd_v)
                                 if sorted(sd_b) == sorted(sd_v) else None}
    z = np.load(ROOT / 'inputs' / 'sel-tokens.npz')
    tok, pos = z['tokens'][:n_src], z['cell_pos'][:n_src]
    ids, cpos, mask = batch_inputs(tok, pos, 'cpu')
    with torch.no_grad():
        torch.manual_seed(1)
        t1 = time.time()
        c_rel, cert = generate(model, ids, cpos, mask, n_cells, None)
        rec['generate_seconds'] = {'cells': n_cells, 'sources': n_src, 'seconds': time.time() - t1}
        torch.manual_seed(1)
        c_man, l_rel, _ = manual_generate(model, ids, cpos, mask, n_cells, None, False)
        rec['G_loop_codes_equal'] = bool(np.array_equal(c_rel, c_man))
        torch.manual_seed(2)
        c_full, l_full, (ids_f, pos_f, mask_f) = manual_generate(model, ids, cpos, mask, n_cells, None, True)
        # the same full-context prefixes through the released loop's cache (teacher forcing of c_full): first-code
        # logits with 25 codes and <S> only
        probe = []
        for j in range(1, n_cells):
            prefix_len = PROMPT_LEN + CELL_BLOCK * j               # up to and including <S> of cell j + 1
            full = model(input_ids=ids_f[:, :prefix_len], cell_pos=pos_f[:, :prefix_len],
                         attention_mask=mask_f[:, :prefix_len], use_cache=False, return_dict=True).logits[:, -1, :]
            full[:, m['ignore']] = float('-inf')
            keep = torch.ones(prefix_len, dtype=torch.bool)
            for jj in range(1, j + 1):                             # the released cache: drop c26, <E>, traj of each cell
                b0 = PROMPT_LEN + CELL_BLOCK * (jj - 1)
                keep[b0 + NUM_CODE - 1:b0 + NUM_CODE + 2] = False
            rel = model(input_ids=ids_f[:, :prefix_len][:, keep], cell_pos=pos_f[:, :prefix_len][:, keep],
                        attention_mask=mask_f[:, :prefix_len][:, keep], use_cache=False, return_dict=True).logits[:, -1, :]
            rel[:, m['ignore']] = float('-inf')
            d, agree = tv(full, rel)
            probe.append({'cell': j + 1, 'tv_first_code': d.tolist(), 'top1_agree': agree.tolist(),
                          'full_context_cache_vs_no_cache_max_abs_logit': float(
                              (torch.nan_to_num(l_full[j - 1], neginf=0) - torch.nan_to_num(full, neginf=0)).abs().max())})
        rec['kv_probe'] = probe
        # decode (notebook recipe) and NB sampling of the generated cells
        codes = torch.as_tensor(c_rel[:, -1, :].astype(np.int64))
        quant = vq.quantize.embedding.weight[codes].reshape(codes.shape[0], -1)
        expr = vq.decoder(quant)
        X, extra = load_csr(ROOT / 'inputs' / 'sel.npz')
        L = torch.as_tensor(extra['L'][:n_src], dtype=torch.float32)
        mu = torch.softmax(expr, -1) * L[:, None]
        counts = m['NB'](mu=mu, theta=torch.exp(vq.theta)).sample_ori()
        rec['decode'] = {'finite': bool(torch.isfinite(counts).all()), 'L': L.tolist(),
                         'sampled_totals': counts.sum(1).tolist(), 'nonzero_genes': (counts > 0).sum(1).tolist(),
                         'input_nonzero_genes': np.diff(X[:n_src].indptr).tolist()}
        rec['certainty_released'] = cert.tolist()
        rec['codes_released_first_cell'] = c_rel[:, 0, :].tolist()
    write_json(ROOT / 'out' / f'smoke-{n_src}x{n_cells}.json', rec)
    log(f'smoke: G-loop {rec["G_loop_codes_equal"]}; vq inside backbone {rec["vq_inside_backbone"]}; '
        f'probe {[(p["cell"], np.round(np.mean(p["tv_first_code"]), 3)) for p in probe]}')


# ------------------------------------------------------------------------------------------------ generation (GPU)


def gen_dir(set_name, mode):
    return ROOT / 'gen' / f'{set_name}-{mode}'


def stage_gen(set_name, mode, n_cells, samples, batch=BATCH):
    """GPU: the released generation for every source of a set, `samples` draws per source (consecutive rows), batches
    of `batch` with seed GEN_SEED + 1,000,003 * code(set, mode) + batch index; resumable (part files per 16 batches),
    so a requeued job continues with the same draws.  -> gen/<set>-<mode>/codes.npz (codes [N, n_cells, 26] int16,
    certainty [N, n_cells], src [N] = row of the set's token file)."""
    import torch
    if mode not in MODES:
        raise SystemExit(f'unknown mode {mode}')
    d = gen_dir(set_name, mode)
    if (d / 'codes.npz').exists():
        log(f'{d} done')
        return
    d.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    z = np.load(ROOT / 'inputs' / f'{set_name}-tokens.npz')
    src = np.repeat(np.arange(len(z['tokens'])), samples)
    n_batch = (len(src) + batch - 1) // batch
    code = SETS.index(set_name) * 10 + MODES.index(mode)
    top_k = None if mode == 'sample' else 1
    t0 = time.time()
    model = load_backbone(device)
    rec = {'utc': now(), 'environment': env(), 'set': set_name, 'mode': mode, 'top_k': top_k, 'n_cells': n_cells,
           'samples_per_source': samples, 'batch': batch, 'n_batches': n_batch, 'n_trajectories': int(len(src)),
           'seed_rule': f'torch.manual_seed({GEN_SEED} + 1000003 * {code} + batch index)',
           'tokens_sha256': sha(ROOT / 'inputs' / f'{set_name}-tokens.npz'), 'load_seconds': time.time() - t0,
           'attempt': int(os.environ.get('SLURM_RESTART_COUNT', '0'))}
    PART = 16
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'
    old_parts = sorted(d.glob('part-*.npz'))
    if old_parts and any(str(np.load(q)['gpu']) != gpu for q in old_parts):   # a run stays on one GPU type
        trash = d / 'trash' / f'attempt-{rec["attempt"]}-{int(time.time())}'
        trash.mkdir(parents=True)
        for q in old_parts:
            q.rename(trash / q.name)
        rec['moved_parts_of_another_gpu_type'] = str(trash)
        log(f'{set_name}-{mode}: parts from another GPU type moved to {trash}')
    rec['gpu'] = gpu
    t1 = time.time()
    with torch.no_grad():
        for p0 in range(0, n_batch, PART):
            part = d / f'part-{p0 // PART:05d}.npz'
            if part.exists():
                continue
            cs, ce = [], []
            for b in range(p0, min(p0 + PART, n_batch)):
                sel = src[b * batch:(b + 1) * batch]
                ids, cpos, mask = batch_inputs(z['tokens'][sel], z['cell_pos'][sel], device)
                torch.manual_seed(GEN_SEED + 1000003 * code + b)
                c, e = generate(model, ids, cpos, mask, n_cells, top_k)
                cs.append(c)
                ce.append(e)
            np.savez(part, codes=np.concatenate(cs), certainty=np.concatenate(ce), gpu=np.array(gpu))
            log(f'{set_name}-{mode}: batches {p0}-{min(p0 + PART, n_batch) - 1} of {n_batch} '
                f'({time.time() - t1:.0f}s)')
    parts = sorted(d.glob('part-*.npz'))
    codes = np.concatenate([np.load(p)['codes'] for p in parts])
    cert = np.concatenate([np.load(p)['certainty'] for p in parts])
    if codes.shape != (len(src), n_cells, NUM_CODE):
        raise SystemExit(f'unexpected codes {codes.shape}')
    np.savez(d / 'codes.npz', codes=codes, certainty=cert, src=src)
    rec.update(generate_seconds=time.time() - t1, codes_sha256=sha(d / 'codes.npz'),
               gpu_seconds_per_trajectory=(time.time() - t1) / len(src))
    write_json(d / 'gen.json', rec)
    for p in parts:
        p.unlink()
    log(f'{set_name}-{mode}: {len(src)} trajectories x {n_cells} cells in {time.time() - t1:.0f}s')


# ------------------------------------------------------------------------------------------------ decoding (CPU)


def decode_counts(vq, codes, L, seed, nb, chunk=4096):
    """The notebook recipe on code arrays [N, 26]: codebook vectors -> decoder -> softmax x L -> NB sample (torch seeded
    per chunk).  Yields (start, counts [n, 18,791] float32 tensor)."""
    import torch
    for a in range(0, len(codes), chunk):
        c = torch.as_tensor(codes[a:a + chunk].astype(np.int64))
        quant = vq.quantize.embedding.weight[c].reshape(c.shape[0], -1)
        mu = torch.softmax(vq.decoder(quant), dim=-1) * torch.as_tensor(L[a:a + chunk], dtype=torch.float32)[:, None]
        torch.manual_seed(seed + a // chunk)
        yield a, nb(mu=mu, theta=torch.exp(vq.theta)).sample_ori()


def to_vocab(counts, ct_of_vocab, use):
    """CellTempo counts [n, 18,791] -> CSR on the vocabulary: the slots in `use` (measured in Weinreb and mapped) take
    their CellTempo gene's count, every other slot 0."""
    import scipy.sparse as sp
    cols = np.where(use)[0]
    x = counts[:, ct_of_vocab[cols]]
    S = sp.csr_matrix(x)
    out = sp.csr_matrix((S.data, cols[S.indices], S.indptr), shape=(x.shape[0], len(ct_of_vocab)))
    out.sort_indices()
    return out


def stage_decode(set_name, mode, steps, latents=False, repeat=1):
    """Codes of the given steps -> NB counts (decode_counts, L = the source's total over its mapped genes) -> vocabulary
    CSR per step (dec/<set>-<mode>-k<k>.npz); with latents, also the VQ encoder latents [n, 624] of the sampled counts on
    the genes that real Weinreb cells carry (route N; dec/<set>-<mode>-k<k>-vq.npy).  repeat > 1 (greedy mode: one
    trajectory per source) decodes every trajectory `repeat` times, so the NB draws are the only variation."""
    import scipy.sparse as sp
    import torch
    m = ct()
    torch.set_num_threads(int(os.environ.get('CT_THREADS', '8')))
    ct_of_vocab, use = gene_map()
    vq = load_vq('cpu')
    g = dict(np.load(gen_dir(set_name, mode) / 'codes.npz'))
    if repeat > 1:
        g['codes'], g['src'] = np.repeat(g['codes'], repeat, axis=0), np.repeat(g['src'], repeat)
    _, extra = load_csr(ROOT / 'inputs' / f'{set_name}.npz')
    L = extra['L'][g['src']]
    out = ROOT / 'dec'
    out.mkdir(parents=True, exist_ok=True)
    code = SETS.index(set_name) * 10 + MODES.index(mode)
    keep_ct = np.zeros(18791, dtype=bool)                    # CellTempo genes that carry Weinreb counts in real cells
    keep_ct[ct_of_vocab[use]] = True
    keep_ct = torch.as_tensor(keep_ct)
    for k in steps:
        target = out / f'{set_name}-{mode}-k{k}.npz'
        if target.exists():
            continue
        mats, lats = [], []
        with torch.no_grad():
            for a, counts in decode_counts(vq, g['codes'][:, k - 1, :], L, DEC_SEED + 100003 * code + 1009 * k,
                                           m['NB']):
                mats.append(to_vocab(counts.numpy(), ct_of_vocab, use))
                if latents:                                   # real Weinreb cells are 0 on the other genes
                    lats.append(vq.encode(counts * keep_ct[None, :]).latents.reshape(counts.shape[0], -1)
                                .numpy().astype(np.float32))
        X = sp.vstack(mats).tocsr()
        save_csr(target, X, src=g['src'])
        if latents:
            np.save(out / f'{set_name}-{mode}-k{k}-vq.npy', np.concatenate(lats))
        log(f'decoded {set_name}-{mode} step {k}: {X.shape[0]} cells, median total {np.median(np.asarray(X.sum(1))):.0f}')


def stage_vqlat():
    """VQ encoder latents [n, 624] of the real-cell sets (their CellTempo inputs, as the authors embed real cells for the
    landscape mapping) -> dec/<set>-real-vq.npy; and the round trip of rt4 / rt6 (VQ encode, quantize, decode, NB sample:
    the route without dynamics) -> dec/<set>-rt.npz on the vocabulary."""
    import scipy.sparse as sp
    import torch
    m = ct()
    torch.set_num_threads(int(os.environ.get('CT_THREADS', '8')))
    ct_of_vocab, use = gene_map()
    vq = load_vq('cpu')
    out = ROOT / 'dec'
    out.mkdir(parents=True, exist_ok=True)
    for name in ('real',) + RT_SETS + ('sel',):
        X, extra = load_csr(ROOT / 'inputs' / f'{name}.npz')
        lat, codes = [], []
        with torch.no_grad():
            for a in range(0, X.shape[0], 4096):
                x = torch.as_tensor(X[a:a + 4096].toarray().astype(np.float32))
                h = vq.encode(x).latents
                lat.append(h.reshape(h.shape[0], -1).numpy().astype(np.float32))
                _, _, (_, _, idx) = vq.quantize(h)
                codes.append(idx.reshape(h.shape[0], -1).numpy())
        np.save(out / f'{name}-real-vq.npy', np.concatenate(lat))
        codes = np.concatenate(codes)
        if name.startswith('rt') or name == 'sel':
            mats = []
            with torch.no_grad():
                for a, counts in decode_counts(vq, codes, extra['L'], DEC_SEED + 7 * SETS.index(name), m['NB']):
                    mats.append(to_vocab(counts.numpy(), ct_of_vocab, use))
            Xr = sp.vstack(mats).tocsr()
            save_csr(out / f'{name}-rt.npz', Xr, rows=extra['rows'])
            if name.startswith('rt'):                                # route N's round trip: re-encode the sampled counts
                cnt = np.zeros((Xr.shape[0], 18791), dtype=np.float32)
                cols = np.where(use)[0]
                cnt[:, ct_of_vocab[cols]] = Xr[:, cols].toarray()
                with torch.no_grad():
                    h = vq.encode(torch.as_tensor(cnt)).latents
                np.save(out / f'{name}-rt-vq.npy', h.reshape(h.shape[0], -1).numpy().astype(np.float32))
        log(f'vq latents {name}: {X.shape[0]} cells')


# ------------------------------------------------------------------------------------------------ the fate pipeline's code (read only)

ROWS = {   # scored rows: name -> (generation mode, route); fixed before scoring, after the round trip
    'CellTempo': ('sample', 'N'),                          # primary
    'CellTempo (expression route)': ('sample', 'E'),       # secondary
    'CellTempo (greedy)': ('greedy', 'N'),                 # sensitivity
}
SLUG = {'CellTempo': 'ct-sample-N', 'CellTempo (expression route)': 'ct-sample-E', 'CellTempo (greedy)': 'ct-greedy-N'}


def SCM():
    """The fate pipeline (experiments.fate.pipeline) and its scorer (experiments.fate.scoring), on their work directory
    FATE; only reading functions are called, outputs go to this module's work directory."""
    if 'sc' not in _M:
        if os.environ.get('S2XE_FATE_ROOT', str(FATE)) != str(FATE):
            raise SystemExit('S2XE_FATE_ROOT must be unset or the fate work directory')
        from experiments.fate import pipeline as D
        if Path(D.FATE) != FATE:
            raise SystemExit(f'the fate pipeline points at {D.FATE}')
        _M['D'], _M['sc'] = D, D.SC()
    return _M['sc']


def enc():
    """The shared-space encoder as the fate pipeline encodes on the CPU (load_arm of
    experiments/encoder/alternative_objectives.py, the codec's encode_csr)."""
    if 'enc' not in _M:
        SCM()
        # load_arm and encode_csr do not depend on the module's ROOT: reuse the encoder module if the fate pipeline's
        # SDE-baseline driver already imported it
        ev = sys.modules.get('experiments.encoder.alternative_objectives') or _M['D'].encv2(ROOT / 'encv2')
        from experiments.common.weights import same_weights
        if not same_weights(S2XE_CKPT, S2XE_SHA):
            raise SystemExit('the encoder checkpoint is not the shared-space encoder (sha256 differs)')
        model, kind, _ = ev.load_arm(S2XE_CKPT, 'cpu')
        if kind != 'split':
            raise SystemExit(f'unexpected encoder kind {kind}')
        _M['enc'] = (ev, model, ev.C1.torch_device('cpu'))
    return _M['enc']


def encode(X):
    ev, model, dev = enc()
    return ev.C1.encode_csr(model, X, dev).astype(np.float32)


def full_reps():
    if 'Z' not in _M:
        with np.load(REP_DIR / 'representations.npz') as z:
            _M['Z'] = z['scvi128'].astype(np.float32)
    return _M['Z']


def train_rows(T=None):
    meta = metadata()
    t = meta['time'].astype(float).to_numpy()
    split = meta['split'].astype(str).to_numpy()
    if SYSTEM == 'C':                                        # the C chain's training pool: the training split
        ok = split == 'train'
        if T is not None:
            ok &= np.isclose(t, T)
        return np.where(ok)[0]
    kept = np.load(VIEW / 'kept_rows.npy')
    ok = split[kept] == 'train'
    if T is not None:
        ok &= np.isclose(t[kept], T)
    return kept[ok]


def stage_encode(threads):
    """Check G-enc (the W-pack rows of rt4 / rt6 encoded here equal the fate pipeline's coordinates in the shared space
    within 1e-4), the gene-restriction control (the same real cells with only the slots CellTempo can carry), then every
    decoded count file -> enc/<name>.npy."""
    import torch
    torch.set_num_threads(threads)
    out = ROOT / 'enc'
    out.mkdir(parents=True, exist_ok=True)
    gate = out / 'g-enc.json'
    if not gate.exists():
        K, _ = w_pack()
        ct_of_vocab, use = gene_map()
        Z = full_reps()
        rec = {'utc': now(), 'environment': env(), 'checkpoint_sha256': S2XE_SHA, 'max_abs': {}}
        for name in RT_SETS:
            rows = np.load(ROOT / 'inputs' / f'{name}.npz')['rows']
            z = encode(K[rows])
            rec['max_abs'][name] = float(np.abs(z - Z[rows]).max())
            Kr = K[rows].multiply(use[None, :].astype(np.float32)).tocsr()
            Kr.eliminate_zeros()
            np.save(out / f'{name}-restricted.npy', encode(Kr))
        rec['pass'] = all(v <= 1e-4 for v in rec['max_abs'].values())
        write_json(gate, rec)
        log(f'G-enc {rec}')
    if not read_json(gate)['pass']:
        raise SystemExit('G-enc failed')
    for f in sorted((ROOT / 'dec').glob('*.npz')):
        target = out / f'{f.stem}.npy'
        if target.exists():
            continue
        X, _ = load_csr(f)
        t0 = time.time()
        np.save(target, encode(X))
        log(f'encoded {f.name}: {X.shape[0]} cells in {time.time() - t0:.0f}s')


class RouteN:
    """The authors' landscape mapping: VQ-encoder latents of the real pool (every training cell of the view), PCA with
    PCA_N components fitted on them, nearest real cell in that PCA space for every generated cell; the real cell's
    coordinates in the shared space stand in for the generated one."""

    def __init__(self):
        from sklearn.decomposition import PCA
        from sklearn.neighbors import NearestNeighbors
        self.rows = np.load(ROOT / 'inputs' / 'real.npz')['rows']
        lat = np.load(ROOT / 'dec' / 'real-real-vq.npy')
        self.pca = PCA(n_components=PCA_N, svd_solver='full', random_state=0).fit(lat)
        self.nn = NearestNeighbors(n_neighbors=1).fit(self.pca.transform(lat))
        self.Z = full_reps()

    def rows_of(self, lat):
        return self.rows[self.nn.kneighbors(self.pca.transform(lat), return_distance=False)[:, 0]]

    def coords(self, lat):
        return self.Z[self.rows_of(lat)]


def route_n():
    if 'rn' not in _M:
        _M['rn'] = RouteN()
    return _M['rn']


def t1ctx():
    """The comparison-table context of the figure-numbers module (table1_context) on the full shared-space directory
    (train-split z-scores, fixed test target pools)."""
    sc = SCM()
    fp = sc.FP1()
    if 'ctx' not in _M:
        _M['ctx'] = fp.table1_context(FULL / 'representations.npz', FULL / 'metadata.tsv')
    return fp, _M['ctx']


def zstd():
    """The z-scoring of the step criterion: W = the std of table1_context (the comparison table's z-scores); C = the C
    chain's train-split statistics (the pretrained-dynamics adaptation's standardization: train rows, s.d. floored at
    1e-6, float32)."""
    if SYSTEM == 'W':
        return t1ctx()[1]['std']
    if 'cstd' not in _M:
        z = full_reps()
        split = metadata()['split'].astype(str).to_numpy()
        train = np.where(split == 'train')[0]
        mu = z[train].mean(axis=0, keepdims=True).astype(np.float32)
        sd = np.maximum(z[train].std(axis=0, keepdims=True), 1e-6).astype(np.float32)
        _M['cstd'] = lambda a: ((a - mu) / sd).astype(np.float32)          # noqa: E731
    return _M['cstd']


def subsample(x, n, tag):
    """subsample of experiments/forecasting/unified_evaluator.py (crc32 of 'table1-cut|' + tag)."""
    import zlib
    if x.shape[0] <= n:
        return x
    rng = np.random.default_rng(zlib.crc32(f'table1-cut|{tag}'.encode()))
    return x[np.sort(rng.choice(x.shape[0], n, replace=False))]


def coords_of(set_name, mode, route, k):
    if route == 'E':
        return np.load(ROOT / 'enc' / f'{set_name}-{mode}-k{k}.npy')
    return route_n().coords(np.load(ROOT / 'dec' / f'{set_name}-{mode}-k{k}-vq.npy'))


def stage_steps(threads):
    """The step choice, fixed before scoring: for every mode, route and target day T, the unbiased energy distance (the
    comparison table's z-scores) between the generated population of the 4,000 non-test day-2 sources at step k
    (k = 1..14) and the target day's training cells of the view (cut to the same size by the unified evaluator's
    subsample, one fixed target cut per day); k*(T) = the step of the smallest distance (ties: the smaller step).
    References: the sources themselves and their VQ round trip (k = 0)."""
    from cellworldmodel.benchmark.common_metrics import energy_distance_unbiased
    if SYSTEM == 'W':
        fp, ctx = t1ctx()
        ET = ctx['ET']
    else:
        SCM()
        ctx = {'std': zstd()}
        ET = type('ET', (), {'subsample': staticmethod(subsample)})
    Z = full_reps()
    sel_rows = np.load(ROOT / 'inputs' / 'sel.npz')['rows']
    rec = {'utc': now(), 'environment': env(), 'grid': list(K_GRID), 'criterion': (
        'unbiased energy distance in train-split z-scores (the std of table1_context) between the step-k population of '
        'the 4,000 sel sources and the target day training cells, both cut to the smaller size by the unified '
        'evaluator\'s subsample (tags celltempo-sel|<mode>|<route>|<k>|<T> and celltempo-sel-target|<T>); '
        'k* = argmin, ties to the smaller k'), 'energy': {}, 'k_star': {}, 'reference': {}}
    targets = {T: ctx['std'](Z[train_rows(T)]) for T in ENDS}
    rec['n_target'] = {str(T): int(len(v)) for T, v in targets.items()}

    def ed(cloud, T, tag):
        n = min(len(cloud), len(targets[T]))
        return float(energy_distance_unbiased(ET.subsample(cloud, n, tag),
                                              ET.subsample(targets[T], n, f'celltempo-sel-target|{T}')))

    import torch
    torch.set_num_threads(threads)
    for T in ENDS:
        rec['reference'][f'sources|{T}'] = ed(ctx['std'](Z[sel_rows]), T, f'celltempo-sel|sources|0|{T}')
        if (ROOT / 'enc' / 'sel-rt.npy').exists():
            rec['reference'][f'round trip|{T}'] = ed(ctx['std'](np.load(ROOT / 'enc' / 'sel-rt.npy')), T,
                                                     f'celltempo-sel|roundtrip|0|{T}')
    for mode in MODES:
        if not (gen_dir('sel', mode) / 'codes.npz').exists():
            continue
        for route in ('E', 'N'):
            key = f'{mode}|{route}'
            rec['energy'][key] = {}
            for k in K_GRID:
                cloud = ctx['std'](coords_of('sel', mode, route, k))
                for T in ENDS:
                    rec['energy'][key][f'{k}|{T}'] = ed(cloud, T, f'celltempo-sel|{mode}|{route}|{k}|{T}')
            rec['k_star'][key] = {str(T): min(K_GRID, key=lambda k: (rec['energy'][key][f'{k}|{T}'], k)) for T in ENDS}
            log(f'steps {key}: k* {rec["k_star"][key]}')
    write_json(ROOT / 'out' / 'steps.json', rec)


def stage_export():
    """fate64.npz of every scored row at its k* (route E: the encoded samples; route N: the nearest real cells), in the
    baselines' layout (test_rows, val_rows, test_t4, test_t6, val_t4, val_t6; 64 consecutive samples per source), and the
    population clouds of the 5,650 test day-2 sources (one sample each) -> out/export/<slug>/."""
    if SYSTEM == 'C':
        return c_export()
    st = read_json(ROOT / 'out' / 'steps.json')
    with np.load(FATE_ROWS) as z:
        test_rows, val_rows = z['test_rows'], z['val_rows']
    pop_rows = np.load(ROOT / 'inputs' / 'pop.npz')['rows']
    nt = len(test_rows) * K_FATE
    for name, (mode, route) in ROWS.items():
        d = ROOT / 'out' / 'export' / SLUG[name]
        if (d / 'fate64.npz').exists():
            continue
        if not all((gen_dir(s_, mode) / 'codes.npz').exists() for s_ in ('fate', 'pop')):
            log(f'{name}: generation not complete, not exported yet')
            continue
        d.mkdir(parents=True, exist_ok=True)
        arrays, pop, ks = {}, {'source_rows': pop_rows}, {}
        for T in ENDS:
            k = int(st['k_star'][f'{mode}|{route}'][str(T)])
            ks[str(T)] = k
            c = coords_of('fate', mode, route, k)
            if c.shape != ((len(test_rows) + len(val_rows)) * K_FATE, 128):
                raise SystemExit(f'{name}: unexpected fate samples {c.shape}')
            arrays[f'test_t{int(T)}'], arrays[f'val_t{int(T)}'] = c[:nt], c[nt:]
            p = coords_of('pop', mode, route, k)
            if p.shape != (len(pop_rows), 128):
                raise SystemExit(f'{name}: unexpected population samples {p.shape}')
            pop[str(T)] = p
        np.savez(d / 'fate64.npz', test_rows=test_rows, val_rows=val_rows, **arrays)
        np.savez(d / 'pop.npz', **pop)
        write_json(d / 'export.json', {'utc': now(), 'row': name, 'mode': mode, 'route': route, 'k_star': ks,
                                       'fate64_sha256': sha(d / 'fate64.npz'), 'pop_sha256': sha(d / 'pop.npz')})
        log(f'exported {name}: k* {ks}')


def stage_classify(threads):
    """Class fractions of every exported row with the fate pipeline's classifier (bl_classifier: its reference set,
    KNN(20) in train-split z-scores of the shared space) and its counting (stage_bl_classify: counts6 / 64)."""
    if SYSTEM == 'C':
        return c_classify(threads)
    sc = SCM()
    D = _M['D']
    ev = D.EV()
    S = ev.ps2()
    test_rows, val_rows = S.fate_sources()
    clf = None
    out = ROOT / 'out' / 'fate'
    out.mkdir(parents=True, exist_ok=True)
    with S.limit_threads(threads):
        for name in ROWS:
            path = ROOT / 'out' / 'export' / SLUG[name] / 'fate64.npz'
            target = out / f'{SLUG[name]}-fate.npz'
            if target.exists() or not path.exists():
                continue
            clf = clf or D.bl_classifier(ev, threads)
            arrays, shares = {}, {}
            with np.load(path) as z:
                if not (np.array_equal(z['test_rows'], test_rows) and np.array_equal(z['val_rows'], val_rows)):
                    raise SystemExit(f'{path}: source rows differ')
                for key in ('test_t4', 'test_t6', 'val_t4', 'val_t6'):
                    n = len(test_rows) if key.startswith('test') else len(val_rows)
                    counts = S.counts6(clf.labels(z[key]).reshape(n, ev.K_FATE), ev.K_FATE)
                    arrays[key] = counts / ev.K_FATE
                    shares[key] = ev.branch_share(counts)
            np.savez_compressed(target, **arrays)
            write_json(target.with_suffix('.json'), {'utc': now(), 'fate64': str(path), 'fate64_sha256': sha(path),
                                                     'fate_npz_sha256': sha(target), 'branch_share': shares,
                                                     'classifier': 'the fate pipeline classifier (reference set of 84,219 cells)'})
            log(f'classified {name}')


def stage_roundtrip(threads):
    """The route's cost without dynamics, on 4,000 training cells per target day (descriptive, no lineage): (a) only the
    genes CellTempo carries (restricted), (b) the VQ round trip through route E (encode, quantize, decode, NB sample,
    vocabulary, shared space), (c) route N on the round-trip counts (nearest real cell).  Per cell: distance to the cell's
    own coordinates in train-split z-scores, against the median distance to its nearest other training cell; population:
    unbiased energy distance to the cells' own coordinates; class agreement of the fate classifier (descriptive)."""
    if SYSTEM == 'C':
        return c_roundtrip(threads)
    from cellworldmodel.benchmark.common_metrics import energy_distance_unbiased
    from sklearn.neighbors import NearestNeighbors
    import torch
    torch.set_num_threads(threads)
    sc = SCM()
    D = _M['D']
    fp, ctx = t1ctx()
    Z = full_reps()
    ev = D.EV()
    S = ev.ps2()
    with S.limit_threads(threads):
        clf = D.bl_classifier(ev, threads)
    real_std = ctx['std'](Z[train_rows()])
    nn = NearestNeighbors(n_neighbors=2).fit(real_std)
    rec = {'utc': now(), 'environment': env(), 'days': {}}
    for T in ENDS:
        name = f'rt{int(T)}'
        rows = np.load(ROOT / 'inputs' / f'{name}.npz')['rows']
        orig = ctx['std'](Z[rows])
        nn_d = nn.kneighbors(orig, return_distance=True)[0][:, 1]       # nearest other training cell
        lab0 = np.asarray(clf.labels(Z[rows]))
        variants = {'restricted genes': np.load(ROOT / 'enc' / f'{name}-restricted.npy'),
                    'route E round trip': np.load(ROOT / 'enc' / f'{name}-rt.npy'),
                    'route N round trip': route_n().coords(np.load(ROOT / 'dec' / f'{name}-rt-vq.npy'))}
        day = {'n': int(len(rows)), 'median_nearest_other_cell_distance': float(np.median(nn_d))}
        for v, zz in variants.items():
            x = ctx['std'](zz)
            dist = np.linalg.norm(x - orig, axis=1)
            day[v] = {'median_distance_to_own': float(np.median(dist)),
                      'share_within_nearest_other_distance': float(np.mean(dist <= nn_d)),
                      'energy_to_own_population': float(energy_distance_unbiased(x, orig)),
                      'class_agreement': float(np.mean(np.asarray(clf.labels(zz)) == lab0))}
        if True:
            rn_rows = route_n().rows_of(np.load(ROOT / 'dec' / f'{name}-rt-vq.npy'))
            day['route N round trip']['share_mapped_to_itself'] = float(np.mean(rn_rows == rows))
        rec['days'][str(T)] = day
        log(f'round trip day {T}: {day}')
    write_json(ROOT / 'out' / 'roundtrip.json', rec)


def stage_poolcheck():
    """Check G-poolN: route N's real pool (every training cell of the view) equals the fate classifier's reference rows
    (bl_classifier: atlas_main without the partners) and holds no test-split cell, no cell of a clone with a test source
    (the 831 exclusion clones) and no technical-duplicate partner of either (targets_and_partners of the fate
    pipeline)."""
    if SYSTEM == 'C':
        return c_poolcheck()
    SCM()
    D = _M['D']
    pool = np.sort(train_rows())
    ev = D.EV()
    S = ev.ps2()
    with np.load(S.CF_EVALSET) as e_:
        ref = e_['atlas_main']
    partner = D.pool_masks()['partner']
    ref = np.sort(ref[~partner[ref]])
    target, partner2, *_ = D.targets_and_partners(D.CH('s2xeX'))
    split = metadata()['split'].astype(str).to_numpy()
    rec = {'utc': now(), 'pool_n': int(len(pool)), 'classifier_reference_n': int(len(ref)),
           'pool_equals_classifier_reference': bool(np.array_equal(pool, ref)),
           'test_split_cells_in_pool': int((split[pool] == 'test').sum()),
           'target_cells_in_pool': int(target[pool].sum()), 'partner_cells_in_pool': int(partner2[pool].sum()),
           'partner_mask_equal_pool_masks': bool(np.array_equal(partner, partner2)),
           'route_n_rows_equal_inputs_real': bool(np.array_equal(pool, np.load(ROOT / 'inputs' / 'real.npz')['rows']))}
    rec['pass'] = (rec['pool_equals_classifier_reference'] and rec['test_split_cells_in_pool'] == 0
                   and rec['target_cells_in_pool'] == 0 and rec['partner_cells_in_pool'] == 0
                   and rec['route_n_rows_equal_inputs_real'])
    write_json(ROOT / 'out' / 'g-pooln.json', rec)
    log(f'G-poolN {rec}')


# ------------------------------------------------------------------------------------------------ scoring (test clones, once)

REF_ROWS = ('WOT', 'OT-CFM', 'PRESCIENT', 'PI-SDE', 'scDiffEq')     # with round 2 at lambda*: the fixed reference rows
CONTEXT_ROWS = ('L-e',)


def stage_score(threads, dry=False):
    """Test clones read once: the fate pipeline's score_rows with its recalibration (CalEval with the duplicate
    partners dropped) on the CellTempo rows and the reference rows (round 2 at lambda*, WOT (default), the four published
    snapshot baselines; round 0 as context), the fixed contrasts, check GT-ref (every reference row
    equals the fate pipeline's score.json), and the population column (the comparison-table scorer of the figure-numbers
    module at the fate pipeline's cut sizes).  A snapshot baseline that is not complete yet is left out here and
    scored later by score-late; round 2 and WOT must be complete."""
    if SYSTEM == 'C':
        return c_score(threads, dry)
    out_path = ROOT / 'out' / ('score-dryrun.json' if dry else 'score.json')
    if out_path.exists() and not dry:
        raise SystemExit(f'{out_path} exists: the test clones are read once')
    sc = SCM()
    D = _M['D']
    with sc.ro().limit_threads(threads):
        st = sc.star()
        r2 = st.get('D1-r2', 'D1-r2')
        avail = sc.available_rows()
        need = (r2,) + REF_ROWS
        missing = [n for n in need if n not in avail]
        if [n for n in missing if n in (r2, 'WOT')]:
            raise SystemExit(f'reference rows not complete yet: {missing}')
        need = tuple(n for n in need if n in avail)                # a late baseline is added afterwards (score-late)
        rows = {n: avail[n] for n in need + tuple(n for n in CONTEXT_ROWS if n in avail)}
        for name in ROWS:
            if dry:                                       # code-path test: WOT (default)'s arrays stand in, no CellTempo data
                rows[name] = [(None, avail['WOT'][0][1])]
                continue
            p = ROOT / 'out' / 'fate' / f'{SLUG[name]}-fate.npz'
            if D.sha(p) != read_json(p.with_suffix('.json'))['fate_npz_sha256']:
                raise SystemExit(f'{p} changed')
            with np.load(p) as z:
                rows[name] = [(None, sc.keys4(z))]
        pairs = [(name, ref) for name in ROWS for ref in need]
        pairs += [('CellTempo (expression route)', 'CellTempo'), ('CellTempo (greedy)', 'CellTempo')]
        cal = sc.CalEval(D.pool_masks()['partner'])
        res = sc.score_rows(rows, pairs, cal=cal)
    ref = read_json(FATE / 'score' / 'score.json')
    gate = {}
    for day in ('day6', 'day4'):
        for n in rows:
            if n in ROWS or n not in ref['endpoints'][day]['rows']:
                continue
            a, b = res['endpoints'][day]['rows'][n]['calibrated_ig'], ref['endpoints'][day]['rows'][n]['calibrated_ig']
            gate[f'{n}|{day}'] = max(abs(a['estimate'] - b['estimate']), *(abs(x - y) for x, y in zip(a['ci95'], b['ci95'])))
    res['GT_ref'] = {'max_abs_diff': gate, 'pass': all(v <= 1e-12 for v in gate.values()),
                     'reference': str(FATE / 'score' / 'score.json'), 'reference_sha256': sha(FATE / 'score' / 'score.json'),
                     'note': 'reference rows rescored here against the fate pipeline score.json (same scorer, same rows)'}
    res['population'] = None if dry else population_rows()
    res['readings'] = readings(res, r2)
    res['dry_run'] = bool(dry)
    res['not_yet_run'] = missing
    res.update(utc=now(), runtime_head=git_head(WORK), lambda_star_map=st, fate_score_utc=ref.get('utc'))
    write_json(out_path, res)
    log(f'score written; GT-ref {"pass" if res["GT_ref"]["pass"] else "FAIL"}; not yet run: {missing}')


def stage_score_late(threads):
    """The fixed reference rows missing at the first score, once complete: the same scorer on the CellTempo rows, the
    references of the first score and the late ones; only the contrasts against the late references are new; check
    G-late: every row and contrast of the first score comes out identical."""
    first = read_json(ROOT / 'out' / 'score.json')
    late = [n for n in first.get('not_yet_run', [])]
    if not late:
        raise SystemExit('no late reference in score.json')
    out_path = ROOT / 'out' / 'score-late.json'
    if out_path.exists():
        raise SystemExit(f'{out_path} exists')
    sc = SCM()
    D = _M['D']
    with sc.ro().limit_threads(threads):
        avail = sc.available_rows()
        still = [n for n in late if n not in avail]
        if still:
            raise SystemExit(f'still not complete: {still}')
        names = list(first['endpoints']['day6']['rows'])
        rows = {n: avail[n] for n in names + late if n in avail}
        for name in ROWS:
            p_ = ROOT / 'out' / 'fate' / f'{SLUG[name]}-fate.npz'
            if sha(p_) != read_json(p_.with_suffix('.json'))['fate_npz_sha256']:
                raise SystemExit(f'{p_} changed')
            with np.load(p_) as z:
                rows[name] = [(None, sc.keys4(z))]
        old_pairs = [tuple(k.split(' - ')) for k in first['endpoints']['day6']['comparisons']]
        pairs = old_pairs + [(name, ref) for name in ROWS for ref in late]
        cal = sc.CalEval(D.pool_masks()['partner'])
        res = sc.score_rows(rows, pairs, cal=cal)
    gate = {}
    for day in ('day6', 'day4'):
        for n, r in first['endpoints'][day]['rows'].items():
            if 'calibrated_ig' not in r:
                continue
            a, b = res['endpoints'][day]['rows'][n]['calibrated_ig'], r['calibrated_ig']
            gate[f'row|{n}|{day}'] = max(abs(a['estimate'] - b['estimate']), *(abs(x - y) for x, y in zip(a['ci95'], b['ci95'])))
        for k, c in first['endpoints'][day]['comparisons'].items():
            a, b = res['endpoints'][day]['comparisons'][k]['calibrated_ig'], c['calibrated_ig']
            gate[f'pair|{k}|{day}'] = max(abs(a['difference'] - b['difference']),
                                          *(abs(x - y) for x, y in zip(a['ci95'], b['ci95'])))
    out = {'utc': now(), 'late': late, 'G_late': {'max_abs_diff': max(gate.values()), 'pass': max(gate.values()) == 0.0},
           'endpoints': {day: {'rows': {n: res['endpoints'][day]['rows'][n] for n in late},
                               'comparisons': {f'{a} - {b}': res['endpoints'][day]['comparisons'][f'{a} - {b}']
                                               for a in ROWS for b in late
                                               if f'{a} - {b}' in res['endpoints'][day]['comparisons']}}
                         for day in ('day6', 'day4')},
           'runtime_head': git_head(WORK)}
    write_json(out_path, out)
    log(f'late score written: {late}; G-late {out["G_late"]}')


def population_rows():
    """The comparison table's population column for the CellTempo rows: pop_metrics of the figure-numbers module at
    the fate pipeline's cut sizes (population.json n_cut), target cut tag 'target|<T>', cloud tag '<row>|0|<T>'."""
    fp, ctx = t1ctx()
    ET = ctx['ET']
    ref = read_json(FATE / 'score' / 'population.json')
    out = {'n_cut': ref['n_cut'], 'rows': {}, 'reference_summary': {k: v for k, v in ref['summary'].items()
                                                                   if k.split('|')[0] in ('L-e', 'D1-r2', 'D1-r2-L3',
                                                                                          'OT-CFM', 'PRESCIENT', 'PI-SDE',
                                                                                          'scDiffEq', 'finite-sample floor')}}
    for name in ROWS:
        with np.load(ROOT / 'out' / 'export' / SLUG[name] / 'pop.npz') as z:
            if not np.array_equal(z['source_rows'], ctx['source_ids']):
                raise SystemExit(f'{name}: population sources differ from the scorer\'s')
            for T in ctx['target_times']:
                n = int(ref['n_cut'][str(T)])
                target_cut = ET.subsample(ctx['targets'][T], n, f'target|{T}')
                cut = ET.subsample(ctx['std'](z[str(T)].astype(np.float32)), n, f'{name}|0|{T}')
                out['rows'][f'{name}|{T}'] = fp.pop_metrics(cut, target_cut, 0)
    return out


def readings(res, r2):
    """The fixed readings: each CellTempo row's own scores on days 6 and 4, and CellTempo - reference (calibrated IG;
    assignment value and, on day 6, Neu vs Mo AUROC), with difference, 95% clone-bootstrap interval and one-sided p."""
    out = {}
    for day in ('day6', 'day4'):
        E = res['endpoints'][day]
        for name in ROWS:
            r = E['rows'][name]
            out[f'{name} ({day})'] = {'calibrated_ig': r['calibrated_ig'], 'assignment_value': r['assignment'],
                                      'resolution': r['dsc'], **({'neu_mo': r['neu_mo']} if 'neu_mo' in r else {})}
            for ref in (r2,) + REF_ROWS:
                c = E['comparisons'].get(f'{name} - {ref}')
                if c is not None:
                    out[f'{name} - {ref} ({day})'] = c
    return out


# ------------------------------------------------------------------------------------------------ part C (CellTag-multi)

C_REFS = ('D1-C-r2', 'WOT-C')                                 # fixed references: round 2 (lambda* = 1) and WOT (default)
C_CONTEXT = ('L-e-C', 'D1-C')


def c_chain():
    SCM()
    return _M['D'].CT(1)


def c_export():
    """fate64.npz in the C chain's layout (test_rows = the evaluation sources, cal_rows, test_t21, cal_t21; 64 consecutive
    samples per source) and pop.npz (source_rows, t21: one sample per population source) of every row at its k*(21)."""
    st = read_json(ROOT / 'out' / 'steps.json')
    with np.load(C_SOURCES) as z:
        ev_rows, cal_rows, pop_rows = z['eval_rows'], z['cal_rows'], z['pop_rows']
    nt = len(ev_rows) * K_FATE
    for name, (mode, route) in ROWS.items():
        d = ROOT / 'out' / 'export' / SLUG[name]
        if (d / 'fate64.npz').exists():
            continue
        d.mkdir(parents=True, exist_ok=True)
        k = int(st['k_star'][f'{mode}|{route}']['21.0'])
        c = coords_of('fate', mode, route, k)
        if c.shape != ((len(ev_rows) + len(cal_rows)) * K_FATE, 128):
            raise SystemExit(f'{name}: unexpected fate samples {c.shape}')
        pop = coords_of('pop', mode, route, k)
        if pop.shape != (len(pop_rows), 128):
            raise SystemExit(f'{name}: unexpected population samples {pop.shape}')
        np.savez(d / 'fate64.npz', test_rows=ev_rows, cal_rows=cal_rows, test_t21=c[:nt], cal_t21=c[nt:])
        np.savez(d / 'pop.npz', source_rows=pop_rows, t21=pop)
        write_json(d / 'export.json', {'utc': now(), 'row': name, 'mode': mode, 'route': route, 'k_star': {'21.0': k},
                                       'fate64_sha256': sha(d / 'fate64.npz'), 'pop_sha256': sha(d / 'pop.npz')})
        log(f'C exported {name}: k* {k}')


def c_atlas(threads):
    """The C chain's classifier (classify of the CellTag-multi self-coupling module: the pretrained-dynamics
    adaptation's Atlas, KNN(20) on the annotated target-time cells of train clones, train-split z-scores of the shared
    space)."""
    ct = c_chain()
    z = ct.rep_array()
    mu, sd = ct.standardization(z)
    return ct, ct.pac().Atlas((z - mu) / sd, threads), mu, sd


def c_classify(threads):
    """Labels of every exported row with the C chain's classifier and its counting (label_arrays: counts_of / 64)."""
    out = ROOT / 'out' / 'fate'
    out.mkdir(parents=True, exist_ok=True)
    ct, atlas, mu, sd = None, None, None, None
    with np.load(C_SOURCES) as z:
        ev_rows, cal_rows = z['eval_rows'], z['cal_rows']
    for name in ROWS:
        path = ROOT / 'out' / 'export' / SLUG[name] / 'fate64.npz'
        target = out / f'{SLUG[name]}-fate.npz'
        if target.exists() or not path.exists():
            continue
        if atlas is None:
            ct, atlas, mu, sd = c_atlas(threads)
        t = ct.task()
        with np.load(path) as f:
            if not (np.array_equal(f['test_rows'], ev_rows) and np.array_equal(f['cal_rows'], cal_rows)):
                raise SystemExit(f'{path}: source rows differ')
            lab = {kind: atlas.labels((f[f'{kind}_t21'] - mu) / sd).reshape(len(f[f'{kind}_rows']), K_FATE)
                   for kind in ('test', 'cal')}
        arrays = {'test': ct.ss().counts_of(lab['test'], t.C) / K_FATE, 'cal': ct.ss().counts_of(lab['cal'], t.C) / K_FATE,
                  'cal_rows': cal_rows}
        np.savez_compressed(target, **arrays)
        write_json(target.with_suffix('.json'), {'utc': now(), 'fate64': str(path), 'fate64_sha256': sha(path),
                                                 'fate_npz_sha256': sha(target),
                                                 'classifier': 'the C chain atlas KNN(20), train-split z-scores'})
        log(f'C classified {name}')


def c_poolcheck():
    """Check G-poolN (C): route N's real pool = every training-split cell; no test-split cell and no cell whose clone is
    a test clone (clone_split); the pool equals inputs/real.npz."""
    meta = metadata()
    pool = np.sort(train_rows())
    split = meta['split'].astype(str).to_numpy()
    cs = meta['clone_split'].astype(str).to_numpy()
    rec = {'utc': now(), 'system': 'C', 'pool_n': int(len(pool)), 'test_split_cells_in_pool': int((split[pool] == 'test').sum()),
           'test_clone_cells_in_pool': int((cs[pool] == 'test').sum()),
           'route_n_rows_equal_inputs_real': bool(np.array_equal(pool, np.load(ROOT / 'inputs' / 'real.npz')['rows'])),
           'note': 'CellTag-multi has no same-clone same-barcode pairs (no technical-duplicate partners)'}
    rec['pass'] = (rec['test_split_cells_in_pool'] == 0 and rec['test_clone_cells_in_pool'] == 0
                   and rec['route_n_rows_equal_inputs_real'])
    write_json(ROOT / 'out' / 'g-pooln.json', rec)
    log(f'G-poolN (C) {rec}')


def c_roundtrip(threads):
    """Part C round trip on 4,000 day-21 training cells (descriptive, no lineage), as stage_roundtrip, with the C chain's
    z-scores and classifier."""
    from cellworldmodel.benchmark.common_metrics import energy_distance_unbiased
    from sklearn.neighbors import NearestNeighbors
    import torch
    torch.set_num_threads(threads)
    ct, atlas, mu, sd = c_atlas(threads)
    Z = full_reps()
    std = zstd()
    real_std = std(Z[train_rows()])
    nn = NearestNeighbors(n_neighbors=2).fit(real_std)
    rows = np.load(ROOT / 'inputs' / 'rt21.npz')['rows']
    orig = std(Z[rows])
    nn_d = nn.kneighbors(orig, return_distance=True)[0][:, 1]
    lab0 = atlas.labels((Z[rows] - mu) / sd)
    variants = {'restricted genes': np.load(ROOT / 'enc' / 'rt21-restricted.npy'),
                'route E round trip': np.load(ROOT / 'enc' / 'rt21-rt.npy'),
                'route N round trip': route_n().coords(np.load(ROOT / 'dec' / 'rt21-rt-vq.npy'))}
    day = {'n': int(len(rows)), 'median_nearest_other_cell_distance': float(np.median(nn_d))}
    for v, zz in variants.items():
        x = std(zz)
        dist = np.linalg.norm(x - orig, axis=1)
        day[v] = {'median_distance_to_own': float(np.median(dist)),
                  'share_within_nearest_other_distance': float(np.mean(dist <= nn_d)),
                  'energy_to_own_population': float(energy_distance_unbiased(x, orig)),
                  'class_agreement': float(np.mean(atlas.labels((zz - mu) / sd) == lab0))}
    day['route N round trip']['share_mapped_to_itself'] = float(np.mean(
        route_n().rows_of(np.load(ROOT / 'dec' / 'rt21-rt-vq.npy')) == rows))
    write_json(ROOT / 'out' / 'roundtrip.json', {'utc': now(), 'environment': env(), 'system': 'C', 'days': {'21.0': day}})
    log(f'C round trip: {day}')


def c_score(threads, dry=False):
    """CellTag-multi, test clones read once: the C chain's scorer (stage_c_score: cm_calibrated, P.summarize, paired
    clone bootstrap, one-sided p) on the CellTempo rows and the references (round 2 = D1-C-r2, WOT (default) = WOT-C;
    round 0 and round 1 as context); check GT-ref against the fate pipeline's c-score.json; the population
    column (the C
    chain's population rule: K = 1 CellTempo sample per population source against the same test D21 target cells)."""
    from cellworldmodel.benchmark.common_metrics import energy_distance_unbiased
    out_path = ROOT / 'out' / ('score-dryrun.json' if dry else 'score.json')
    if out_path.exists() and not dry:
        raise SystemExit(f'{out_path} exists: the test clones are read once')
    ct = c_chain()
    D, sc = _M['D'], _M['sc']
    wf = ct.WF
    cf = wf.M()['cf']
    Dm = wf.D()
    P = ct.pac()
    c = ct.ctx()
    avail = D.c_rows()
    missing = [n for n in C_REFS if n not in avail]
    if missing:
        raise SystemExit(f'C reference rows not complete yet: {missing}')
    rows_in = {n: avail[n] for n in C_REFS + C_CONTEXT if n in avail}
    for name in ROWS:
        if dry:                                           # code-path test: WOT-C's arrays stand in
            rows_in[name] = [(None, avail['WOT-C'][0][1])]
            continue
        p_ = ROOT / 'out' / 'fate' / f'{SLUG[name]}-fate.npz'
        if sha(p_) != read_json(p_.with_suffix('.json'))['fate_npz_sha256']:
            raise SystemExit(f'{p_} changed')
        with np.load(p_) as z:
            rows_in[name] = [(None, {k: z[k] for k in z.files})]
    rows, scores, pers = {}, {}, {}
    with wf.limit_threads(threads):
        for name, per in rows_in.items():
            res = [(s_, Dm.cm_calibrated('C', a)) for s_, a in per]
            rows[name], scores[name] = P.summarize(res, c)
            pers[name] = res
        const = Dm.cm_constant('C')
        contrasts = {}
        pairs = [(x, y) for x in ROWS for y in C_REFS + C_CONTEXT]
        pairs += [('CellTempo (expression route)', 'CellTempo'), ('CellTempo (greedy)', 'CellTempo')]
        for x, y in pairs:
            if x in scores and y in scores:
                t_ = {k: cf.paired_clone_test(scores[y][k] - scores[x][k], c['weights']) for k in ('uncal', 'cal')}
                t_['cal']['p_one_sided_greater'] = sc.one_sided(t_['cal'])
                if any(s_ is not None for s_, _ in pers[y]) or any(s_ is not None for s_, _ in pers[x]):
                    t_['per_seed'] = wf.per_seed_contrast(pers[x], pers[y], c)
                ps = [v['cal'] for v in t_.get('per_seed', {}).values()]
                t_['reading'] = sc.AV1().reading(*t_['cal']['ci95'], ps or None)
                contrasts[f'{x} - {y}'] = t_
    ref = read_json(FATE / 'score' / 'c-score.json')
    gate = {}
    for n in rows:
        if n in ROWS or n not in ref['rows']:
            continue
        a, b = rows[n]['cal'], ref['rows'][n]['cal']
        gate[n] = max(abs(a['estimate'] - b['estimate']), *(abs(x - y) for x, y in zip(a['ci95'], b['ci95'])))
    # population (descriptive): the C chain's rule
    z = ct.rep_array()
    mu, sd = ct.standardization(z)
    t = ct.task()
    tgt = np.where(np.isclose(t.t, 21.0) & (t.split == 'test'))[0]
    if len(tgt) > P.POP_MAX:
        tgt = np.sort(np.random.default_rng(P.POP_SEED + 1).choice(tgt, P.POP_MAX, replace=False))
    target = ((z[tgt] - mu) / sd).astype(np.float32)
    pop = {'n_target': int(len(tgt)), 'rows': {}, 'chain_round1': ct.population(), 'chain_round2': D.CT(2).population()}
    for name in ([] if dry else ROWS):
        with np.load(ROOT / 'out' / 'export' / SLUG[name] / 'pop.npz') as f:
            pz = ((f['t21'] - mu) / sd).astype(np.float32)
        pop['rows'][name] = {'energy': float(energy_distance_unbiased(pz, target)),
                             'variance_ratio': float(pz.var(0).sum() / target.var(0).sum()), 'n_pred': int(len(pz))}
    out = {'utc': now(), 'unit': {'n_clones': int(c['n']), 'n_sources': int(len(c['q']))},
           'rows': rows, 'contrasts': contrasts, 'calibrated_constant': {'ig': const['ig'], 'tb': const['tb']},
           'GT_ref': {'max_abs_diff': gate, 'pass': all(v <= 1e-12 for v in gate.values()),
                      'reference': str(FATE / 'score' / 'c-score.json'), 'reference_sha256': sha(FATE / 'score' / 'c-score.json')},
           'population': pop, 'runtime_head': git_head(WORK), 'dry_run': bool(dry)}
    write_json(out_path, out)
    log(f'C score written; GT-ref {"pass" if out["GT_ref"]["pass"] else "FAIL"}')


# ------------------------------------------------------------------------------------------------ post hoc (W, descriptive)

POSTHOC = {   # rows added after the score, to read day 4: no generation, descriptive
    'route N, step 0': 'each source\'s own VQ latent mapped by route N (PCA 50, nearest training cell); no generation',
    'no movement (s2xe)': 'each source\'s own coordinates in the shared space classified directly',
}


def stage_srclat():
    """VQ-encoder latents of the fate sources' own counts (the real-cell embedding of route N) -> dec/fate-src-vq.npy."""
    import torch
    torch.set_num_threads(int(os.environ.get('CT_THREADS', '8')))
    vq = load_vq('cpu')
    X, _ = load_csr(ROOT / 'inputs' / 'fate.npz')
    with torch.no_grad():
        h = vq.encode(torch.as_tensor(X.toarray().astype(np.float32))).latents
    np.save(ROOT / 'dec' / 'fate-src-vq.npy', h.reshape(h.shape[0], -1).numpy().astype(np.float32))
    log(f'source latents: {X.shape[0]} cells')


def stage_posthoc(threads):
    """Post hoc, descriptive (after the score; the test clones are read again): two no-movement rows, each a fixed row of
    64 identical samples per source (the same coordinates for days 4 and 6), labelled with the fate pipeline's classifier and
    scored with the same scorer next to CellTempo, round 2 and WOT (default) -> out/score-posthoc.json."""
    if not (ROOT / 'out' / 'score.json').exists():
        raise SystemExit('the first score comes first')
    out_path = ROOT / 'out' / 'score-posthoc.json'
    if out_path.exists():
        raise SystemExit(f'{out_path} exists')
    sc = SCM()
    D = _M['D']
    ev = D.EV()
    S = ev.ps2()
    test_rows, val_rows = S.fate_sources()
    fate_rows = np.load(ROOT / 'inputs' / 'fate.npz')['rows']
    if not np.array_equal(fate_rows, np.concatenate([test_rows, val_rows])):
        raise SystemExit('fate sources differ')
    Z = full_reps()
    coords = {'route N, step 0': route_n().coords(np.load(ROOT / 'dec' / 'fate-src-vq.npy')),
              'no movement (s2xe)': Z[fate_rows]}
    nt = len(test_rows)
    with S.limit_threads(threads):
        clf = D.bl_classifier(ev, threads)
        extra = {}
        for name, c in coords.items():
            lab = np.asarray(clf.labels(c))
            lab64 = np.repeat(lab[:, None], ev.K_FATE, axis=1)
            frac_t = S.counts6(lab64[:nt], ev.K_FATE) / ev.K_FATE
            frac_v = S.counts6(lab64[nt:], ev.K_FATE) / ev.K_FATE
            extra[name] = {'test_t4': frac_t, 'test_t6': frac_t, 'val_t4': frac_v, 'val_t6': frac_v}
        st = sc.star()
        r2 = st.get('D1-r2', 'D1-r2')
        avail = sc.available_rows()
        rows = {n: avail[n] for n in (r2, 'WOT')}
        with np.load(ROOT / 'out' / 'fate' / f'{SLUG["CellTempo"]}-fate.npz') as z:
            rows['CellTempo'] = [(None, sc.keys4(z))]
        for name, a in extra.items():
            rows[name] = [(None, a)]
        pairs = [('CellTempo', n) for n in POSTHOC] + [('route N, step 0', 'no movement (s2xe)')]
        pairs += [(n, ref) for n in POSTHOC for ref in (r2, 'WOT')]
        cal = sc.CalEval(D.pool_masks()['partner'])
        res = sc.score_rows(rows, pairs, cal=cal)
    first = read_json(ROOT / 'out' / 'score.json')
    gate = {}
    for day in ('day6', 'day4'):
        a, b = res['endpoints'][day]['rows']['CellTempo']['calibrated_ig'], first['endpoints'][day]['rows']['CellTempo']['calibrated_ig']
        gate[day] = max(abs(a['estimate'] - b['estimate']), *(abs(x - y) for x, y in zip(a['ci95'], b['ci95'])))
    res.update(utc=now(), posthoc=POSTHOC, note=('post hoc and descriptive: added after the first score was read, to read the '
                                              'day-4 result; the test clones are read a second time; no fixed row changes'),
               G_same_celltempo={'max_abs_diff': gate, 'pass': max(gate.values()) == 0.0},
               runtime_head=git_head(WORK))
    write_json(out_path, res)
    log(f'post hoc score written; CellTempo row unchanged: {res["G_same_celltempo"]}')


# ------------------------------------------------------------------------------------------------ report

LABEL_ZH = {'CellTempo': 'CellTempo (primary: sampling + route N)', 'CellTempo (expression route)': 'CellTempo (secondary: sampling + route E)',
            'CellTempo (greedy)': 'CellTempo (sensitivity: greedy + route N)', 'D1-r2-L3': 'round 2 (λ* = 3)', 'D1-r2': 'round 2',
            'WOT': 'WOT (default)', 'L-e': 'round 0', 'OT-CFM': 'OT-CFM', 'PRESCIENT': 'PRESCIENT',
            'PI-SDE': 'PI-SDE', 'scDiffEq': 'scDiffEq', 'prior': 'population prior (recalibrated)', 'D1-C-r2': 'round 2',
            'WOT-C': 'WOT (default)', 'L-e-C': 'round 0', 'D1-C': 'round 1'}


def normal_sf(x):
    import math
    return 0.5 * math.erfc(x / math.sqrt(2.0))


def fmt_ci(ci):
    return f'[{ci[0]:+.3f}, {ci[1]:+.3f}]'


def reading_zh(diff, ci, p_greater):
    """Reading of a difference: an interval excluding 0 is better / worse; otherwise higher / lower by the difference
    with the one-sided p in the direction of the estimate."""
    if ci[0] > 0:
        return 'better'
    if ci[1] < 0:
        return 'worse'
    p_dir = p_greater if diff > 0 else 1.0 - p_greater
    return f'{"higher" if diff > 0 else "lower"} by {abs(diff):.3f}, one-sided p = {p_dir:.2g}'


def stage_report():
    """out/results-<system>.md: the fixed readings as tables (rows, contrasts, population)."""
    res = read_json(ROOT / 'out' / 'score.json')
    late = read_json(ROOT / 'out' / 'score-late.json') if (ROOT / 'out' / 'score-late.json').exists() else None
    lines = [f'# CellTempo results ({"LARRY" if SYSTEM == "W" else "CellTag-multi"}, written by `celltempo.py report` from '
             f'`{ROOT / "out" / "score.json"}`)', '',
             f'Scored at {res["utc"]}; code commit `{(res.get("runtime_head") or "")[:8]}`. '
             'Every interval is the 95% interval of 2,000 clone-bootstrap draws, which resample the test clones only.', '']
    if SYSTEM == 'W':
        days = (('day6', 'Day 6 (primary endpoint)'), ('day4', 'Day 4'))
        for day, title in days:
            E = res['endpoints'][day]
            rows = dict(E['rows'])
            comps = dict(E['comparisons'])
            if late:
                rows.update(late['endpoints'][day]['rows'])
                comps.update(late['endpoints'][day]['comparisons'])
            lines += [f'## {title}: {E["n_clones"]} test clones, {E["n_sources"]} source cells', '',
                      '| Row | calibrated IG [95% interval] | one-sided p of IG > 0 | assignment value [95% interval] | resolution | Neu vs Mo AUROC |',
                      '|---|---|---|---|---|---|']
            order = list(ROWS) + [n for n in rows if n not in ROWS]
            for n in order:
                r = rows[n]
                ig = r['calibrated_ig']
                p1 = normal_sf(ig['estimate'] / ig['se']) if ig.get('se') else float('nan')
                av = r.get('assignment', {})
                av_s = (f'{av["assignment_value"]:+.3f} {fmt_ci(av["interval"]["ci95"])}' if av else '')
                ds = f'{r["dsc"]["estimate"]:+.3f}' if 'dsc' in r else ''
                au = (f'{r["neu_mo"]["auroc"]:.3f} {fmt_ci(r["neu_mo"]["auroc_ci95"])}' if 'neu_mo' in r else '')
                lines.append(f'| {LABEL_ZH.get(n, n)} | {ig["estimate"]:+.3f} {fmt_ci(ig["ci95"])} | {p1:.2g} | {av_s} | {ds} | {au} |')
            lines += ['', '| Contrast | difference of calibrated IG [95% interval] | reading | difference of assignment value [95% interval] | difference of AUROC [95% interval] |',
                      '|---|---|---|---|---|']
            for k, c in comps.items():
                x, y = k.split(' - ', 1)
                if x not in ROWS:
                    continue
                g = c['calibrated_ig']
                avd = c.get('assignment_value')
                aud = c.get('auroc')
                lines.append(f'| {LABEL_ZH.get(x, x)} − {LABEL_ZH.get(y, y)} | {g["difference"]:+.3f} {fmt_ci(g["ci95"])} | '
                             f'{reading_zh(g["difference"], g["ci95"], g["p_one_sided_greater"])} | '
                             + (f'{avd["difference"]:+.3f} {fmt_ci(avd["ci95"])}' if avd else '') + ' | '
                             + (f'{aud["difference"]:+.3f} {fmt_ci(aud["ci95"])}' if aud else '') + ' |')
            lines.append('')
        pop = res.get('population') or {}
        if pop:
            lines += ['## Population energy distance (the comparison table\'s scorer, test target cells, cut to the fate pipeline\'s sizes)', '',
                      '| Row | day 4 | day 6 |', '|---|---|---|']
            for n in ROWS:
                lines.append(f'| {LABEL_ZH[n]} | {pop["rows"][f"{n}|4.0"]["energy"]:.3f} | {pop["rows"][f"{n}|6.0"]["energy"]:.3f} |')
            for key in ('D1-r2-L3', 'D1-r2', 'L-e', 'OT-CFM', 'PRESCIENT', 'PI-SDE', 'scDiffEq', 'finite-sample floor'):
                a, b = pop['reference_summary'].get(f'{key}|4.0'), pop['reference_summary'].get(f'{key}|6.0')
                if a and b:
                    lines.append(f'| {LABEL_ZH.get(key, key)} (three seeds, mean ± s.d.) | {a["energy"]["mean"]:.3f} ± {a["energy"]["sd"]:.3f} | '
                                 f'{b["energy"]["mean"]:.3f} ± {b["energy"]["sd"]:.3f} |')
            lines.append('')
        lines += [f'GT-ref: {"pass" if res["GT_ref"]["pass"] else "fail"} (largest difference between the reference rows and the fate pipeline\'s score.json '
                  f'{max(res["GT_ref"]["max_abs_diff"].values()):.1e}). Reference rows not yet run: {res.get("not_yet_run") or "none"}'
                  + (f'; scored later {late["late"]}, G-late {"pass" if late["G_late"]["pass"] else "fail"}' if late else '') + '.']
    else:
        lines += [f'## Day 21: {res["unit"]["n_clones"]} test clones, {res["unit"]["n_sources"]} source cells', '',
                  '| Row | calibrated IG [95% interval] | one-sided p of IG > 0 | assignment value |', '|---|---|---|---|']
        order = list(ROWS) + [n for n in res['rows'] if n not in ROWS]
        for n in order:
            r = res['rows'][n]
            ig = r['cal']
            p1 = normal_sf(ig['estimate'] / ig['se']) if ig.get('se') else float('nan')
            lines.append(f'| {LABEL_ZH.get(n, n)} | {ig["estimate"]:+.3f} {fmt_ci(ig["ci95"])} | {p1:.2g} | {r["assignment_value"]:+.3f} |')
        lines += ['', f'IG of the population prior (recalibrated): {res["calibrated_constant"]["ig"]["estimate"]:+.3f} '
                  f'{fmt_ci(res["calibrated_constant"]["ig"]["ci95"])}', '',
                  '| Contrast | difference of calibrated IG [95% interval] | reading |', '|---|---|---|']
        for k, c in res['contrasts'].items():
            x, y = k.split(' - ', 1)
            g = c['cal']
            lines.append(f'| {LABEL_ZH.get(x, x)} − {LABEL_ZH.get(y, y)} | {g["estimate"]:+.3f} {fmt_ci(g["ci95"])} | '
                         f'{reading_zh(g["estimate"], g["ci95"], g["p_one_sided_greater"])} |')
        pop = res['population']
        lines += ['', '## Population energy distance (descriptive: one sample per population source cell, against at most 5,000 test day-21 cells)', '',
                  '| Row | energy distance | variance ratio |', '|---|---|---|']
        for n, v in pop['rows'].items():
            lines.append(f'| {LABEL_ZH.get(n, n)} | {v["energy"]:.3f} | {v["variance_ratio"]:.3f} |')
        for blk, arm, tag in ((pop['chain_round1'], 'L-e-C', 'round 0'), (pop['chain_round1'], 'D1-C', 'round 1'),
                              (pop['chain_round2'], 'D1-C', 'round 2')):
            if f'{arm}|mean' in blk:
                lines.append(f'| {tag} (mean of three seeds) | {blk[f"{arm}|mean"]["energy"]:.3f} | '
                             f'{blk[f"{arm}|mean"]["variance_ratio"]:.3f} |')
        if 'floor' in pop['chain_round1']:
            fl = pop['chain_round1']['floor']
            lines.append(f'| finite-sample floor | {fl["energy"]:.3f} | {fl["variance_ratio"]:.3f} |')
        lines += ['', f'GT-ref: {"pass" if res["GT_ref"]["pass"] else "fail"} (largest difference {max(res["GT_ref"]["max_abs_diff"].values()):.1e}).']
    out = ROOT / 'out' / f'results-{"weinreb" if SYSTEM == "W" else "celltag"}.md'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text('\n'.join(lines) + '\n')
    log(f'report written: {out}')


# ------------------------------------------------------------------------------------------------ main


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = p.add_subparsers(dest='stage', required=True)
    sub.add_parser('genes')
    sub.add_parser('inputs')
    sub.add_parser('tokens')
    q = sub.add_parser('smoke')
    q.add_argument('--sources', type=int, default=4)
    q.add_argument('--cells', type=int, default=3)
    q = sub.add_parser('gen')
    q.add_argument('--set', required=True, choices=('sel', 'fate', 'pop'))
    q.add_argument('--mode', required=True, choices=MODES)
    q.add_argument('--cells', type=int, required=True)
    q.add_argument('--samples', type=int, required=True)
    q.add_argument('--batch', type=int, default=BATCH)
    q = sub.add_parser('decode')
    q.add_argument('--set', required=True, choices=('sel', 'fate', 'pop'))
    q.add_argument('--mode', required=True, choices=MODES)
    q.add_argument('--steps', type=int, nargs='+', required=True)
    q.add_argument('--latents', action='store_true')
    q.add_argument('--repeat', type=int, default=1)
    sub.add_parser('vqlat')
    for name in ('encode', 'steps', 'classify', 'roundtrip', 'score', 'score-late'):
        q = sub.add_parser(name)
        q.add_argument('--threads', type=int, default=8)
        if name == 'score':
            q.add_argument('--dry-run', action='store_true', help='WOT\'s arrays in place of the CellTempo rows (code-path test)')
    sub.add_parser('export')
    sub.add_parser('poolcheck')
    sub.add_parser('report')
    sub.add_parser('srclat')
    q = sub.add_parser('posthoc')
    q.add_argument('--threads', type=int, default=8)
    a = p.parse_args()
    if a.stage == 'genes':
        stage_genes()
    elif a.stage == 'inputs':
        stage_inputs()
    elif a.stage == 'tokens':
        stage_tokens()
    elif a.stage == 'smoke':
        stage_smoke(a.sources, a.cells)
    elif a.stage == 'gen':
        stage_gen(a.set, a.mode, a.cells, a.samples, a.batch)
    elif a.stage == 'decode':
        stage_decode(a.set, a.mode, a.steps, a.latents, a.repeat)
    elif a.stage == 'vqlat':
        stage_vqlat()
    elif a.stage == 'encode':
        stage_encode(a.threads)
    elif a.stage == 'steps':
        stage_steps(a.threads)
    elif a.stage == 'export':
        stage_export()
    elif a.stage == 'classify':
        stage_classify(a.threads)
    elif a.stage == 'roundtrip':
        stage_roundtrip(a.threads)
    elif a.stage == 'score':
        stage_score(a.threads, a.dry_run)
    elif a.stage == 'poolcheck':
        stage_poolcheck()
    elif a.stage == 'score-late':
        stage_score_late(a.threads)
    elif a.stage == 'report':
        stage_report()
    elif a.stage == 'srclat':
        stage_srclat()
    elif a.stage == 'posthoc':
        stage_posthoc(a.threads)


if __name__ == '__main__':
    main()
