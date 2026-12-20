#!/usr/bin/env python3
"""Population forecasting on six further time courses that the main benchmarks do not use, with the protocol of the
Veres and ZESTA benchmarks of the forecasting pipeline (``experiments.forecasting.pipeline``).

Data sets (chosen before any result by fixed criteria: raw counts at three or more time points keeping at least 100
test cells after quality control, outside the encoder and dynamics pretraining corpora): NOTCH1 cardiac
differentiation (GSE196632; wild type and NOTCH1 knockout as separate benchmarks), Oren et al. Watermelon PC9 under
osimertinib (GSE150949), MOSTA mouse organogenesis Stereo-seq (bin50 spots, one section per stage), A549 + TGFB1 EMT
time course (GSE147405) and the RENGE iPSC CRISPR screen (GSE213069).
Aissa et al. PC9 under erlotinib (GSE134839) was audited and dropped by the time-point rule.

Every benchmark is built like Veres and ZESTA in the forecasting pipeline: the authors' released cells, integer counts
mapped onto the encoder vocabulary and encoded zero-shot with the shared-space encoder (core codec n2nxe128, the call of
``experiments.states.encode_studies.build``), per-time 70 / 10 / 20 % train / validation / test cells by the ZESTA
export's rule (train_test_split seed 42, then validation / test seed 43), standardization on training cells, times in
days.

Stages (outputs under $SUPPDS_WORK, default <work>/further_time_courses):
  audit        CPU: per data set: counts, species, cells per time, vocabulary coverage (share of genes and of counts),
               corpus membership (accessions; exact count-profile matches against the encoder's training pack); Veres
               and ZESTA coverage with the same code as the reference for the drop rule
  corpus-check CPU: the per-cell corpus check of the audit on its own (used by prep)
  build        CPU: the benchmark's representation directory (representations.npz key scvi128, metadata.tsv,
               metric_standardization.npz, split_manifest.json, build.json); check: the same call reproduces the
               pipeline's Veres latents
  split        CPU: the baseline split data (the snapshot-baseline pipeline's split)
  plan         CPU: plan.json + binding.json (fine-tune commands of both arms from the pipeline's Veres commands with
               --dataset, --seed, --lr and --output-dir replaced)
  prep         CPU: a data set added after the main plan (MOSTA, EMT, RENGE), once downloaded: audit, corpus check,
               build, split, the drop rules and, if kept, its own plan
  mosta-prep   CPU: the same for MOSTA
  ft-job       GPU: one fine-tune (selection run, or a final seed at the selected learning rate), then the K = 8 test
               predictions of the selected checkpoint (written, not scored)
  select       CPU: each arm's learning rate on one benchmark from its three seed-0 runs (lowest best validation energy)
  bl-job       GPU: OT-CFM (adjacent), OT-MFM, PI-SDE, PRESCIENT (with the divergence rule); seeds as concurrent
               processes (each one a bl-run)
  wfr-job      CPU: WFR-MFM, three seeds
  score        CPU: the single test read of one benchmark: real-cell reference, one unified-evaluator call over every
               arm and seed, references (no movement, copy previous), the readings
  rescore      CPU: a second joint scoring that adds one baseline row and checks that the first read is unchanged
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time

import numpy as np

from experiments.common import paths
from experiments.common.io import now, read_json, sha

WORK = paths.repo()
W = Path(os.environ.get('SUPPDS_WORK', str(paths.work('further_time_courses'))))
CONFIGS = paths.repo('configs', 'forecasting')       # the design and the later additions (hand-written settings)
DYN = Path(os.environ.get('S2XE_DYN', str(paths.work('forecasting'))))   # the forecasting pipeline's tree (read only)
S2XE_CKPT = paths.work('encoder/shared', 'codec', 'ckpt', 's2xe.pt')
S2XE_SHA = '48667e6b8a1729ef18711c507812a29b7d86c353ed7624276277f3eb1aa74877'
CODEC = 'n2nxe128'
SPACE = W / 'space'
T1WS = SPACE / 'tier1ws'
REPS = T1WS / 'reps' / CODEC                          # CWM_PAPER_BENCH_REPRESENTATION_ROOT of every stage
ENCV2 = SPACE / 'encv2'                               # ENCV2_ROOT: split data and outputs of the snapshot baselines
FT = W / 'finetune'
JOINT = W / 'joint'
PT_DIR = DYN / 'pretrain' / 'PT-SL-s2xe+'
PT_MODEL = PT_DIR / 'dyn_steps28400' / 'model.pt'
ARMS = ('PT-SL-s2xe+', 'E-S-s2xe')                    # the pretrained model, the from-scratch control (pipeline names)
ARM_TAG = {'PT-SL-s2xe+': 'pt', 'E-S-s2xe': 'es'}
LR_GRID = ('1e-4', '3e-4', '1e-3')
SEEDS = (0, 1, 2)
SCORE_LABEL = 'temporal'
FT_STATE = 'resume_state.pt'
SMOKE = bool(os.environ.get('SUPPDS_SMOKE'))          # code-path smoke: tiny budgets on CPU under a scratch SUPPDS_WORK
if SMOKE:
    os.environ['ENCV2_P2_SMOKE'] = os.environ['EVALV3_SMOKE'] = '1'
# split rule of the ZESTA representation export (per time point: train_test_split seed 42, then validation / test
# seed 43)
SPLIT_RATIO, SPLIT_SEED = 0.7, 42

# ------------------------------------------------------------------------------------------------ data sets

RAW = paths.work('downloads')                         # downloaded GEO files: notch1/, aissa_gse134839/
OREN = paths.work('downloads', 'watermelon')
MOSTA_RAW = W / 'data' / 'mosta' / 'raw'
MOSTA_E95 = MOSTA_RAW / 'E9.5_E2S1.MOSTA.h5ad'                # written by experiments.data.fetch_mosta
MOSTA_SECTIONS = {9.5: 'E9.5_E2S1', 10.5: 'E10.5_E2S1', 11.5: 'E11.5_E1S3', 12.5: 'E12.5_E2S1', 13.5: 'E13.5_E1S4',
                  14.5: 'E14.5_E1S3', 15.5: 'E15.5_E2S1', 16.5: 'E16.5_E2S1'}   # the smallest bin50 file of each stage
DATASETS = {
    'notch1wt': {'title': 'NOTCH1 cardiac differentiation, wild type (Ye et al.; GEO GSE196632)', 'species': 'human',
                 'loader': 'notch1', 'series': 'Con', 'accession': 'GSE196632', 'assay': '10x Chromium scRNA-seq',
                 'series_rule': 'wild-type (Con) cells of days 0, 2, 5, 10, 14, 30; the knockout is its own benchmark'},
    'notch1ko': {'title': 'NOTCH1 cardiac differentiation, NOTCH1 knockout (GEO GSE196632)', 'species': 'human',
                 'loader': 'notch1', 'series': 'KO', 'accession': 'GSE196632', 'assay': '10x Chromium scRNA-seq',
                 'series_rule': 'NOTCH1-knockout (KO) cells of the same six days; never mixed with the wild type'},
    'aissa': {'title': 'PC9 lung adenocarcinoma under erlotinib (Aissa et al. 2021; GEO GSE134839)', 'species': 'human',
              'loader': 'aissa', 'accession': 'GSE134839', 'assay': 'Drop-seq',
              'series_rule': 'the paper\'s time course: untreated day 0, erlotinib days 1, 2, 4, 9, 11'},
    'watermelon': {'title': 'PC9 under osimertinib, Watermelon (Oren et al. 2021; GEO GSE150949)', 'species': 'human',
                   'loader': 'oren', 'accession': 'GSE150949', 'assay': '10x Chromium scRNA-seq',
                   'series_rule': 'the paper\'s time course: untreated day 0, osimertinib 300 nM days 3, 7, 14 (both '
                                  'replicates; day 14 = its three mCherry sort bins together, sequenced in chosen '
                                  'amounts, so the day-14 composition is set by the sort)'},
    'mosta': {'title': 'MOSTA mouse organogenesis spatiotemporal atlas (Chen et al. 2022; CNGB STDS0000058)',
              'species': 'mouse', 'loader': 'mosta', 'accession': 'STDS0000058', 'assay': 'Stereo-seq, bin50 spots',
              'series_rule': 'one bin50 section per stage E9.5-E16.5 (the smallest file of each stage); a spot mixes '
                             'cells (as the bins of ZESTA)'},
    'emt': {'title': 'A549 lung adenocarcinoma + TGFB1, EMT time course (Cook and Vanderhyden 2020; GEO GSE147405)',
            'species': 'human', 'loader': 'emt', 'accession': 'GSE147405', 'assay': '10x Chromium scRNA-seq',
            'series_rule': ('the TGFB1 induction series 0 h, 8 h, 1 d, 3 d, 7 d (days 0, 1/3, 1, 3, 7); withdrawal samples '
                            'excluded')},
    'renge': {'title': 'human iPSC scCRISPR screen of 23 TFs, days 2-5 (Ishikawa et al. 2023, RENGE; GEO GSE213069)',
              'species': 'human', 'loader': 'renge', 'accession': 'GSE213069', 'assay': '10x Chromium 5prime + CRISPR',
              'series_rule': ('days 2, 3, 4, 5 after transduction, all Cell Ranger-called cells of each day pooled (23 TF '
                              'knockouts and controls mixed); gRNA assignments not used')},
}


def log(msg):
    print(f'[further-time-courses {time.strftime("%H:%M:%S")}] {msg}', flush=True)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=1, default=str) + '\n')
    tmp.replace(path)


def git_head(path):
    return subprocess.run(['git', '-C', str(path), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()


def environment():
    import platform
    out = {'python': platform.python_version(), 'host': os.uname().nodename, 'utc': now(),
           'slurm_job': os.environ.get('SLURM_JOB_ID'), 'threads': os.environ.get('OMP_NUM_THREADS')}
    for mod in ('numpy', 'scipy', 'torch', 'pandas', 'anndata'):
        try:
            out[mod] = __import__(mod).__version__
        except ImportError:
            pass
    return out


def run(argv, env, log_path, cwd=WORK):
    log(f'run: {shlex.join(str(a) for a in argv)}')
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, 'a') as handle:
        handle.write(f'===== {now()} {shlex.join(str(a) for a in argv)}\n')
        handle.flush()
        rc = subprocess.run([str(a) for a in argv], env=env, cwd=cwd, stdout=handle, stderr=subprocess.STDOUT).returncode
    if rc:
        raise SystemExit(f'failed ({rc}): see {log_path}')


# ------------------------------------------------------------------------------------------------ loaders


def read_dense_genes_by_cells(path, sep=','):
    """Gene-by-cell dense text matrix (gzip) -> (cells x genes CSR float64, cell names, gene names), line by line."""
    import gzip
    import scipy.sparse as sp
    indptr, indices, data, genes = [0], [], [], []
    with gzip.open(path, 'rt') as f:
        cells = [h.strip().strip('"') for h in f.readline().rstrip('\n').split(sep)[1:]]
        for line in f:
            name, rest = line.rstrip('\n').split(sep, 1)
            v = np.array(rest.split(sep), dtype=np.float64) if sep != ',' else np.fromstring(rest, sep=',', dtype=np.float64)
            if len(v) != len(cells):
                raise SystemExit(f'{path}: row {name}: {len(v)} values for {len(cells)} cells')
            nz = np.flatnonzero(v)
            indices.append(nz.astype(np.int32))
            data.append(v[nz])
            indptr.append(indptr[-1] + len(nz))
            genes.append(name.strip('"'))
    m = sp.csr_matrix((np.concatenate(data), np.concatenate(indices), np.array(indptr, dtype=np.int64)),
                      shape=(len(genes), len(cells)))
    return m.T.tocsr(), cells, genes


LOADER_NOTES = {}


def load_notch1(series):
    """GSE196632: the authors' released matrix (25,000 cells x 18,999 genes, gene x cell CSV) holds Seurat
    log-normalized values log1p(count / nCount_RNA * 1e4); the integer counts are recovered exactly with the metadata's
    nCount_RNA (largest deviation from an integer must stay below 1e-6) and rounded.  The matrix lacks the
    mitochondrial genes and keeps about 78 % of each cell's nCount_RNA; recorded as a limitation.  One series."""
    import pandas as pd
    d = RAW / 'notch1'
    x, cells, genes = read_dense_genes_by_cells(d / 'GSE196632_counts.csv.gz')
    meta = pd.read_csv(d / 'GSE196632_metadata.csv.gz', index_col=0)
    ids = [c[:c.rfind('.')] + '-' + c[c.rfind('.') + 1:] if '.' in c else c for c in cells]   # R's make.names: -1 -> .1
    if list(meta.index.astype(str)) != ids:
        if set(meta.index.astype(str)) != set(ids):
            raise SystemExit('GSE196632: matrix columns and metadata rows differ')
        meta = meta.loc[ids]
    n_umi = meta['nCount_RNA'].to_numpy(float)
    rows = np.repeat(np.arange(x.shape[0]), np.diff(x.indptr))
    x.data = np.expm1(x.data) * n_umi[rows] / 1e4
    dev = float(np.abs(x.data - np.rint(x.data)).max()) if x.nnz else 0.0
    if dev > 1e-6:
        raise SystemExit(f'GSE196632: counts not exactly recoverable (largest deviation {dev})')
    x.data = np.rint(x.data)
    kept = np.asarray(x.sum(1)).ravel() / n_umi
    LOADER_NOTES['notch1'] = {'recovery': 'count = expm1(value) * nCount_RNA / 1e4, rounded',
                              'largest_deviation_from_integer': dev,
                              'share_of_nCount_RNA_in_matrix_median': float(np.median(kept)),
                              'share_of_nCount_RNA_in_matrix_q05': float(np.quantile(kept, 0.05)),
                              'mitochondrial_genes_in_matrix': int(sum(g.upper().startswith('MT-') for g in genes))}
    keep = np.flatnonzero(meta['condition'].astype(str).to_numpy() == series)
    m = meta.iloc[keep]
    day = m['sample'].astype(str).str.extract(r'D(\d+)$')[0].astype(float).to_numpy()
    obs = pd.DataFrame({'source_cell': np.array(ids)[keep], 'time': day, 'cell_type': m['cell_type'].astype(str).to_numpy(),
                        'sample': m['sample'].astype(str).to_numpy(), 'condition': m['condition'].astype(str).to_numpy()})
    inputs = {p.name: sha(p) for p in sorted(d.glob('GSE196632_*'))}
    LOADER_NOTES['notch1']['share_of_nCount_RNA_in_matrix_median_series'] = float(np.median(kept[keep]))
    return x[keep], genes, obs, inputs


def load_aissa():
    """GSE134839: six Drop-seq digital expression files (genes x cells, tab), one per day; every released cell."""
    import pandas as pd
    import scipy.sparse as sp
    d = RAW / 'aissa_gse134839'
    files = sorted(d.glob('GSM*_D*.dge.txt.gz'), key=lambda p: int(p.name.split('_D')[1].split('.')[0]))
    mats, obs, gene_sets = [], [], []
    for f in files:
        day = float(f.name.split('_D')[1].split('.')[0])
        x, cells, genes = read_dense_genes_by_cells(f, sep='\t')
        mats.append((x, genes))
        gene_sets.append(genes)
        obs.append(pd.DataFrame({'source_cell': [f'D{day:g}_{c}' for c in cells], 'time': day,
                                 'cell_type': 'control' if day == 0 else 'erlotinib', 'sample': f.name.split('.')[0],
                                 'condition': 'control' if day == 0 else 'erlotinib'}))
    union = sorted(set().union(*gene_sets))
    col = {g: i for i, g in enumerate(union)}
    blocks = []
    for x, genes in mats:
        idx = np.array([col[g] for g in genes])
        coo = x.tocoo()
        blocks.append(sp.csr_matrix((coo.data, (coo.row, idx[coo.col])), shape=(x.shape[0], len(union))))
    inputs = {p.name: sha(p) for p in files}
    return sp.vstack(blocks).tocsr(), union, pd.concat(obs, ignore_index=True), inputs


def load_oren():
    """GSE150949: the authors' released PC9 matrix (gene x cell CSV, integer counts) and metadata; every cell."""
    import pandas as pd
    meta = pd.read_csv(OREN / 'GSE150949_metaData_with_lineage.txt.gz', sep='\t', dtype={'lineage_barcode': str})
    x, cells, genes = read_dense_genes_by_cells(OREN / 'GSE150949_pc9_count_matrix.csv.gz')
    if list(meta.index.astype(str)) != cells:
        raise SystemExit('GSE150949: metadata rows and matrix columns differ')
    sample = meta['sample_name'].astype(str).to_numpy()
    obs = pd.DataFrame({'source_cell': [f'{s}-{c}' for s, c in zip(sample, cells)],
                        'time': meta['time_point'].astype(float).to_numpy(),
                        'cell_type': meta['sample_type'].astype(str).to_numpy(), 'sample': sample,
                        'condition': np.where(meta['time_point'].astype(float).to_numpy() == 0, 'untreated', 'osimertinib')})
    inputs = {p.name: sha(p) for p in sorted(OREN.glob('GSE150949_*'))}
    return x, genes, obs, inputs


def mosta_files():
    return {t: (MOSTA_E95 if t == 9.5 else MOSTA_RAW / f'{s}.MOSTA.h5ad') for t, s in MOSTA_SECTIONS.items()}


def load_mosta(codec=None):
    """MOSTA bin50 sections (layers['count'], integer): one per stage; each section is mapped onto the vocabulary on its
    own (sections differ in their gene lists), so this loader returns vocabulary columns when a codec is given."""
    import anndata as ad
    import pandas as pd
    import scipy.sparse as sp
    blocks, obs, inputs, genes_out = [], [], {}, None
    per_section = {}
    for t, path in mosta_files().items():
        a = ad.read_h5ad(path)
        x = a.layers['count'].tocsr().astype(np.float64)
        genes = [str(g) for g in a.var_names]
        label = next((c for c in ('annotation', 'cell_type', 'celltype') if c in a.obs.columns), None)
        xy = np.asarray(a.obsm['spatial'], dtype=np.float32) if 'spatial' in a.obsm else np.full((a.n_obs, 2), np.nan)
        obs.append(pd.DataFrame({'source_cell': [f'{MOSTA_SECTIONS[t]}:{c}' for c in a.obs_names.astype(str)], 'time': t,
                                 'cell_type': a.obs[label].astype(str).to_numpy() if label else 'na',
                                 'sample': MOSTA_SECTIONS[t], 'condition': 'embryo',
                                 'spatial_x': xy[:, 0], 'spatial_y': xy[:, 1]}))
        per_section[MOSTA_SECTIONS[t]] = {'bins': int(a.n_obs), 'genes': len(genes)}
        if codec is not None:
            blocks.append(codec.map_counts(x, genes).astype(np.float64))
            genes_out = list(codec.genes)
        else:
            blocks.append((x, genes))
        inputs[path.name] = sha(path)
    if codec is None:
        union = sorted(set().union(*[set(g) for _, g in blocks]))
        col = {g: i for i, g in enumerate(union)}
        mats = []
        for x, genes in blocks:
            idx = np.array([col[g] for g in genes])
            coo = x.tocoo()
            mats.append(sp.csr_matrix((coo.data, (coo.row, idx[coo.col])), shape=(x.shape[0], len(union))))
        return sp.vstack(mats).tocsr(), union, pd.concat(obs, ignore_index=True), inputs
    return sp.vstack(blocks).tocsr(), genes_out, pd.concat(obs, ignore_index=True), inputs


EMT_RAW = W / 'data' / 'emt' / 'raw'
EMT_TIMES = {'0d': 0.0, '8h': 1.0 / 3.0, '1d': 1.0, '3d': 3.0, '7d': 7.0}   # the TGFB1 induction series


def load_emt():
    """GSE147405 A549 + TGFB1: the released UMI matrix (gene x cell CSV, integer) and metadata; the induction samples
    (Time 0d, 8h, 1d, 3d, 7d) only, the withdrawal samples (_rm) excluded."""
    import pandas as pd
    meta = pd.read_csv(EMT_RAW / 'GSE147405_A549_TGFB1_TimeCourse_metadata.csv.gz', index_col=0)
    x, cells, genes = read_dense_genes_by_cells(EMT_RAW / 'GSE147405_A549_TGFB1_TimeCourse_UMI_matrix.csv.gz')
    if list(meta.index.astype(str)) != cells:
        if set(meta.index.astype(str)) != set(cells):
            raise SystemExit('GSE147405: matrix columns and metadata rows differ')
        meta = meta.loc[cells]
    label = meta['Time'].astype(str).to_numpy()
    keep = np.flatnonzero(np.isin(label, list(EMT_TIMES)))
    m = meta.iloc[keep]
    LOADER_NOTES['emt'] = {'time_labels_all': meta['Time'].value_counts().to_dict(),
                           'kept_labels': {k: EMT_TIMES[k] for k in EMT_TIMES},
                           'excluded_withdrawal': {k: int(v) for k, v in meta['Time'].value_counts().items()
                                                   if k not in EMT_TIMES},
                           'doublet_labels': meta['Doublet'].value_counts().to_dict()}
    obs = pd.DataFrame({'source_cell': np.array(cells)[keep], 'time': [EMT_TIMES[t] for t in label[keep]],
                        'cell_type': m['Time'].astype(str).to_numpy(), 'sample': m['Sample'].astype(str).to_numpy(),
                        'condition': 'TGFB1'})
    inputs = {p.name: sha(p) for p in sorted(EMT_RAW.glob('GSE147405_*'))}
    return x[keep], genes, obs, inputs


RENGE_RAW = W / 'data' / 'renge' / 'raw'
RENGE_DAYS = (2.0, 3.0, 4.0, 5.0)


def load_renge():
    """GSE213069: each day's Cell Ranger matrix (the called cells) read from its archive; the Gene Expression features only
    (the 50 CRISPR Guide Capture features are dropped); every cell of each day (the pooled screen); symbols as genes."""
    import gzip
    import io
    import tarfile
    import pandas as pd
    import scipy.io
    import scipy.sparse as sp
    mats, obs, gene_lists, notes = [], [], [], {}
    for day in RENGE_DAYS:
        path = RENGE_RAW / f'GSE213069_day{int(day)}.tar.gz'
        with tarfile.open(path) as t:
            names = {mm.name.split('/')[-1]: mm for mm in t.getmembers() if mm.isfile()}
            bc = gzip.decompress(t.extractfile(names['barcodes.tsv.gz']).read()).decode().split()
            feat = [ln.split('\t') for ln in gzip.decompress(t.extractfile(names['features.tsv.gz']).read()).decode()
                    .strip().split('\n')]
            m = scipy.io.mmread(io.BytesIO(gzip.decompress(t.extractfile(names['matrix.mtx.gz']).read()))).tocsr()
        ge = np.array([f[2] == 'Gene Expression' for f in feat])
        x = m[ge].T.tocsr().astype(np.float64)
        genes = [f[1] for f in feat if f[2] == 'Gene Expression']
        mats.append(x)
        gene_lists.append(genes)
        notes[f'day{int(day)}'] = {'cells': len(bc), 'features': len(feat), 'gene_expression_features': int(ge.sum()),
                                   'guide_features_dropped': int((~ge).sum())}
        obs.append(pd.DataFrame({'source_cell': [f'd{int(day)}_{b}' for b in bc], 'time': day, 'cell_type': 'pooled',
                                 'sample': f'day{int(day)}', 'condition': 'scCRISPR pool'}))
    if any(g != gene_lists[0] for g in gene_lists):
        raise SystemExit('GSE213069: the days have different feature lists')
    LOADER_NOTES['renge'] = notes
    inputs = {p.name: sha(p) for p in sorted(RENGE_RAW.glob('GSE213069_*'))}
    return sp.vstack(mats).tocsr(), gene_lists[0], pd.concat(obs, ignore_index=True), inputs


def load_dataset(name):
    spec = DATASETS[name]
    if spec['loader'] == 'notch1':
        return load_notch1(spec['series'])
    if spec['loader'] == 'aissa':
        return load_aissa()
    if spec['loader'] == 'oren':
        return load_oren()
    if spec['loader'] == 'mosta':
        return load_mosta()
    if spec['loader'] == 'emt':
        return load_emt()
    if spec['loader'] == 'renge':
        return load_renge()
    raise SystemExit(name)


def integer_check(x, name):
    dev = float(np.abs(x.data - np.rint(x.data)).max()) if x.nnz else 0.0
    if dev > 0 or (x.nnz and x.data.min() < 0):
        raise SystemExit(f'{name}: the counts are not non-negative integers (max deviation {dev})')


def codec():
    from cellworldmodel.foundation.codec import build_codec
    from experiments.common.weights import encoder_checkpoint, gene_vocabulary, same_codec_checkpoint, same_weights
    if not same_weights(S2XE_CKPT, S2XE_SHA):
        raise SystemExit('the encoder checkpoint differs from its recorded sha256')
    c = build_codec(CODEC, device='cpu', checkpoint=encoder_checkpoint(), gene_vocab=gene_vocabulary())
    if not same_codec_checkpoint(c.identity(), S2XE_SHA):
        raise SystemExit('the registered codec checkpoint differs')
    return c


def coverage(x, genes, c):
    """Vocabulary coverage of a count matrix with the codec's own mapping (map_counts, upper-case symbol or human
    alias, duplicate slots summed): genes mapped, vocabulary slots filled, per-cell share of counts on mapped genes."""
    audit = {}
    from cellworldmodel.foundation.codec import map_to_vocabulary
    xv = map_to_vocabulary(x, genes, c.gene_to_id, len(c.genes), audit)
    total = np.asarray(x.sum(1)).ravel()
    mapped = np.asarray(xv.sum(1)).ravel()
    share = mapped / np.maximum(total, 1e-12)
    expressed = np.asarray((x > 0).sum(0)).ravel() > 0
    lookup = c.gene_to_id
    expressed_mapped = sum(1 for g, e in zip(genes, expressed) if e and str(g).upper() in lookup)
    return {'source_genes': len(genes), 'source_genes_mapped': audit['mapped_source_columns'],
            'share_of_genes_mapped': audit['mapped_source_columns'] / max(len(genes), 1),
            'expressed_genes': int(expressed.sum()), 'expressed_genes_mapped': int(expressed_mapped),
            'share_of_expressed_genes_mapped': expressed_mapped / max(int(expressed.sum()), 1),
            'vocabulary_slots_filled': audit['unique_target_slots'], 'vocabulary_size': len(c.genes),
            'colliding_slots': audit['colliding_target_slots'],
            'share_of_counts_mapped_total': float(mapped.sum() / max(total.sum(), 1e-12)),
            'share_of_counts_mapped_cell_median': float(np.median(share)),
            'share_of_counts_mapped_cell_q05': float(np.quantile(share, 0.05)),
            'cells_with_zero_vocabulary_counts': int((mapped <= 0).sum())}, xv


# ------------------------------------------------------------------------------------------------ audit (CPU)

PACK = paths.work('encoder/shared', 'codec', 'data', 'corpus')   # the encoder's training pack (its pack.json sha256 below)
PACK_SHA = '4cd6fd80a99404f597eb16d50167367cddbe9bb279571cbaafa0e94afce674ab'
# the dynamics pretraining corpus (the six time-series studies of the encoder corpus plus scLTdb Ratz 2022 and
# Marsolier 2022)
DYNAMICS_CORPUS = ('E-MTAB-6967', 'GSE106340', 'GSE115943_C1', 'GSE115943_C2', 'GSE132188', 'tome-mouse',
                   'scLTdb:Ratz_2022', 'scLTdb:Marsolier_2022')
VERES_RAW = paths.work('downloads', 'veres', 'Stage_5.all.processed_counts.tsv.gz')   # GEO processed counts, stage 5
ZESTA_H5AD = paths.data('external', 'zesta', 'spatial_sixtime_slice_stereoseq.h5ad')   # the STOmicsDB file


def c1_module():
    """The count-splitting codec module (through the alternative-objectives module, which configures it): the external
    gene mapping the encoder's training pack used."""
    os.environ.setdefault('ENCV2_ROOT', str(W / 'scratch' / 'unused-objectives-root'))
    from experiments.encoder import alternative_objectives as E
    return E.C1


def row_hash(indices, data, a, b):
    h = hashlib.blake2b(digest_size=16)
    h.update(np.asarray(indices[a:b], dtype=np.int16).tobytes())
    h.update(np.asarray(data[a:b], dtype=np.uint16).tobytes())
    return h.hexdigest()


def corpus_matches(xv_list):
    """Exact count-profile matches between the audited cells (vocabulary CSR through the pack's own mapping, sorted
    indices, integer counts) and every row of the encoder's training pack (train, val, valx): candidates by (nnz,
    total), then a hash of indices and counts.  The pack is read in sequential chunks of 100,000 rows (np.fromfile with
    offsets; no memmap: random page reads on a network file system are slow).  Returns {name: {splits, leaves}}."""
    if sha(PACK / 'pack.json') != PACK_SHA:
        raise SystemExit('the encoder pack record differs from the recorded sha256')
    leaf_name = {v: k for k, v in read_json(PACK / 'pack.json')['leaf_code'].items()}
    mine = {}
    for name, xv in xv_list.items():
        xv = xv.tocsr()
        xv.sort_indices()
        if xv.nnz and (np.abs(xv.data - np.rint(xv.data)).max() > 0 or xv.data.max() > 65535):
            raise SystemExit(f'{name}: mapped counts are not uint16 integers')
        nnz, tot = np.diff(xv.indptr).astype(np.int64), np.asarray(xv.sum(1)).ravel().astype(np.int64)
        ind, dat = xv.indices.astype(np.int16), np.rint(xv.data).astype(np.uint16)
        hashes = {}
        for i in range(xv.shape[0]):
            hashes.setdefault(row_hash(ind, dat, xv.indptr[i], xv.indptr[i + 1]), []).append(i)
        mine[name] = {'pairs': np.unique(nnz * (1 << 40) + tot), 'hashes': hashes}
    out = {name: {'splits': {}, 'leaves': {}} for name in mine}
    step = 100_000
    for split in ('train', 'val', 'valx'):
        indptr = np.load(PACK / f'{split}_indptr.npy').astype(np.int64)
        meta = np.load(PACK / f'{split}_meta.npz')
        leaf = meta['leaf'] if 'leaf' in meta.files else None
        n_rows = len(indptr) - 1
        res = {name: {'candidates_by_nnz_and_total': 0, 'exact_matches': 0} for name in mine}
        with open(PACK / f'{split}_indices.int16', 'rb') as fi, open(PACK / f'{split}_data.uint16', 'rb') as fd:
            for a in range(0, n_rows, step):
                b = min(a + step, n_rows)
                lo, hi = int(indptr[a]), int(indptr[b])
                fi.seek(2 * lo)
                fd.seek(2 * lo)
                ind = np.fromfile(fi, dtype=np.int16, count=hi - lo)
                dat = np.fromfile(fd, dtype=np.uint16, count=hi - lo)
                ptr = indptr[a:b + 1] - lo
                nnz = np.diff(ptr)
                tot = np.zeros(b - a, dtype=np.int64)
                nz = nnz > 0
                if nz.any():
                    tot[nz] = np.add.reduceat(dat.astype(np.int64), ptr[:-1][nz])
                pairs = nnz * (1 << 40) + tot
                for name, m in mine.items():
                    cand = np.flatnonzero(np.isin(pairs, m['pairs']))
                    res[name]['candidates_by_nnz_and_total'] += int(len(cand))
                    for r in cand:
                        hits = m['hashes'].get(row_hash(ind, dat, ptr[r], ptr[r + 1]))
                        if hits:
                            res[name]['exact_matches'] += len(hits)
                            lf = leaf_name.get(int(leaf[a + r]), str(int(leaf[a + r]))) if leaf is not None else '?'
                            out[name]['leaves'][lf] = out[name]['leaves'].get(lf, 0) + len(hits)
        for name in mine:
            out[name]['splits'][split] = {'pack_rows': int(n_rows), **res[name]}
        log(f'corpus check {split}: {json.dumps({n: out[n]["splits"][split] for n in out})}')
    return out


def stage_corpus_check(args):
    """CPU: the per-cell corpus check of the audit for the given data sets (the audit JSONs exist)."""
    C1 = c1_module()
    mapped = {}
    for name in args.datasets:
        x, genes, obs, inputs = load_dataset(name)
        xv, _, _ = C1.map_to_vocab(x, genes)
        mapped[name] = xv
    tw = C1.load_target('W')                         # positive control: Weinreb target-pack rows (the eval leaf's source)
    mapped['positive-control-W'] = tw['counts'][np.arange(3000)]
    res = corpus_matches(mapped)
    write_json(W / 'audit' / 'corpus-positive-control.json', {'utc': now(), 'rows': 'first 3,000 rows of the W target pack',
                                                              'expect': 'matches in the train split, leaf eval:Weinreb_2020, '
                                                                        'for the rows that are fit cells', **res.pop('positive-control-W')})
    for name, r in res.items():
        p = W / 'audit' / f'{name}.json'
        rec = read_json(p)
        rec['corpus_check'] = {'pack': str(PACK / 'pack.json'), 'pack_sha256': PACK_SHA, 'rule': corpus_matches.__doc__,
                               **r, 'utc': now(),
                               'dynamics_corpus_note': 'the dynamics pretraining corpus cells are rows of the same pack '
                                                       f'(leaves {", ".join(DYNAMICS_CORPUS)})'}
        write_json(p, rec)


def per_time_counts(obs):
    t = obs['time'].astype(float)
    n = t.value_counts().sort_index()
    return {f'{k:g}': int(v) for k, v in n.items()}


def expected_test(n):
    """Test cells of a time point under the ZESTA exporter's split (30 % held, two thirds of it test)."""
    from sklearn.model_selection import train_test_split
    ids = np.arange(n)
    if n < 5:
        return 0
    _, hold = train_test_split(ids, test_size=1 - SPLIT_RATIO, random_state=SPLIT_SEED, shuffle=True)
    _, te = train_test_split(hold, test_size=2 / 3, random_state=SPLIT_SEED + 1, shuffle=True)
    return int(len(te))


def reference_coverage(c):
    """Veres (its full processed GEO matrix, before the ortholog filter of veres_ortholog.h5ad) and ZESTA (the counts
    layer of the file the benchmark encodes), with the same coverage code: the reference of the drop rule."""
    import anndata as ad
    import gzip
    import scipy.sparse as sp
    out = {}
    with gzip.open(VERES_RAW, 'rt') as f:
        genes = f.readline().rstrip('\n').split('\t')[1:]
        indptr, indices, data = [0], [], []
        for line in f:
            v = np.array(line.rstrip('\n').split('\t')[1:], dtype=np.float64)
            nz = np.flatnonzero(v)
            indices.append(nz.astype(np.int32))
            data.append(v[nz])
            indptr.append(indptr[-1] + len(nz))
    xv = sp.csr_matrix((np.concatenate(data), np.concatenate(indices), np.array(indptr)), shape=(len(indptr) - 1, len(genes)))
    out['veres'], _ = coverage(xv, genes, c)
    out['veres'].update(file=str(VERES_RAW), sha256=sha(VERES_RAW), cells=int(xv.shape[0]),
                        note='GEO processed counts of all Veres stage-5 cells (the file veres_ortholog.h5ad was cut from)')
    a = ad.read_h5ad(ZESTA_H5AD)
    out['zesta'], _ = coverage(a.layers['counts'].tocsr().astype(np.float64), [str(g) for g in a.var_names], c)
    out['zesta'].update(file=str(ZESTA_H5AD), sha256=sha(ZESTA_H5AD), cells=int(a.n_obs),
                        note='zebrafish symbols, upper-cased onto the mouse-human vocabulary')
    return out


def stage_audit(args):
    """CPU: the data audit, one JSON per data set plus the reference coverage; reads the inputs only."""
    c = codec()
    C1 = c1_module()
    ref_path = W / 'audit' / 'reference-coverage.json'
    if not ref_path.exists():
        write_json(ref_path, {'utc': now(), **reference_coverage(c), 'environment': environment()})
    mapped_for_check = {}
    for name in args.datasets:
        out_path = W / 'audit' / f'{name}.json'
        if out_path.exists() and not args.redo:
            log(f'{out_path} exists')
            continue
        started = time.time()
        try:
            x, genes, obs, inputs = load_dataset(name)
            integer_check(x, name)
        except SystemExit as e:
            write_json(out_path, {'utc': now(), 'dataset': name, **DATASETS[name], 'error': str(e)})
            log(f'{name}: {e}')
            continue
        cov, _ = coverage(x, genes, c)
        total = np.asarray(x.sum(1)).ravel()
        nnz = np.diff(x.indptr)
        xv_pack, _, _ = C1.map_to_vocab(x, genes)
        mapped_for_check[name] = xv_pack
        per_time = per_time_counts(obs)
        rec = {'utc': now(), 'dataset': name, **DATASETS[name], 'inputs_sha256': inputs,
               'cells': int(x.shape[0]), 'genes': len(genes), 'integer_counts': True,
               'cells_per_time': per_time, 'expected_test_cells_per_time': {k: expected_test(v) for k, v in per_time.items()},
               'time_points': len(per_time),
               'counts_per_cell': {'median': float(np.median(total)), 'q05': float(np.quantile(total, 0.05)),
                                   'min': float(total.min())},
               'genes_per_cell': {'median': float(np.median(nnz)), 'q05': float(np.quantile(nnz, 0.05)), 'min': int(nnz.min())},
               'per_time_cell_types': {f'{t:g}': obs[obs['time'] == t]['cell_type'].value_counts().head(12).to_dict()
                                       for t in sorted(obs['time'].unique())},
               'coverage': cov, 'loader_notes': LOADER_NOTES.get(DATASETS[name]['loader']),
               'seconds': round(time.time() - started, 1)}
        if LOADER_NOTES.get(DATASETS[name]['loader'], {}).get('share_of_nCount_RNA_in_matrix_median_series'):
            rec['coverage']['share_of_counts_mapped_vs_nCount_RNA_median'] = (
                cov['share_of_counts_mapped_cell_median'] *
                LOADER_NOTES[DATASETS[name]['loader']]['share_of_nCount_RNA_in_matrix_median_series'])
        write_json(out_path, rec)
        log(f'{name}: {x.shape}, {per_time}, coverage {cov["vocabulary_slots_filled"]} slots, '
            f'count share {cov["share_of_counts_mapped_cell_median"]:.3f}')
    if mapped_for_check and not args.skip_corpus:
        res = corpus_matches(mapped_for_check)
        for name, r in res.items():
            p = W / 'audit' / f'{name}.json'
            rec = read_json(p)
            rec['corpus_check'] = {'pack': str(PACK / 'pack.json'), 'pack_sha256': PACK_SHA,
                                   'rule': corpus_matches.__doc__, **r,
                                   'dynamics_corpus_note': 'the dynamics pretraining corpus cells are rows of the same '
                                                           f'pack (leaves {", ".join(DYNAMICS_CORPUS)})'}
            write_json(p, rec)


# ------------------------------------------------------------------------------------------------ build (CPU)

GENC_ROWS = 512


def rep_dir(name):
    return REPS / name


def split_cells(times):
    """The ZESTA exporter's split: per time point train_test_split(ids, test_size 0.3, seed 42), then the held-out part
    train_test_split(test_size 2/3, seed 43) into validation and test; time points with fewer than 5 cells train only."""
    from sklearn.model_selection import train_test_split
    split = np.empty(len(times), dtype=object)
    for t in sorted(np.unique(times)):
        ids = np.flatnonzero(times == t)
        if len(ids) < 5:
            split[ids] = 'train'
            continue
        tr, hold = train_test_split(ids, test_size=1 - SPLIT_RATIO, random_state=SPLIT_SEED, shuffle=True)
        va, te = train_test_split(hold, test_size=2 / 3, random_state=SPLIT_SEED + 1, shuffle=True)
        split[tr], split[va], split[te] = 'train', 'val', 'test'
    return split


def stage_build(args):
    """CPU: one benchmark's representation directory in the layout and with the call of
    experiments.states.encode_studies.build (codec.prepare_counts + codec.encode on CPU); QC = the authors' released
    cells, minus cells without any count on the vocabulary."""
    import pandas as pd
    from experiments.states.encode_studies import encoder_block, standardization
    c = codec()
    gate_path = W / 'gates' / 'genc-veres.json'
    if not gate_path.exists():                      # check: this call reproduces the pipeline's Veres latents
        from experiments.states import encode_studies as R
        x, genes = R.load_expression('veres', verify=False)
        rows = np.arange(GENC_ROWS)
        vals, mg = c.prepare_counts(x[rows], genes)
        z = c.encode(vals, mg)
        ref = np.load(DYN / 'space' / 'full' / 'reps' / CODEC / 'veres' / 'representations.npz')['scvi128'][rows]
        g = {'rows': GENC_ROWS, 'max_abs_diff': float(np.abs(z - ref).max()), 'tol': 1e-4,
             'reference': str(DYN / 'space' / 'full' / 'reps' / CODEC / 'veres' / 'representations.npz')}
        g['pass'] = g['max_abs_diff'] <= g['tol']
        write_json(gate_path, {'utc': now(), **g})
        if not g['pass']:
            raise SystemExit(f'G-enc failed: {g}')
        log(f'G-enc {g["max_abs_diff"]:.2e}')
    for name in args.datasets:
        out = rep_dir(name)
        if (out / 'build.json').exists():
            log(f'{out} exists')
            continue
        started = time.time()
        if DATASETS[name]['loader'] == 'mosta':
            x, genes, obs, inputs = load_mosta(codec=c)      # already on the vocabulary, section by section
        else:
            x, genes, obs, inputs = load_dataset(name)
        integer_check(x, name)
        vals, mapped_genes = c.prepare_counts(x, genes)
        vocab_total = np.asarray(vals.sum(1)).ravel()
        keep = np.flatnonzero(vocab_total > 0)
        dropped = int(len(vocab_total) - len(keep))
        obs = obs.iloc[keep].reset_index(drop=True)
        vals = vals[keep]
        times = obs['time'].astype(float).to_numpy()
        split = split_cells(times)
        z = c.encode(vals, mapped_genes)
        if z.shape != (len(obs), c.latent_dim) or not np.isfinite(z).all():
            raise SystemExit(f'{name}: bad latent {z.shape}')
        meta = pd.DataFrame({'cell_id': np.arange(len(obs), dtype=np.int64), 'time': times,
                             'cell_type': obs['cell_type'].astype(str).to_numpy(), 'dataset': name, 'split': split})
        for col in ('sample', 'condition', 'source_cell', 'spatial_x', 'spatial_y'):
            if col in obs.columns:
                meta[col] = obs[col].to_numpy()
        mu, sd = standardization(z, split.astype(str))
        tmp = REPS / f'.{name}.tmp'
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
        np.savez(tmp / 'representations.npz', scvi128=z, latent=z)
        meta.to_csv(tmp / 'metadata.tsv', sep='\t', index=False)
        np.savez(tmp / 'metric_standardization.npz', mean=mu[0], std=sd[0])
        spec = {'name': CODEC, 'options': {}, 'key': CODEC}
        counts = {f'{s}_t{t:g}': int(((split == s) & (times == t)).sum()) for t in sorted(np.unique(times))
                  for s in ('train', 'val', 'test')}
        write_json(tmp / 'split_manifest.json', {
            'dataset': name, 'n_cells': int(len(meta)), 'dim': int(z.shape[1]),
            'encoder': encoder_block(c, spec, REPS), 'codec': {'identity': c.identity(), 'spec': spec},
            'representation_note': (f'{DATASETS[name]["title"]}: the authors\' released cells in source order minus '
                                    'cells without vocabulary counts; coordinates are the shared-space latents '
                                    '(zero-shot) written through codec.encode as encode_studies.py; the array key '
                                    '"scvi128" is the adapter\'s fixed name.'),
            'split_rule': split_cells.__doc__, 'counts': counts})
        write_json(tmp / 'build.json', {'utc': now(), 'dataset': name, 'inputs_sha256': inputs,
                                        'loader_notes': LOADER_NOTES.get(DATASETS[name]['loader']),
                                        'seconds': round(time.time() - started, 1), 'shape': list(z.shape),
                                        'cells_dropped_no_vocabulary_counts': dropped,
                                        'mapped_genes': int(len(mapped_genes)), 'counts': counts,
                                        'representations_sha256': sha(tmp / 'representations.npz'),
                                        'metadata_sha256': sha(tmp / 'metadata.tsv'),
                                        'metric_standardization_sha256': sha(tmp / 'metric_standardization.npz'),
                                        'environment': environment()})
        tmp.rename(out)
        log(f'{name}: {z.shape} in {time.time() - started:.0f}s; dropped {dropped}; {counts}')


def stage_split(args):
    """CPU: the snapshot-baseline pipeline's split (split_data_export.export_one with reuse_export_statistics, as for
    ZESTA)."""
    E = baseline_modules()
    E.use('q')
    for name in args.datasets:
        E.P2.split('s2xe', name)


# ------------------------------------------------------------------------------------------------ baselines


def baseline_modules():
    """The SDE-baseline driver (and through it the snapshot-baseline pipeline) with a space 'q' for these benchmarks
    (the forecasting pipeline's baseline_modules pattern): every new benchmark takes ZESTA's accepted baseline commands
    (one runtime with the generic PI-SDE branch and the generic PRESCIENT driver; the five frameworks' settings are the
    same on all three accepted benchmarks once paths are masked), with only the representation, split data and output
    paths replaced; PI-SDE's --benchmark name is set to the benchmark (generic branch either way); PRESCIENT with lr
    0.0025 (the setting that fixed its divergence on ZESTA) as framework 'prescient-lr0.0025' for the divergence
    rule."""
    os.environ.setdefault('EVALV3_ROOT', str(W / 'evalv3'))     # the driver's own trees are never written from here
    os.environ['ENCV2_ROOT'] = str(ENCV2)
    os.environ['CWM_BOTTLENECK_ROOT'] = str(ENCV2)
    os.environ['CWM_TIER1_WORKSPACE'] = str(T1WS)
    os.environ['S2XE_CKPT'] = str(S2XE_CKPT)
    os.environ.pop('EVALV3_FOLD', None)
    if ('experiments.baselines.sde_baselines' in sys.modules
            and hasattr(sys.modules['experiments.baselines.sde_baselines'], '_suppds')):
        return sys.modules['experiments.baselines.sde_baselines']
    from experiments.baselines import sde_baselines as E
    P2 = E.P2
    E.SPACES['q'] = {'arm': 's2xe', 't1ws': T1WS, 'p2': ENCV2 / 'p2', 'benches': tuple(DATASETS),
                     'what': 'the further time courses in the shared space'}
    for b in DATASETS:
        P2.REP_NAME[b] = b
        E.REP_NAME[b] = b
        P2.BASELINE_MANIFESTS[b] = P2.BASELINE_MANIFESTS['zesta']
    E.KINDS['prescient-lr0.0025'] = 'prescient-lr0.0025'
    original = E.sde_argv

    def sde_argv(space, framework, bench, seed):
        base = 'prescient' if framework == 'prescient-lr0.0025' else framework
        argv, env, root, rec, out = original(space, base, bench, seed)
        if base.startswith('pisde'):
            for seq in (argv, rec['args']):
                i = seq.index('--benchmark')
                if seq[i + 1] != 'zestaspatial':
                    raise SystemExit('unexpected PI-SDE benchmark name')
                seq[i + 1] = bench
            rec['edits'].append(f'--benchmark zestaspatial -> {bench} (generic branch of the PI-SDE runner either way)')
            rec['argv'] = argv
        if framework == 'prescient-lr0.0025':
            out = E.run_dir(space, framework, bench, seed)
            for seq in (argv, rec['args']):
                i = seq.index('--train_lr')
                seq[i + 1] = '0.0025'
            rec['edits'].append('--train_lr 0.005 -> 0.0025 (the setting that fixed ZESTA; the divergence rule)')
            old = str(E.run_dir(space, 'prescient', bench, seed))
            argv = [a.replace(old, str(out)) if isinstance(a, str) else a for a in argv]
            rec['args'] = [a.replace(old, str(out)) if isinstance(a, str) else a for a in rec['args']]
            rec['argv'] = argv
            rec['path_mapping'] = {k: (str(out) if v == old else v) for k, v in rec['path_mapping'].items()}
        return argv, env, root, rec, out
    E.sde_argv = sde_argv
    E._suppds = True
    return E


ADJ_SRC = 'zesta'           # OT-CFM (adjacent): the accepted ZESTA command, paths replaced
WFR_SRC = 'veres'           # WFR-MFM: the accepted Veres command, paths replaced (as the pipeline did for ZESTA)


def adjacent_argv(P2, bench, seed):
    from experiments.baselines import accepted_commands
    src = P2.ADJ_RUNS / ADJ_SRC / f'seed{seed}'
    accepted = accepted_commands.otcfm_adjacent(ADJ_SRC, seed)
    if P2.opt(accepted, '--time-pairing') != 'adjacent' or P2.opt(accepted, '--seed') != str(seed):
        raise SystemExit(f'{src}: not the adjacent seed-{seed} command')
    out = P2.baseline_out('s2xe', 'otcfm-adj', bench, seed)
    mapping = {str(P2.SCVI_REPS / 'zestaspatial'): str(P2.rep_root('s2xe') / bench), str(src): str(out)}
    argv = P2.substitute(accepted, mapping)
    if any(P2.foreign(a, 's2xe') for a in argv):
        raise SystemExit(f'{src}: unreplaced accepted paths')
    return argv, Path(accepted[1]).parents[2], {'accepted_command': str(accepted_commands.ACCEPTED_FILE),
                                                 'accepted_sha256': sha(accepted_commands.ACCEPTED_FILE),
                                                 'accepted_argv': accepted, 'path_mapping': mapping}, out


def wfr_argv(P2, bench, seed):
    from experiments.baselines import accepted_commands
    src = P2.WFR_RUNS / WFR_SRC / f'seed{seed}'
    accepted = accepted_commands.wfrmfm(WFR_SRC, seed)
    out = P2.baseline_out('s2xe', 'wfrmfm', bench, seed)
    mapping = {str(P2.SCVI_REPS / WFR_SRC): str(P2.rep_root('s2xe') / bench), str(src): str(out)}
    argv = P2.substitute(accepted, mapping)
    if any(P2.foreign(a, 's2xe') for a in argv) or P2.opt(argv, '--seed') != str(seed):
        raise SystemExit(f'{src}: unexpected WFR-MFM command {argv}')
    return argv, P2.WFR_ROOT, {'accepted_command': str(accepted_commands.ACCEPTED_FILE),
                               'accepted_sha256': sha(accepted_commands.ACCEPTED_FILE),
                               'accepted_argv': accepted, 'path_mapping': mapping}, out


def run_simple(P2, kind, bench, seed):
    argv, cwd, rec, out = (adjacent_argv if kind == 'otcfm-adj' else wfr_argv)(P2, bench, seed)
    if (out / 'predictions.npz').exists():
        return
    if out.exists():
        aside = out.with_name(f'{out.name}.interrupted-{int(time.time())}')
        out.rename(aside)
        log(f'{out}: interrupted earlier, moved to {aside}')
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', CUBLAS_WORKSPACE_CONFIG=':4096:8', OMP_NUM_THREADS='4',
               MKL_NUM_THREADS='4', TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD='1', PYTHONPATH=f'{cwd / "src"}:{cwd}')
    if SMOKE:                                        # the snapshot-baseline pipeline's smoke values, CPU
        small = {'--max-steps': '4', '--flow-steps': '4', '--geopath-steps': '2', '--eval-every': '2', '--device': 'cpu',
                 '--epochs': '4', '--steps': '4', '--n-steps': '4', '--eval-interval': '2'}
        argv = [small.get(argv[i - 1], a) if i else a for i, a in enumerate(argv)]
        env['CUDA_VISIBLE_DEVICES'] = ''
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out.parent / f'seed{seed}.launch.json', {'utc': now(), 'argv': argv, **rec, 'environment': environment()})
    P2.run_logged(argv, env, out.parent / f'seed{seed}.log', cwd=cwd)
    if not (out / 'predictions.npz').exists():
        raise SystemExit(f'{out}: no predictions.npz')


def diverged(E, framework, bench, seed):
    """A PI-SDE / PRESCIENT run stopped before its budget with saved checkpoints, or saved non-finite weights."""
    import torch
    _, _, _, rec, out = E.sde_argv('q', framework, bench, seed)
    cks = sorted(p for p in out.rglob('train.epoch_*.pt') if 'attempt-' not in str(p))
    if not cks:
        return False
    if not E.trained(out, rec):
        return True
    for p in cks:
        sd = torch.load(p, map_location='cpu', weights_only=False)
        state = sd.get('model_state_dict', sd) if isinstance(sd, dict) else sd
        for v in (state.values() if isinstance(state, dict) else []):
            if hasattr(v, 'dtype') and v.is_floating_point() and not torch.isfinite(v).all():
                return True
    return False


def run_baseline(framework, bench, seed):
    E = baseline_modules()
    P2 = E.P2
    E.use('q')
    assert str(P2.P2).startswith(str(W)) and str(P2.T1WS).startswith(str(W)), (P2.P2, P2.T1WS)
    if framework == 'otcfm':
        run_simple(P2, 'otcfm-adj', bench, seed)
    elif framework == 'otmfm':
        P2.baseline('s2xe', 'otmfm', bench, seed)
    elif framework == 'wfrmfm':
        run_simple(P2, 'wfrmfm', bench, seed)
    elif framework in ('pisde', 'prescient', 'prescient-lr0.0025'):
        try:
            E.train_sde('q', framework, bench, seed)
        except SystemExit as e:
            if framework.startswith('prescient') and diverged(E, framework, bench, seed):
                write_json(E.run_dir('q', framework, bench, seed).parent / f'seed{seed}-diverged.json',
                           {'utc': now(), 'error': str(e)})
                log(f'{framework} {bench} seed {seed}: diverged ({e})')
                raise SystemExit(f'DIVERGED {framework} {bench} seed {seed}')
            raise
    else:
        raise SystemExit(f'unknown framework {framework}')


def stage_bl_run(args):
    run_baseline(args.framework, args.bench, args.seed)


def parallel_seeds(framework, bench, seeds):
    """The seeds as concurrent processes on the job's GPU (as the pipeline's baseline job with --parallel); returns
    {seed: rc, log}."""
    procs = {}
    logdir = W / 'logs' / 'baselines'
    logdir.mkdir(parents=True, exist_ok=True)
    for s in seeds:
        lp = logdir / f'{framework}-{bench}-seed{s}.log'
        env = dict(os.environ, OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
        handle = open(lp, 'a')
        procs[s] = (subprocess.Popen([sys.executable, str(Path(__file__).resolve()), 'bl-run', '--framework', framework,
                                      '--bench', bench, '--seed', str(s)], env=env, stdout=handle,
                                     stderr=subprocess.STDOUT), handle, lp)
    res = {}
    for s, (proc, handle, lp) in procs.items():
        rc = proc.wait()
        handle.close()
        text = Path(lp).read_text()[-4000:]
        res[s] = {'rc': rc, 'log': str(lp), 'diverged': f'DIVERGED {framework} {bench} seed {s}' in text}
    return res


def stage_bl_job(args):
    """GPU job body: the frameworks one after another, three seeds in parallel each.  PRESCIENT's divergence rule
    (fixed before any run): the accepted recipe (lr 0.005) first; if any seed diverges (stops before its budget, or
    saves non-finite weights), every seed runs with lr 0.0025 (the setting that fixed ZESTA) and that row is
    PRESCIENT; a seed that diverges at lr 0.0025 is selected
    by the usual validation rule among its checkpoints before the first non-finite one (rescue row, outside the best-
    baseline pool).  The lr 0.005 runs stay as a descriptive row."""
    E = baseline_modules()
    failed = []
    for fw in args.frameworks:
        res = parallel_seeds(fw, args.bench, SEEDS)
        bad = {s: r for s, r in res.items() if r['rc']}
        rule = {'utc': now(), 'framework': fw, 'bench': args.bench, 'seeds': res}
        if fw == 'prescient' and bad:
            if any(not r['diverged'] for r in bad.values()):
                failed.append(f'{fw}: {bad}')
                continue
            rule['decision'] = 'a seed diverged at lr 0.005: every seed runs at lr 0.0025 (row PRESCIENT)'
            res2 = parallel_seeds('prescient-lr0.0025', args.bench, SEEDS)
            rule['lr0.0025'] = res2
            for s, r in res2.items():
                if r['rc'] and r['diverged']:
                    E.rescue_sde('q', 'prescient-lr0.0025', args.bench, s)
                    rule.setdefault('rescued', []).append(s)
                elif r['rc']:
                    failed.append(f'prescient-lr0.0025 seed {s}: {r}')
        elif bad:
            failed.append(f'{fw}: {bad}')
        write_json(W / 'baselines' / args.bench / f'{fw}.json', rule)
    if failed:
        raise SystemExit('failed: ' + '; '.join(failed))


def stage_wfr_job(args):
    res = parallel_seeds('wfrmfm', args.bench, SEEDS)
    write_json(W / 'baselines' / args.bench / 'wfrmfm.json', {'utc': now(), 'seeds': res})
    if any(r['rc'] for r in res.values()):
        raise SystemExit(f'WFR-MFM failed: {res}')


# ------------------------------------------------------------------------------------------------ plan

PLAN_DIR = W / 'plan'
TEMPLATE = {'bench': 'veres', 'part': 'nsfinal-veres', 'job': 'table1-veres-s1'}   # the pipeline's Veres commands
TEMPLATE_CHECK = {'part': 'nsfinal-zesta', 'job': 'table1-zesta-s1'}
VARYING = ('--dataset', '--seed', '--lr', '--output-dir')
ADA_FLAG = '--wdit-activation-checkpointing'          # memory only, for 48 GB cards


def dyn_plan(arm, part):
    plan_path = DYN / 'finetune' / f'plan-{arm}-{part}.json'
    return read_json(plan_path), plan_path


def options(argv):
    a, i, out = list(argv), list(argv).index('-m') + 2, {}
    while i < len(a):
        j = i + 1
        while j < len(a) and not str(a[j]).startswith('--'):
            j += 1
        out[a[i]] = tuple(str(x) for x in a[i + 1:j])
        i = j
    return out


def template(arm):
    """The executed command of the pipeline's Veres final seed 1 of the arm (trained for the full budget, the checkpoint
    with the best validation energy kept), checked against its ZESTA one: the two differ only in --dataset, --lr and
    --output-dir."""
    plan, path = dyn_plan(arm, TEMPLATE['part'])
    argv = [str(a) for a in plan['jobs'][TEMPLATE['job']]['argv']]
    zplan, _ = dyn_plan(arm, TEMPLATE_CHECK['part'])
    zargv = [str(a) for a in zplan['jobs'][TEMPLATE_CHECK['job']]['argv']]
    a, b = options(argv), options(zargv)
    diff = {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
    if not diff <= {'--dataset', '--lr', '--output-dir'}:
        raise SystemExit(f'{arm}: the Veres and ZESTA commands differ in {diff}')
    if arm == 'PT-SL-s2xe+' and a['--init-checkpoint'] != (str(PT_MODEL),):
        raise SystemExit('unexpected init checkpoint')
    if arm == 'E-S-s2xe' and '--init-checkpoint' in a:
        raise SystemExit('the from-scratch command has an --init-checkpoint')
    return argv, {'plan': str(path), 'plan_sha256': sha(path), 'job': TEMPLATE['job'], 'veres_vs_zesta_differ_in':
                  sorted(diff)}


def set_flag(argv, flag, value):
    if argv.count(flag) != 1:
        raise SystemExit(f'{flag} must appear exactly once')
    argv[argv.index(flag) + 1] = str(value)


def ft_entry_id(bench, arm, lr, seed):
    return f'{bench}-{ARM_TAG[arm]}-lr{lr}-s{seed}'


def ft_entries(bench):
    out = {}
    for arm in ARMS:
        base, src = template(arm)
        for lr in LR_GRID:
            run_root = FT / arm / 'runs' / bench / f'lr{lr}'
            for s in SEEDS:
                argv = list(base)
                set_flag(argv, '--dataset', f'paper_native_{bench}')
                set_flag(argv, '--seed', s)
                set_flag(argv, '--lr', lr)
                set_flag(argv, '--output-dir', run_root / f'seed{s}')
                jid = ft_entry_id(bench, arm, lr, s)
                out[jid] = {'id': jid, 'bench': bench, 'arm': arm, 'lr': lr, 'seed': s,
                            'kind': 'select' if s == 0 else 'final', 'argv': argv, 'template': src,
                            'run_root': str(run_root), 'run_dir': str(run_root / f'seed{s}'),
                            'export_dir': str(FT / arm / 'exports' / bench / f'lr{lr}'),
                            'done': str(FT / arm / 'done' / f'{jid}.json'),
                            'segments': str(FT / arm / 'segments' / f'{jid}.jsonl')}
    return out


def bench_files(bench):
    d = rep_dir(bench)
    return {n: sha(d / n) for n in ('representations.npz', 'metadata.tsv', 'metric_standardization.npz')}


def stage_plan(args):
    """CPU: write plan[-<tag>].json and its binding[-<tag>].json (the index the later stages read) for the benchmarks
    given (each must be built and split)."""
    tag = f'-{args.tag}' if args.tag else ''
    plan_path, bind_path = PLAN_DIR / f'plan{tag}.json', PLAN_DIR / f'binding{tag}.json'
    if bind_path.exists():
        raise SystemExit(f'{bind_path} exists')
    comp = read_json(PT_DIR / 'completion.json')
    if sha(PT_MODEL) != comp['model_sha256']:
        raise SystemExit('the pretrained model differs from its completion record')
    E = baseline_modules()
    E.use('q')
    jobs, data = {}, {}
    for b in args.datasets:
        if not (rep_dir(b) / 'build.json').exists() or not (E.P2.split_dir('s2xe', b) / 'manifest.json').exists():
            raise SystemExit(f'{b}: build and split first')
        jobs.update(ft_entries(b))
        data[b] = {'representation_dir': str(rep_dir(b)), 'sha256': bench_files(b),
                   'build': read_json(rep_dir(b) / 'build.json'), 'audit': read_json(W / 'audit' / f'{b}.json'),
                   'split_data': str(E.P2.split_dir('s2xe', b))}
    design = read_json(Path(args.design)) if args.design else {}
    plan = {'schema': 'further-time-courses-plan', 'tag': args.tag or 'main', 'created_utc': now(),
            'code': {'outer': git_head(WORK), 'core': git_head(WORK / 'src' / 'cellworldmodel')},
            'init': {'path': str(PT_MODEL), 'sha256': sha(PT_MODEL), 'completion': str(PT_DIR / 'completion.json')},
            'codec': {'name': CODEC, 'checkpoint': str(S2XE_CKPT), 'sha256': S2XE_SHA},
            'datasets': data, 'design': design, 'ada_rule': f'on a GPU with less than 60 GB the command '
            f'gets {ADA_FLAG} (memory only)', 'jobs': jobs}
    write_json(plan_path, plan)
    write_json(bind_path, {'plan': str(plan_path), 'plan_sha256': sha(plan_path), 'utc': now(),
                           'state_at_binding': args.state})
    log(f'wrote {plan_path} {sha(plan_path)}: {len(jobs)} fine-tune entries')


def bound_plans():
    """Every plan with a binding file (the main plan and those of the data sets added later)."""
    out = []
    for bind in sorted(PLAN_DIR.glob('binding*.json')):
        rec = read_json(bind)
        out.append(read_json(rec['plan']))
    return out


def plan_entry(jid):
    for p in bound_plans():
        if jid in p['jobs']:
            return p, p['jobs'][jid]
    raise SystemExit(f'{jid}: not in any plan')


# ------------------------------------------------------------------------------------------------ fine-tune (GPU)


def selection_path(bench, arm):
    return FT / 'selection' / f'{bench}-{ARM_TAG[arm]}.json'


def gpu_name():
    return subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader,nounits'],
                          capture_output=True, text=True).stdout.strip()


def ft_export(entry):
    """The fine-tuning helpers' export: K = 8 raw predictions of every test source at every later time from the selected
    checkpoint (unified_evaluator.py --export-predictions; returns before any scoring)."""
    from experiments.forecasting.finetune.recipes import child_env
    rep = rep_dir(entry['bench'])
    out = Path(entry['export_dir'])
    seed = entry['seed']
    if (out / SCORE_LABEL / f'seed{seed}' / 'predictions.npz').exists():
        return str(out)
    argv = [sys.executable, paths.repo('experiments', 'forecasting', 'unified_evaluator.py'), '--representations',
            rep / 'representations.npz', '--metadata', rep / 'metadata.tsv', '--seeds', str(seed), '--k-samples', '8',
            '--max-target', '20000', '--json-only', '--out', out / f'unused-seed{seed}.json', '--ours', f'{SCORE_LABEL}={entry["run_root"]}',
            '--export-predictions', out, '--device', 'cpu' if SMOKE else 'cuda']
    out.mkdir(parents=True, exist_ok=True)
    run(argv, child_env(REPS, cpu=SMOKE), out / f'export-seed{seed}.log')
    return str(out)


def stage_ft_job(args):
    """One fine-tune (the logic of the pipeline's finetune-job): done -> exit; trained -> export; otherwise the planned
    command plus --resume-state and --max-wall-minutes (a job that reaches its wall time stops cleanly; running ft-job
    again with the same arguments continues it, on the same kind of GPU) and, on a GPU below 60 GB, the memory-only
    activation checkpointing."""
    from experiments.forecasting.finetune.recipes import child_env
    if args.final:
        bench, tag, seed = args.final
        arm = next(a for a, t in ARM_TAG.items() if t == tag)
        sel = read_json(selection_path(bench, arm))
        jid = ft_entry_id(bench, arm, sel['lr'], int(seed))
    else:
        jid = args.id
    plan, entry = plan_entry(jid)
    code = {'outer': git_head(WORK), 'core': git_head(WORK / 'src' / 'cellworldmodel')}
    for n, digest in plan['datasets'][entry['bench']]['sha256'].items():
        if sha(rep_dir(entry['bench']) / n) != digest:
            raise SystemExit(f'{rep_dir(entry["bench"]) / n}: sha256 differs from the plan')
    if entry['arm'] == 'PT-SL-s2xe+' and sha(PT_MODEL) != plan['init']['sha256']:
        raise SystemExit('the pretrained model differs from the plan')
    done, run_dir, seg_log = Path(entry['done']), Path(entry['run_dir']), Path(entry['segments'])
    state = run_dir / FT_STATE
    gpu = 'cpu (smoke)' if SMOKE else gpu_name()
    small = False
    try:
        small = float(gpu.split(',')[-1]) < 60000
    except ValueError:
        pass

    def note(**kw):
        seg_log.parent.mkdir(parents=True, exist_ok=True)
        with seg_log.open('a') as handle:
            handle.write(json.dumps({'utc': now(), 'job': os.environ.get('SLURM_JOB_ID'),
                                     'node': os.environ.get('SLURMD_NODENAME'), 'gpu': gpu, 'code': code, **kw}) + '\n')
    if done.exists():
        note(event='already_done')
        return
    if not (run_dir / 'results.json').is_file():
        fresh = not state.exists()
        if fresh and run_dir.exists() and any(run_dir.iterdir()):
            aside = run_dir.with_name(f'{run_dir.name}.interrupted-{int(time.time())}')
            run_dir.rename(aside)
            note(event='moved_aside', to=str(aside))
        run_dir.mkdir(parents=True, exist_ok=True)
        argv = list(entry['argv']) + (['--wdit-activation-checkpointing'] if small else [])
        if SMOKE:                                    # code-path smoke on CPU: 30 updates of 32 sources, small validation
            set_flag(argv, '--epochs', 30)
            set_flag(argv, '--val-every', 10)
            set_flag(argv, '--log-every', 10)
            set_flag(argv, '--batch-size', 32)
            for flag, v in (('--validation-source-subsample', 64), ('--validation-max-target', 128),
                            ('--validation-max-preds', 128)):
                set_flag(argv, flag, v)
            i = argv.index('--checkpoint-updates')
            del argv[i:i + 5]
        if fresh:
            write_json(run_dir / 'train-launch.json', {'utc': now(), 'id': jid, 'argv': argv, 'gpu': gpu, 'code': code,
                                                       'activation_checkpointing': small})
        argv += ['--resume-state', str(state), '--max-wall-minutes', str(args.max_wall_minutes)]
        started = time.time()
        with (run_dir.parent / f'{run_dir.name}.log').open('a') as handle:
            handle.write(f'===== {now()} job {os.environ.get("SLURM_JOB_ID")} on {gpu} '
                         f'{"fresh start" if fresh else "resume"} =====\n')
            handle.flush()
            rc = subprocess.run([sys.executable, *argv], cwd=WORK, env=child_env(REPS, cpu=SMOKE), stdout=handle,
                                stderr=subprocess.STDOUT).returncode
        status = read_json(run_dir / f'{FT_STATE}.json') if (run_dir / f'{FT_STATE}.json').exists() else None
        finished = (run_dir / 'results.json').is_file()
        note(event='trained', returncode=rc, train_wall_s=round(time.time() - started, 1), fresh=fresh, finished=finished,
             activation_checkpointing=small, next_update=None if status is None else status.get('next_update'))
        if rc:
            raise SystemExit(f'training failed (rc {rc})')
        if not finished:
            if status is None or status.get('finished') is not False:
                raise SystemExit(f'{run_dir}: stopped without results.json or an unfinished status')
            log(f'{jid}: stopped at update {status["next_update"]}; run ft-job again on the same kind of GPU')
            Path(entry['segments'] + '.continue').write_text(json.dumps({'utc': now(), 'gpu': gpu}) + '\n')
            return
        (run_dir / 'command.txt').write_text(shlex.join(str(a) for a in entry['argv']) + '\n')
    export = ft_export(entry)
    events = [json.loads(x) for x in seg_log.read_text().splitlines()] if seg_log.exists() else []
    segs = [e for e in events if e.get('event') == 'trained']
    res = read_json(run_dir / 'results.json')
    write_json(done, {'utc': now(), 'id': jid, 'arm': entry['arm'], 'export': export, 'gpu': gpu,
                      'train_s': sum(float(e['train_wall_s']) for e in segs), 'segments': segs,
                      'best_validation': res.get('best_validation'), 'epochs': res.get('epochs'),
                      'slurm_job': os.environ.get('SLURM_JOB_ID'), 'code': code})
    note(event='exported', export=export)
    log(f'{jid}: done')


def stage_select(args):
    """CPU (seconds): the rule of the pipeline's finetune-select for both arms of one benchmark: the lowest
    best_validation.best_validation_metric (val_energy_standardized_mean) over the three seed-0 runs; a run must have
    finished with finite losses; no tie band, no extension, edge flagged."""
    for arm in ARMS:
        out = selection_path(args.bench, arm)
        if out.exists():
            log(f'{out} exists')
            continue
        runs = {}
        for lr in LR_GRID:
            _, e = plan_entry(ft_entry_id(args.bench, arm, lr, 0))
            rp = Path(e['run_dir']) / 'results.json'
            if not rp.exists() or not Path(e['done']).exists():
                raise SystemExit(f'{args.bench} {arm} lr {lr}: not finished')
            res = read_json(rp)
            losses = [h['loss'] for h in res['train_history'] if 'loss' in h]
            bv = res.get('best_validation') or {}
            value = bv.get('best_validation_metric')
            finite = value is not None and math.isfinite(value) and all(math.isfinite(x) for x in losses)
            runs[lr] = {'selectable': bool(finite), 'best_validation_metric': value,
                        'validation_metric': bv.get('validation_metric'), 'best_update': bv.get('epoch'),
                        'run_dir': e['run_dir'], 'results_sha256': sha(rp), 'gpu': read_json(e['done']).get('gpu')}
        ok = {lr: r for lr, r in runs.items() if r['selectable']}
        if not ok:
            raise SystemExit(f'{args.bench} {arm}: no selectable run')
        lr = min(ok, key=lambda k: ok[k]['best_validation_metric'])
        write_json(out, {'utc': now(), 'bench': args.bench, 'arm': arm, 'grid': list(LR_GRID), 'runs': runs, 'lr': lr,
                         'edge': lr in (LR_GRID[0], LR_GRID[-1]), 'rule': stage_select.__doc__})
        log(f'{args.bench} {arm}: lr {lr} {json.dumps({k: v["best_validation_metric"] for k, v in runs.items()})}')


# ------------------------------------------------------------------------------------------------ scoring (CPU, the one test read)

BASELINE_ROWS = ('otcfm', 'otmfm', 'wfrmfm_reimplementation', 'pisde', 'prescient')
ROW_NAMES = {'PT-SL-s2xe+': 'Chreode (pretrained, fine-tuned)', 'E-S-s2xe': 'from-scratch control',
             'otcfm': 'OT-CFM (adjacent)', 'otmfm': 'OT-MFM', 'wfrmfm_reimplementation': 'WFR-MFM', 'pisde': 'PI-SDE',
             'prescient': 'PRESCIENT',
             'real_cells': 'real cells (training cells of the target time; finite-sample floor)'}
METRICS = ('energy', 'mmd', 'w2', 'variance_ratio')


def score_patterns(bench):
    """Every row's prediction directory pattern ({seed}); rescue rows replace a main row that lacks a seed."""
    b = ENCV2 / 'p2' / 'baselines' / 's2xe'
    sel = {arm: read_json(selection_path(bench, arm))['lr'] for arm in ARMS}
    rule_path = W / 'baselines' / bench / 'prescient.json'
    zp = 'prescient-lr0.0025' if rule_path.exists() and 'lr0.0025' in read_json(rule_path) else 'prescient'
    out = {arm: str(FT / arm / 'exports' / bench / f'lr{sel[arm]}' / SCORE_LABEL / 'seed{seed}') for arm in ARMS}
    out.update({'otcfm': str(b / 'otcfm-adj' / bench / 'seed{seed}'), 'otmfm': str(b / 'otmfm' / bench / 'seed{seed}'),
                'wfrmfm_reimplementation': str(b / 'wfrmfm' / bench / 'seed{seed}'),
                'pisde': str(b / 'pisde' / bench / 'seed{seed}' / 'evaluation'),
                'prescient': str(b / zp / bench / 'seed{seed}' / 'evaluation'),
                'real_cells': str(JOINT / 'reference' / bench)})
    if zp != 'prescient':
        out['prescient-lr0.005'] = str(b / 'prescient' / bench / 'seed{seed}' / 'evaluation')
    for row, (fw, sub) in {'prescient': (zp, 'evaluation')}.items():
        runs = {s: b / fw / bench / f'seed{s}' for s in SEEDS}
        partial = {s: d / f'{sub}-partial' for s, d in runs.items() if (d / f'{sub}-partial' / 'predictions.npz').exists()}
        if not partial:
            continue
        tree = JOINT / 'rescue' / f'{row}-rescue' / bench
        for s, d in runs.items():
            link, src = tree / f'seed{s}', partial.get(s, d / sub)
            if not link.exists():
                link.parent.mkdir(parents=True, exist_ok=True)
                link.symlink_to(src, target_is_directory=True)
        out.pop(row, None)
        out[f'{row}-rescue'] = str(tree / 'seed{seed}')
    return out, sel, zp


def one_sided_p(d):
    from scipy import stats
    d = np.asarray(d, dtype=float)
    se = d.std(ddof=1) / math.sqrt(len(d))
    if se == 0:
        return 0.0 if d.mean() < 0 else 1.0
    return float(stats.t.cdf(d.mean() / se, len(d) - 1))


def compare_reads(new_rows, old_rows, new_arm):
    """Every (arm, seed, target time) row of the first read must come back with the same n_scored and metric values
    (exact), and the only new arm may be new_arm."""
    key = lambda r: (r['arm'], int(r['seed']), float(r['target_time']))       # noqa: E731
    old = {key(r): r for r in old_rows}
    new = {key(r): r for r in new_rows}
    diffs = []
    for k, r in old.items():
        if k not in new:
            diffs.append({'row': k, 'problem': 'missing in the second read'})
            continue
        for f in ('n_scored', 'n_pred_available', 'w2', 'mmd', 'w2_top2', 'variance_ratio', 'energy'):
            if f in r and r[f] != new[k].get(f):
                diffs.append({'row': k, 'field': f, 'first': r[f], 'second': new[k].get(f)})
    extra_arms = sorted({k[0] for k in new} - {k[0] for k in old})
    if extra_arms != [new_arm]:
        diffs.append({'problem': f'new arms {extra_arms}, expected [{new_arm}]'})
    return diffs


def stage_score(args):
    """CPU, the single test read of one benchmark (after both arms' selections and every run of the benchmark): the
    real-cell reference, one unified-evaluator call (K = 8, target pools <= 20,000 test cells, every cloud cut to the
    smallest, energy distance, MMD^2, W2, variance ratio) over every row with three seeds, then the readings fixed
    before scoring: raw values (mean +- s.d. over the three seeds; long horizon = every later time predicted from the
    earliest, averaged over target times), the pretrained model minus the best baseline (the lowest three-seed mean
    among the five, per metric), the pretrained model minus the from-scratch control, the from-scratch control minus the
    best baseline: paired by seed, t 95 % interval (df 2), one-sided p (H1: the first row lower); references no movement
    and copy previous (as in the forecasting pipeline)."""
    import pandas as pd
    from experiments.forecasting import joint_scoring_inputs as A2M
    bench = args.bench
    rep = rep_dir(bench)
    ref = JOINT / 'reference' / bench
    if not (ref / 'predictions.npz').exists():                  # the rule of joint_scoring.cmd_reference
        z = np.load(rep / 'representations.npz')['scvi128'].astype(np.float32)
        meta = pd.read_csv(rep / 'metadata.tsv', sep='\t')
        times = sorted(float(t) for t in meta['time'].astype(float).unique())
        sp_, tv = meta['split'].astype(str).to_numpy(), meta['time'].astype(float).to_numpy()
        arrays = {str(t): z[np.where(np.isclose(tv, t) & (sp_ == 'train'))[0]] for t in times[1:]}
        ref.mkdir(parents=True, exist_ok=True)
        np.savez(ref / 'predictions.npz', **arrays)
    pats, sel, zp = score_patterns(bench)
    sources, missing = {}, {}
    for name, pat in pats.items():
        dirs = {s: Path(pat.format(seed=s)) for s in SEEDS}
        absent = [s for s, d in dirs.items() if not (d / 'predictions.npz').is_file()]
        if absent:
            missing[name] = absent
            continue
        sources[name] = {'pattern': pat, 'sha256': {s: sha(d / 'predictions.npz') for s, d in dirs.items()}}
    joint = JOINT / 'joint' / f'{bench}.json'
    if not joint.exists():
        argv = [sys.executable, paths.repo('experiments', 'forecasting', 'unified_evaluator.py'), '--representations',
                rep / 'representations.npz', '--metadata', rep / 'metadata.tsv', '--seeds', '0', '1', '2', '--k-samples',
                '8', '--max-target', '20000', '--energy-distance', '--device', 'cpu', '--out', joint]
        for name in sources:
            argv += ['--baseline', f'{name}={sources[name]["pattern"]}']
        write_json(joint.with_suffix('.launch.json'), {'utc': now(), 'argv': [str(a) for a in argv], 'sources': sources,
                                                       'missing': missing, 'selection': sel, 'prescient_row': zp,
                                                       'host': os.uname().nodename,
                                                       'slurm_job': os.environ.get('SLURM_JOB_ID')})
        from experiments.forecasting.finetune.recipes import child_env
        env = child_env(REPS, cpu=True)
        env['OMP_NUM_THREADS'] = env['MKL_NUM_THREADS'] = os.environ.get('SLURM_CPUS_PER_TASK', '8')
        run(argv, env, joint.with_suffix('.log'))
    res = read_json(joint)
    rows = res['rows']
    check = getattr(args, 'check_against', None)        # rescore: the first read, compared before anything is written
    if check:
        diffs = compare_reads(rows, read_json(check['joint'])['rows'], check['new_arm'])
        write_json(JOINT / 'tables' / f'{bench}.rescore-check.json', {'utc': now(), 'first_read': check, 'row_diffs': diffs})
        if diffs:
            raise SystemExit(f'{bench}: the second read differs from the first in {len(diffs)} places; no table written')
    arms = sorted({r['arm'] for r in rows})
    per_seed = {a: {s: {m: float(np.mean([r[m] for r in rows if r['arm'] == a and int(r['seed']) == s]))
                        for m in METRICS} for s in SEEDS} for a in arms}
    per_target = {a: {f'{t:g}': {m: float(np.mean([r[m] for r in rows if r['arm'] == a and float(r['target_time']) == t]))
                                for m in ('energy', 'mmd')} for t in sorted({float(r['target_time']) for r in rows})}
                  for a in arms}
    summary = {a: {m: {'mean': float(np.mean([per_seed[a][s][m] for s in SEEDS])),
                       'sd': float(np.std([per_seed[a][s][m] for s in SEEDS], ddof=1)),
                       'per_seed': [per_seed[a][s][m] for s in SEEDS]} for m in METRICS} for a in arms}
    present = [b for b in BASELINE_ROWS if b in arms]
    best = {m: min(present, key=lambda x: A2M.loss(m, summary[x][m]['mean'])) for m in ('energy', 'mmd')}

    def contrast(a, b_, m):
        d = [A2M.loss(m, per_seed[a][s][m]) - A2M.loss(m, per_seed[b_][s][m]) for s in SEEDS]
        t = A2M.t_interval(d)
        return {'first': a, 'second': b_, 'mean': t['mean'], 'ci95': t['ci95'], 'per_seed': t['per_seed'],
                'p_one_sided_first_lower': one_sided_p(d)}
    readings = {}
    for m in ('energy', 'mmd'):
        r = {}
        if 'PT-SL-s2xe+' in arms and present:
            r['Chreode - best baseline'] = contrast('PT-SL-s2xe+', best[m], m)
        if 'E-S-s2xe' in arms and present:
            r['from-scratch - best baseline'] = contrast('E-S-s2xe', best[m], m)
        if 'PT-SL-s2xe+' in arms and 'E-S-s2xe' in arms:
            r['Chreode - from-scratch'] = contrast('PT-SL-s2xe+', 'E-S-s2xe', m)
        readings[m] = {'best_baseline': best[m], 'contrasts': r}
    refs = references(bench, rows)
    if check:                                          # every summary row and contrast of the first read unchanged,
        first = read_json(check['table'])              # compared in the form the table file stores (a JSON round trip)
        js = lambda x: json.loads(json.dumps(x, default=str))   # noqa: E731
        summary_j, readings_j, refs_j = js(summary), js(readings), js(refs)
        tdiffs = [a for a in first['summary'] if first['summary'][a] != summary_j.get(a)]
        for m in ('energy', 'mmd'):
            if first['readings'][m]['best_baseline'] != readings_j[m]['best_baseline']:
                tdiffs.append(f'best baseline {m}')
            tdiffs += [f'{m}: {k}' for k, c in first['readings'][m]['contrasts'].items()
                       if readings_j[m]['contrasts'].get(k) != c]
        if first['references'] != refs_j:
            tdiffs.append('references')
        rc = read_json(JOINT / 'tables' / f'{bench}.rescore-check.json')
        rc['table_diffs'] = tdiffs
        rc['new_contrasts'] = {m: [k for k in readings[m]['contrasts'] if k not in first['readings'][m]['contrasts']]
                               for m in ('energy', 'mmd')}
        write_json(JOINT / 'tables' / f'{bench}.rescore-check.json', rc)
        if tdiffs:
            raise SystemExit(f'{bench}: summary rows or contrasts of the first read changed: {tdiffs}; no table written')
    out = {'utc': now(), 'bench': bench, 'title': DATASETS[bench]['title'], 'rule': stage_score.__doc__,
           'selection': sel, 'prescient_row': zp, 'rows': {a: ROW_NAMES.get(a, a) for a in arms}, 'missing': missing,
           'summary': summary, 'per_target': per_target, 'readings': readings, 'references': refs,
           'n_scored': sorted({(float(r['target_time']), int(r['n_scored'])) for r in rows}),
           'joint': str(joint), 'joint_sha256': sha(joint)}
    write_json(JOINT / 'tables' / f'{bench}.json', out)
    (JOINT / 'tables' / f'{bench}.md').write_text(readings_markdown(out))
    log(f'{bench}: scored; best baseline {best}; {json.dumps(readings["energy"]["contrasts"])[:600]}')


def stage_rescore(args):
    """CPU: a second joint scoring of one benchmark, only to add a baseline row that a fixed path now produces: the
    first read's joint and table files are renamed with the suffix .read1 (kept), the joint call runs again, every row
    of the first read must come back identical and the only new arm must be --new-arm, every summary row, best baseline,
    contrast and reference line of the first read must be unchanged; only then is the new table written."""
    bench = args.bench
    jdir, tdir = JOINT / 'joint', JOINT / 'tables'
    first = {'joint': str(jdir / f'{bench}.read1.json'), 'table': str(tdir / f'{bench}.read1.json'), 'new_arm': args.new_arm,
             'reason': args.reason}
    if not Path(first['joint']).exists():
        for d, sfx in ((jdir, ('.json', '.launch.json', '.log')), (tdir, ('.json', '.md'))):
            for x in sfx:
                src = d / f'{bench}{x}'
                if src.exists():
                    src.rename(d / f'{bench}.read1{x}')
    elif (jdir / f'{bench}.json').exists():            # the second read's joint exists: checked and tabled, not rerun
        log(f'{jdir / bench}.json (second read) exists next to the kept first read; reusing it, no new scoring')
    stage_score(argparse.Namespace(bench=bench, check_against=first))


def references(bench, rows):
    """The forecasting pipeline's reference lines on this joint scoring: no movement (the source test cells), copy
    previous (training cells of the previous observed time), each cut as the scorer cuts; averages over target times."""
    from cellworldmodel.benchmark.common_metrics import energy_distance_unbiased
    from experiments.analyses import figure_numbers as F
    rep = rep_dir(bench)
    ctx = F.table1_context(rep / 'representations.npz', rep / 'metadata.tsv')
    ET, std = ctx['ET'], ctx['std']
    n_scored = {float(r['target_time']): int(r['n_scored']) for r in rows}
    out = {'targets': {}}
    times = ctx['times']
    for t in ctx['target_times']:
        n_cut = n_scored[t]
        target_cut = ET.subsample(ctx['targets'][t], n_cut, f'target|{t}')
        t_prev = times[times.index(t) - 1]
        clouds = {'no-movement': std(ctx['z'][ctx['source_ids']]),
                  'copy-previous': std(ctx['z'][np.where(np.isclose(ctx['t'], t_prev) & (ctx['split'] == 'train'))[0]])}
        tb = {}
        for name, cloud in clouds.items():
            vals = [energy_distance_unbiased(ET.subsample(cloud, n_cut, f'{name}|{s}|{t}'), target_cut) for s in SEEDS]
            tb[name] = {'mean': float(np.mean(vals)), 'per_seed': vals, 'from_time': ctx['source_t'] if name == 'no-movement'
                        else t_prev}
        out['targets'][f'{t:g}'] = tb
    out['average_over_targets'] = {name: float(np.mean([out['targets'][f'{t:g}'][name]['mean'] for t in ctx['target_times']]))
                                   for name in ('no-movement', 'copy-previous')}
    return out


def _fmt(x, d=4):
    return 'nan' if x is None or not np.isfinite(x) else f'{x:.{d}g}'


def readings_markdown(o):
    lines = [f'# {o["title"]}', '', f'Selected learning rates: {o["selection"]}; PRESCIENT row: {o["prescient_row"]}.', '',
             '| row | energy distance (mean ± s.d., 3 seeds) | MMD² (mean ± s.d.) |', '|---|---|---|']
    for a, s in o['summary'].items():
        lines.append(f'| {o["rows"].get(a, a)} | {_fmt(s["energy"]["mean"])} ± {_fmt(s["energy"]["sd"], 2)} | '
                     f'{_fmt(s["mmd"]["mean"])} ± {_fmt(s["mmd"]["sd"], 2)} |')
    ref = o['references']['average_over_targets']
    lines += ['', f'References (energy distance, mean over target times): no movement {_fmt(ref["no-movement"])}, '
                  f'copy previous {_fmt(ref["copy-previous"])}.', '',
              '| metric | contrast | difference | 95% interval (t, df 2) | one-sided p |', '|---|---|---|---|---|']
    for m, r in o['readings'].items():
        for k, c in r['contrasts'].items():
            ci = c['ci95'] or [float('nan')] * 2
            lines.append(f'| {m} | {k} ({c["second"]}) | {_fmt(c["mean"])} | [{_fmt(ci[0])}, {_fmt(ci[1])}] | '
                         f'{_fmt(c["p_one_sided_first_lower"], 2)} |')
    return '\n'.join(lines) + '\n'


# ------------------------------------------------------------------------------------ data sets added later (CPU)

DESIGN = CONFIGS / 'further_time_courses_design.json'        # the design: drop rules and their thresholds
AMENDMENT_MOSTA = 'further_time_courses_mosta.json'          # the settings of the MOSTA addition (in CONFIGS)


AMEND_PREP = {   # data set -> the settings file of its addition (in CONFIGS)
    'mosta': AMENDMENT_MOSTA,
    'emt': 'further_time_courses_emt_renge.json',
    'renge': 'further_time_courses_emt_renge.json',
}


def data_raw(name):
    return MOSTA_RAW if name == 'mosta' else W / 'data' / name / 'raw'


def stage_prep(args):
    """CPU, after a data set's download (FETCH_DONE): its addition applied mechanically, exactly as stage_mosta_prep
    does for MOSTA: audit, corpus check, build, split, the main plan's drop rules, and plan-<name>.json with the main
    protocol if the data set is kept."""
    name = args.dataset
    if name == 'mosta':
        return stage_mosta_prep(args)
    amendment = AMEND_PREP[name]
    amend = CONFIGS / amendment
    if not (data_raw(name) / 'FETCH_DONE').exists():
        raise SystemExit(f'the {name} download has not finished')
    decision_path = W / 'audit' / f'{name}-decision.json'
    if decision_path.exists():
        log(f'{decision_path} exists')
        return
    stage_audit(argparse.Namespace(datasets=[name], redo=False, skip_corpus=True))
    stage_corpus_check(argparse.Namespace(datasets=[name]))
    stage_build(argparse.Namespace(datasets=[name]))
    stage_split(argparse.Namespace(datasets=[name]))
    keep = drop_rule_decision(name, amend, decision_path)
    if keep:
        stage_plan(argparse.Namespace(tag=name, datasets=[name], design=str(amend),
                                      state=(f'{amendment[:-5]} applied after the download: {name} audited, built and '
                                             f'split; no fine-tune, baseline, prediction or score of {name} exists')))


def drop_rule_decision(name, amend, decision_path):
    design = read_json(DESIGN)
    th = design['drop_rules']['thresholds']
    audit = read_json(W / 'audit' / f'{name}.json')
    counts = read_json(rep_dir(name) / 'build.json')['counts']
    test = {k.split('_t')[1]: v for k, v in counts.items() if k.startswith('test_')}
    enough = sorted(t for t, v in test.items() if v >= th['min_test_cells'])
    cov = audit['coverage']
    checks = {'time_points_with_enough_test_cells': len(enough), 'test_cells': test,
              'vocabulary_slots_filled': cov['vocabulary_slots_filled'],
              'share_of_counts_mapped_cell_median': cov['share_of_counts_mapped_cell_median'],
              'corpus_exact_matches': {k: v['exact_matches'] for k, v in audit['corpus_check']['splits'].items()}}
    keep = (len(enough) >= 3 and cov['vocabulary_slots_filled'] >= th['min_slots']
            and cov['share_of_counts_mapped_cell_median'] >= th['min_count_share'])
    write_json(decision_path, {'utc': now(), 'amendment': str(amend), 'thresholds': th, 'checks': checks,
                               'decision': 'kept' if keep else 'dropped'})
    log(f'{name} {"kept" if keep else "dropped"}: {json.dumps(checks)}')
    return keep


def stage_mosta_prep(args):
    """CPU, after the download (FETCH_DONE): the MOSTA addition applied mechanically: audit (counts, cells per stage,
    coverage), the per-cell corpus check, build and split with the main plan's rules (every bin of each section, as
    ZESTA), the main plan's drop rules with its thresholds, and, if MOSTA is kept, plan-mosta.json with the main plan's
    protocol (its own fine-tune entries)."""
    amend = CONFIGS / AMENDMENT_MOSTA
    if not (MOSTA_RAW / 'FETCH_DONE').exists():
        raise SystemExit('the MOSTA download has not finished')
    decision_path = W / 'audit' / 'mosta-decision.json'
    if decision_path.exists():
        log(f'{decision_path} exists')
        return
    stage_audit(argparse.Namespace(datasets=['mosta'], redo=False, skip_corpus=True))
    stage_corpus_check(argparse.Namespace(datasets=['mosta']))
    stage_build(argparse.Namespace(datasets=['mosta']))
    stage_split(argparse.Namespace(datasets=['mosta']))
    design = read_json(DESIGN)
    th = design['drop_rules']['thresholds']
    audit = read_json(W / 'audit' / 'mosta.json')
    counts = read_json(rep_dir('mosta') / 'build.json')['counts']
    test = {k.split('_t')[1]: v for k, v in counts.items() if k.startswith('test_')}
    enough = sorted(t for t, v in test.items() if v >= th['min_test_cells'])
    cov = audit['coverage']
    checks = {'time_points_with_enough_test_cells': len(enough), 'test_cells': test,
              'vocabulary_slots_filled': cov['vocabulary_slots_filled'],
              'share_of_counts_mapped_cell_median': cov['share_of_counts_mapped_cell_median'],
              'corpus_exact_matches': {k: v['exact_matches'] for k, v in audit['corpus_check']['splits'].items()}}
    keep = (len(enough) >= 3 and cov['vocabulary_slots_filled'] >= th['min_slots']
            and cov['share_of_counts_mapped_cell_median'] >= th['min_count_share'])
    write_json(decision_path, {'utc': now(), 'amendment': str(amend), 'thresholds': th, 'checks': checks,
                               'decision': 'kept' if keep else 'dropped'})
    log(f'MOSTA {"kept" if keep else "dropped"}: {json.dumps(checks)}')
    if keep:
        stage_plan(argparse.Namespace(tag='mosta', datasets=['mosta'], design=str(amend),
                                      state=('the MOSTA addition applied after the download: MOSTA audited, built and split; '
                                             'no fine-tune, baseline, prediction or score of MOSTA exists')))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='stage', required=True)
    p = sub.add_parser('audit', help='data audit of the given data sets (CPU)')
    p.add_argument('--datasets', nargs='+', default=['notch1wt', 'notch1ko', 'aissa', 'watermelon'])
    p.add_argument('--redo', action='store_true', help='audit again even if the audit file exists')
    p.add_argument('--skip-corpus', action='store_true', help='skip the per-cell corpus check (run corpus-check later)')
    p.set_defaults(func=stage_audit)
    p = sub.add_parser('build', help='representation directories of the given benchmarks (CPU)')
    p.add_argument('--datasets', nargs='+', required=True)
    p.set_defaults(func=stage_build)
    p = sub.add_parser('split', help='baseline split data of the given benchmarks (CPU)')
    p.add_argument('--datasets', nargs='+', required=True)
    p.set_defaults(func=stage_split)
    p = sub.add_parser('plan', help='fine-tune entries of the given benchmarks (CPU)')
    p.add_argument('--datasets', nargs='+', required=True)
    p.add_argument('--tag', default='', help='plan-<tag>.json (empty: the main plan.json)')
    p.add_argument('--design', default='', help='JSON file stored as the plan\'s design block')
    p.add_argument('--state', required=True, help='what exists when the plan is written')
    p.set_defaults(func=stage_plan)
    p = sub.add_parser('ft-job', help='one fine-tune and its test predictions (GPU)')
    p.add_argument('--id', help='fine-tune entry id <bench>-<pt|es>-lr<lr>-s<seed>')
    p.add_argument('--final', nargs=3, metavar=('BENCH', 'ARM_TAG', 'SEED'),
                   help='a final seed at the selected learning rate')
    p.add_argument('--max-wall-minutes', type=int, default=390,
                   help='stop cleanly after this many minutes; ft-job again continues from the resume state')
    p.set_defaults(func=stage_ft_job)
    p = sub.add_parser('select', help='learning rate of both arms on one benchmark (CPU)')
    p.add_argument('--bench', required=True)
    p.set_defaults(func=stage_select)
    p = sub.add_parser('bl-run', help='one baseline seed (run by bl-job and wfr-job)')
    p.add_argument('--framework', required=True)
    p.add_argument('--bench', required=True)
    p.add_argument('--seed', type=int, required=True)
    p.set_defaults(func=stage_bl_run)
    p = sub.add_parser('bl-job', help='baseline frameworks on one benchmark, three seeds each (GPU)')
    p.add_argument('--bench', required=True)
    p.add_argument('--frameworks', nargs='+', required=True)
    p.set_defaults(func=stage_bl_job)
    p = sub.add_parser('wfr-job', help='WFR-MFM on one benchmark, three seeds (CPU)')
    p.add_argument('--bench', required=True)
    p.set_defaults(func=stage_wfr_job)
    p = sub.add_parser('rescore', help='second joint scoring that adds one baseline row (CPU)')
    p.add_argument('--bench', required=True)
    p.add_argument('--new-arm', required=True)
    p.add_argument('--reason', required=True)
    p.set_defaults(func=stage_rescore)
    p = sub.add_parser('score', help='the single test read of one benchmark (CPU)')
    p.add_argument('--bench', required=True)
    p.set_defaults(func=stage_score)
    sub.add_parser('mosta-prep', help='audit, build, split, drop rules and plan of MOSTA (CPU)').set_defaults(
        func=stage_mosta_prep)
    p = sub.add_parser('prep', help='audit, build, split, drop rules and plan of a data set added later (CPU)')
    p.add_argument('--dataset', required=True)
    p.set_defaults(func=stage_prep)
    p = sub.add_parser('corpus-check', help='the per-cell corpus check of the audit (CPU)')
    p.add_argument('--datasets', nargs='+', default=['notch1wt', 'notch1ko', 'aissa', 'watermelon'])
    p.set_defaults(func=stage_corpus_check)
    args = ap.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
