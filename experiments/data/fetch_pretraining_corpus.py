#!/usr/bin/env python3
"""Download the studies of the dynamics-pretraining corpus (five time-series studies and two held-out families) and
convert them into the h5ad files the corpus catalog reads.

What: the corpus catalog of the dynamics pretraining (``python -m cellworldmodel.script.run_foundation build-catalog
--config configs/dynamics_pretraining.yaml``) and every step after it (the reference Stage-1 VAE, the transition index,
the corpus packs of experiments/encoder/count_splitting_codec.py) read one h5ad file per study, leaf and time point
under the config's ``data_root``.  The paper's catalog listed 135 such files: the time-series corpus, 123 files from
five public studies in six leaves (corpus/dynamics_files.tsv and corpus/encoder_files.tsv of the dataset repository),
and 12 files of two held-out families, whose cells the catalog marks 'heldout' and never trains on:

  E-MTAB-6967   mouse gastrulation atlas (Pijuan-Sala et al., Nature 2019), E6.5-E8.5, 9 files, 130,006 cells
  GSE106340     fibroblast-to-iPSC reprogramming, 2i and serum (Schiebinger et al., Cell 2019), days 0-16 and the
                iPSC samples (day 17), 11 files, 68,339 cells
  GSE115943     fibroblast-to-iPSC reprogramming in half-day steps (Schiebinger et al., Cell 2019), one leaf per 10x
                channel (GSE115943_C1, GSE115943_C2), days 0-18 and the iPSC samples (day 19), 40 files per leaf,
                91,554 and 89,634 cells
  GSE132188     pancreatic endocrinogenesis (Bastidas-Ponce et al., Development 2019), E12.5-E15.5, 4 files,
                37,977 cells
  tome-mouse    TOME, trajectories of mouse embryogenesis (Qiu et al., Nat. Genet. 2022), which combines Mohammed et
                al. 2017, Cheng et al. 2019, Pijuan-Sala et al. 2019, new E8.5 embryos and deeper sequencing of Cao et
                al. 2019; E3.5-E13.5, 19 files, 1,658,968 cells
  GSE140802     held out: LARRY (Weinreb et al., Science 2020), three leaves: in vitro (days 2, 4, 6; 130,887 cells),
                in vivo (days 2, 9, 16; 182,173 cells), cytokine perturbation (days 2, 4, 6; 65,075 cells)
  GSE275562     held out: moscot's pancreatic endocrinogenesis multiome (Klein et al., Nature 2025), RNA part,
                E14.5-E16.5, 3 files, 22,604 cells

The held-out files matter for the catalog even though no cell of theirs is trained on: the catalog numbers files in
path order and seeds each file's train / validation / test split with its number (and numbers cells across all files),
so the splits of the tome-mouse files, and the cell ids in the corpus packs, equal the paper's only when all 135 files
are in the data root.

Every file holds one time point on one table of 33,075 mouse genes (columns ``gene_id``, ``gene_name`` and
``resolution`` of ``var``, written from configs/pretraining_corpus/genes.tsv; the GSE140802 files also carry
``aliases``, from gene_aliases.tsv): raw counts, except GSE140802, which GEO holds only as the authors' normalized
counts; the cells' barcodes, cell types (where used), treatment (the reprogramming studies) and time point in ``obs``;
the study's description in ``uns['metadata']``.

From where: the authors' depositions, read as published, with no filtering of cells:

  E-MTAB-6967   ArrayExpress / BioStudies, atlas_data.tar.gz (raw counts, cell metadata of the whole atlas)
  GSE106340     GEO, GSE106340_RAW.tar (22 samples, 10x matrices)
  GSE115943     GEO, GSE115943_RAW.tar (126 samples, 10x HDF5 matrices)
  GSE132188     GEO, GSE132188_RAW.tar (4 stages, 10x matrices)
  tome-mouse    the per-time-point Seurat objects linked from tome.gs.washington.edu (20 files; E8.5 comes as two
                objects, E8.5a and E8.5b); reading them needs the ``rdata`` package (``pip install rdata``; tested with
                0.11.2), no R installation
  GSE140802     GEO samples GSM4185642, GSM4185643, GSM4185644: metadata, gene names and normed counts of each
  GSE275562     GEO, GSE275562_mudata_with_annotation_all.h5mu (25 GB; only the RNA modality's cell table, gene table
                and raw_counts layer are read)

The download is 43.0 GB (GSE275562 25.0 GB, TOME 9.7 GB, GSE140802 4.5 GB); each file is checked against its recorded
size and SHA-256 (experiments/data/fetching.py) and kept in <work>/downloads/pretraining_corpus/<study>/.

How each study was converted (the rules the study's files follow; every file is checked below):

- genes: each source gene goes to the column of the gene table with its Ensembl id.  Every gene of the ArrayExpress
  and GEO depositions has a column; 74 genes of some TOME objects have none and are left out, as in the study's files.
  GSE140802 names its genes by symbol only: a symbol goes to the first column whose gene_name equals it, else to the
  first column whose aliases list it; values of symbols that meet in one column are summed (in float32).  Columns
  without a source gene are zero.  Values are stored as float32, except GSE132188 (int64, as the Matrix Market reader
  returns them).
- cells: all cells of the source, in its order, one file per time point.  GSE106340 joins the samples of a day in GEO
  sample order (day 17 = the two iPSC samples).  GSE115943 keeps the two 10x channels apart; up to day 8 a file is the
  channel's Dox sample, from day 8.25 on its serum sample (the 2i samples of those days are not part of the study's
  files); day 19 = the iPSC samples.  E-MTAB-6967 leaves out the cells of the pooled 'mixed_gastrulation' stage.
  TOME's E8.5 file joins the E8.5a and E8.5b objects with anndata.concat (cell names suffixed _0 and _1; concat drops
  uns, so this file has none).  GSE140802: one file per sample and time point, cells in the metadata's order, named
  <library>|<cell barcode>; the cell type is looked up by that name, so where a name occurs more than once (34 in vivo
  names) all its cells get the type of its last row.  GSE275562: one file per stage (E15.5 joins both replicates), cells
  in the cell table's order, cell type left empty.
- names and types: duplicate cell names are made unique as anndata does (-1, -2, ... appended), within a file, or for
  E-MTAB-6967 over the atlas; string columns of obs with repeated values become categoricals when anndata writes.

Files written (the layout matters: the catalog derives leaf and time point from the folder and file names):

  <work>/foundation_corpus/h5ad/E-MTAB-6967/h5ad_out/day_6p50.h5ad ... day_8p50.h5ad
  <work>/foundation_corpus/h5ad/GSE106340/h5ad_out/day_0p00.h5ad ... day_17p00.h5ad
  <work>/foundation_corpus/h5ad/GSE115943/h5ad_out/{C1,C2}/day_0p00.h5ad ... day_19p00.h5ad
  <work>/foundation_corpus/h5ad/GSE132188/h5ad_out/Day_12p50.h5ad ... Day_15p50.h5ad
  <work>/foundation_corpus/h5ad/tome-mouse/h5ad_out/day_3p50.h5ad ... day_13p50.h5ad
  <work>/foundation_corpus/h5ad/GSE140802/h5ad_out/<GSM4185642_stateFate_inVitro | GSM4185643_stateFate_inVivo |
      GSM4185644_stateFate_cytokinePerturbation>/Day_<day>p00.h5ad
  <work>/foundation_corpus/h5ad/GSE275562/h5ad_out/day_14p50.h5ad ... day_16p50.h5ad

``<work>/foundation_corpus/h5ad`` is the ``data_root`` of configs/dynamics_pretraining.yaml.

Check: every written file is compared with the study's file (configs/pretraining_corpus/files.tsv): first the SHA-256
of its bytes (equal with the locked environment, environment/requirements-lock-*.txt: anndata 0.11.4, h5py 3.16.0),
then, if the bytes differ, the SHA-256 of its content as anndata reads it (X as CSR arrays; obs and var index and
columns with dtypes, categories and codes; uns).  A file whose content differs is not put in place; an existing file
with other content is not overwritten; a study whose files are all present and checked is not downloaded again.

  python -m experiments.data.fetch_pretraining_corpus                      # all seven: 135 files
  python -m experiments.data.fetch_pretraining_corpus --studies GSE132188 tome-mouse
  python -m experiments.data.fetch_pretraining_corpus --out <data root> --downloads <folder>

Time and memory (one 8-thread CPU node, the paper's environment): about 26 min for the five time-series studies and
about 5 min for the two held-out families after the download; peak memory 44 GB (the TOME E11.5 object, 455,124
cells), 28 GB for E-MTAB-6967 (the whole atlas is read at once), less for the others (6 GB for the held-out families).

Terms: GEO and ArrayExpress records carry no data licence (public submissions); TOME's objects state none.  Cite the
studies above when using the files.  They are not redistributed with this repository.
"""
from __future__ import annotations

import argparse
import gzip
import io
import json
from pathlib import Path
import re
import shutil
import tarfile

from experiments.common import paths
from experiments.data.fetching import Log, arrays_digest, digest, fetch, write_sha256_list

STUDIES = ('E-MTAB-6967', 'GSE106340', 'GSE115943', 'GSE132188', 'tome-mouse', 'GSE140802', 'GSE275562')
OUT = paths.work('foundation_corpus', 'h5ad')
DOWNLOADS = paths.work('downloads', 'pretraining_corpus')
TABLES = paths.repo('configs', 'pretraining_corpus')
GENES = TABLES / 'genes.tsv'                       # gene_id, gene_name, resolution of the 33,075 columns, in order
NAME_CATEGORIES = TABLES / 'gene_name_categories.txt'  # the category order of var['gene_name'] in the study's files
ALIASES = TABLES / 'gene_aliases.tsv'              # row, aliases: the gene symbols GSE140802 maps through aliases
ALIAS_CATEGORIES = TABLES / 'gene_alias_categories.txt'  # the category order of var['aliases'] in GSE140802's files
FILES = TABLES / 'files.tsv'                       # path, cells, bytes, sha256, content_sha256 of the study's files
TABLE_SHA = {GENES: 'acb4c8f2e4ca77ef4c4edd3477fcbacf7e2fe274fcfe3216a2de19999ee6486e',
             NAME_CATEGORIES: '2ce108e129ea149a0fe433a2f8d17e8b3de81677cc9163d9b668d2ac5b3b989a',
             ALIASES: '8a2c64f5cfe9dba30fafd591ac7c90359e20bde3cdffa48ee06f42b89b6d0c8a',
             ALIAS_CATEGORIES: '33855d6e91a2c1c3bfdb3423c172af03b5cfa6228e7993e6877f159ad99ee970',
             FILES: '1de46148df68c5d06cee3238cd2ae60ee08eddf1d60de269f8b97a6545a527a4'}

GEO = 'https://ftp.ncbi.nlm.nih.gov/geo/series'
TOME = ('https://shendure-web.gs.washington.edu/content/members/cxqiu/public/nobackup/tome_summary_data/mm/'
        'seurat_object_{}.rds')
TOME_STAGES = ('E3.5', 'E4.5', 'E5.25', 'E5.5', 'E6.25', 'E6.5', 'E6.75', 'E7.0', 'E7.25', 'E7.5', 'E7.75', 'E8',
               'E8.25', 'E8.5a', 'E8.5b', 'E9.5', 'E10.5', 'E11.5', 'E12.5', 'E13.5')
# file name, URL, size and SHA-256 of each source file, as downloaded when the conversion was checked
SOURCES = {
    'E-MTAB-6967': [('atlas_data.tar.gz',
                     'https://ftp.ebi.ac.uk/biostudies/fire/E-MTAB-/967/E-MTAB-6967/Files/atlas_data.tar.gz',
                     1_669_415_283, 'ef7674e9801dce2907cf7319e5e217d22c59599cc437bcb1ed6227104655a2b0')],
    'GSE106340': [('GSE106340_RAW.tar', f'{GEO}/GSE106nnn/GSE106340/suppl/GSE106340_RAW.tar', 512_071_680,
                   '2ed48cdb50f1aa3167ea5ea123096ffabe8db726f31831da80a32a1fe75703ac')],
    'GSE115943': [('GSE115943_RAW.tar', f'{GEO}/GSE115nnn/GSE115943/suppl/GSE115943_RAW.tar', 1_127_966_720,
                   'f612416639997232af82a5547746dfbb7523c7b8bf4ac294f193bceaa791ed44')],
    'GSE132188': [('GSE132188_RAW.tar', f'{GEO}/GSE132nnn/GSE132188/suppl/GSE132188_RAW.tar', 430_428_160,
                   '96126316b95286091ab65319b27412120daf54f43f1ecea206003cd9b4442fa6')],
    'tome-mouse': [(f'seurat_object_{s}.rds', TOME.format(s), size, sha) for s, size, sha in (
        ('E3.5', 3_268_564, 'da26fee0c25b8358ad81f45e8931789c128e45a8fd25fafa3ff532f091439d03'),
        ('E4.5', 2_866_340, '1513698a15f8eadaf52cbb5e57f954f9f09bba8a5a9076a1c908d8a80a9a2111'),
        ('E5.25', 24_534_508, '345923c8bd7d330bd0ea87c6a14f99f8668512fad17f8b15de040fe0900f815a'),
        ('E5.5', 27_065_555, '1c9d97e4f738f43002e404ce3e174f0340543a2c5f6bab8fd6e837f6f7d323fa'),
        ('E6.25', 23_325_116, 'bb5e74213d4f8523af06baa0d399b0a2776e866bb2e238d01155e80d79b83c33'),
        ('E6.5', 113_642_385, 'b854628cb9d544bba1402e661f4dd4bc10735d7f53aec69e75da17b58c482eb9'),
        ('E6.75', 25_705_115, '3af5a7c6f907196832e4748cb1d81198e67f756b29d4cfa02c8b2536595ffc30'),
        ('E7.0', 223_655_162, '7ab5b22f23eb67369b0e64c68ef43fbf1d2c58ca31a70d6d3c31db6cab57e4e8'),
        ('E7.25', 192_728_457, '3518d057feb9d1eb98dffacaeb620625ae524939f5e1f0e23f39558a364a8beb'),
        ('E7.5', 174_046_875, 'd565d3aa5075fd32f67f470a7c65ee3fd0ba41e4ab9c79e342779f7cc15acaf4'),
        ('E7.75', 235_178_552, 'dec483d09de634f6cbf1aa1b55c56778f5c5d4f202a77e868cdc9112b70343aa'),
        ('E8', 247_580_745, '1b50d8a6088f12f458182cd196bb21e379e7550066661776c998f5ff5cd6b125'),
        ('E8.25', 243_603_624, '9dec51502c30fd8277b597f6a12d54fcb2a6ac87efd51dfc541c815d6cb71328'),
        ('E8.5a', 263_283_487, '19e54eb311b2ada96111e764a977fabe73b2f9f8590ee288963291d40e5824fe'),
        ('E8.5b', 2_312_206_577, '6c279ffcd07c8558cb5415b48d542c6294c5e385b25b24cc4dc1bfdfb60abf0e'),
        ('E9.5', 522_850_280, 'a10bc89c82737a14ccd20d34354f3d41c0998a9e68eacbc1597f8621bb1856d9'),
        ('E10.5', 1_156_501_718, 'e3f180da0c6eae25f02c28998e047644802a50f24dae0d57350fc4f55345097c'),
        ('E11.5', 2_046_620_906, '4df2666439dc1cdf94fcf18c1e871a56a2a22cd349cf8b132c37777c7a1d7d80'),
        ('E12.5', 1_002_115_259, '37bd1ca998e323aa587ddb9bd8babd3be14524ccc933af2fd6522188ebed4b4a'),
        ('E13.5', 898_474_245, 'b3937faca167748d42ca232fa187d84448995f9097b125ce40ef952725047643'),
    )],
    'GSE140802': [(f'{sample}_{name}', f'https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM4185nnn/{sample[:10]}/suppl/'
                   f'{sample}_{name}', size, sha) for sample, name, size, sha in (
        ('GSM4185642_stateFate_inVitro', 'metadata.txt.gz', 2_215_288,
         'd98f67d01aa5d9aa3f8000466d6bf19bdb0596ecdc3eb7ef896b6f6ff49b55a2'),
        ('GSM4185642_stateFate_inVitro', 'gene_names.txt.gz', 66_130,
         '0e4513b828461b9ea1c48740a14686d417f06ff0137c4ae61a780a2c4ae0303d'),
        ('GSM4185642_stateFate_inVitro', 'normed_counts.mtx.gz', 2_065_697_092,
         'f0736087e71f039baaa3d735f6fde87f391eb8df89c6a8223593e37ab48e2564'),
        ('GSM4185643_stateFate_inVivo', 'metadata.txt.gz', 5_224_264,
         '6da971028a622d0744fbadeebb102822e282996e2528a17e1ba9257f0a03085f'),
        ('GSM4185643_stateFate_inVivo', 'gene_names.txt.gz', 66_129,
         '2816aa0b10cca7e69e1165e407dc966a02f373cd3eedf189fcedd47eace82255'),
        ('GSM4185643_stateFate_inVivo', 'normed_counts.mtx.gz', 2_113_610_033,
         'e40c66221709541ef188ed1edbd022eb73fae07c913b9a8223e07102b95a99e7'),
        ('GSM4185644_stateFate_cytokinePerturbation', 'metadata.txt.gz', 1_841_487,
         'c91681cd71163b485ce3f740004b06972478a104319240200c990dc2feceba33'),
        ('GSM4185644_stateFate_cytokinePerturbation', 'gene_names.txt.gz', 66_143,
         '61f02cca1813e00dfe6563d856a39e5fa9e703f52671dc3ae65d5dd98c40d8c9'),
        ('GSM4185644_stateFate_cytokinePerturbation', 'normed_counts.mtx.gz', 341_833_106,
         'df86b0efce1b20c57faadb279840e73bc98ec5c3979f9d26c58bca85e1d35dbc'),
    )],
    'GSE275562': [('GSE275562_mudata_with_annotation_all.h5mu',
                   f'{GEO}/GSE275nnn/GSE275562/suppl/GSE275562_mudata_with_annotation_all.h5mu', 25_013_766_356,
                   '3fa925446c152e3513a26404f814e8d28081c8596be0b151c20f748fb1f5cf75')],
}
# uns['metadata'] of each study (time_of_experiment is added per file)
METADATA = {
    'E-MTAB-6967': {'organ': 'embryo', 'platform': '', 'tissue': ''},
    'GSE106340': {'organ': 'fibroblast', 'platform': '10x Genomics', 'tissue': 'Mouse embryonic fibroblast'},
    'GSE115943': {'organ': 'fibroblast', 'platform': '10x Genomics', 'tissue': 'Mouse embryonic fibroblast'},
    'GSE132188': {'organ': 'pancreas', 'platform': '10x Genomics', 'tissue': 'embryonic pancreatic epithelial cells'},
    'tome-mouse': {'organ': 'embryo', 'platform': '', 'tissue': ''},
    'GSE140802': {'expression_unit': 'normed counts', 'organ': 'bone marrow', 'platform': 'inDrops',
                  'tissue': 'mouse bone marrow progenitors'},
    'GSE275562': {'organ': 'pancreas', 'platform': '10x Genomics', 'technology': '10x Multiome',
                  'tissue': 'pancreatic epithelial cells'},
}
LARRY_SAMPLES = ('GSM4185642_stateFate_inVitro', 'GSM4185643_stateFate_inVivo',
                 'GSM4185644_stateFate_cytokinePerturbation')
LARRY_FILES = ('metadata.txt.gz', 'gene_names.txt.gz', 'normed_counts.mtx.gz')


# ------------------------------------------------------------------------------------------------ gene table, AnnData

def gene_table(aliases=False):
    """var of every corpus file: the 33,075 genes in table order, index '0'..'33074', gene_name as a categorical in the
    category order of the study's files, resolution as a categorical; with ``aliases``, the GSE140802 files' fourth
    column (comma-separated symbols, '' for most genes) as a categorical in its stored category order."""
    import pandas as pd
    genes = pd.read_csv(GENES, sep='\t', dtype=str, keep_default_na=False)
    categories = NAME_CATEGORIES.read_text().split('\n')[:-1]
    var = pd.DataFrame({'gene_id': genes['gene_id'].to_numpy(dtype=object),
                        'gene_name': pd.Categorical(genes['gene_name'], categories=categories),
                        'resolution': pd.Categorical(genes['resolution'])},
                       index=pd.Index([str(i) for i in range(len(genes))], dtype=object))
    if aliases:
        listed = pd.read_csv(ALIASES, sep='\t', dtype={'row': int, 'aliases': str}, keep_default_na=False)
        values = [''] * len(genes)
        for row, value in zip(listed['row'], listed['aliases']):
            values[row] = value
        var['aliases'] = pd.Categorical(values, categories=ALIAS_CATEGORIES.read_text().split('\n')[:-1])
    return var


def to_gene_table(counts, gene_ids, column, dtype):
    """Counts (cells x source genes, scipy sparse) as a CSR matrix on the gene table: each source gene goes to the
    column of its Ensembl id (``column``: id -> column), genes without a column are left out; sorted indices."""
    import numpy as np
    import scipy.sparse as sp
    cols = np.array([column.get(g, -1) for g in gene_ids], dtype=np.int64)
    mapped = cols[cols >= 0]
    if len(np.unique(mapped)) != len(mapped):
        raise SystemExit('two source genes share one column of the gene table')
    coo = counts.tocoo()
    keep = cols[coo.col] >= 0
    out = sp.csr_matrix((coo.data[keep].astype(dtype), (coo.row[keep], cols[coo.col[keep]])),
                        shape=(counts.shape[0], len(column)))
    out.sum_duplicates()
    out.sort_indices()
    return out


def corpus_file(X, obs, study, time, var, names=None):
    """One corpus file as AnnData: X on the gene table; obs = the given columns (barcode first) and time_of_sampling,
    indexed by ``names`` (default: the barcodes), made unique as anndata does; var = the gene table; uns['metadata'] =
    the study's description with the time point."""
    import anndata as ad
    import pandas as pd
    obs = pd.DataFrame(obs)
    obs['time_of_sampling'] = float(time)
    index = obs['barcode'] if names is None else names
    obs.index = pd.Index(pd.Series(index).astype(str).to_numpy(dtype=object), dtype=object)
    meta = {'expression_unit': 'raw counts', 'species': 'mus musculus', 'technology': 'scRNA-seq',
            'time_of_experiment': float(time), **METADATA[study]}
    adata = ad.AnnData(X=X, obs=obs, var=var.copy(), uns={'metadata': dict(sorted(meta.items()))})
    adata.obs_names_make_unique()
    return adata


def day_name(day, prefix='day'):
    """File name of a time point as the catalog parses it: day 8.25 -> day_8p25.h5ad."""
    whole, frac = divmod(round(day * 100), 100)
    return f'{prefix}_{whole}p{frac:02d}.h5ad'


# ----------------------------------------------------------------------------------------------- readers of the sources

def read_mtx(handle):
    """A Matrix Market matrix (genes x cells) from a file object, as cells x genes CSR."""
    import scipy.io
    return scipy.io.mmread(handle).T.tocsr()


def read_lines(handle):
    return [line.rstrip('\n').split('\t') for line in io.TextIOWrapper(handle, encoding='utf-8')]


def read_tenx_h5(handle):
    """A Cell Ranger 2 HDF5 matrix (one genome group: data, indices, indptr, shape, genes, barcodes) as cells x genes
    CSR, Ensembl ids, barcodes."""
    import h5py
    import scipy.sparse as sp
    with h5py.File(handle, 'r') as h:
        g = h[list(h.keys())[0]]
        m = sp.csc_matrix((g['data'][:], g['indices'][:], g['indptr'][:]), shape=tuple(g['shape'][:]))
        return m.T.tocsr(), [x.decode() for x in g['genes'][:]], [x.decode() for x in g['barcodes'][:]]


def read_seurat(path):
    """Counts (cells x genes CSR), gene ids, cell names and cell types of a TOME Seurat object (assay RNA, slot
    counts; meta.data column cell_type), read with the rdata package."""
    import numpy as np
    import scipy.sparse as sp
    import warnings
    try:
        import rdata
    except ImportError:
        raise SystemExit('reading the TOME objects needs the rdata package: pip install rdata') from None
    with warnings.catch_warnings():                # rdata has no Python classes for Seurat, Assay, dgCMatrix: it
        warnings.simplefilter('ignore')            # warns and returns their slots, which is what is read here
        parsed = rdata.parser.parse_file(path)
        obj = rdata.conversion.SimpleConverter().convert(parsed)
    del parsed
    counts = vars(obj.assays['RNA'].counts)
    genes, cells = (list(map(str, names)) for names in counts['Dimnames'])
    m = sp.csc_matrix((counts['x'], counts['i'], counts['p']), shape=tuple(int(d) for d in counts['Dim']))
    types = getattr(obj, 'meta.data')['cell_type'].astype(str).to_numpy(dtype=object)
    if len(types) != len(cells):
        raise SystemExit(f'{path}: {len(types)} rows of meta.data for {len(cells)} cells')
    return m.T.tocsr(), genes, np.asarray(cells, dtype=object), types


# ------------------------------------------------------------------------------------------------------ the studies
# Each builder yields (path relative to the data root, function returning the AnnData of that file), one per file.

def emtab6967(folder, var, column):
    """The whole atlas (atlas_data.tar.gz: atlas/raw_counts.mtx, genes x 139,331 cells; atlas/genes.tsv;
    atlas/meta.csv, one row per cell in matrix order with barcode, sample, stage and celltype); one file per stage
    E6.5-E8.5, the cells of the pooled 'mixed_gastrulation' stage are left out.  Cell names are the barcodes made
    unique over the remaining cells in matrix order (a barcode seen in an earlier sample gets -1, -2, ...); cell types
    without an annotation (doublets, stripped nuclei) are the string 'nan'."""
    import numpy as np
    import pandas as pd
    from anndata.utils import make_index_unique
    tar = tarfile.open(folder / 'atlas_data.tar.gz', mode='r:gz')
    meta = genes = counts = None
    for member in tar:                                 # one pass over the compressed archive
        if member.name == 'atlas/meta.csv':
            meta = pd.read_csv(tar.extractfile(member), low_memory=False)
        elif member.name == 'atlas/genes.tsv':
            genes = [row[0] for row in read_lines(tar.extractfile(member))]
        elif member.name == 'atlas/raw_counts.mtx':
            counts = read_mtx(tar.extractfile(member))
    if counts is None or meta is None or genes is None or counts.shape != (len(meta), len(genes)):
        raise SystemExit('atlas_data.tar.gz: raw_counts.mtx, genes.tsv or meta.csv missing or inconsistent')
    counts = to_gene_table(counts, genes, column, np.float32)
    staged = meta['stage'].astype(str).str.fullmatch(r'E\d+(\.\d+)?').to_numpy()
    names = pd.Series(make_index_unique(pd.Index(meta['barcode'].astype(str).to_numpy(dtype=object)[staged])),
                      index=np.flatnonzero(staged))
    stages = pd.unique(meta['stage'][staged])

    def build(stage):
        rows = np.flatnonzero(meta['stage'].to_numpy() == stage)
        obs = {'barcode': meta['barcode'].to_numpy()[rows], 'cell_type': meta['celltype'].astype(str).to_numpy()[rows]}
        return corpus_file(counts[rows], obs, 'E-MTAB-6967', float(stage[1:]), var, names=names.loc[rows].to_numpy())
    for stage in sorted(stages, key=lambda s: float(s[1:])):
        yield f'E-MTAB-6967/h5ad_out/{day_name(float(stage[1:]))}', (lambda s=stage: build(s))


def gse106340(folder, var, column):
    """22 samples (GSE106340_RAW.tar: <GSM>_<label>.{matrix.mtx,genes.tsv,barcodes.tsv}.gz); label D<day>[-<rep>]
    [-2i|-serum] or iPSCs-<medium>; the samples of a day are joined in GEO sample order; the iPSC samples are day 17."""
    import numpy as np
    import scipy.sparse as sp
    tar = tarfile.open(folder / 'GSE106340_RAW.tar')
    samples = {}
    for name in sorted(m.name for m in tar.getmembers() if m.name.endswith('.matrix.mtx.gz')):
        label = name[:-len('.matrix.mtx.gz')].split('_', 1)[1]
        day = float(re.match(r'D(\d+)', label).group(1)) if label.startswith('D') else 17.0
        medium = '2i' if label.endswith('2i') else 'serum' if label.endswith('serum') else ''
        samples.setdefault(day, []).append((name[:-len('.matrix.mtx.gz')], medium))

    def build(day):
        X, barcodes, media = [], [], []
        for prefix, medium in samples[day]:
            genes = read_lines(gzip.open(tar.extractfile(prefix + '.genes.tsv.gz')))
            cells = [row[0] for row in read_lines(gzip.open(tar.extractfile(prefix + '.barcodes.tsv.gz')))]
            X.append(to_gene_table(read_mtx(gzip.open(tar.extractfile(prefix + '.matrix.mtx.gz'))),
                                   [g[0] for g in genes], column, np.float32))
            barcodes += cells
            media += [medium] * len(cells)
        obs = {'barcode': barcodes, 'cell_type': [''] * len(barcodes), 'cell_treatment': media}
        return corpus_file(sp.vstack(X, format='csr'), obs, 'GSE106340', day, var)
    for day in sorted(samples):
        yield f'GSE106340/h5ad_out/{day_name(day)}', (lambda day=day: build(day))


def gse115943(folder, var, column):
    """126 samples (GSE115943_RAW.tar: <GSM>_D<day>_<Dox|2i|serum>_<C1|C2>_gene_bc_mat.h5); one leaf per channel;
    days up to 8 have one Dox sample per channel, later days one 2i and one serum sample, of which the study's files
    hold the serum sample; DiPSC = day 19."""
    import numpy as np
    tar = tarfile.open(folder / 'GSE115943_RAW.tar')
    samples = {}
    for name in sorted(m.name for m in tar.getmembers() if m.name.endswith('_gene_bc_mat.h5')):
        _, day, medium, channel = name[:-len('_gene_bc_mat.h5')].split('_')
        day = 19.0 if day == 'DiPSC' else float(day[1:])
        if medium in ('Dox', 'serum'):
            if (channel, day) in samples:
                raise SystemExit(f'two samples for {channel} day {day}')
            samples[channel, day] = (name, medium)

    def build(channel, day):
        name, medium = samples[channel, day]
        counts, genes, barcodes = read_tenx_h5(tar.extractfile(name))
        obs = {'barcode': barcodes, 'cell_type': [''] * len(barcodes), 'cell_treatment': [medium] * len(barcodes)}
        return corpus_file(to_gene_table(counts, genes, column, np.float32), obs, 'GSE115943', day, var)
    for channel, day in sorted(samples):
        yield f'GSE115943/h5ad_out/{channel}/{day_name(day)}', (lambda c=channel, d=day: build(c, d))


def gse132188(folder, var, column):
    """4 stages (GSE132188_RAW.tar: <GSM>_E<stage>_counts.tar.gz with mm10/{matrix.mtx, genes.tsv, barcodes.tsv});
    counts kept as the int64 the Matrix Market reader returns; obs index named 'barcode'."""
    import numpy as np
    tar = tarfile.open(folder / 'GSE132188_RAW.tar')
    stages = {float(re.search(r'_E(\d+)_(\d)_counts', m.name).expand(r'\1.\2')): m.name
              for m in tar.getmembers() if m.name.endswith('_counts.tar.gz')}

    def build(stage):
        inner = tarfile.open(fileobj=tar.extractfile(stages[stage]), mode='r:gz')
        member = {m.name.rsplit('/', 1)[-1]: m for m in inner.getmembers() if m.isfile()}
        genes = [row[0] for row in read_lines(inner.extractfile(member['genes.tsv']))]
        barcodes = [row[0] for row in read_lines(inner.extractfile(member['barcodes.tsv']))]
        counts = read_mtx(inner.extractfile(member['matrix.mtx']))
        obs = {'barcode': barcodes, 'cell_type': [''] * len(barcodes)}
        adata = corpus_file(to_gene_table(counts, genes, column, np.int64), obs, 'GSE132188', stage, var)
        adata.obs.index.name = 'barcode'
        return adata
    for stage in sorted(stages):
        yield f'GSE132188/h5ad_out/{day_name(stage, "Day")}', (lambda s=stage: build(s))


def tome(folder, var, column):
    """20 Seurat objects, one per stage; E8.5a and E8.5b form the E8.5 file (anndata.concat: cell names suffixed _0
    and _1, uns dropped)."""
    import anndata as ad
    import numpy as np

    def part(stage, day):
        counts, genes, cells, types = read_seurat(folder / f'seurat_object_{stage}.rds')
        obs = {'barcode': cells, 'cell_type': types}
        return corpus_file(to_gene_table(counts, genes, column, np.float32), obs, 'tome-mouse', day, var)

    def build(stages, day):
        if len(stages) == 1:
            return part(stages[0], day)
        joined = ad.concat([part(s, day) for s in stages], index_unique='_')
        joined.var = var.copy()                    # concat keeps only the var index
        return joined
    days = {}
    for stage in TOME_STAGES:
        days.setdefault(float(re.match(r'E(\d+(?:\.\d+)?)', stage).group(1)), []).append(stage)
    for day, stages in sorted(days.items()):
        yield f'tome-mouse/h5ad_out/{day_name(day)}', (lambda s=stages, d=day: build(s, d))


def larry(folder, var, column):
    """GSE140802, three samples (GSM4185642-GSM4185644), each published as <sample>_metadata.txt.gz (one row per cell:
    Library, Cell barcode, Time point, Cell type annotation, ...), <sample>_gene_names.txt.gz (gene symbols) and
    <sample>_normed_counts.mtx.gz (cells x genes, the authors' normalized counts); one file per sample and time point.
    Genes: a symbol goes to the first column whose gene_name equals it, else to the first column that lists it among its
    aliases; the values are converted to float32 and symbols that meet in one column are summed.  Cells in the
    metadata's order, named <Library>|<Cell barcode>; the cell type is looked up by that name (dict, last row wins)."""
    import numpy as np
    import pandas as pd
    import scipy.io
    import scipy.sparse as sp
    var = gene_table(aliases=True)
    by_name, by_alias = {}, {}
    for j, (name, listed) in enumerate(zip(var['gene_name'].astype(str), var['aliases'].astype(str))):
        by_name.setdefault(name, j)
        for symbol in (listed.split(',') if listed else ()):
            by_alias.setdefault(symbol, j)
    loaded = {}

    def load(sample):
        """Metadata, cell names and the counts on the gene table of one sample (kept while its files are built)."""
        if sample not in loaded:
            loaded.clear()
            prefix = folder / sample
            meta = pd.read_csv(f'{prefix}_metadata.txt.gz', sep='\t')
            symbols = [line.rstrip('\n') for line in gzip.open(f'{prefix}_gene_names.txt.gz', 'rt')]
            counts = scipy.io.mmread(f'{prefix}_normed_counts.mtx.gz').tocsr()
            if counts.shape != (len(meta), len(symbols)):
                raise SystemExit(f'{sample}: counts {counts.shape}, {len(meta)} cells and {len(symbols)} genes listed')
            cols = np.array([by_name.get(x, by_alias.get(x, -1)) for x in symbols])
            if (cols < 0).any():
                raise SystemExit(f'{sample}: {int((cols < 0).sum())} gene symbols have no column in the gene table')
            if np.bincount(cols).max() > 2:            # a sum of two float32 values does not depend on its order
                raise SystemExit(f'{sample}: more than two symbols meet in one column')
            onto = sp.csr_matrix((np.ones(len(cols), np.float32), (np.arange(len(cols)), cols)),
                                 shape=(len(cols), len(var)))
            names = (meta['Library'].astype(str) + '|' + meta['Cell barcode'].astype(str)).to_numpy(dtype=object)
            types = dict(zip(names, meta['Cell type annotation'].astype(str)))
            loaded[sample] = meta, names, types, counts.astype(np.float32) @ onto
        return loaded[sample]

    def build(sample, day):
        meta, names, types, counts = load(sample)
        rows = np.flatnonzero(meta['Time point'].to_numpy() == day)
        X = sp.csr_matrix(counts[rows])
        X.sort_indices()
        obs = {'barcode': meta['Cell barcode'].astype(str).to_numpy()[rows],
               'cell_type': [types[n] for n in names[rows]]}
        return corpus_file(X, obs, 'GSE140802', day, var, names=names[rows])
    for sample in LARRY_SAMPLES:
        days = pd.read_csv(folder / f'{sample}_metadata.txt.gz', sep='\t', usecols=['Time point'])['Time point']
        for day in sorted(days.unique()):
            yield (f'GSE140802/h5ad_out/{sample}/{day_name(float(day), "Day")}',
                   (lambda s=sample, d=day: build(s, d)))


def gse275562(folder, var, column):
    """The RNA modality of GSE275562_mudata_with_annotation_all.h5mu (mod/rna): its cell table (stage_num per cell), its
    gene table (gene_ids: Ensembl ids) and its raw_counts layer; nothing else of the 25 GB file is read.  One file per
    stage (E15.5 holds both replicates), cells in the cell table's order, cell type left empty."""
    import h5py
    import numpy as np
    try:
        from anndata.io import read_elem
    except ImportError:                            # anndata < 0.11
        from anndata.experimental import read_elem
    with h5py.File(folder / 'GSE275562_mudata_with_annotation_all.h5mu', 'r') as f:
        cells = read_elem(f['mod/rna/obs'])
        genes = read_elem(f['mod/rna/var'])['gene_ids'].astype(str).tolist()
        counts = read_elem(f['mod/rna/layers/raw_counts'])
    counts = to_gene_table(counts.tocsr(), genes, column, np.float32)
    stage = cells['stage_num'].to_numpy()

    def build(day):
        rows = np.flatnonzero(stage == day)
        obs = {'barcode': cells.index.to_numpy(dtype=object)[rows], 'cell_type': [''] * len(rows)}
        return corpus_file(counts[rows], obs, 'GSE275562', day, var)
    for day in sorted(np.unique(stage)):
        yield f'GSE275562/h5ad_out/{day_name(float(day))}', (lambda d=day: build(d))


# ------------------------------------------------------------------------------------------------ checks

def _strings(values):
    """Strings as one uint8 array (each followed by a NUL byte), for arrays_digest."""
    import numpy as np
    return np.frombuffer(''.join(f'{v}\0' for v in values).encode(), dtype=np.uint8)


def _frame_items(name, frame):
    import pandas as pd
    items = [(f'{name}.index[{frame.index.name}]', _strings(frame.index))]
    for col in frame.columns:
        s = frame[col]
        if isinstance(s.dtype, pd.CategoricalDtype):
            items += [(f'{name}.{col}:categories', _strings(s.cat.categories)),
                      (f'{name}.{col}:codes[{s.cat.ordered}]', s.cat.codes.to_numpy())]
        elif s.dtype == object:
            items.append((f'{name}.{col}:object', _strings(s)))
        else:
            items.append((f'{name}.{col}', s.to_numpy()))
    return items


def content_digest(path):
    """SHA-256 of an h5ad file's content as anndata reads it: X (dtype, shape and CSR arrays), obs and var (index
    with its name; each column in order: categories and codes of a categorical, the strings of an object column, the
    values of a numeric one) and uns (JSON with sorted keys)."""
    import anndata as ad
    import numpy as np
    adata = ad.read_h5ad(path)
    X = adata.X
    items = [(f'X.shape{X.shape}', np.zeros(0)), ('X.data', X.data), ('X.indices', X.indices), ('X.indptr', X.indptr)]
    items += _frame_items('obs', adata.obs) + _frame_items('var', adata.var)

    def plain(v):
        if isinstance(v, dict):
            return {k: plain(x) for k, x in v.items()}
        return v.item() if hasattr(v, 'item') else v
    items.append(('uns', _strings([json.dumps(plain(dict(adata.uns)), sort_keys=True)])))
    return arrays_digest(items)


def expected_files():
    import pandas as pd
    return pd.read_csv(FILES, sep='\t', dtype={'path': str}).set_index('path')


def compare(path, row):
    """How the file at ``path`` compares with the study's file (``row`` of files.tsv): 'bytes identical to the study's
    file', 'same content as the study's file, other bytes', or None when the content differs."""
    if path.stat().st_size == row['bytes'] and digest(path) == row['sha256']:
        return "bytes identical to the study's file"
    if content_digest(path) == row['content_sha256']:
        return "same content as the study's file, other bytes"
    return None


# ------------------------------------------------------------------------------------------------ main

BUILDERS = {'E-MTAB-6967': emtab6967, 'GSE106340': gse106340, 'GSE115943': gse115943, 'GSE132188': gse132188,
            'tome-mouse': tome, 'GSE140802': larry, 'GSE275562': gse275562}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--studies', nargs='+', choices=STUDIES, default=list(STUDIES))
    ap.add_argument('--out', type=Path, default=OUT,
                    help='data root to write the h5ad files into (default %(default)s)')
    ap.add_argument('--downloads', type=Path, default=DOWNLOADS,
                    help='folder for the downloaded source files, one subfolder per study (default %(default)s)')
    args = ap.parse_args()
    log = Log(args.out)
    for table, sha in TABLE_SHA.items():
        if digest(table) != sha:
            log.stop(f'{table}: not the table this script was written for (SHA-256 {sha})')
    expected = expected_files()
    var = gene_table()
    column = {g: i for i, g in enumerate(var['gene_id'])}
    written = []

    def keep(rel):
        """Check a file already in the data root; one with other content stops the script."""
        present = compare(args.out / rel, expected.loc[rel])
        if present is None:
            log.stop(f'{args.out / rel} exists with other content; it is not overwritten')
        log(f'{rel}: present ({present}), kept')
        written.append(args.out / rel)
    for study in args.studies:
        rels = [rel for rel in expected.index if rel.split('/', 1)[0] == study]
        if all((args.out / rel).exists() for rel in rels):      # nothing to convert: no download either
            for rel in rels:
                keep(rel)
            log(f'{study}: done')
            continue
        folder = args.downloads / study
        staging = folder / 'staging'               # outside the data root: the catalog reads every .h5ad under it
        for name, url, size, sha in SOURCES[study]:
            fetch(url, folder / name, sha, log, size=size)
        for rel, build in BUILDERS[study](folder, var, column):
            final, row = args.out / rel, expected.loc[rel]
            if final.exists():
                keep(rel)
                continue
            path = staging / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            adata = build()
            if adata.n_obs != row['cells']:
                log.stop(f'{rel}: {adata.n_obs} cells, the study\'s file has {row["cells"]}')
            adata.write_h5ad(path)
            del adata
            verdict = compare(path, row)
            if verdict is None:
                log.stop(f'{rel}: content differs from the study\'s file; the converted file is left in {path}')
            final.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(path), final)
            written.append(final)
            log(f'{rel}: written, {row["cells"]} cells ({verdict})')
        if staging.exists():
            shutil.rmtree(staging)
        log(f'{study}: done')
    present = [args.out / rel for rel in expected.index if (args.out / rel).exists()]
    write_sha256_list(args.out, present)
    log(f'done: {len(written)} files checked in this run; {len(present)} of the {len(expected)} corpus files are in '
        f'{args.out} (sha256.txt)')


if __name__ == '__main__':
    main()
