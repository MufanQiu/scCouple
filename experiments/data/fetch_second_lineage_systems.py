#!/usr/bin/env python3
"""Download the published files of the second lineage-traced systems and convert them into the count files the code
reads.

What: two lineage-traced single-cell data sets, each converted by the build stage of
``experiments.fate.second_lineage_systems`` (``build``) into a cell-by-gene count matrix, a cell table and a gene list:

  celltagiep  CellTag-multi: mouse embryonic fibroblasts reprogrammed to induced endoderm progenitors (Jindal et al.,
              Nat. Biotechnol. 2024; GEO SuperSeries GSE216521).  Inputs: the 21 single-cell RNA libraries of days 3,
              12 and 21 (GSM6675617-GSM6675637, 10x filtered feature-barcode matrices) and the authors' clone table
              b4.rna&atac.r1&2_master_rev1_annotated.csv (clone and cell type of every barcoded cell).
  watermelon  Watermelon: PC9 lung cancer cells under osimertinib (Oren et al., Nature 2021; GSE150949).  Inputs: the
              count matrix and the cell metadata with lineage barcodes.

From where: GEO, through the presets celltag_multi and watermelon of ``experiments.data.fetch_geo``, which check the
size and SHA-256 of every file against the copy the study used.  GEO does not hold the CellTag-multi clone table;
the preset takes it from the authors' repository github.com/morris-lab/CellTag-multi-2023 (folder clone_tables/) at
commit ba88240170931150e8a67c979967ffddb31d0ffc, the commit that added it; the default branch holds the same file.

Why: the code reads these files as <work>/fate/second_lineage_systems/data/<dataset>/{counts.npz, obs.tsv, genes.tsv}:
``experiments.fate.lineage_readout`` (counts_qc, tsv_genes), and through it ``experiments.fate.ot_fate_baseline.System``
with expression (systems C and M), the codec's target packs C and M (``experiments.encoder.count_splitting_codec``
stages pack-targets and fit-digests), ``experiments.encoder.train_shared_encoder`` (totals_all) and the cell-cycle score
of ``experiments.self_coupling.cycle_regressed_cost_celltag_multi``.  Those readers of System also read the task
directory <work>/fate/second_lineage_systems/representations/<dataset>/, which this script does not write.

Files written, in <work>/fate/second_lineage_systems/data/<dataset>/:
  counts.npz   cells x genes counts (scipy CSR, float32; scipy.sparse.save_npz, compressed)
  obs.tsv      one row per cell in matrix order: cell id, sample, day, replicate, total counts, detected genes, percent
               mitochondrial counts, clone, fate (and the authors' annotation), quality-control flag qc_pass
  genes.tsv    gene symbol and gene id of every matrix column
  build.json   the build record: SHA-256 of every input, cells per sample, quality control, clone inventory
  sha256.txt   digest, name and size of the four files
The downloads go to <work>/downloads/{celltag_multi, watermelon}/ (experiments/forecasting/further_time_courses.py
reads the watermelon folder too); this script's log is <work>/fate/second_lineage_systems/data/fetch.log.

The check: every written file is compared with the file the study used, by the size and SHA-256 of its bytes.
obs.tsv, genes.tsv and counts.npz have the bytes of the study's files with the library versions of
environment/requirements-lock-cpu.txt (numpy 1.26.4, scipy 1.13.1, pandas 2.3.3, h5py 3.16.0) and zlib 1.3.1.  Other
versions of numpy or zlib can compress counts.npz into other bytes; it then passes when its arrays are equal (SHA-256
over the name, dtype, shape and data of each array, in file order; ``fetching.arrays_digest``).  build.json records the
time of the build, the environment of the run and the digests of the written files, so it is compared without its
fields 'utc', 'environment' and 'files' (the files are checked one by one).  The files are built in a staging folder
and put in place only when all four pass; a file that fails stays in the staging folder and the script stops; an
existing file with other content is not overwritten, and a complete set already in place is kept without building
again.

  python -m experiments.data.fetch_second_lineage_systems   # both data sets

Cost, measured on a Linux server with 8 threads: 1.16 GB of downloads (CellTag-multi 1.03 GB, Watermelon 0.12 GB); the
conversion of CellTag-multi took 8 minutes with a peak of 12.3 GB of memory, Watermelon 3.5 minutes and 3.7 GB; the
written files take 1.92 GB.  The build runs on CPU with at most CWM_SECOND_SYSTEM_THREADS threads (default 8).

GEO records carry no data licence (public under the NCBI GEO terms); the CellTag-multi repository states no licence.
Cite the two papers when using the data.  None of these files is redistributed with this repository.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import shutil

from experiments.data import fetch_geo
from experiments.data.fetching import Log, arrays_digest, digest, write_sha256_list
from experiments.fate import second_lineage_systems as ss
from experiments.fate.lineage_readout import SS_OUT

DATASETS = ('celltagiep', 'watermelon')
FILES = ('counts.npz', 'obs.tsv', 'genes.tsv', 'build.json')
# data set -> (fetch_geo preset, the folder the build stage reads it from)
INPUTS = {'celltagiep': ('celltag_multi', ss.CELLTAG), 'watermelon': ('watermelon', ss.WATERMELON)}
OUT = SS_OUT / 'data'                           # where experiments.fate.lineage_readout reads the files
STAGE = OUT / '.fetch-second-lineage-systems.tmp'   # this script's staging folder, emptied on every build
RECORD_SKIP = ('utc', 'environment', 'files')   # build.json fields left out of its comparison
# the files the study used: size and SHA-256 of the bytes, and the SHA-256 of the content (the arrays of counts.npz,
# build.json without RECORD_SKIP; None: only identical bytes are accepted)
EXPECTED = {
    'celltagiep': {
        'counts.npz': (1_622_289_179, 'cca21f58e1346377d7b6bd6e0e7e7c6a686ffc174b7d6ae804087ff3ea33d0eb',
                       'f91d0d974f64e8151ccfbfe60d8c8a997cc79de57933397cc3c11c2dfec9a22d'),
        'obs.tsv': (24_489_428, 'f5321826797f59e8d6167e40c65f5eb1dd5e165a142018e8f48dc7a1105a27b0', None),
        'genes.tsv': (823_925, '621cc91be2a23e558f3bf50b15687074e091be67d97ec6ce3228673fa3103bb1', None),
        'build.json': (6_218, '8f3e1c1172d41993e1d27f027b7b96762276a07c64ae89c40c43e22cd308d275',
                       '215ce709c1e83dcbc7e4f46fe6638d4348261a77a07538069ecca50c8e2e14b7')},
    'watermelon': {
        'counts.npz': (267_991_334, '8458be81909ca1e8f9283731800e37cc7c7393ef1622e7913e78a0075ec0ba12',
                       'd8faf5c429b468353f68ae1e635aa6804ffddf8572000293a833fbdb4ddc1f08'),
        'obs.tsv': (6_574_498, '1a3983b861944b648e49c01cd6ecdae8bc2d75c2813fc5e804ac56e6829c6fd4', None),
        'genes.tsv': (356_806, '2170c758743751831e8fcb8340d8cc72e0e0f44f68dac6c5cc4a6d589d101ae2', None),
        'build.json': (2_745, '98bb4c255ed8a9ce1ff42b287c83d71a163e35d8ceae441a09633a33b54f83a9',
                       '522e06710aec5611f438bf442649b8db314e609e4af672b8faf81fabe67f6b81')},
}


def content_digest(path):
    """SHA-256 of what is compared when the bytes differ: the arrays of an .npz (name, dtype, shape and data, in file
    order) or the JSON of build.json without RECORD_SKIP (sorted keys, no spaces)."""
    import numpy as np
    path = Path(path)
    if path.suffix == '.npz':
        with np.load(path) as z:
            return arrays_digest([(k, z[k]) for k in z.files])
    record = {k: v for k, v in json.loads(path.read_text()).items() if k not in RECORD_SKIP}
    return hashlib.sha256(json.dumps(record, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def compare(path, ds, name):
    """How the file at ``path`` compares with the study's file ``name`` of data set ``ds``: 'bytes identical to the
    study's file', 'same content as the study's file, other bytes', or None when the content differs."""
    size, sha, content = EXPECTED[ds][name]
    if path.stat().st_size == size and digest(path) == sha:
        return "bytes identical to the study's file"
    if content is not None and content_digest(path) == content:
        return "same content as the study's file, other bytes"
    return None


@contextmanager
def staged(root):
    """The build stage writes under ss.OUT / 'data' / <dataset> (ss.ds_dir); it writes under ``root`` meanwhile."""
    previous = ss.OUT
    ss.OUT = root
    try:
        yield root / 'data'
    finally:
        ss.OUT = previous


def present(ds, log):
    """The files of ``ds`` already in place: {name: verdict}; stops when one of them has other content."""
    found = {}
    for name in FILES:
        path = OUT / ds / name
        if path.exists():
            verdict = compare(path, ds, name)
            if verdict is None:
                log.stop(f'{path} exists with other content; it is not overwritten (move it aside and run again)')
            found[name] = verdict
    return found


def build_dataset(ds, log):
    """Download the inputs of ``ds``, build its files in the staging folder, check them and put them in place."""
    from threadpoolctl import threadpool_limits
    final = OUT / ds
    found = present(ds, log)
    if len(found) == len(FILES):
        for name, verdict in found.items():
            log(f'{ds}/{name}: present ({verdict}), kept')
        write_sha256_list(final, [final / name for name in FILES])
        return
    preset, folder = INPUTS[ds]
    if fetch_geo.PRESETS[preset][0]() != folder:
        log.stop(f'the fetch_geo preset {preset} writes {fetch_geo.PRESETS[preset][0]()}, the build reads {folder}')
    fetch_geo.fetch_preset(preset)
    if STAGE.exists():
        shutil.rmtree(STAGE)
    STAGE.mkdir(parents=True)
    log(f'{ds}: building in {STAGE} with at most {ss.THREADS} threads')
    with threadpool_limits(limits=ss.THREADS), staged(STAGE) as data:
        ss.build([ds])
    built = data / ds
    verdicts = {}
    for name in FILES:
        verdict = compare(built / name, ds, name)
        if verdict is None:
            log.stop(f'{ds}/{name}: content differs from the study\'s file; the built file is left in {built}')
        verdicts[name] = verdict
    final.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        if name in found:
            log(f'{ds}/{name}: present ({found[name]}), kept')
            continue
        shutil.move(str(built / name), final / name)
        log(f'{ds}/{name}: written ({verdicts[name]})')
    shutil.rmtree(STAGE)
    write_sha256_list(final, [final / name for name in FILES])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0].replace('\n', ' '))
    ap.add_argument('--datasets', default=','.join(DATASETS),
                    help=f'comma-separated, from {", ".join(DATASETS)} (default: both)')
    args = ap.parse_args()
    which = [d for d in args.datasets.split(',') if d]
    unknown = sorted(set(which) - set(DATASETS))
    if unknown or not which:
        raise SystemExit(f'unknown data sets {unknown}; choose from {", ".join(DATASETS)}')
    log = Log(OUT)
    for ds in which:
        build_dataset(ds, log)
    log(f'done: {", ".join(which)} in place and checked against the files the study used')


if __name__ == '__main__':
    main()
