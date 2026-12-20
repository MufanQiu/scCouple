#!/usr/bin/env python3
"""Download the PRESCIENT authors' KEGG growth rates of the LARRY cells and convert them into the files the code reads.

What: PRESCIENT (Yeo, Saksena and Gifford, Nat. Commun. 12:3222, 2021) estimated a log growth rate per day for every
cell of the LARRY in vitro data (Weinreb et al., Science 2020) from KEGG birth and death gene sets and published them as
``Weinreb2020_growth-all_kegg.pt`` with the pre-processed data of github.com/gifford-lab/prescient-analysis.  The file
holds one array per time point (days 2, 4 and 6), each in the GEO order of that day's cells, which is the row order
of our LARRY cell table.  The WOT transport plans and the self-coupling projection weight every source cell by exp(2 g) with
these rates, and the scDiffEq rows read them as the authors' growth weights.

From where: the pre-processed data folder linked from the prescient-analysis README (a Dropbox share) has been removed
by its owner.  The scDiffEq authors republished the same file, byte for byte, on figshare (article 29096231,
doi:10.6084/m9.figshare.29096231.v1, file 54635780) and in github.com/scDiffEq/scdiffeq-analyses (commit 0c630b3d,
``assets/``).  The script downloads it from figshare, falling back to the GitHub copy, and checks its size, md5
(figshare's record) and SHA-256 against the copy the study read.

Why the conversion: the fate code reads the rates through the study's mapping onto benchmark rows, which this script
rebuilds exactly as the study did:

  third_party/prescient-analysis/artifacts/data/data/Weinreb2020_fate/Weinreb2020_growth-all_kegg.pt
      the authors' file, where experiments/baselines/scdiffeq.py and scdiffeq_positive_control.py read it
      (PRESCIENT_GROWTH; inside the prescient-analysis checkout of experiments.baselines.fetch_third_party)
  <work>/earlier_runs/baselines_intervention/growth_inputs/weinreb/growth-kegg.pt, training_rows.npz
      the rates of the training-split cells of each day ({'w': [3 arrays], 'm': [3 all-true masks]}) and their rows in
      the cell table (keys '2.0', '4.0', '6.0')
  <work>/earlier_runs/baselines_intervention/growth_reporting_inputs/weinreb/source_growth.npz, inputs.json
      the rates of the day-2 cells of the validation and test splits (keys 'val', 'test') and their rows
      (inputs.json 'source_rows'), with the fingerprints of the authors' file and of source_growth.npz

experiments/fate/clone_fate_diagnostics.py (Context.growth) reads the last four.  The rows come from the released cell
table processed/larry/cells.tsv (checked against its SHA-256).  Every written file is compared with the file the study
used: by the SHA-256 of its bytes, or, when only the bytes differ (torch.save and np.savez_compressed write the same
arrays as other bytes under other library versions), by the SHA-256 of its arrays (name, dtype, shape and data of every
array, in order); inputs.json is compared without its two 'path' fields, which name local files.  A file that differs
in content is not put in place, and an existing file with other content is not overwritten.

With --fate-train PATH the study's identity check runs first: the authors' fate_train.pt (part of the same removed
pre-processed data, 5.4 GB; obtainable only from someone who kept a copy) must give every LARRY cell the time point of
our cell table and the well of the released counts (processed/larry/counts.h5ad), and the same zero pattern of
expression on 256 genes.  Without it the check is skipped; the study ran it when it first converted the file, and the
outputs are still compared with the study's files.

  python -m experiments.baselines.fetch_third_party --only prescient-analysis      # first: the checkout
  python -m experiments.data.fetch_prescient_growth [--fate-train PATH]

The prescient-analysis repository and the figshare record state no licence; cite PRESCIENT (Yeo et al. 2021), the
LARRY data (Weinreb et al. 2020) and the figshare record when using the file.  It is not redistributed with this
repository.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil

from experiments.baselines.scdiffeq import PRESCIENT_GROWTH, PRESCIENT_GROWTH_SHA
from experiments.common import paths
from experiments.data.fetching import Log, arrays_digest, digest, fetch, write_sha256_list
from experiments.fate import clone_fate_diagnostics as diag

SOURCES = ('https://ndownloader.figshare.com/files/54635780',
           'https://raw.githubusercontent.com/scDiffEq/scdiffeq-analyses/0c630b3d2c8e71df2ce65f02b4f70c52b0948711/'
           'assets/Weinreb2020_growth-all_kegg.pt')
SIZE, MD5 = 1_749_873, '7a2b95761c4a68888a5baed5a07ce508'
CELLS = paths.data('processed', 'larry', 'cells.tsv')
CELLS_SHA = diag.cf.EXPECTED_INPUTS['metadata'][1]        # the cell table = the study's LARRY metadata
COUNTS = paths.data('processed', 'larry', 'counts.h5ad')   # read with --fate-train only
COUNTS_SHA = 'a342d091c98a1f503dbe172bfca37896431cbf0b4f30b4e9f04a0ddc5d8ad210'
FATE_TRAIN_SIZE, FATE_TRAIN_SHA = 5_437_011_471, 'aa9663cb371b36af8b78af4e9f42096a49031d0275e5b3f893d2d9872e8f4903'
GENES_SHA = 'ae8c5a5f04726a82f41997e73d8ff1ecfc752bde27f1d089c21c5063d9fd7a99'   # the check's 256 genes, joined by '\n'
SAMPLING = ('Original train.weighted_samp with exp(time_elapsed * source_log_growth); same number of simulated rows as '
            'accepted unweighted export.')
OUT = diag.GROWTH
# the files the study used: size and SHA-256 of the bytes, and the SHA-256 of the content (arrays, or the JSON without
# its 'path' fields)
EXPECTED = {
    diag.GROWTH_TRAIN: (1_226_053, '8c7059e4e8c96a661cb54c3d4f594073133edf9bb4af85488923f5251af62933',
                        '6a79dc8d189e0938a2f33c521f31a9d99a59d819c7a71f042ef844a3ed1fc71b'),
    diag.GROWTH_TRAIN_ROWS: (139_713, '74b42739300ddc38a26c5cfa22fde7b5f13d173021c365fdd6cceb938b839402',
                            'c47255386377d3e2e1b1bd622c012f480b3ca6535a9e5ec454a2456433733e42'),
    diag.GROWTH_SOURCE: (65_158, '68ad4ade5960e49a35df75d6c3bfc1fb369bb15a9de5455e4e544a9b2dabf66c',
                       '1183ea6cf204cd280031801627fae641a9c7dd047c47af65f800fe48da6509d5'),
    diag.GROWTH_SOURCE_INPUTS: (110_978, '1e31e4d029e7ba589d088d5b3003d7c7db2645eb511e2fa7fa2161ce9af71b24',
                              '394829e8774ff552404858101e00304cc6d8842d2919ad560297cc5752434d0e'),
}


def fingerprint(path, record_as=None):
    """The study's file record: path, SHA-256 and size (``record_as``: the path to record, when the file is read from a
    temporary location)."""
    path = Path(path)
    return {'path': str(record_as or path), 'sha256': digest(path), 'size_bytes': path.stat().st_size}


def content_digest(path):
    """SHA-256 of what the code reads from one of the four files: the arrays of growth-kegg.pt ('w' then 'm') or of an
    .npz (in file order), or the JSON of inputs.json without its 'path' fields (sorted keys, no spaces)."""
    import numpy as np
    path = Path(path)
    if path.suffix == '.pt':
        import torch
        obj = torch.load(path, map_location='cpu', weights_only=False)
        if list(obj) != ['w', 'm']:
            raise SystemExit(f'{path}: keys {list(obj)}, expected w and m')
        return arrays_digest([(f'{k}/{i}', a) for k in ('w', 'm') for i, a in enumerate(obj[k])])
    if path.suffix == '.npz':
        with np.load(path) as z:
            return arrays_digest([(k, z[k]) for k in z.files])

    def strip(v):
        if isinstance(v, dict):
            return {k: strip(x) for k, x in v.items() if k != 'path'}
        return [strip(x) for x in v] if isinstance(v, list) else v
    text = json.dumps(strip(json.loads(path.read_text())), sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(text.encode()).hexdigest()


def compare(path, role):
    """How the file at ``path`` compares with the study's file for the output ``role`` (a key of EXPECTED): 'bytes
    identical to the study's file', 'same content as the study's file, other bytes', or None when the content
    differs."""
    size, sha, content = EXPECTED[role]
    if path.stat().st_size == size and digest(path) == sha:
        return "bytes identical to the study's file"
    if content_digest(path) == content:
        return "same content as the study's file, other bytes"
    return None


def identity_check(fate_train, log):
    """The study's check that the authors' arrays are in the order of our cells (port of its prepare step): cell ids
    0..n-1; time point per cell equal in our table, the released counts and the authors' fate_train.pt; well per cell
    equal in the counts and fate_train.pt; on 256 genes spread over the genes both files hold, expression > 0 in the
    counts exactly where the authors' scaled expression is above its per-gene minimum."""
    import anndata as ad
    import numpy as np
    import pandas as pd
    import torch
    for path, size, sha in ((fate_train, FATE_TRAIN_SIZE, FATE_TRAIN_SHA), (COUNTS, None, COUNTS_SHA)):
        if (size is not None and path.stat().st_size != size) or digest(path) != sha:
            log.stop(f'{path}: not the file the study checked against (SHA-256 {sha})')
    meta = pd.read_csv(CELLS, sep='\t')
    adata = ad.read_h5ad(COUNTS, backed='r')
    np.testing.assert_array_equal(meta.cell_id, np.arange(len(meta)))
    np.testing.assert_array_equal(meta.time, adata.obs['Time point'])
    original = torch.load(fate_train, map_location='cpu', weights_only=False)
    np.testing.assert_array_equal(original['meta'].index, np.arange(len(meta)))
    np.testing.assert_array_equal(original['meta']['Time point'], meta.time)
    np.testing.assert_array_equal(original['meta'].Well, adata.obs.Well)
    genes = [g for g in original['data'].columns if g in adata.var_names]
    genes = [genes[i] for i in np.linspace(0, len(genes) - 1, 256, dtype=int)]
    expression = adata[:, genes].X.toarray()
    published = original['data'][genes].to_numpy()
    observed_bits = expression > 0
    published_bits = published > published.min(axis=0, keepdims=True) + 1e-8
    np.testing.assert_array_equal(observed_bits, published_bits)
    adata.file.close()
    genes_sha = hashlib.sha256('\n'.join(genes).encode()).hexdigest()
    if genes_sha != GENES_SHA:
        log.stop(f'the 256 genes of the check differ from the study\'s (SHA-256 {genes_sha}, expected {GENES_SHA})')
    log(f'identity check passed: {len(meta)} cells (time point and well), zero patterns of 256 genes '
        f'({observed_bits.size} comparisons)')


def convert(kegg, tmp, log):
    """The study's conversion (its prepare and prepare-reporting-growth steps, Weinreb part) into the folder ``tmp``,
    under the final file names (torch.save names the archive after the file).  Returns the source rows of
    inputs.json."""
    import numpy as np
    import pandas as pd
    import torch
    meta = pd.read_csv(CELLS, sep='\t')
    if not np.array_equal(meta.cell_id.to_numpy(), np.arange(len(meta))):
        log.stop(f'{CELLS}: cell ids are not 0..n-1')
    weights = torch.load(kegg, map_location='cpu', weights_only=False)
    times = sorted(meta.time.unique())
    if len(weights['w']) != len(times):
        log.stop(f'{len(weights["w"])} arrays in the growth file, {len(times)} time points in the cell table')
    selected, indices = [], []
    for i, t in enumerate(times):
        all_rows = np.flatnonzero(meta.time.to_numpy() == t)
        train = meta.iloc[all_rows]['split'].eq('train').to_numpy()
        w = np.asarray(weights['w'][i])
        if len(w) != len(all_rows) or not np.isfinite(w).all():
            log.stop(f'day {t}: {len(w)} rates for {len(all_rows)} cells, or a rate that is not finite')
        if 'm' in weights and not np.asarray(weights['m'][i]).all():
            log.stop(f'day {t}: the authors\' mask excludes cells')
        selected.append(w[train].copy())
        indices.append(all_rows[train])
    train_dir, report_dir = tmp / 'growth_inputs', tmp / 'growth_reporting_inputs'
    train_dir.mkdir()
    report_dir.mkdir()
    torch.save({'w': selected, 'm': [np.ones(len(w), dtype=bool) for w in selected]}, train_dir / 'growth-kegg.pt')
    np.savez_compressed(train_dir / 'training_rows.npz', **{str(float(t)): ids for t, ids in zip(times, indices)})
    log(f'training rows: {[len(w) for w in selected]} cells on days {[float(t) for t in times]}')
    first = meta.time.min()
    source_meta = meta[meta.time == first]
    rates = np.asarray(weights['w'][0])
    if len(rates) != len(source_meta):
        log.stop(f'{len(rates)} day-{first} rates for {len(source_meta)} cells')
    arrays = {split: rates[source_meta.split.eq(split).to_numpy()].copy() for split in ('val', 'test')}
    np.savez_compressed(report_dir / 'source_growth.npz', **arrays)
    log(f'source rows: {len(arrays["val"])} validation and {len(arrays["test"])} test cells on day {first}')
    return {split: source_meta.index[source_meta.split.eq(split)].tolist() for split in ('val', 'test')}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--fate-train', type=Path, default=None,
                    help="the authors' fate_train.pt (5.4 GB, SHA-256 aa9663cb...): run the study's identity check")
    args = ap.parse_args()
    log = Log(OUT)
    checkout = paths.third_party('prescient-analysis')
    if not (checkout / '.git').exists():
        log.stop(f'{checkout} is not a git checkout; run `python -m experiments.baselines.fetch_third_party --only '
                 'prescient-analysis` first (the growth file goes inside that checkout, where scdiffeq.py reads it)')
    kegg = fetch(SOURCES, PRESCIENT_GROWTH, PRESCIENT_GROWTH_SHA, log, size=SIZE, md5=MD5)
    if digest(CELLS) != CELLS_SHA:
        log.stop(f'{CELLS}: not the released LARRY cell table (SHA-256 {CELLS_SHA})')
    if args.fate_train is not None:
        identity_check(args.fate_train, log)
    else:
        log("identity check against the authors' fate_train.pt skipped (no --fate-train)")
    tmp = OUT / '.fetch-prescient-growth.tmp'           # this script's own staging folder, emptied on every run
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    rows = convert(kegg, tmp, log)
    staged = {diag.GROWTH_TRAIN: tmp / 'growth_inputs' / 'growth-kegg.pt',
              diag.GROWTH_TRAIN_ROWS: tmp / 'growth_inputs' / 'training_rows.npz',
              diag.GROWTH_SOURCE: tmp / 'growth_reporting_inputs' / 'source_growth.npz',
              diag.GROWTH_SOURCE_INPUTS: tmp / 'growth_reporting_inputs' / 'inputs.json'}
    record = {'source_weight': fingerprint(kegg), 'output': fingerprint(staged[diag.GROWTH_SOURCE], diag.GROWTH_SOURCE),
              'source_rows': rows, 'sampling': SAMPLING}
    staged[diag.GROWTH_SOURCE_INPUTS].write_text(json.dumps(record, indent=2, allow_nan=False) + '\n')
    for final, path in staged.items():
        name = final.relative_to(OUT)
        verdict = compare(path, final)
        if verdict is None:
            log.stop(f'{name}: content differs from the study\'s file; the converted file is left in {path}')
        if final.exists():
            present = compare(final, final)
            if present is None:
                log.stop(f'{final} exists with other content; it is not overwritten')
            log(f'{name}: present ({present}), kept')
            continue
        final.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(path), final)
        log(f'{name}: written ({verdict})')
    shutil.rmtree(tmp)
    write_sha256_list(OUT, [kegg, *staged])
    log('done: the growth file and its four converted files are in place and checked')


if __name__ == '__main__':
    main()
