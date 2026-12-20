"""Representations of the evaluation studies in an encoder's latent space, in the exact cells, order and splits of the
reference exports.

The expression of each study is loaded the way its reference exporter loaded it (LARRY and Veres: the X matrix of the
ortholog-mapped h5ad; ZESTA: the 'counts' layer of the original STOmicsDB file), then encoded with ``codec.encode``.
The output directory has the layout every downstream step reads (representations.npz with the fixed key ``scvi128``
holding the latent, metadata.tsv byte-identical to the reference export, split_manifest.json with the encoder
identity), so every downstream script runs unchanged with its representation root pointing at the encoder's root.

With ``compare``, the encoded arrays are also compared with the reference export (a regression of the encoding path).
"""
from __future__ import annotations

from pathlib import Path
import shutil
import time

import numpy as np

from experiments.common import paths
from experiments.forecasting.finetune.recipes import (REPRESENTATIONS, SCVI_REPS, array_sha, environment, log, now,
                                                      read_json, sha, write_json)

SOURCES = {
    'weinreb': {'h5ad': paths.data('processed/larry/counts.h5ad'),
                'sha256': 'a342d091c98a1f503dbe172bfca37896431cbf0b4f30b4e9f04a0ddc5d8ad210', 'layer': 'X'},
    'veres': {'h5ad': paths.data('processed/veres/counts.h5ad'), 'sha256': None, 'layer': 'X'},
    # ZESTA counts are not redistributed: the original STOmicsDB file, downloaded by the data scripts
    'zestaspatial': {'h5ad': paths.data('external/zesta/spatial_sixtime_slice_stereoseq.h5ad'), 'sha256': None,
                     'layer': 'counts'},
}


def load_expression(name, verify=True):
    """(linear expression csr, gene symbols) of every cell of a study, in the reference export's row order.  ``verify``
    is kept for the callers' signature; the input files are verified by the download manifest."""
    import anndata as ad
    import scipy.sparse as sp

    spec = SOURCES[name]
    path = spec['h5ad']
    a = ad.read_h5ad(path)
    selected = a.X if spec['layer'] == 'X' else a.layers[spec['layer']]
    x = selected.tocsr() if sp.issparse(selected) else sp.csr_matrix(np.asarray(selected, dtype=np.float32))
    return x, [str(g) for g in a.var_names]


ENCODER_FIELDS = ('vae_checkpoint', 'vae_sha256', 'gene_vocab', 'gene_vocab_sha256', 'n_vocab_genes')


def encoder_block(codec, codec_spec, root):
    """The adapter's required encoder provenance (provenance.models.EncoderProvenance: exactly these five fields) for
    a codec: the codec's own checkpoint and vocabulary when it names them (scvi128: the existing values), otherwise
    the codec identity record and the vocabulary list written next to the representations."""
    ident = codec.identity()
    if all(k in ident for k in ENCODER_FIELDS):
        return {k: ident[k] for k in ENCODER_FIELDS}
    root = Path(root)
    record, genes_file = root / 'codec.json', root / 'codec-genes.txt'
    if not record.exists():
        write_json(record, {'identity': ident, 'spec': codec_spec})
    if not genes_file.exists():
        genes_file.write_text('\n'.join(codec.genes) + '\n')
    return {'vae_checkpoint': ident.get('checkpoint') or str(record),
            'vae_sha256': ident.get('checkpoint_sha256') or sha(record),
            'gene_vocab': ident.get('gene_vocab') or str(genes_file),
            'gene_vocab_sha256': ident.get('gene_vocab_sha256') or sha(genes_file),
            'n_vocab_genes': int(len(codec.genes))}


def standardization(z, split):
    train = np.where(split == 'train')[0]
    mu = z[train].mean(axis=0, keepdims=True).astype(np.float32)
    sd = np.maximum(z[train].std(axis=0, keepdims=True), 1e-6).astype(np.float32)
    return mu, sd


def build(codec, codec_spec, root, names=REPRESENTATIONS, compare=False, verify=True):
    """Write <root>/<name>/ for every name; returns the build record.  ``compare`` = also compare with the reference
    export (the regression of the encoding path)."""
    import pandas as pd

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    record = {'utc': now(), 'codec': codec_spec, 'identity': codec.identity(), 'root': str(root), 'datasets': {},
              'environment': environment()}
    for name in names:
        target = root / name
        if (target / 'build.json').exists():
            log(f'{target} already built')
            record['datasets'][name] = read_json(target / 'build.json')
            continue
        started = time.time()
        ref = SCVI_REPS / name
        meta_path = ref / 'metadata.tsv'
        meta = pd.read_csv(meta_path, sep='\t')
        x, genes = load_expression(name, verify=verify)
        if x.shape[0] != len(meta):
            raise SystemExit(f'{name}: {x.shape[0]} expression rows but {len(meta)} metadata rows')
        values, mapped_genes = codec.prepare_counts(x, genes)
        z = codec.encode(values, mapped_genes)
        if z.shape != (len(meta), codec.latent_dim) or not np.isfinite(z).all():
            raise SystemExit(f'{name}: bad latent {z.shape}')
        split = meta['split'].astype(str).to_numpy()
        mu, sd = standardization(z, split)
        tmp = root / f'.{name}.tmp'
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
        np.savez(tmp / 'representations.npz', scvi128=z, latent=z)
        shutil.copyfile(meta_path, tmp / 'metadata.tsv')
        np.savez(tmp / 'metric_standardization.npz', mean=mu[0], std=sd[0])
        manifest = {
            'dataset': name, 'n_cells': int(len(meta)), 'dim': int(z.shape[1]),
            'encoder': encoder_block(codec, codec_spec, root),
            'codec': {'identity': codec.identity(), 'spec': codec_spec},
            'representation_note': (f'{name} cells in the order, metadata and splits of {ref}; coordinates are the '
                                    f'{codec.name} latent written by experiments/states/encode_studies.py through codec.encode. The array key '
                                    '"scvi128" is the adapter\'s fixed name; it holds this codec\'s latent.'),
            'expression_source': {k: str(v) for k, v in SOURCES[name].items()},
            'metadata': {'source': str(meta_path), 'sha256': sha(meta_path)},
        }
        write_json(tmp / 'split_manifest.json', manifest)
        item = {'utc': now(), 'seconds': time.time() - started, 'shape': list(z.shape),
                'representations_sha256': sha(tmp / 'representations.npz'), 'latent_sha256': array_sha(z),
                'metadata_sha256': sha(tmp / 'metadata.tsv'), 'mapped_genes': int(len(mapped_genes))}
        if compare:
            with np.load(ref / 'representations.npz') as archive:
                accepted = archive['scvi128'].astype(np.float32)
            item['compare_accepted'] = {
                'accepted': str(ref / 'representations.npz'), 'accepted_latent_sha256': array_sha(accepted),
                'bitwise_equal': bool(accepted.shape == z.shape and accepted.tobytes() == z.tobytes()),
                'max_abs_diff': float(np.abs(accepted - z).max()) if accepted.shape == z.shape else None,
                'rows_bitwise_equal': int((accepted == z).all(axis=1).sum()) if accepted.shape == z.shape else None}
        write_json(tmp / 'build.json', item)
        tmp.rename(target)
        record['datasets'][name] = item
        log(f'{name}: {z.shape} in {item["seconds"]:.0f}s {item.get("compare_accepted", "")}')
    return record
