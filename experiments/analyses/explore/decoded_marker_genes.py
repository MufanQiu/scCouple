"""Landscape analyses, CPU job: check 2 (decoder round trip) and question B (decoded marker genes of the samples).

Decoder: the count-splitting encoder of the paper (CODEC_CKPT: count-split encoder + multinomial
decoder over the 16,485-gene vocabulary), built with the codec's build_model; expected normalised expression of a
latent = the codec's own `proportions` (softmax of the null-batch decoder logits) x 1e4, i.e. expected counts per
10,000 vocabulary molecules (CP10k). Measured normalised expression = 1e4 x / (sum of the cell's vocabulary counts)
from the codec's W target pack (the encoder's input counts, benchmark row order).

Gene names: the decoder slot of each marker is found from the data rather than from the vocabulary file: the LARRY
counts file's column of the gene (14,978 mouse genes, all mapped into the vocabulary by the pack; X holds per-cell
scaled counts, so each cell is divided by its factor = X row sum / pack row sum and rounded) equals exactly one
vocabulary column of the W pack (every cell).

Check 2: the 10,828 day-6 test-split cells: encode (codec encode_csr, CPU) against the stored coordinates; decode the
stored coordinates; per marker, Pearson of log1p CP10k and Spearman across cells, decoded against measured; class means.
Also the decode with the Weinreb leaf's decoder residual (leaf 21) for comparison.

B: decoded day-6 samples (fate64 test_t6, seed 0) of the 939 test sources, rounds 2 and 0, labelled by the saved 20-NN
labels: mean expected CP10k per coarse class, beside the measured and the round-trip decoded mean of the observed
day-6 test cells of that class; the three bipotent progenitors' neutrophil- and monocyte-labelled samples beside the
clone's observed day-4 and day-6 relatives.
"""
import os
import time

import numpy as np
import pandas as pd

from experiments.analyses.explore.landscape_inputs import (BIPOTENT, CLASSES, CODEC_CKPT, CODEC_ROOT, CODEC_SHA,
                                                            COLLAPSE, K, MARKER_GROUP, MARKER_LIST, ORTHOLOG, OUT,
                                                            P1_INP, ROUNDS, TAB, W_PACK, coarse_of_labels, env_info,
                                                            full_rep, log, metadata, read_json, save_npz, sha,
                                                            write_json)

LEAF_W = 21   # 'eval:Weinreb_2020' in the codec's leaf_code


def load_codec():
    import torch
    from experiments.encoder import count_splitting_codec as C1
    if sha(CODEC_CKPT) != CODEC_SHA:
        raise SystemExit('the encoder checkpoint differs from its record')
    rec = read_json(CODEC_CKPT.with_suffix('.json'))
    ck = torch.load(CODEC_CKPT, map_location='cpu', weights_only=False)
    model = C1.build_model(ck['kind'], ck['latent'], ck['n_batches'], ck['G'])
    model.load_state_dict(ck['state_dict'])
    model.eval()
    info = {k: ck.get(k) for k in ('arm', 'kind', 'latent', 'G', 'n_batches', 'seed')}
    info['leaf_code_weinreb'] = rec['leaf_code'].get('eval:Weinreb_2020')
    info['record_sha256_field'] = rec.get('sha256')
    return C1, model, info


def decode_slots(C1, model, Zq, slots, batch=None, chunk=4096):
    """Expected proportions at the given vocabulary slots: C1.proportions (null batch), or softmax of the logits with
    the given leaf's decoder residual."""
    import torch
    out = np.empty((len(Zq), len(slots)), np.float64)
    with torch.no_grad():
        for a in range(0, len(Zq), chunk):
            z = torch.from_numpy(np.ascontiguousarray(Zq[a:a + chunk], dtype=np.float32))
            if batch is None:
                p = C1.proportions(model, 'split', z)
            else:
                p = torch.softmax(model.decode(z, torch.full((len(z),), int(batch), dtype=torch.long)), 1)
            out[a:a + len(z)] = p[:, slots].double().numpy()
    return out


def csr_column(M, c):
    """Dense column c of a CSR matrix without scipy's fancy indexing (memory: one boolean mask over the entries)."""
    nz = np.flatnonzero(M.indices == c)
    out = np.zeros(M.shape[0])
    out[np.searchsorted(M.indptr, nz, side='right') - 1] = M.data[nz]
    return out


def marker_slots(W, chunk=20000):
    """Vocabulary slot of every marker present among the LARRY counts file's genes, by exact column equality.  Its X
    holds per-cell scaled counts (X = c_i x counts); c_i = row sum of X / row sum of the pack's counts (all 14,978 genes
    map into the vocabulary, so the totals agree).  X is read in row chunks."""
    import h5py
    import scipy.sparse as sp
    with h5py.File(ORTHOLOG, 'r') as f:
        genes = [x.decode() if isinstance(x, bytes) else str(x) for x in f['var']['_index'][:]]
        g = f['X']
        n, G0 = (int(v) for v in g.attrs['shape'])
        if n != W.shape[0]:
            raise SystemExit('LARRY counts file and W pack differ in cell count')
        pos = {name: i for i, name in enumerate(genes)}
        present = [m for m in MARKER_LIST if m in pos]
        cols = [pos[m] for m in present]
        indptr = g['indptr'][:]
        xsum = np.zeros(n)
        xm = np.zeros((n, len(cols)))
        for a in range(0, n, chunk):
            b = min(n, a + chunk)
            lo, hi = int(indptr[a]), int(indptr[b])
            sub = sp.csr_matrix((g['data'][lo:hi], g['indices'][lo:hi], indptr[a:b + 1] - lo), shape=(b - a, G0))
            xsum[a:b] = np.asarray(sub.sum(1), dtype=np.float64).ravel()
            xm[a:b] = sub[:, cols].toarray()
    wrow = np.asarray(W.sum(1), dtype=np.float64).ravel()
    scale = xsum / np.maximum(wrow, 1e-12)
    wsum = np.zeros(W.shape[1])
    for a in range(0, W.nnz, 20_000_000):
        wsum += np.bincount(W.indices[a:a + 20_000_000], weights=W.data[a:a + 20_000_000], minlength=W.shape[1])
    rows = []
    for j, m in enumerate(present):
        xj_raw = xm[:, j] / scale
        xj = np.rint(xj_raw)
        cands = np.where(np.abs(wsum - xj.sum()) < 0.5)[0]
        hits = [int(c) for c in cands if np.array_equal(csr_column(W, int(c)), xj)]
        rows.append({'gene': m, 'group': MARKER_GROUP[m], 'in_weinreb_genes': True, 'h5ad_column': pos[m],
                     'candidate_slots_same_total': int(len(cands)), 'matching_slots': hits,
                     'slot': hits[0] if len(hits) == 1 else -1, 'total_counts': float(xj.sum()),
                     'integrality_max_abs': float(np.abs(xj_raw - xj).max())})
    for m in MARKER_LIST:
        if m not in pos:
            rows.append({'gene': m, 'group': MARKER_GROUP[m], 'in_weinreb_genes': False, 'h5ad_column': -1,
                         'candidate_slots_same_total': 0, 'matching_slots': [], 'slot': -1, 'total_counts': 0.0,
                         'integrality_max_abs': float('nan')})
    scale_info = {'h5ad_X': 'per-cell scaled counts', 'factor_min': float(scale.min()), 'factor_max': float(scale.max()),
                  'factor_median': float(np.median(scale))}
    return pd.DataFrame(rows).set_index('gene').loc[list(MARKER_LIST)].reset_index(), len(genes), scale_info


def corr_table(dec_cp, meas_cp, meas_counts, genes):
    from scipy.stats import pearsonr, spearmanr
    out = []
    for i, g in enumerate(genes):
        d, m = dec_cp[:, i], meas_cp[:, i]
        out.append({'gene': g, 'pearson_log1p': float(pearsonr(np.log1p(d), np.log1p(m))[0]),
                    'spearman': float(spearmanr(d, m)[0]), 'detected_share': float((meas_counts[:, i] > 0).mean()),
                    'mean_measured_cp10k': float(m.mean()), 'mean_decoded_cp10k': float(d.mean())})
    return out


def class_means(values, coarse, min_n=1):
    """(classes, genes) means of values (n, genes) by coarse class, and counts; NaN where n < min_n."""
    means = np.full((len(CLASSES), values.shape[1]), np.nan)
    counts = np.zeros(len(CLASSES), dtype=np.int64)
    for c in range(len(CLASSES)):
        sel = coarse == c
        counts[c] = int(sel.sum())
        if counts[c] >= min_n:
            means[c] = values[sel].mean(0)
    return means, counts


def main():
    import torch
    t0 = time.time()
    threads = int(os.environ.get('OMP_NUM_THREADS', '4'))
    torch.set_num_threads(threads)
    rec = {'env': env_info()}
    meta = metadata()
    split = meta['split'].astype(str).to_numpy()
    t = meta['time'].astype(float).to_numpy()
    coarse_all = np.array([COLLAPSE[n] for n in meta['cell_type'].astype(str)], dtype=np.int64)
    Z = full_rep()
    C1, model, info = load_codec()
    rec['codec'] = info
    pack = read_json(CODEC_ROOT / 'data' / 'targets' / 'pack.json')
    rec['w_pack_sha256_ok'] = sha(W_PACK) == pack['targets']['W']['npz_sha256']
    # the codec's W target pack (C1.load_target's counts and mask; the other arrays of the pack are not loaded)
    import scipy.sparse as sp
    with np.load(W_PACK) as z:
        W = sp.csr_matrix((z['data'], z['indices'], z['indptr']), shape=tuple(z['shape']))
        T = {'mask': z['mask']}
    rec['w_pack'] = {'shape': list(W.shape), 'nnz': int(W.nnz), 'data_dtype': str(W.data.dtype),
                     'measured_slots': int(T['mask'].sum())}
    if W.shape != (len(meta), info['G']):
        raise SystemExit(f'W pack shape {W.shape}')
    log(f'codec {info}; W {rec["w_pack"]} ({time.time() - t0:.0f}s)')

    genes_df, n_h5ad_genes, scale_info = marker_slots(W)
    rec['h5ad_scale'] = scale_info
    genes_df['measured_slot_in_pack_mask'] = [bool(T['mask'][s]) if s >= 0 else False for s in genes_df['slot']]
    genes_df.to_csv(TAB / 'B_genes.csv', index=False)
    rec['genes'] = {'h5ad_genes': n_h5ad_genes, 'markers': len(MARKER_LIST),
                    'with_slot': int((genes_df['slot'] >= 0).sum()),
                    'absent_from_weinreb_genes': genes_df.loc[~genes_df['in_weinreb_genes'], 'gene'].tolist()}
    use = genes_df[genes_df['slot'] >= 0]
    genes, slots = use['gene'].tolist(), use['slot'].to_numpy()
    if not genes:
        write_json(TAB / 'B_gate2.json', rec)
        raise SystemExit('no marker gene matched a vocabulary slot')
    log(f'marker slots: {dict(zip(genes, slots.tolist()))}; absent {rec["genes"]["absent_from_weinreb_genes"]}')

    # ---------------------------------------------------------------- gate 2: round trip of the day-6 test cells
    rows6 = np.where((split == 'test') & np.isclose(t, 6.0))[0]
    Wr = W[rows6]
    N = np.asarray(Wr.sum(1)).ravel().astype(np.float64)
    meas_counts = Wr[:, slots].toarray().astype(np.float64)
    meas_cp = 1e4 * meas_counts / N[:, None]
    Zenc = C1.encode_csr(model, Wr, torch.device('cpu'))
    lat = np.abs(Zenc - Z[rows6])
    dec = 1e4 * decode_slots(C1, model, Z[rows6], slots)
    dec_enc = 1e4 * decode_slots(C1, model, Zenc, slots)
    dec_leaf = 1e4 * decode_slots(C1, model, Z[rows6], slots, batch=LEAF_W)
    c6 = coarse_all[rows6]
    g2 = {'cells': int(len(rows6)), 'vocabulary_molecules_per_cell_median': float(np.median(N)),
          'latent_cpu_encode_vs_stored': {'max_abs': float(lat.max()), 'mean_abs': float(lat.mean()),
                                          'p99_9_abs': float(np.quantile(lat, 0.999)),
                                          'stored_coordinate_scale_sd': float(Z[rows6].std())},
          'decoded_markers_stored_vs_reencoded_max_rel': float(np.max(np.abs(dec_enc - dec) / np.maximum(dec, 1e-12))),
          'per_gene_null_batch': corr_table(dec, meas_cp, meas_counts, genes),
          'per_gene_leaf21': corr_table(dec_leaf, meas_cp, meas_counts, genes)}
    for key, d in (('null_batch', dec), ('leaf21', dec_leaf)):
        dm, n_c = class_means(d, c6, min_n=20)
        mm, _ = class_means(meas_cp, c6, min_n=20)
        ok = ~np.isnan(dm[:, 0])
        a, b = np.log1p(dm[ok]).ravel(), np.log1p(mm[ok]).ravel()
        per_gene = [float(np.corrcoef(np.log1p(dm[ok, i]), np.log1p(mm[ok, i]))[0, 1]) for i in range(len(genes))]
        g2[f'class_means_{key}'] = {'classes_used': [CLASSES[c] for c in np.where(ok)[0]],
                                    'cells_per_class': n_c.tolist(),
                                    'pearson_log1p_all_gene_class_pairs': float(np.corrcoef(a, b)[0, 1]),
                                    'per_gene_pearson_across_classes': dict(zip(genes, per_gene)),
                                    'per_gene_argmax_class_equal': dict(zip(genes, [
                                        bool(np.nanargmax(dm[:, i]) == np.nanargmax(mm[:, i])) for i in range(len(genes))]))}
    rec['gate2'] = g2
    write_json(TAB / 'B_gate2.json', rec)
    log(f'gate 2 done ({time.time() - t0:.0f}s): latent {g2["latent_cpu_encode_vs_stored"]}')

    # ---------------------------------------------------------------- B: decoded samples by fate class
    long_rows = []
    dm6, n6 = class_means(dec, c6)
    mm6, _ = class_means(meas_cp, c6)
    for src, means, counts in (('observed day-6 test cells, measured', mm6, n6),
                               ('observed day-6 test cells, decoded', dm6, n6)):
        for c in range(len(CLASSES)):
            for i, g in enumerate(genes):
                long_rows.append({'source': src, 'class': CLASSES[c], 'n': int(counts[c]), 'gene': g,
                                  'mean_cp10k': float(means[c, i])})
    saved = {'genes': np.array(genes), 'slots': slots, 'rows6': rows6, 'obs_measured_cp10k': meas_cp.astype(np.float32),
             'obs_decoded_cp10k': dec.astype(np.float32), 'obs_coarse': c6.astype(np.int8)}
    samples = {}
    for name, R in ROUNDS.items():
        summary = read_json(R['export'] / 'summary.json')
        fpath = R['export'] / 'fate64.npz'
        if sha(fpath) != summary['sha256']['fate64']:
            raise SystemExit(f'{fpath} differs from its export record')
        with np.load(fpath) as z:
            test_rows, S = z['test_rows'], z['test_t6']
        with np.load(R['labels']) as z:
            lab = z['test_t6'].reshape(-1)
        cs = coarse_of_labels(lab)
        d = 1e4 * decode_slots(C1, model, S, slots)
        samples[name] = (test_rows, d, cs)
        means, counts = class_means(d, cs)
        for c in range(len(CLASSES)):
            for i, g in enumerate(genes):
                long_rows.append({'source': f'{name} samples, decoded', 'class': CLASSES[c], 'n': int(counts[c]),
                                  'gene': g, 'mean_cp10k': float(means[c, i])})
        tag = R['tag'].replace('-', '_')
        saved[f'{tag}_decoded_cp10k'] = d.astype(np.float32)
        saved[f'{tag}_coarse'] = cs.astype(np.int8)
        log(f'{name}: decoded {len(d)} samples; class counts {counts.tolist()} ({time.time() - t0:.0f}s)')
    pd.DataFrame(long_rows).to_csv(TAB / 'B_class_means.csv', index=False)

    # ---------------------------------------------------------------- B: the three bipotent progenitors
    src = pd.read_csv(P1_INP / 'weinreb-sources.csv')
    pts = pd.read_csv(P1_INP / 'fig3c-points-all.csv.gz')
    test_rows, d2, cs2 = samples['round 2']
    _, d0, cs0 = samples['round 0']
    bip_rows = []
    bip_check = []
    for b in BIPOTENT:
        pos = b['source_pos']
        ok = (int(src.loc[pos, 'metadata_row']) == b['row'] and int(src.loc[pos, 'clone']) == b['clone']
              and int(test_rows[pos]) == b['row'])
        rel = pts[(pts['example'] == f'source-{pos}') & (pts['layer'] == 'relative') & pts['day'].isin([4, 6])]
        rel_rows = rel['row'].to_numpy()
        rel_coarse = np.array([CLASSES.index(c) for c in rel['coarse']])
        rel_day = rel['day'].to_numpy()
        Wrel = W[rel_rows]
        Nrel = np.asarray(Wrel.sum(1)).ravel().astype(np.float64)
        rel_meas = 1e4 * Wrel[:, slots].toarray() / Nrel[:, None]
        rel_dec = 1e4 * decode_slots(C1, model, Z[rel_rows], slots)
        ok = ok and np.array_equal(coarse_all[rel_rows], rel_coarse)
        bip_check.append({**b, 'rows_and_clone_agree': bool(ok), 'relatives_day4_day6': int(len(rel_rows))})
        sl = slice(pos * K, (pos + 1) * K)
        groups = []
        for lab_name, c in (('Neutrophil', 1), ('Monocyte', 2)):
            groups.append((f'round 2 samples labelled {lab_name}', 'decoded', d2[sl][cs2[sl] == c]))
        for lab_name, c in (('Neutrophil', 1), ('Monocyte', 2), ('Undifferentiated', 0)):
            for day in (4, 6):
                sel = (rel_coarse == c) & (rel_day == day)
                groups.append((f'relatives day {day} {lab_name}', 'measured', rel_meas[sel]))
                groups.append((f'relatives day {day} {lab_name}', 'decoded', rel_dec[sel]))
        for gname, kind, vals in groups:
            for i, g in enumerate(genes):
                bip_rows.append({'rank': b['rank'], 'clone': b['clone'], 'source_pos': pos, 'group': gname,
                                 'kind': kind, 'n': int(len(vals)), 'gene': g,
                                 'mean_cp10k': float(vals[:, i].mean()) if len(vals) else float('nan')})
        comp2 = np.bincount(cs2[sl], minlength=len(CLASSES)).tolist()
        comp0 = np.bincount(cs0[sl], minlength=len(CLASSES)).tolist()
        bip_check[-1].update({'round2_sample_classes_day6': comp2, 'round0_sample_classes_day6': comp0})
    pd.DataFrame(bip_rows).to_csv(TAB / 'B_bipotent.csv', index=False)
    rec['bipotent'] = bip_check
    save_npz(OUT / 'B_decoded.npz', **saved)
    rec['seconds'] = round(time.time() - t0, 1)
    write_json(TAB / 'B_gate2.json', rec)
    log(f'done ({rec["seconds"]}s)')


if __name__ == '__main__':
    main()
