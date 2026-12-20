"""Rebuild the clonal fate arrays that the PRESCIENT analysis code reads for LARRY (Weinreb et al. 2020, Figure 5).

The PRESCIENT analysis code loads six arrays from the Figure 5 data of Weinreb et al.; ``build_clonal_arrays``
regenerates them from the published clone matrix (cells x clones) and the per-cell time point and cell-type labels.
The PRESCIENT evaluation (``weinreb.py``, ``evaluate_fate``) simulates trajectories from each held-out day-2 cell to
day 6, classifies the predictions by kNN over day-6 cell types and compares the neutrophil fraction
(neu + 1) / (neu + mono + 2) with the clonal ground truth.

Arrays (one entry per cell in the order of the clone matrix, except clonal_fate_matrix), returned with the per-cell
time points and cell-type indices:
  - clonal_fate_matrix: (clones, cell types) count of the late (day 4 and 6) cells of every clone per cell type
  - early_cells: day-2 cells that belong to a clone
  - heldout_mask: cells of the 20% of clones held out of training (random clone draw, seed 42)
  - neu_mo_mask: early cells whose clone has a neutrophil or monocyte late cell, and late cells annotated as either
  - smoothed_groundtruth: per early cell, the neutrophil fraction neu / (neu + mono) of its clones' late cells (a
    simpler version of the published smoothed ground truth)
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix


def build_clonal_arrays(clone_mat: csr_matrix, timepoints: np.ndarray, cell_types: np.ndarray) -> dict:
    """The clonal fate arrays from the clone matrix and the per-cell time point and cell-type labels.

    The clone-level fate scoring (``experiments.fate.clone_fate_metrics``) rebuilds the saved arrays with this
    function from the GEO clone matrix and the study's metadata and checks that every array matches.
    """
    n_cells, n_clones = clone_mat.shape

    # Celltype labels → integer indices (consistent with value_counts)
    celltype_order = ["Undifferentiated", "Baso", "Ccr7_DC", "Eos", "Erythroid",
                      "Monocyte", "Neutrophil", "Mast", "Meg", "Lymphoid", "pDC"]
    # The published Figure 5 matrix has Monocyte at index 5 and Neutrophil at index 6 (the PRESCIENT analysis
    # notebook 03a reads clonal_fate_matrix[:, 5:7])
    celltype_to_idx = {c: i for i, c in enumerate(celltype_order)}
    n_types = len(celltype_order)

    # Cell-level labels (-1 if not mapped)
    cell_type_idx = np.array([celltype_to_idx.get(ct, -1) for ct in cell_types])
    print(f"cell_type_idx: {np.bincount(cell_type_idx[cell_type_idx >= 0]).tolist()[:11]}")

    # 3. Build clonal_fate_matrix: for each clone, count its late (d4+d6) cells per celltype
    late_mask = timepoints > 2  # d4 + d6
    clone_late = clone_mat[late_mask].tocoo()
    # For each (cell_idx_in_late, clone_idx) nonzero, add 1 to (clone_idx, cell_type_idx)
    late_celltype_idx = cell_type_idx[np.where(late_mask)[0]]
    clonal_fate_matrix = np.zeros((n_clones, n_types), dtype=np.int32)
    for i, (r, c) in enumerate(zip(clone_late.row, clone_late.col)):
        ct = late_celltype_idx[r]
        if ct >= 0:
            clonal_fate_matrix[c, ct] += 1
    print(f"clonal_fate_matrix: {clonal_fate_matrix.shape}, sum={clonal_fate_matrix.sum()}")
    print(f"  clones with any fate: {(clonal_fate_matrix.sum(1) > 0).sum()}")
    # Neu+Mono counts
    neu_mo_clone = clonal_fate_matrix[:, 5] + clonal_fate_matrix[:, 6]
    print(f"  clones with Neu+Mono: {(neu_mo_clone > 0).sum()}")

    # 4. early_cells: boolean per cell, True if t=2 AND belongs to a clone
    cells_with_clone = np.array((clone_mat > 0).sum(1)).flatten() > 0
    early_cells = (timepoints == 2) & cells_with_clone
    print(f"early_cells (t=2 with clone): {early_cells.sum()}")

    # 5. neu_mo_mask: cell is in Neu/Mono lineage.
    # Paper defn: cell's CLONE has late descendants that are Neu or Mono
    # For t=2 early cells: check if their clone has ≥1 Neu or Mono late cell
    neu_mo_mask = np.zeros(n_cells, dtype=bool)
    for cell_idx in np.where(early_cells)[0]:
        clone_indices = clone_mat[cell_idx].indices
        for c in clone_indices:
            if neu_mo_clone[c] > 0:
                neu_mo_mask[cell_idx] = True
                break
    # For late cells: directly Neu or Mono annotated
    neu_mo_mask |= (cell_type_idx == 5) | (cell_type_idx == 6)
    print(f"neu_mo_mask total: {neu_mo_mask.sum()}")
    print(f"  of early_cells in Neu/Mono lineage: {(neu_mo_mask & early_cells).sum()}")

    # 6. heldout_mask: hold out 20% of clones (seed=42) → heldout_mask[cell] = True if cell's clone is heldout
    rng = np.random.RandomState(42)
    heldout_clones = rng.rand(n_clones) < 0.2
    # heldout_mask is cell-level: True if at least one of this cell's clones is heldout
    heldout_mask = np.zeros(n_cells, dtype=bool)
    coo = clone_mat.tocoo()
    for r, c in zip(coo.row, coo.col):
        if heldout_clones[c]:
            heldout_mask[r] = True
    print(f"heldout cells: {heldout_mask.sum()} / clones heldout: {heldout_clones.sum()}")

    # 7. smoothed_groundtruth: per early cell, the neutrophil fraction neu / (neu + mono) over the late cells of all
    # its clones. The published array (smoothed_groundtruth_from_heldout.npy, read in cell 12 of the PRESCIENT
    # notebook 03a) is smoothed by kNN on the cell state; this is the simpler clone-level version.
    smoothed_gt = np.full(n_cells, np.nan)
    for cell_idx in np.where(early_cells)[0]:
        clones_of_cell = clone_mat[cell_idx].indices
        neu_total = sum(clonal_fate_matrix[c, 6] for c in clones_of_cell)
        mo_total = sum(clonal_fate_matrix[c, 5] for c in clones_of_cell)
        if neu_total + mo_total > 0:
            smoothed_gt[cell_idx] = neu_total / (neu_total + mo_total)
    has_gt = ~np.isnan(smoothed_gt)
    print(f"cells with smoothed_gt: {has_gt.sum()}")
    print(f"  of early + neu_mo: {(has_gt & early_cells & neu_mo_mask).sum()}")

    return dict(timepoints=timepoints,
                cell_type_idx=cell_type_idx,
                celltype_order=np.array(celltype_order),
                clonal_fate_matrix=clonal_fate_matrix,
                early_cells=early_cells,
                neu_mo_mask=neu_mo_mask,
                heldout_clones=heldout_clones,
                heldout_mask=heldout_mask,
                smoothed_groundtruth=smoothed_gt)

