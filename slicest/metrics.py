"""Clustering and spatial boundary evaluation metrics for SliceST."""

from typing import Dict

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.neighbors import NearestNeighbors


def spatial_refine(
    pred: np.ndarray, coords: np.ndarray, k_clusters: int, k_nn: int = 15
) -> np.ndarray:
    """Apply post-hoc majority-vote spatial refinement over k_nn physical neighbors."""
    pred = np.asarray(pred, dtype=np.int32)
    coords = np.asarray(coords, dtype=np.float32)
    n_nbrs = min(int(k_nn), len(pred) - 1)
    if n_nbrs <= 0:
        return pred.copy()

    idx = (
        NearestNeighbors(n_neighbors=n_nbrs + 1, n_jobs=1)
        .fit(coords)
        .kneighbors(coords, return_distance=False)[:, 1:]
    )
    nbr_labels = pred[idx]
    counts = np.zeros((len(pred), k_clusters), dtype=np.int32)
    for c in range(k_clusters):
        counts[:, c] = (nbr_labels == c).sum(axis=1)

    max_c = counts.max(axis=1, keepdims=True)
    is_max = counts == max_c
    unique_winner = is_max.sum(axis=1) == 1
    orig_is_max = is_max[np.arange(len(pred)), pred]
    out = pred.copy()
    replace = (~orig_is_max) & unique_winner
    out[replace] = counts[replace].argmax(axis=1)
    return out


def evaluate_partition(
    y_true: np.ndarray, y_pred: np.ndarray, edges: np.ndarray, k: int
) -> Dict[str, float]:
    """Compute ARI, NMI, physical boundary F1, and smallest-quartile domain recall."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    if y_pred.shape != y_true.shape or y_pred.min() < 0 or y_pred.max() >= k:
        raise ValueError("Invalid cluster predictions for metric evaluation.")

    counts = np.zeros((k, k), dtype=int)
    np.add.at(counts, (y_true, y_pred), 1)
    row_ind, col_ind = linear_sum_assignment(-counts)
    sizes = counts.sum(axis=1)
    recall = np.zeros(k, dtype=float)
    recall[row_ind] = counts[row_ind, col_ind] / np.maximum(1, sizes[row_ind])

    i, j = edges.T
    truth_edge = y_true[i] != y_true[j]
    pred_edge = y_pred[i] != y_pred[j]
    boundary_f1 = float(
        2.0 * (truth_edge & pred_edge).sum() / max(1, truth_edge.sum() + pred_edge.sum())
    )

    return {
        "ari": float(adjusted_rand_score(y_true, y_pred)),
        "nmi": float(normalized_mutual_info_score(y_true, y_pred)),
        "boundary_f1": boundary_f1,
        "small_recall": float(recall[sizes <= np.quantile(sizes, 0.25)].mean()),
    }
