"""Clustering and spatial boundary evaluation metrics for SliceST."""

from typing import Dict

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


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
