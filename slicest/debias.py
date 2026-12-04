"""Dual-view mutual-kNN consensus debiasing for distant false negatives."""

from typing import Dict, Optional, Tuple

import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize
from torch import nn

from slicest.losses import spatial_contrastive_loss


def _neighbor_ranks(view: np.ndarray, k: int):
    x = normalize(view - view.mean(axis=0))
    count = min(k + 1, len(x))
    indices = (
        NearestNeighbors(n_neighbors=count, metric="cosine", algorithm="brute", n_jobs=1)
        .fit(x)
        .kneighbors(x, return_distance=False)
    )
    return [
        {int(j): rank for rank, j in enumerate(row[row != i][:k], start=1)}
        for i, row in enumerate(indices)
    ]


def _find_distant_consensus(
    xp: np.ndarray,
    sp: np.ndarray,
    coords: np.ndarray,
    edges: np.ndarray,
    near: torch.Tensor,
    neg: torch.Tensor,
    k: int,
    min_ring_distance: float,
) -> Tuple[np.ndarray, float]:
    allowed = ((neg == 1) & (near == 0)).detach().cpu().numpy()
    allowed = allowed & allowed.T
    np.fill_diagonal(allowed, False)

    i_e, j_e = edges.T
    edge_lens = np.linalg.norm(coords[i_e] - coords[j_e], axis=1)
    positive = edge_lens[edge_lens > 0]
    if not len(positive):
        raise ValueError("No positive-length physical edges found.")
    ring_scale = float(np.median(positive))

    x_ranks = _neighbor_ranks(xp, k)
    s_ranks = _neighbor_ranks(sp, k)

    pairs = []
    for i, (a, b) in enumerate(zip(x_ranks, s_ranks)):
        for j in sorted(a.keys() & b.keys()):
            if j <= i or not allowed[i, j] or i not in x_ranks[j] or i not in s_ranks[j]:
                continue
            if np.linalg.norm(coords[i] - coords[j]) <= min_ring_distance * ring_scale:
                continue
            pairs.append((i, j))

    return np.asarray(pairs, dtype=np.int64).reshape(-1, 2), ring_scale


class ConsensusDebiaser(nn.Module):
    """Identifies high-confidence distant same-domain pairs and masks their negative repulsion."""

    def __init__(
        self,
        xp: np.ndarray,
        sp: np.ndarray,
        coords: np.ndarray,
        edges: np.ndarray,
        near: torch.Tensor,
        neg: torch.Tensor,
        k: int = 48,
        min_ring_distance: float = 3.0,
    ):
        super().__init__()
        pairs, ring_scale = _find_distant_consensus(
            xp, sp, coords, edges, near, neg, k=k, min_ring_distance=min_ring_distance
        )
        self.masked_pairs = pairs

        negatives = neg.detach().clone().to(torch.float32)
        if len(pairs):
            idx = torch.as_tensor(pairs, device=neg.device)
            i, j = idx.T
            negatives[i, j] = 0.0
            negatives[j, i] = 0.0

        self.register_buffer("negative_mask", negatives, persistent=False)
        self.stats: Dict[str, object] = {
            "k": int(k),
            "min_ring_distance": float(min_ring_distance),
            "physical_ring_spacing": ring_scale,
            "masked_count": int(len(pairs)),
            "masked_negative_fraction": 2.0 * len(pairs) / max(1, int(neg.sum().item())),
        }

    def spatial_loss(self, z: torch.Tensor, near: torch.Tensor) -> torch.Tensor:
        """Compute spatial contrastive loss using the consensus-debiased negative mask."""
        return spatial_contrastive_loss(z, near, self.negative_mask)

    def audit_purity(self, y: np.ndarray) -> Dict[str, Optional[float]]:
        """Post-hoc diagnostic checking ground-truth same-domain rate of masked pairs."""
        if not len(self.masked_pairs):
            return {"masked_same_domain": None}
        y = np.asarray(y)
        i, j = self.masked_pairs.T
        return {"masked_same_domain": float(np.mean(y[i] == y[j]))}
