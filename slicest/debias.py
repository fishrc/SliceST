"""Dual-view mutual-kNN consensus debiasing for distant false negatives."""

from typing import Dict, Optional, Tuple

import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize
from torch import nn
from torch.nn import functional as F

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


def _pair_distances(coords: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    if not len(pairs):
        return np.empty(0, dtype=np.float32)
    return np.linalg.norm(coords[pairs[:, 0]] - coords[pairs[:, 1]], axis=1)


def _distance_bins(values: np.ndarray, scale: float) -> np.ndarray:
    return np.floor(values / (4.0 * scale)).astype(np.int64)


def _find_distant_consensus(
    xp: np.ndarray,
    sp: np.ndarray,
    coords: np.ndarray,
    edges: np.ndarray,
    near: torch.Tensor,
    neg: torch.Tensor,
    k: int,
    min_ring_distance: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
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

    pairs, confidence = [], []
    for i, (a, b) in enumerate(zip(x_ranks, s_ranks)):
        for j in sorted(a.keys() & b.keys()):
            if j <= i or not allowed[i, j] or i not in x_ranks[j] or i not in s_ranks[j]:
                continue
            if np.linalg.norm(coords[i] - coords[j]) <= min_ring_distance * ring_scale:
                continue
            worst_rank = max(a[j], b[j], x_ranks[j][i], s_ranks[j][i])
            pairs.append((i, j))
            confidence.append((k + 1 - worst_rank) / k)

    pairs_arr = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    conf_arr = np.asarray(confidence, dtype=np.float32)
    dists = _pair_distances(coords, pairs_arr)

    selected = np.empty(0, dtype=np.int64)
    if len(pairs_arr):
        beyond = np.flatnonzero(dists > np.median(dists))
        ranked = beyond[np.argsort(-conf_arr[beyond], kind="stable")]
        selected = ranked[: int(np.ceil(0.30 * len(beyond)))]

    return pairs_arr, conf_arr, selected, ring_scale


def _random_controls(
    coords: np.ndarray,
    allowed: np.ndarray,
    candidates: np.ndarray,
    ring_scale: float,
    min_ring_distance: float,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    bins = _distance_bins(_pair_distances(coords, candidates), ring_scale)
    forbidden = set(map(tuple, candidates))
    controls = np.empty_like(candidates)
    requested_side = rng.integers(2, size=len(candidates))
    unique, counts = np.unique(bins, return_counts=True)
    small_first = {int(b): int(n) for b, n in zip(unique, counts)}
    order = sorted(rng.permutation(len(candidates)), key=lambda t: small_first[int(bins[t])])

    def draw(anchor: int, group: int) -> Optional[Tuple[int, int]]:
        dist = np.linalg.norm(coords - coords[anchor], axis=1)
        mask = allowed[anchor] & (dist > min_ring_distance * ring_scale)
        eligible = np.flatnonzero(mask & (_distance_bins(dist, ring_scale) == group))
        for partner in rng.permutation(eligible):
            pair = (min(anchor, int(partner)), max(anchor, int(partner)))
            if pair not in forbidden:
                return pair
        return None

    for t in order:
        first = int(requested_side[t])
        pair = None
        for anchor in candidates[t, [first, 1 - first]]:
            pair = draw(int(anchor), int(bins[t]))
            if pair is not None:
                break
        if pair is None:
            for anchor in rng.permutation(len(coords)):
                pair = draw(int(anchor), int(bins[t]))
                if pair is not None:
                    break
        if pair is None:
            raise ValueError(f"No distinct random controls left in distance bin {bins[t]}")
        controls[t] = pair
        forbidden.add(pair)
    return controls


class ConsensusDebiaser(nn.Module):
    """Identifies high-confidence distant same-domain pairs and removes their negative repulsion."""

    def __init__(
        self,
        xp: np.ndarray,
        sp: np.ndarray,
        coords: np.ndarray,
        edges: np.ndarray,
        near: torch.Tensor,
        neg: torch.Tensor,
        seed: int = 100,
        mode: str = "debias",
        k: int = 48,
        min_ring_distance: float = 3.0,
        positive_weight: float = 0.05,
        soft_strength: float = 0.0,
        sem_unit: Optional[np.ndarray] = None,
        k_clusters: Optional[int] = None,
        cluster_prior: Optional[dict] = None,
        prior_pos_weight: float = 0.05,
    ):
        super().__init__()
        if mode not in {"debias", "positive", "random", "none"}:
            raise ValueError(f"Unknown debias mode: {mode!r}")
        self.mode = mode
        self.positive_weight = float(positive_weight)
        self.prior_pos_weight = float(prior_pos_weight)

        if mode == "none":
            self.candidate_pairs = np.empty((0, 2), dtype=np.int64)
            self.masked_pairs = np.empty((0, 2), dtype=np.int64)
            negatives = neg.detach().clone().to(torch.float32)
            self.register_buffer(
                "positive_pairs", torch.empty((0, 2), dtype=torch.long, device=neg.device), persistent=False
            )
            self.register_buffer(
                "positive_c", torch.empty((0,), dtype=torch.float32, device=neg.device), persistent=False
            )
            self.stats: Dict[str, object] = {
                "mode": mode,
                "candidate_count": 0,
                "masked_count": 0,
                "positive_count": 0,
                "masked_negative_fraction": 0.0,
            }
        else:
            candidates, confidence, selected, ring_scale = _find_distant_consensus(
                xp, sp, coords, edges, near, neg, k=k, min_ring_distance=min_ring_distance
            )
            self.candidate_pairs = candidates
            self.confidence = confidence

            if mode == "random" and len(candidates):
                allowed = ((neg == 1) & (near == 0)).detach().cpu().numpy()
                allowed = allowed & allowed.T
                np.fill_diagonal(allowed, False)
                pairs = _random_controls(coords, allowed, candidates, ring_scale, min_ring_distance, seed)
            else:
                pairs = candidates
            self.masked_pairs = pairs

            negatives = neg.detach().clone().to(torch.float32)
            if len(pairs):
                idx = torch.as_tensor(pairs, device=neg.device)
                i, j = idx.T
                negatives[i, j] = 0.0
                negatives[j, i] = 0.0

            active = selected if mode == "positive" else np.empty(0, dtype=np.int64)
            self.register_buffer(
                "positive_pairs",
                torch.as_tensor(candidates[active], dtype=torch.long, device=neg.device),
                persistent=False,
            )
            self.register_buffer(
                "positive_c",
                torch.as_tensor(confidence[active], dtype=torch.float32, device=neg.device),
                persistent=False,
            )

            self.stats = {
                "mode": mode,
                "k": int(k),
                "min_ring_distance": float(min_ring_distance),
                "physical_ring_spacing": ring_scale,
                "candidate_count": int(len(candidates)),
                "masked_count": int(len(pairs)),
                "positive_count": int(len(active)),
                "masked_negative_fraction": 2.0 * len(pairs) / max(1, int(neg.sum().item())),
            }

        if soft_strength > 0.0:
            xu = normalize(xp - xp.mean(axis=0))
            su = sem_unit if sem_unit is not None else normalize(sp - sp.mean(axis=0))
            sim_dual = 0.5 * (xu @ xu.T) + 0.5 * (su @ su.T)
            neg_np = (negatives.detach().cpu().numpy() > 0.5)
            # Adaptive domain-scale quantile: ~half of average domain fraction (1/(2K)), clipped to [0.85, 0.99]
            q_level = (
                float(np.clip(1.0 - 0.5 / max(int(k_clusters), 2), 0.85, 0.99))
                if k_clusters is not None
                else 0.85
            )
            q_val = float(np.quantile(sim_dual[neg_np], q_level)) if neg_np.any() else 0.0
            excess = np.maximum(sim_dual - q_val, 0.0).astype(np.float32)
            soft_w = (0.25 + 0.75 * np.exp(-float(soft_strength) * excess)).astype(np.float32)
            negatives = negatives * torch.as_tensor(soft_w, device=neg.device)
            self.stats["soft_debias_strength"] = float(soft_strength)
            self.stats["soft_debias_q_level"] = q_level
            self.stats["soft_debias_q_val"] = q_val
            self.stats["soft_neg_mean_weight"] = float(soft_w[neg_np].mean()) if neg_np.any() else 1.0

        prior_pairs = np.empty((0, 2), dtype=np.int64)
        prior_w = np.empty((0,), dtype=np.float32)
        if cluster_prior is not None:
            cids = np.asarray(cluster_prior["cluster_ids"], dtype=np.int64)
            aff = np.asarray(cluster_prior["affinity"], dtype=np.float32)
            # Same-cluster or LLM-confirmed same-domain micro-clusters (aff > 0): mask distant repulsion
            same_mat = aff[cids[:, None], cids[None, :]]
            same_t = torch.as_tensor(same_mat, dtype=torch.float32, device=neg.device)
            # Smoothly reduce negative weight for aff > 0 pairs (up to 100% mask at aff >= 1.0)
            negatives = negatives * torch.clamp(1.0 - torch.clamp(same_t, 0.0, 1.0), 0.0, 1.0)
            # Sample balanced anchor pairs from LLM-merged cross-cluster pairs (c_i != c_j and aff >= 0.5)
            rng = np.random.default_rng(seed)
            merge_pairs_list = []
            merge_w_list = []
            m_clusters = aff.shape[0]
            for a in range(m_clusters):
                for b in range(a + 1, m_clusters):
                    if aff[a, b] >= 0.5:
                        ia = np.flatnonzero(cids == a)
                        ib = np.flatnonzero(cids == b)
                        if len(ia) and len(ib):
                            n_draw = min(512, len(ia) * len(ib))
                            sa = rng.choice(ia, size=n_draw, replace=True)
                            sb = rng.choice(ib, size=n_draw, replace=True)
                            merge_pairs_list.append(np.stack([sa, sb], axis=1))
                            merge_w_list.append(np.full(n_draw, float(aff[a, b]), dtype=np.float32))
            if merge_pairs_list:
                prior_pairs = np.concatenate(merge_pairs_list, axis=0).astype(np.int64)
                prior_w = np.concatenate(merge_w_list, axis=0).astype(np.float32)
            self.stats["prior_merge_pairs"] = int(len(prior_pairs))
            self.stats["prior_masked_frac"] = float(
                ((same_mat > 0.5) & (neg.detach().cpu().numpy() > 0.5)).mean()
            )

        self.register_buffer("negative_mask", negatives, persistent=False)
        self.register_buffer(
            "prior_pairs",
            torch.as_tensor(prior_pairs, dtype=torch.long, device=neg.device),
            persistent=False,
        )
        self.register_buffer(
            "prior_w",
            torch.as_tensor(prior_w, dtype=torch.float32, device=neg.device),
            persistent=False,
        )

    def spatial_loss(self, z: torch.Tensor, near: torch.Tensor) -> torch.Tensor:
        """Compute SemST spatial contrastive loss using the debiased negative mask."""
        return spatial_contrastive_loss(z, near, self.negative_mask)

    def extra_loss(self, z: torch.Tensor) -> torch.Tensor:
        """Optional weak attraction on top-confidence distant pairs or LLM-reasoned merge pairs."""
        total = z.new_zeros(())
        if self.positive_pairs.numel() and self.positive_weight != 0.0:
            i, j = self.positive_pairs.T
            sim = F.cosine_similarity(z[i], z[j], dim=1)
            total = total + self.positive_weight * (self.positive_c * (1.0 - sim)).mean()
        if self.prior_pairs.numel() and self.prior_pos_weight != 0.0:
            i, j = self.prior_pairs.T
            sim = F.cosine_similarity(z[i], z[j], dim=1)
            total = total + self.prior_pos_weight * (self.prior_w * (1.0 - sim)).mean()
        return total

    def audit_purity(self, y: np.ndarray) -> Dict[str, Optional[float]]:
        """Post-hoc diagnostic checking ground-truth same-domain rate of masked pairs."""
        y = np.asarray(y)

        def rate(pairs: np.ndarray) -> Optional[float]:
            if not len(pairs):
                return None
            i, j = pairs.T
            return float(np.mean(y[i] == y[j]))

        return {
            "candidate_same_domain": rate(self.candidate_pairs),
            "masked_same_domain": rate(self.masked_pairs),
            "positive_same_domain": rate(self.positive_pairs.detach().cpu().numpy()),
        }
