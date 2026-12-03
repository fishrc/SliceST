"""Loss functions for SliceST (ZINB reconstruction, spatial contrastive, DICR)."""

import numpy as np
import torch
from torch.nn import functional as F


def _nan2zero(x: torch.Tensor) -> torch.Tensor:
    return torch.where(torch.isnan(x), torch.zeros_like(x), x)


def _nan2inf(x: torch.Tensor) -> torch.Tensor:
    return torch.where(torch.isnan(x), torch.zeros_like(x) + np.inf, x)


def cosine_similarity(emb: torch.Tensor) -> torch.Tensor:
    """Pairwise cosine similarity matrix with zeroed diagonal."""
    mat = torch.matmul(emb, emb.T)
    norm = torch.norm(emb, p=2, dim=1, keepdim=True)
    mat = torch.div(mat, torch.matmul(norm, norm.T))
    if torch.any(torch.isnan(mat)):
        mat = _nan2zero(mat)
    return mat - torch.diag_embed(torch.diag(mat))


def spatial_contrastive_loss(
    emb: torch.Tensor, near: torch.Tensor, neg: torch.Tensor
) -> torch.Tensor:
    """Pairwise sigmoid-cosine spatial regularization loss over positive and negative masks."""
    mat = torch.sigmoid(cosine_similarity(emb))
    neigh_loss = torch.mul(near, torch.log(mat)).mean()
    neg_loss = torch.mul(neg, torch.log(1.0 - mat)).mean()
    return -(neigh_loss + neg_loss) / 2.0


def _off_diagonal(x: torch.Tensor) -> torch.Tensor:
    n, m = x.shape
    assert n == m
    return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()


def dicr_loss(emb_spatial: torch.Tensor, emb_feature: torch.Tensor) -> torch.Tensor:
    """Feature-level Dual Information Correlation Reduction (DICR) loss."""
    s_mat = torch.mm(
        F.normalize(emb_spatial.t(), dim=1), F.normalize(emb_feature.t(), dim=1).t()
    )
    return torch.diagonal(s_mat).add(-1.0).pow(2).mean() + _off_diagonal(s_mat).pow(2).mean()


def semantic_relational_loss(emb: torch.Tensor, sem_sim: torch.Tensor) -> torch.Tensor:
    """Align normalized latent cosine structure with frozen LLM semantic similarity."""
    z_norm = F.normalize(emb, p=2, dim=1, eps=1e-8)
    z_sim = torch.mm(z_norm, z_norm.t())
    return F.mse_loss(z_sim, sem_sim)


class NB:
    """Negative Binomial negative log-likelihood loss."""

    def __init__(self, theta: torch.Tensor, scale_factor: float = 1.0):
        self.eps = 1e-10
        self.scale_factor = scale_factor
        self.theta = theta

    def loss(self, y_true: torch.Tensor, y_pred: torch.Tensor, mean: bool = True) -> torch.Tensor:
        y_pred = y_pred * self.scale_factor
        theta = torch.minimum(self.theta, torch.tensor(1e6, device=self.theta.device, dtype=self.theta.dtype))
        t1 = (
            torch.lgamma(theta + self.eps)
            + torch.lgamma(y_true + 1.0)
            - torch.lgamma(y_true + theta + self.eps)
        )
        t2 = (theta + y_true) * torch.log(1.0 + (y_pred / (theta + self.eps))) + (
            y_true * (torch.log(theta + self.eps) - torch.log(y_pred + self.eps))
        )
        final = _nan2inf(t1 + t2)
        return torch.mean(final) if mean else final


class ZINB(NB):
    """Zero-Inflated Negative Binomial loss with dropout probability ridge penalty."""

    def __init__(self, pi: torch.Tensor, theta: torch.Tensor, ridge_lambda: float = 0.05, **kwargs):
        super().__init__(theta=theta, **kwargs)
        self.pi = pi
        self.ridge_lambda = ridge_lambda

    def loss(self, y_true: torch.Tensor, y_pred: torch.Tensor, mean: bool = True) -> torch.Tensor:
        eps = self.eps
        theta = torch.minimum(self.theta, torch.tensor(1e6, device=self.theta.device, dtype=self.theta.dtype))
        nb_case = super().loss(y_true, y_pred, mean=False) - torch.log(1.0 - self.pi + eps)
        y_pred_scaled = y_pred * self.scale_factor
        zero_nb = torch.pow(theta / (theta + y_pred_scaled + eps), theta)
        zero_case = -torch.log(self.pi + ((1.0 - self.pi) * zero_nb) + eps)
        result = torch.where(torch.lt(y_true, 1e-8), zero_case, nb_case)
        result = result + self.ridge_lambda * torch.square(self.pi)
        if mean:
            result = torch.mean(result)
        return _nan2inf(result)
