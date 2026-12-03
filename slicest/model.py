"""SliceST neural network architecture."""

import math
from typing import Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from slicest.config import DatasetConfig, SliceSTConfig
from slicest.spectral import NodeAdaptiveBernsteinLayer


class GraphConvolution(nn.Module):
    """Standard graph convolutional layer (Kipf & Welling)."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(out_features))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1.0 / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        support = torch.mm(x, self.weight)
        output = torch.spmm(adj, support)
        return output + self.bias if self.bias is not None else output


class GCN(nn.Module):
    """Two-layer graph convolutional encoder."""

    def __init__(self, nfeat: int, nhid: int, out: int, dropout: float):
        super().__init__()
        self.gc1 = GraphConvolution(nfeat, nhid)
        self.gc2 = GraphConvolution(nhid, out)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.gc1(x, adj))
        x = F.dropout(x, self.dropout, training=self.training)
        return self.gc2(x, adj)


class LLMHead(nn.Module):
    """Two-layer projection head mapping frozen LLM embeddings into latent space."""

    def __init__(self, input_dim: int, output_dim: int, hidden_dim_ratio: float = 0.5):
        super().__init__()
        hidden_dim = max(1, int(input_dim * hidden_dim_ratio))
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


class ZINBDecoder(nn.Module):
    """Zero-Inflated Negative Binomial expression decoder."""

    def __init__(self, nfeat: int, nhid1: int, nhid2: int):
        super().__init__()
        self.decoder = nn.Sequential(
            nn.Linear(nhid2, nhid1),
            nn.BatchNorm1d(nhid1),
            nn.ReLU(),
        )
        self.pi = nn.Linear(nhid1, nfeat)
        self.disp = nn.Linear(nhid1, nfeat)
        self.mean = nn.Linear(nhid1, nfeat)

    def forward(self, emb: torch.Tensor):
        x = self.decoder(emb)
        pi = torch.sigmoid(self.pi(x))
        disp = torch.clamp(F.softplus(self.disp(x)), 1e-4, 1e4)
        mean = torch.clamp(torch.exp(self.mean(x)), 1e-5, 1e6)
        return pi, disp, mean


class SliceST(nn.Module):
    """SliceST model: dual-graph GCN + node-adaptive spectral gate + LLM FiLM modulation."""

    def __init__(
        self,
        nfeat: int,
        llm_dim: int,
        dataset_cfg: DatasetConfig,
        slice_cfg: SliceSTConfig,
        seed: int = 100,
    ):
        super().__init__()
        nhid1, nhid2 = dataset_cfg.nhid1, dataset_cfg.nhid2
        dropout = dataset_cfg.dropout

        self.SGCN = GCN(nfeat, nhid1, nhid2, dropout)
        self.FGCN = GCN(nfeat, nhid1, nhid2, dropout)
        self.ZINB = ZINBDecoder(nfeat, nhid1, nhid2)
        self.dropout = dropout
        self.use_llm = slice_cfg.use_llm
        self.sem_ctx_alpha = float(slice_cfg.sem_ctx_alpha)

        if self.use_llm:
            self.llm_head = LLMHead(llm_dim, nhid2)
            mod_hidden = max(1, int(nhid2 * dataset_cfg.llm_modulation_ratio))
            self.modulation_mlp = nn.Sequential(
                nn.Linear(nhid2, mod_hidden),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(mod_hidden, 4 * nhid2),
            )

        self.MLP = nn.Sequential(
            nn.Linear(2 * nhid2, nhid1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(nhid1, nhid2),
        )

        self.spectral_layer = (
            NodeAdaptiveBernsteinLayer(slice_cfg, seed=seed)
            if slice_cfg.use_spectral
            else None
        )

    def encode(
        self,
        x: torch.Tensor,
        s_adj: torch.Tensor,
        f_adj: torch.Tensor,
        llm_emb: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Encode spot features into latent representation z and branch embeddings."""
        h = F.dropout(
            F.relu(self.SGCN.gc1(x, s_adj)), self.SGCN.dropout, training=self.training
        )
        if self.spectral_layer is not None:
            emb_spa, gate = self.spectral_layer(
                h, self.SGCN.gc2.weight, self.SGCN.gc2.bias, s_adj
            )
        else:
            emb_spa = self.SGCN.gc2(h, s_adj)
            gate = None

        emb_feat = self.FGCN(x, f_adj)
        emb_combined = torch.cat((emb_spa, emb_feat), dim=1)

        if self.use_llm:
            llm_in = (
                (1.0 - self.sem_ctx_alpha) * llm_emb
                + self.sem_ctx_alpha * torch.spmm(s_adj, llm_emb)
                if self.sem_ctx_alpha > 0.0
                else llm_emb
            )
            sem = self.llm_head(llm_in)
            alpha, beta = torch.chunk(self.modulation_mlp(sem), 2, dim=1)
            emb = (1.0 + alpha) * emb_combined + beta
        else:
            emb = emb_combined

        z = self.MLP(emb)
        return z, emb_spa, emb_feat, gate

    def forward(
        self,
        x: torch.Tensor,
        s_adj: torch.Tensor,
        f_adj: torch.Tensor,
        llm_emb: torch.Tensor,
    ):
        z, emb_spa, emb_feat, gate = self.encode(x, s_adj, f_adj, llm_emb)
        pi, disp, mean = self.ZINB(z)
        return z, pi, disp, mean, emb_spa, emb_feat, gate
