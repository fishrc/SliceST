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


class TriViewSemanticAttention(nn.Module):
    """Compact low-rank bottleneck + deterministic 3-token cross-view attention replacing FiLM."""

    def __init__(
        self,
        llm_dim: int,
        nhid2: int,
        rank: int = 32,
        num_heads: int = 4,
        dropout: float = 0.0,
    ):
        super().__init__()
        assert nhid2 % num_heads == 0, f"nhid2={nhid2} must be divisible by num_heads={num_heads}"
        self.nhid2 = nhid2
        self.num_heads = num_heads
        self.head_dim = nhid2 // num_heads

        self.sem_proj = nn.Sequential(
            nn.Linear(llm_dim, rank),
            nn.LayerNorm(rank),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(rank, nhid2),
            nn.LayerNorm(nhid2),
        )
        self.ln_spa = nn.LayerNorm(nhid2)
        self.ln_feat = nn.LayerNorm(nhid2)
        self.qkv = nn.Linear(nhid2, 3 * nhid2, bias=False)
        self.attn_drop = nn.Dropout(dropout)
        self.out_proj = nn.Linear(3 * nhid2, 4 * nhid2)
        nn.init.xavier_uniform_(self.out_proj.weight, gain=0.25)
        nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        emb_spa: torch.Tensor,
        emb_feat: torch.Tensor,
        llm_in: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        n = emb_spa.size(0)
        sem_tok = self.sem_proj(llm_in)
        tokens = torch.stack((self.ln_spa(emb_spa), self.ln_feat(emb_feat), sem_tok), dim=1)  # (N, 3, D)

        qkv = self.qkv(tokens).reshape(n, 3, 3, self.num_heads, self.head_dim)
        q = qkv[:, :, 0].permute(0, 2, 1, 3)  # (N, H, 3, Dh)
        k = qkv[:, :, 1].permute(0, 2, 1, 3)
        v = qkv[:, :, 2].permute(0, 2, 1, 3)

        scores = torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        attn = self.attn_drop(torch.softmax(scores, dim=-1))  # (N, H, 3, 3)
        attended = torch.matmul(attn, v).permute(0, 2, 1, 3).reshape(n, 3 * self.nhid2)

        emb_combined = torch.cat((emb_spa, emb_feat), dim=1)
        gate_raw, val = torch.chunk(self.out_proj(attended), 2, dim=1)
        emb = emb_combined * (1.0 + 0.5 * torch.tanh(gate_raw)) + val
        return emb, attn.mean(dim=1)  # (N, 2D), (N, 3, 3)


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
        self.llm_mode = "none" if not slice_cfg.use_llm else slice_cfg.llm_mode
        self.use_llm = self.llm_mode != "none"
        self.sem_ctx_alpha = float(slice_cfg.sem_ctx_alpha)

        if self.llm_mode == "fsm":
            self.llm_head = LLMHead(llm_dim, nhid2)
            mod_hidden = max(1, int(nhid2 * dataset_cfg.llm_modulation_ratio))
            self.modulation_mlp = nn.Sequential(
                nn.Linear(nhid2, mod_hidden),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(mod_hidden, 4 * nhid2),
            )
        elif self.llm_mode == "tri_attn":
            self.tri_attn = TriViewSemanticAttention(
                llm_dim=llm_dim,
                nhid2=nhid2,
                rank=slice_cfg.tri_attn_rank,
                num_heads=slice_cfg.tri_attn_heads,
                dropout=dropout,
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
        self.last_view_attn: Optional[torch.Tensor] = None

    def encode(
        self,
        x: torch.Tensor,
        s_adj: torch.Tensor,
        f_adj: torch.Tensor,
        llm_emb: torch.Tensor,
        s_sem: Optional[torch.Tensor] = None,
        sem_stats: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Encode spot features into latent representation z and branch embeddings."""
        s_use = s_sem if s_sem is not None else s_adj
        h = F.dropout(
            F.relu(self.SGCN.gc1(x, s_use)), self.SGCN.dropout, training=self.training
        )
        if self.spectral_layer is not None:
            emb_spa, gate = self.spectral_layer(
                h,
                self.SGCN.gc2.weight,
                self.SGCN.gc2.bias,
                s_use,
                sem_stats=sem_stats,
            )
        else:
            emb_spa = self.SGCN.gc2(h, s_use)
            gate = None

        emb_feat = self.FGCN(x, f_adj)
        emb_combined = torch.cat((emb_spa, emb_feat), dim=1)
        self.last_view_attn = None

        if self.llm_mode in {"fsm", "tri_attn"}:
            llm_in = (
                (1.0 - self.sem_ctx_alpha) * llm_emb
                + self.sem_ctx_alpha * torch.spmm(s_adj, llm_emb)
                if self.sem_ctx_alpha > 0.0
                else llm_emb
            )
            if self.llm_mode == "fsm":
                sem = self.llm_head(llm_in)
                alpha, beta = torch.chunk(self.modulation_mlp(sem), 2, dim=1)
                emb = (1.0 + alpha) * emb_combined + beta
            else:
                emb, view_attn = self.tri_attn(emb_spa, emb_feat, llm_in)
                self.last_view_attn = view_attn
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
        s_sem: Optional[torch.Tensor] = None,
        sem_stats: Optional[torch.Tensor] = None,
    ):
        z, emb_spa, emb_feat, gate = self.encode(
            x, s_adj, f_adj, llm_emb, s_sem=s_sem, sem_stats=sem_stats
        )
        pi, disp, mean = self.ZINB(z)
        return z, pi, disp, mean, emb_spa, emb_feat, gate
