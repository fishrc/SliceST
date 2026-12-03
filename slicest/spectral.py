"""Node-adaptive 2nd-order Bernstein multi-band spectral graph filtering."""

from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F

from slicest.config import SliceSTConfig


class NodeAdaptiveBernsteinLayer(nn.Module):
    """Adaptive spectral graph filter bank replacing fixed low-pass 2nd-layer aggregation.

    Decomposes projected features X0 = hW using a 2nd-order Bernstein basis over
    T = (I - S)/2 into low-pass (B0), band-pass (B1), and high-pass (B2) responses,
    then predicts per-node mixing weights with DC-gain calibration.
    """

    def __init__(self, config: SliceSTConfig, seed: int = 100):
        super().__init__()
        self.cfg = config
        self.use_sem_gate = bool(config.use_sem_gate)
        gate_in_dim = 9 if self.use_sem_gate else 6
        # Isolate gate initialization RNG so baseline weights/dropout stay aligned in ablations.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.gate_mlp = nn.Sequential(
                nn.Linear(gate_in_dim, config.gate_hidden),
                nn.Tanh(),
                nn.Linear(config.gate_hidden, 3),
            )
            nn.init.xavier_uniform_(self.gate_mlp[-1].weight, gain=0.25)
            nn.init.zeros_(self.gate_mlp[-1].bias)
        self.register_buffer(
            "prior", torch.tensor(config.prior_logits, dtype=torch.float32)
        )

    def filter_bands(
        self,
        original: torch.Tensor,
        once: torch.Tensor,
        twice: torch.Tensor,
        sem_stats: Optional[torch.Tensor] = None,
    ):
        """Compute per-node spectral weights and DC-calibrated filtered representation."""
        bands = torch.stack(
            (
                (original + 2.0 * once + twice) / 4.0,  # B0: low-pass
                (original - twice) / 2.0,               # B1: band-pass
                (original - 2.0 * once + twice) / 4.0,  # B2: high-pass
            ),
            dim=1,
        )
        rms = (bands.square().mean(dim=-1) + 1e-8).sqrt()
        fractions = rms / rms.sum(dim=1, keepdim=True)
        alignment = F.cosine_similarity(bands, original[:, None], dim=2, eps=1e-6)
        stats = torch.cat((fractions, alignment), dim=1)

        # Self-driven high-frequency bias prevents collapse to uniform low-pass before training.
        hf = fractions[:, 1:].sum(dim=1)
        energy_logits = torch.stack((-hf, torch.zeros_like(hf), hf), dim=1)

        if self.use_sem_gate and sem_stats is not None:
            gate_in = torch.cat((stats, sem_stats), dim=1)
            sb = torch.tanh(0.5 * (sem_stats[:, 0] + sem_stats[:, 1]))
            sem_logits = torch.stack((-sb, torch.zeros_like(sb), sb), dim=1)
        else:
            gate_in = stats
            sem_logits = 0.0

        logits = (
            self.prior
            + self.cfg.local_energy_gain * energy_logits
            + self.cfg.sem_gate_gain * sem_logits
            + self.cfg.learned_logit_limit * torch.tanh(self.gate_mlp(gate_in))
        )
        gate = torch.softmax(logits, dim=1)
        floor = self.cfg.uniform_floor
        gate = (1.0 - floor) * gate + floor / gate.shape[1]

        # Calibrate unit DC gain: for a spatial constant c, B0=c and B1=B2=0.
        filtered = (gate[:, :, None] * bands).sum(dim=1) / gate[:, :1]
        return filtered, gate

    def forward(
        self,
        h: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        s_adj: torch.Tensor,
        sem_stats: Optional[torch.Tensor] = None,
    ):
        """Aggregate projected hidden features with residual adaptive spectral filtering."""
        original = h @ weight
        once = torch.sparse.mm(s_adj, original)
        twice = torch.sparse.mm(s_adj, once)
        spectral, gate = self.filter_bands(original, once, twice, sem_stats=sem_stats)
        mixed = torch.lerp(once, spectral, self.cfg.residual_mix)
        out = mixed if bias is None else mixed + bias
        return out, gate
