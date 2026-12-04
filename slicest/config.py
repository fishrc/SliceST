"""Dataset presets and model hyperparameters for SliceST."""

from dataclasses import dataclass
from typing import Tuple


DLPFC_SLICES: Tuple[str, ...] = tuple(
    map(str, [151507, 151508, 151509, 151510, *range(151669, 151677)])
)
SUPPORTED_DATASETS: Tuple[str, ...] = DLPFC_SLICES + ("HBC", "MBA", "ME", "MVC")

SEMANTIC_FILENAMES = {
    "HBC": "embeddings_Human_Breast_Cancer.npy",
    "MBA": "embeddings_Mouse_Brain_Anterior.npy",
    "ME": "embeddings_E1S1.npy",
    "MVC": "embeddings_MVC.npy",
}


@dataclass(frozen=True)
class DatasetConfig:
    """Per-dataset training and hidden-dimension presets."""

    name: str
    epochs: int
    lr: float
    weight_decay: float
    nhid1: int
    nhid2: int
    dropout: float
    alpha: float
    gamma: float
    beta: float
    fdim: int


PRESETS = {
    "DLPFC": DatasetConfig(
        name="DLPFC",
        epochs=100,
        lr=1e-3,
        weight_decay=5e-4,
        nhid1=256,
        nhid2=128,
        dropout=0.0,
        alpha=1.0,
        gamma=0.1,
        beta=0.1,
        fdim=3000,
    ),
    "HBC": DatasetConfig(
        name="HBC",
        epochs=600,
        lr=1e-4,
        weight_decay=5e-4,
        nhid1=256,
        nhid2=128,
        dropout=0.0,
        alpha=1.0,
        gamma=0.1,
        beta=0.1,
        fdim=2000,
    ),
    "MBA": DatasetConfig(
        name="MBA",
        epochs=200,
        lr=1e-3,
        weight_decay=5e-4,
        nhid1=128,
        nhid2=64,
        dropout=0.0,
        alpha=1.0,
        gamma=0.1,
        beta=0.1,
        fdim=3000,
    ),
    "ME": DatasetConfig(
        name="ME",
        epochs=500,
        lr=1e-3,
        weight_decay=5e-4,
        nhid1=256,
        nhid2=128,
        dropout=0.0,
        alpha=1.0,
        gamma=1.0,
        beta=1.0,
        fdim=3000,
    ),
    "MVC": DatasetConfig(
        name="MVC",
        epochs=2000,
        lr=1e-3,
        weight_decay=5e-4,
        nhid1=128,
        nhid2=64,
        dropout=0.0,
        alpha=1.0,
        gamma=1.0,
        beta=1.0,
        fdim=128,
    ),
}


@dataclass(frozen=True)
class SliceSTConfig:
    """Hyperparameters for the final SliceST architecture."""

    # Module 1: Node-Adaptive Bernstein Spectral Spatial Encoder
    residual_mix: float = 0.30
    gate_hidden: int = 12
    prior_logits: Tuple[float, float, float] = (0.4, -0.2, -0.8)
    local_energy_gain: float = 0.50
    learned_logit_limit: float = 0.60
    uniform_floor: float = 0.05

    # Module 2: Semantic Denoising & Gated Tri-View Attention
    sem_ctx_alpha: float = 0.50
    tri_attn_rank: int = 64
    tri_attn_heads: int = 4

    # Module 3: Dual-View Consensus Distant Debiasing
    debias_k: int = 48
    min_ring_distance: float = 3.0

    # Loss & Spatial Refinement
    ridge_lambda: float = 0.05
    refine_k: int = 15


def get_dataset_config(dataset: str) -> DatasetConfig:
    """Return the preset configuration for a supported dataset identifier."""
    if dataset in DLPFC_SLICES:
        return PRESETS["DLPFC"]
    if dataset in PRESETS:
        return PRESETS[dataset]
    raise ValueError(f"Unknown dataset {dataset!r}. Supported: {SUPPORTED_DATASETS}")


def semantic_filename(dataset: str) -> str:
    """Return the expected LLM embedding filename for a dataset."""
    return SEMANTIC_FILENAMES.get(dataset, f"embeddings_{dataset}.npy")
