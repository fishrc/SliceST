"""Dataset loading and frozen LLM semantic embedding utilities for SliceST."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Sequence, Tuple

import numpy as np
from scipy import sparse
import torch

from slicest.config import DatasetConfig, get_dataset_config, semantic_filename


DEFAULT_CACHE_ROOT = Path("/home/liangtao/research/me/full_auto/input_cache")
DEFAULT_SEM_ROOT = Path("/home/liangtao/research/SemST/data/npys")


def normalize_sparse_matrix(mx: sparse.spmatrix) -> sparse.spmatrix:
    """Row-normalize a SciPy sparse matrix."""
    rowsum = np.asarray(mx.sum(1)).ravel()
    with np.errstate(divide="ignore"):
        r_inv = np.power(rowsum, -1.0)
    r_inv[np.isinf(r_inv)] = 0.0
    return sparse.diags(r_inv).dot(mx)


def sparse_mx_to_torch_sparse_tensor(mx: sparse.spmatrix) -> torch.Tensor:
    """Convert a SciPy sparse matrix to a coalesced PyTorch sparse COO tensor."""
    coo = mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(np.vstack((coo.row, coo.col)).astype(np.int64))
    values = torch.from_numpy(coo.data)
    return torch.sparse_coo_tensor(indices, values, torch.Size(coo.shape)).coalesce()


def _center_unit(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    centered = arr - arr.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(centered, axis=1, keepdims=True).clip(min=1e-8)
    return (centered / norms).astype(np.float32, copy=False)


def _node_boundary_stats(
    rows: np.ndarray, cols: np.ndarray, unit: np.ndarray, edge_cos: np.ndarray, n: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    deg = np.bincount(rows, minlength=n).astype(np.float32)
    nbr_sum = np.zeros_like(unit)
    if len(rows):
        np.add.at(nbr_sum, rows, unit[cols])
    has_nbr = deg > 0
    nbr_mean = np.zeros_like(unit)
    nbr_mean[has_nbr] = nbr_sum[has_nbr] / deg[has_nbr, None]
    nbr_mean_norm = np.linalg.norm(nbr_mean, axis=1)
    nbr_unit = nbr_mean / np.maximum(nbr_mean_norm[:, None], 1e-8)

    div = np.where(has_nbr, 1.0 - np.einsum("ij,ij->i", unit, nbr_unit), 0.0)
    jump = np.zeros(n, dtype=np.float32)
    if len(rows):
        np.maximum.at(jump, rows, (1.0 - edge_cos).astype(np.float32))
    disp = np.where(has_nbr, 1.0 - np.clip(nbr_mean_norm, 0.0, 1.0), 0.0)
    return div.astype(np.float32), jump.astype(np.float32), disp.astype(np.float32)


def build_semantic_spatial_signals(
    s_raw: sparse.spmatrix,
    sem: np.ndarray,
    xp: np.ndarray = None,
    edge_view: str = "dual",
    sem_ctx_alpha: float = 0.50,
    w_min: float = 0.40,
    tau: float = 1.0,
    device: str = "cuda",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, float]]:
    """Build coherence-gated LLM/dual-view spatial adjacency and 3D node boundary stats."""
    n = s_raw.shape[0]
    coo_raw = s_raw.tocoo()
    off = coo_raw.row != coo_raw.col
    rows = coo_raw.row[off].astype(np.int64, copy=False)
    cols = coo_raw.col[off].astype(np.int64, copy=False)

    sem_arr = np.asarray(sem, dtype=np.float32)
    if sem_ctx_alpha > 0.0:
        s_norm = normalize_sparse_matrix(s_raw.tocsr() + sparse.eye(n, dtype=np.float32))
        sem_proc = (1.0 - float(sem_ctx_alpha)) * sem_arr + float(sem_ctx_alpha) * (s_norm @ sem_arr)
    else:
        sem_proc = sem_arr
    s_unit = _center_unit(sem_proc)

    if len(rows):
        sem_cos = np.clip(np.einsum("ij,ij->i", s_unit[rows], s_unit[cols]), -1.0, 1.0).astype(np.float32)
        sem_cos_mean = float(sem_cos.mean())
        sem_cos_std = float(sem_cos.std())
        z_sem = (sem_cos - sem_cos_mean) / max(sem_cos_std, 1e-6)
    else:
        sem_cos = np.empty(0, dtype=np.float32)
        sem_cos_mean, sem_cos_std = 0.0, 0.0
        z_sem = np.empty(0, dtype=np.float32)

    rho_s = float(np.clip(sem_cos_mean, 0.0, 1.0))
    sem_div, sem_jump, sem_disp = _node_boundary_stats(rows, cols, s_unit, sem_cos, n)

    if edge_view == "dual" and xp is not None and len(rows):
        x_unit = _center_unit(xp)
        x_cos = np.clip(np.einsum("ij,ij->i", x_unit[rows], x_unit[cols]), -1.0, 1.0).astype(np.float32)
        x_cos_mean = float(x_cos.mean())
        x_cos_std = float(x_cos.std())
        z_x = (x_cos - x_cos_mean) / max(x_cos_std, 1e-6)
        rho_x = float(np.clip(x_cos_mean, 0.0, 1.0))
        denom = max(rho_x + rho_s, 1e-6)
        wx, ws = rho_x / denom, rho_s / denom
        z_edge = (wx * z_x + ws * z_sem).astype(np.float32)
        x_div, x_jump, x_disp = _node_boundary_stats(rows, cols, x_unit, x_cos, n)
        div = wx * x_div + ws * sem_div
        jump = wx * x_jump + ws * sem_jump
        disp = wx * x_disp + ws * sem_disp
    else:
        x_cos_mean, rho_x = 0.0, 0.0
        wx, ws = 0.0, 1.0
        z_edge = z_sem
        div, jump, disp = sem_div, sem_jump, sem_disp

    if len(rows):
        sig = 1.0 / (1.0 + np.exp(-np.clip(z_edge / max(float(tau), 1e-6), -20.0, 20.0)))
        w_edge = (float(w_min) + (1.0 - float(w_min)) * sig).astype(np.float32)
    else:
        w_edge = np.empty(0, dtype=np.float32)

    w_mat = sparse.coo_matrix((w_edge, (rows, cols)), shape=(n, n), dtype=np.float32).tocsr()
    w_norm = normalize_sparse_matrix(w_mat + sparse.eye(n, dtype=np.float32))
    s_sem = sparse_mx_to_torch_sparse_tensor(w_norm).to(device)

    raw_stats = np.stack((div, jump, disp), axis=1).astype(np.float32)
    mu = raw_stats.mean(axis=0, keepdims=True)
    sd = raw_stats.std(axis=0, keepdims=True).clip(min=1e-6)
    sem_stats = np.clip((raw_stats - mu) / sd, -3.0, 3.0).astype(np.float32)

    summary = {
        "edge_view": edge_view,
        "n_edges": int(len(rows)),
        "sem_cos_mean": sem_cos_mean,
        "sem_cos_std": sem_cos_std,
        "expr_cos_mean": x_cos_mean,
        "rho_sem": rho_s,
        "rho_expr": rho_x,
        "weight_sem": ws,
        "weight_expr": wx,
        "edge_w_mean": float(w_edge.mean()) if len(w_edge) else 0.0,
        "edge_w_p10": float(np.percentile(w_edge, 10)) if len(w_edge) else 0.0,
        "edge_w_p90": float(np.percentile(w_edge, 90)) if len(w_edge) else 0.0,
    }
    return (
        s_sem,
        torch.as_tensor(sem_stats, dtype=torch.float32, device=device),
        torch.as_tensor(s_unit, dtype=torch.float32, device=device),
        summary,
    )


def build_semantic_feature_graph(
    f_raw: sparse.spmatrix,
    s_unit: np.ndarray,
    k: int = 15,
    alpha: float = 0.30,
    device: str = "cuda",
) -> torch.Tensor:
    """Fuse expression kNN graph with a symmetrized LLM-semantic kNN graph."""
    from sklearn.neighbors import NearestNeighbors

    n = f_raw.shape[0]
    k_eff = min(int(k), max(1, n - 1))
    nn_idx = (
        NearestNeighbors(n_neighbors=k_eff + 1, metric="cosine", algorithm="brute", n_jobs=1)
        .fit(s_unit)
        .kneighbors(s_unit, return_distance=False)
    )
    rows = np.repeat(np.arange(n, dtype=np.int64), k_eff)
    cols = np.empty(n * k_eff, dtype=np.int64)
    for i in range(n):
        nbrs = nn_idx[i][nn_idx[i] != i][:k_eff]
        cols[i * k_eff : i * k_eff + len(nbrs)] = nbrs
    a_sem = sparse.coo_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n, n)
    ).tocsr()
    a_sem = a_sem.maximum(a_sem.T)
    a_sem.setdiag(0.0)
    a_sem.eliminate_zeros()

    f_expr_norm = normalize_sparse_matrix(f_raw.tocsr().astype(np.float32) + sparse.eye(n, dtype=np.float32))
    f_sem_norm = normalize_sparse_matrix(a_sem + sparse.eye(n, dtype=np.float32))
    fused = (1.0 - float(alpha)) * f_expr_norm + float(alpha) * f_sem_norm
    return sparse_mx_to_torch_sparse_tensor(fused).to(device)


def load_cached_dataset(
    dataset: str,
    device: str = "cuda",
    cache_root: Path = DEFAULT_CACHE_ROOT,
    sem_root: Path = DEFAULT_SEM_ROOT,
) -> Tuple[DatasetConfig, SimpleNamespace, np.ndarray, np.ndarray]:
    """Load preprocessed spatial transcriptomics dataset and semantic embeddings."""
    dataset = str(dataset)
    cfg = get_dataset_config(dataset)
    folder = Path(cache_root) / dataset
    if not (folder / "input.json").is_file():
        raise FileNotFoundError(
            f"Prepared input cache not found for {dataset!r} in {folder}"
        )

    sem_path = Path(sem_root) / semantic_filename(dataset)
    if not sem_path.is_file():
        info = json.loads((folder / "input.json").read_text())
        sem_path = Path(info["semantic_file"])
    if not sem_path.is_file():
        raise FileNotFoundError(f"Semantic embedding file not found: {sem_path}")

    sraw = sparse.load_npz(folder / "s.npz")
    fraw = sparse.load_npz(folder / "f.npz")

    def normalized_adj(adj: sparse.spmatrix) -> torch.Tensor:
        mx = normalize_sparse_matrix(adj + sparse.eye(adj.shape[0]))
        return sparse_mx_to_torch_sparse_tensor(mx).to(device)

    near = torch.as_tensor(sraw.toarray(), dtype=torch.long, device=device)
    sem = np.load(sem_path, allow_pickle=False)

    with np.load(folder / "features.npz", allow_pickle=False) as packet:
        data = SimpleNamespace(
            x=torch.as_tensor(packet["x"], dtype=torch.float32, device=device),
            sem=torch.as_tensor(sem, dtype=torch.float32, device=device),
            s=normalized_adj(sraw),
            f=normalized_adj(fraw),
            s_raw=sraw,
            f_raw=fraw,
            near=near,
            neg=1 - near,
            coords=packet["coords"],
            edges=packet["edges"],
            xp=packet["xp"],
            sp=packet["sp"],
        )
        ids = np.asarray(packet["ids"], dtype=str)
        y = np.asarray(packet["y"])

    data.k = int(len(np.unique(y)))
    return cfg, data, ids, y


def extract_llm_embeddings(
    gene_texts: Sequence[str],
    model_path: str,
    output_npy: Path,
    batch_size: int = 8,
    max_length: int = 256,
    device: str = "cuda",
) -> Path:
    """Precompute frozen LLM mean-pooled embeddings for spot gene descriptions."""
    from tqdm import tqdm
    from transformers import AutoModel, AutoTokenizer

    output_npy = Path(output_npy)
    output_npy.parent.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModel.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    for param in model.parameters():
        param.requires_grad = False
    model.eval().to(device)

    system_prompt = (
        "You are an expert in bioinformatics. Represent the biological state of a cell "
        "characterized by the following highly expressed genes. Focus on capturing the "
        "functional essence relevant for spatial domain identification. Output a dense vector representation."
    )
    user_prefix = "Highly expressed genes: "

    chunks = []
    for start in tqdm(range(0, len(gene_texts), batch_size), desc="LLM embeddings"):
        batch = gene_texts[start : start + batch_size]
        prompts = [
            f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
            f"<|im_start|>user\n{user_prefix}{text}<|im_end|>\n"
            f"<|im_start|>assistant\n"
            for text in batch
        ]
        inputs = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        ).to(device)
        with torch.no_grad():
            hidden = model(**inputs, output_hidden_states=False).last_hidden_state
        mask = inputs["attention_mask"].unsqueeze(-1).expand(hidden.size())
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1e-9)
        chunks.append(pooled.cpu().numpy())

    embeddings = np.concatenate(chunks, axis=0).astype(np.float32)
    np.save(output_npy, embeddings)
    return output_npy
