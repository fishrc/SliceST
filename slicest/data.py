"""Dataset loading and frozen LLM semantic embedding utilities for SliceST."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Sequence, Tuple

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


def load_cached_dataset(
    dataset: str,
    device: str = "cuda",
    cache_root: Path = DEFAULT_CACHE_ROOT,
    sem_root: Path = DEFAULT_SEM_ROOT,
) -> Tuple[DatasetConfig, SimpleNamespace, np.ndarray, np.ndarray]:
    """Load preprocessed spatial transcriptomics dataset and frozen Qwen3-4B embeddings."""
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
        sp = packet["sp"]
        if sem_path.resolve().parent != DEFAULT_SEM_ROOT.resolve():
            from sklearn.decomposition import PCA

            n_comp = min(sp.shape[1], sem.shape[0], sem.shape[1])
            sp = PCA(n_components=n_comp, random_state=0).fit_transform(
                np.asarray(sem, dtype=np.float32)
            ).astype(np.float32)
        data = SimpleNamespace(
            x=torch.as_tensor(packet["x"], dtype=torch.float32, device=device),
            sem=torch.as_tensor(sem, dtype=torch.float32, device=device),
            s=normalized_adj(sraw),
            f=normalized_adj(fraw),
            near=near,
            neg=1 - near,
            coords=packet["coords"],
            edges=packet["edges"],
            xp=packet["xp"],
            sp=sp,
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
