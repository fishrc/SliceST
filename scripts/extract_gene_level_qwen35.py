"""Extract gene-level quantitative LLM embeddings using Qwen3.5-9B (Scheme 3, qwen35 venv)."""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, "/home/liangtao/research/SliceST")
from slicest.config import semantic_filename

DATASETS = ["MBA", "MVC", "HBC", "ME", "151508", "151509", "151510", "151671", "151672"]
MODEL_PATH = "/home/liangtao/research/models/Qwen3.5-9B"
OUT_ROOT = Path("/home/liangtao/research/SliceST/sem_cache/gene_level_qwen35")

SYS_PROMPT = (
    "You are an expert in molecular biology and spatial transcriptomics. "
    "Represent the biological function, cell-type specificity, and tissue localization "
    "of the given gene as a dense vector."
)
BATCH_SIZE = 64
MAX_LENGTH = 128


def extract_vocab_embeddings(vocab):
    vocab_file = OUT_ROOT / "gene_vocab_qwen35.npz"
    if vocab_file.is_file():
        with np.load(vocab_file, allow_pickle=False) as pkt:
            if pkt["genes"].tolist() == vocab:
                print(f"[cache hit] loaded {vocab_file}", flush=True)
                return pkt["embeddings"]

    t0 = time.monotonic()
    tok = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    lm = AutoModel.from_pretrained(
        MODEL_PATH,
        dtype=torch.bfloat16,
        trust_remote_code=True,
    ).to("cuda")
    lm.eval()
    for p in lm.parameters():
        p.requires_grad = False

    prompts = [
        f"<|im_start|>system\n{SYS_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\nGene symbol: {g}<|im_end|>\n"
        f"<|im_start|>assistant\n"
        for g in vocab
    ]
    n = len(prompts)
    out = np.empty((n, 4096), dtype=np.float32)

    for start in range(0, n, BATCH_SIZE):
        batch = prompts[start : start + BATCH_SIZE]
        inp = tok(
            batch,
            return_tensors="pt",
            padding=True,
            pad_to_multiple_of=16,
            truncation=True,
            max_length=MAX_LENGTH,
        ).to("cuda")
        with torch.no_grad():
            hidden = lm(**inp, output_hidden_states=False).last_hidden_state
        mask = inp["attention_mask"]
        last_idx = mask.sum(dim=1) - 1
        rows = torch.arange(hidden.size(0), device=hidden.device)
        out[start : start + len(batch)] = hidden[rows, last_idx].float().cpu().numpy()
        if (start // BATCH_SIZE) % 40 == 0 or start + len(batch) >= n:
            print(
                f"[extract] {min(start + len(batch), n)}/{n} elapsed={time.monotonic() - t0:.1f}s",
                flush=True,
            )

    assert np.isfinite(out).all(), "Non-finite gene embeddings!"
    out = out - out.mean(axis=0, keepdims=True)
    out = (out / np.linalg.norm(out, axis=1, keepdims=True).clip(min=1e-8)).astype(np.float32)

    np.savez_compressed(vocab_file, genes=np.asarray(vocab), embeddings=out)
    print(f"[saved] {vocab_file} shape={out.shape} in {time.monotonic() - t0:.1f}s", flush=True)
    return out


def build_spot_embeddings(gene_emb):
    zpos_dir = OUT_ROOT / "zpos_s4"
    expr_dir = OUT_ROOT / "expr_s4"
    zpos_dir.mkdir(parents=True, exist_ok=True)
    expr_dir.mkdir(parents=True, exist_ok=True)

    for ds in DATASETS:
        with np.load(OUT_ROOT / f"slice_{ds}.npz", allow_pickle=False) as pkt:
            X = pkt["X"].astype(np.float32, copy=False)
            idx = pkt["gene_idx"].astype(np.int64, copy=False)
        E = gene_emb[idx]

        mu = X.mean(axis=0, keepdims=True)
        sd = X.std(axis=0, keepdims=True) + 1e-6
        Z_pos = np.maximum((X - mu) / sd, 0.0).astype(np.float32)
        W_z = Z_pos / (Z_pos.sum(axis=1, keepdims=True) + 1e-8)
        S_z = W_z @ E
        S_z = S_z - S_z.mean(axis=0, keepdims=True)
        S_z = (4.0 * S_z / np.linalg.norm(S_z, axis=1, keepdims=True).clip(min=1e-8)).astype(np.float32)
        np.save(zpos_dir / semantic_filename(ds), S_z)

        X_pos = np.maximum(X, 0.0).astype(np.float32)
        W_x = X_pos / (X_pos.sum(axis=1, keepdims=True) + 1e-8)
        S_x = W_x @ E
        S_x = S_x - S_x.mean(axis=0, keepdims=True)
        S_x = (4.0 * S_x / np.linalg.norm(S_x, axis=1, keepdims=True).clip(min=1e-8)).astype(np.float32)
        np.save(expr_dir / semantic_filename(ds), S_x)
        print(f"[spot_emb] {ds}: saved zpos_s4 & expr_s4 shape={S_z.shape}", flush=True)


def main():
    vocab = json.loads((OUT_ROOT / "vocab.json").read_text())
    gene_emb = extract_vocab_embeddings(vocab)
    build_spot_embeddings(gene_emb)
    print("ALL GENE-LEVEL EMBEDDINGS READY.", flush=True)


if __name__ == "__main__":
    main()
