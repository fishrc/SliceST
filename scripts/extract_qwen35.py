import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, "/home/liangtao/research/SliceST")
from slicest.config import semantic_filename

DATASETS = ["MVC", "MBA", "HBC", "ME", "151508", "151509", "151510", "151671", "151672"]
RECIPES = ["raw10_mean", "zscore10_last", "zscore20_last", "zscore30_last", "zscore50_last"]
PROMPT_DIR = Path("/home/liangtao/research/SliceST/sem_cache/prompts")
OUT_ROOT = Path("/home/liangtao/research/SliceST/sem_cache/qwen35_bf16")
MODEL_PATH = "/home/liangtao/research/models/Qwen3.5-9B"

SYS_PROMPT = (
    "You are an expert in bioinformatics. Represent the biological state of a cell "
    "characterized by the following highly expressed genes. Focus on capturing the "
    "functional essence relevant for spatial domain identification. Output a dense vector representation."
)
BATCH_SIZE = 32
MAX_LENGTH = 512


def random_pair_cos(emb: np.ndarray, seed: int = 42) -> float:
    rng = np.random.default_rng(seed)
    n = emb.shape[0]
    i = rng.integers(0, n, size=2000)
    j = rng.integers(0, n, size=2000)
    a = emb[i]
    b = emb[j]
    na = np.linalg.norm(a, axis=1).clip(min=1e-12)
    nb = np.linalg.norm(b, axis=1).clip(min=1e-12)
    return float(((a * b).sum(axis=1) / (na * nb)).mean())


def is_valid_npy(path: Path, n_spots: int) -> bool:
    if not path.is_file():
        return False
    try:
        arr = np.load(path, allow_pickle=False)
        return (
            arr.shape == (n_spots, 4096)
            and arr.dtype == np.float32
            and bool(np.isfinite(arr).all())
        )
    except Exception:
        return False


def encode_prompts(lm, tok, gene_lists, mode: str) -> np.ndarray:
    n = len(gene_lists)
    prompts = [
        f"<|im_start|>system\n{SYS_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\nHighly expressed genes: {g}<|im_end|>\n"
        f"<|im_start|>assistant\n"
        for g in gene_lists
    ]
    # Sort by character length so batches share tightly matched token lengths
    order = np.argsort([len(p) for p in prompts])
    out = np.empty((n, 4096), dtype=np.float32)

    for start in range(0, n, BATCH_SIZE):
        idx = order[start : start + BATCH_SIZE]
        batch_prompts = [prompts[k] for k in idx]
        inp = tok(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            pad_to_multiple_of=32,
            truncation=True,
            max_length=MAX_LENGTH,
        ).to("cuda")
        with torch.no_grad():
            hidden = lm(**inp, output_hidden_states=False).last_hidden_state
        mask = inp["attention_mask"]
        if mode == "mean":
            m = mask.unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * m).sum(dim=1) / m.sum(dim=1).clamp_min(1e-9)
        else:
            last_idx = mask.sum(dim=1) - 1
            batch_rows = torch.arange(hidden.size(0), device=hidden.device)
            pooled = hidden[batch_rows, last_idx]
        out[idx] = pooled.float().cpu().numpy()

    if not np.isfinite(out).all():
        raise FloatingPointError("Non-finite embeddings produced by Qwen3.5-9B")

    if mode == "last_norm":
        out = out - out.mean(axis=0, keepdims=True)
        norms = np.linalg.norm(out, axis=1, keepdims=True).clip(min=1e-12)
        out = (out / norms).astype(np.float32, copy=False)

    return out


def main():
    t_start = time.monotonic()
    tok = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModel.from_pretrained(MODEL_PATH, dtype=torch.bfloat16, trust_remote_code=True)
    if hasattr(model, "visual"):
        del model.visual
    lm = model.language_model if hasattr(model, "language_model") else model
    lm = lm.eval().to("cuda")
    for p in lm.parameters():
        p.requires_grad = False
    torch.cuda.empty_cache()
    print(f"Loaded Qwen3.5-9B bf16 LM in {time.monotonic() - t_start:.1f}s", flush=True)

    done_count = 0
    total_count = len(DATASETS) * len(RECIPES)
    for ds in DATASETS:
        payload = json.loads((PROMPT_DIR / f"{ds}.json").read_text())
        n_spots = payload["n_spots"]
        fname = semantic_filename(ds)

        for recipe in RECIPES:
            done_count += 1
            out_dir = OUT_ROOT / recipe
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / fname
            if is_valid_npy(out_path, n_spots):
                print(f"[{done_count:2d}/{total_count}] SKIP {ds}/{recipe} ({out_path.name})", flush=True)
                continue

            mode = "mean" if recipe == "raw10_mean" else "last_norm"
            t0 = time.monotonic()
            emb = encode_prompts(lm, tok, payload[recipe], mode=mode)
            dt = time.monotonic() - t0
            tmp = out_path.with_name(out_path.name + ".tmp.npy")
            np.save(tmp, emb)
            os.replace(tmp, out_path)
            cos = random_pair_cos(emb)
            print(
                f"[{done_count:2d}/{total_count}] {ds}/{recipe}: shape={emb.shape} dtype={emb.dtype} "
                f"cos={cos:.4f} sps={n_spots/dt:.1f} dt={dt:.1f}s",
                flush=True,
            )

    print(f"EXTRACTION COMPLETE in {(time.monotonic() - t_start)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
