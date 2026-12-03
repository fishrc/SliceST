"""Scheme 5: Qwen3.5-9B biological reasoning over unsupervised micro-cluster marker genes (qwen35 venv)."""

import json
import re
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DATASETS = ["MBA", "MVC", "HBC", "ME", "151508", "151509", "151510", "151671", "151672"]
MODEL_PATH = "/home/liangtao/research/models/Qwen3.5-9B"
OUT_DIR = Path("/home/liangtao/research/SliceST/sem_cache/llm_reasoning_priors")


def extract_json(text: str):
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if not m:
        raise ValueError(f"No JSON object found in output: {cleaned[:300]}")
    return json.loads(m.group(0))


def main():
    t0 = time.monotonic()
    bundle = json.loads((OUT_DIR / "prompts_all.json").read_text())

    tok = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    lm = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        dtype=torch.bfloat16,
        trust_remote_code=True,
    ).to("cuda")
    lm.eval()

    sys_prompt = (
        "You are a senior computational biologist specializing in spatial transcriptomics and cell-type marker analysis. "
        "Respond directly with valid JSON without extra markdown or preamble."
    )

    for ds in DATASETS:
        item_cfg = bundle[ds]
        m_clusters = int(item_cfg["m_clusters"])
        user_prompt = item_cfg["user_prompt"]
        with np.load(OUT_DIR / f"init_{ds}.npz", allow_pickle=False) as pkt:
            cids = np.asarray(pkt["cluster_ids"], dtype=np.int32)
            y_cache = np.asarray(pkt["y_audit"])

        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ]
        try:
            prompt_text = tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            prompt_text = tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )

        inp = tok(prompt_text, return_tensors="pt").to("cuda")
        t_ds = time.monotonic()
        with torch.no_grad():
            gen = lm.generate(
                **inp,
                max_new_tokens=2048,
                do_sample=False,
                pad_token_id=tok.eos_token_id,
            )
        gen_text = tok.decode(gen[0][inp["input_ids"].shape[1] :], skip_special_tokens=True)

        aff = np.zeros((m_clusters, m_clusters), dtype=np.float32)
        parsed = None
        parse_err = None
        try:
            parsed = extract_json(gen_text)
            for item in parsed.get("pairs", []):
                a_id, b_id = int(item["a"]), int(item["b"])
                lbl = str(item.get("label", "DISTINCT")).upper().strip()
                if 0 <= a_id < m_clusters and 0 <= b_id < m_clusters and a_id != b_id:
                    val = 1.0 if lbl == "SAME" else (0.5 if lbl == "RELATED" else 0.0)
                    aff[a_id, b_id] = val
                    aff[b_id, a_id] = val
        except Exception as e:
            parse_err = str(e)

        n_same = int((np.triu(aff, 1) >= 0.99).sum())
        n_rel = int(((np.triu(aff, 1) >= 0.49) & (np.triu(aff, 1) < 0.99)).sum())

        # Post-hoc audit ONLY for logging
        maj = {}
        for c in range(m_clusters):
            vals, cnts = np.unique(y_cache[cids == c], return_counts=True)
            maj[c] = vals[cnts.argmax()] if len(vals) else -1
        same_edges = np.argwhere(np.triu(aff, 1) >= 0.99)
        same_purity = (
            float(np.mean([maj[i] == maj[j] for i, j in same_edges]))
            if len(same_edges)
            else None
        )

        np.savez_compressed(OUT_DIR / f"{ds}.npz", cluster_ids=cids, affinity=aff)
        (OUT_DIR / f"{ds}.json").write_text(
            json.dumps(
                {
                    "dataset": ds,
                    "m_clusters": m_clusters,
                    "n_same": n_same,
                    "n_related": n_rel,
                    "audit_same_majority_match": same_purity,
                    "parse_error": parse_err,
                    "parsed": parsed,
                    "raw_output": gen_text,
                    "seconds": round(time.monotonic() - t_ds, 1),
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n"
        )
        print(
            f"[{ds}] M={m_clusters} SAME={n_same} REL={n_rel} "
            f"audit_maj_match={same_purity} err={parse_err} ({time.monotonic() - t_ds:.1f}s)",
            flush=True,
        )

    print(f"ALL 9 LLM REASONING PRIORS DONE in {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
