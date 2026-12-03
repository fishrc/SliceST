"""Prepare aligned gene matrices (Scheme 3) and unsupervised marker prompts (Scheme 5) using semst venv."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.cluster import KMeans

sys.path.insert(0, "/home/liangtao/research/me/full_auto")
import datasets as ds_mod

DATASETS = ["MBA", "MVC", "HBC", "ME", "151508", "151509", "151510", "151671", "151672"]
CACHE_ROOT = Path("/home/liangtao/research/me/full_auto/input_cache")
INIT_EMB_ROOT = Path("/home/liangtao/research/SliceST/outputs/final_p4b/abl_no_llm")
GENE_OUT = Path("/home/liangtao/research/SliceST/sem_cache/gene_level_qwen35")
REASON_OUT = Path("/home/liangtao/research/SliceST/sem_cache/llm_reasoning_priors")
GENE_OUT.mkdir(parents=True, exist_ok=True)
REASON_OUT.mkdir(parents=True, exist_ok=True)


def main():
    all_genes = set()
    slice_data = {}

    for ds in DATASETS:
        cfg = ds_mod._config(ds)
        a, ids_raw, y_raw, _ = ds_mod._official_input(ds, cfg)
        with np.load(CACHE_ROOT / ds / "features.npz", allow_pickle=False) as pkt:
            ids_cache = np.asarray(pkt["ids"], dtype=str)
            y_cache = np.asarray(pkt["y"])
            xp = np.asarray(pkt["xp"], dtype=np.float32)
        assert np.array_equal(ids_raw, ids_cache), f"{ds}: spot ID mismatch"
        assert np.array_equal(y_raw, y_cache), f"{ds}: label mismatch"

        X = a.X.toarray() if not isinstance(a.X, np.ndarray) else np.asarray(a.X)
        X = X.astype(np.float32, copy=False)
        genes = a.var_names.to_numpy(dtype=str)
        all_genes.update(genes.tolist())
        slice_data[ds] = (X, genes, xp, y_cache)
        print(f"[prep] {ds}: spots={X.shape[0]} genes={X.shape[1]}", flush=True)

    vocab = sorted(all_genes)
    g2i = {g: i for i, g in enumerate(vocab)}
    (GENE_OUT / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False))
    print(f"[prep] total unique genes: {len(vocab)}", flush=True)

    reasoning_bundle = {}
    for ds, (X, genes, xp, y_cache) in slice_data.items():
        # Save compact aligned slice matrix + vocab indices for Scheme 3
        gene_idx = np.asarray([g2i[g] for g in genes], dtype=np.int32)
        np.savez_compressed(GENE_OUT / f"slice_{ds}.npz", X=X, gene_idx=gene_idx)

        # Prepare unsupervised micro-clusters + marker prompts for Scheme 5
        k_true = int(len(np.unique(y_cache)))
        init_npz = INIT_EMB_ROOT / ds / "seed_100" / "best.npz"
        with np.load(init_npz, allow_pickle=False) as pkt:
            z_init = np.asarray(pkt["z"], dtype=np.float32)

        m_clusters = min(k_true + 4, 24) if k_true <= 20 else min(k_true, 28)
        cids = KMeans(n_clusters=m_clusters, init="k-means++", n_init=10, random_state=42).fit_predict(z_init)

        mu = X.mean(axis=0, keepdims=True)
        sd = X.std(axis=0, keepdims=True) + 1e-6
        Z = (X - mu) / sd

        markers = {}
        counts = {}
        centroids = np.zeros((m_clusters, xp.shape[1]), dtype=np.float32)
        for c in range(m_clusters):
            mask = cids == c
            counts[c] = int(mask.sum())
            if counts[c] > 0:
                mean_z = Z[mask].mean(axis=0)
                top_idx = np.argsort(mean_z)[-12:][::-1]
                markers[c] = genes[top_idx].tolist()
                v = xp[mask].mean(axis=0)
                centroids[c] = v / max(float(np.linalg.norm(v)), 1e-8)
            else:
                markers[c] = []

        s_raw = sparse.load_npz(CACHE_ROOT / ds / "s.npz").tocoo()
        touch = np.zeros((m_clusters, m_clusters), dtype=np.int32)
        np.add.at(touch, (cids[s_raw.row], cids[s_raw.col]), 1)

        pair_scores = []
        for i in range(m_clusters):
            for j in range(i + 1, m_clusters):
                if counts[i] == 0 or counts[j] == 0:
                    continue
                sim = float(np.dot(centroids[i], centroids[j]))
                pair_scores.append((sim, i, j, bool(touch[i, j] > 0)))
        pair_scores.sort(key=lambda t: t[0], reverse=True)
        cand_pairs = pair_scores[:20]

        cluster_lines = [
            f"C{c} (n={counts[c]}): {', '.join(markers[c])}"
            for c in range(m_clusters)
            if counts[c] > 0
        ]
        pair_lines = [
            f"({i},{j}) [{'adjacent' if adj else 'distant'}, expr_sim={sim:.2f}]"
            for sim, i, j, adj in cand_pairs
        ]

        user_prompt = (
            "Below are unsupervised micro-clusters from a spatial transcriptomics tissue slice, "
            "each described by its top-12 overexpressed marker genes:\n"
            + "\n".join(cluster_lines)
            + "\n\nCandidate cluster pairs to adjudicate:\n"
            + ", ".join(pair_lines)
            + "\n\nTask:\n"
            "1. Briefly infer the biological cell type or tissue compartment for each cluster.\n"
            "2. For each candidate pair (a,b), classify whether they belong to the SAME biological domain "
            "(label='SAME', e.g. over-split subclusters or disconnected parts of the same tissue layer/cell type), "
            "RELATED transitional subtype (label='RELATED'), or DISTINCT domains/layers (label='DISTINCT').\n"
            "Be conservative with 'SAME': only mark SAME when canonical marker genes clearly match the same cell type/layer.\n"
            "Return ONLY valid JSON with exact schema:\n"
            '{"annotations": {"0": "brief type", ...}, "pairs": [{"a": 0, "b": 1, "label": "SAME|RELATED|DISTINCT", "reason": "short"}]}'
        )
        np.savez_compressed(
            REASON_OUT / f"init_{ds}.npz",
            cluster_ids=cids.astype(np.int32),
            y_audit=y_cache,
        )
        reasoning_bundle[ds] = {
            "m_clusters": m_clusters,
            "user_prompt": user_prompt,
        }
        print(f"[reason_prep] {ds}: M={m_clusters} cands={len(cand_pairs)}", flush=True)

    (REASON_OUT / "prompts_all.json").write_text(
        json.dumps(reasoning_bundle, ensure_ascii=False, indent=2)
    )
    print("PREP FOR SCHEME 3 & SCHEME 5 COMPLETE.", flush=True)


if __name__ == "__main__":
    main()
