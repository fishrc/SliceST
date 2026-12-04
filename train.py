"""End-to-end training entrypoint for SliceST."""

import argparse
import dataclasses
import json
import os
import random
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import sklearn
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
import torch

from slicest import ConsensusDebiaser, SliceST, SliceSTConfig
from slicest.config import SUPPORTED_DATASETS
from slicest.data import (
    DEFAULT_CACHE_ROOT,
    DEFAULT_SEM_ROOT,
    build_semantic_feature_graph,
    build_semantic_spatial_signals,
    load_cached_dataset,
)
from slicest.losses import ZINB, dicr_loss, semantic_relational_loss
from slicest.metrics import evaluate_partition, spatial_refine


def set_deterministic(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cpu_state(module: torch.nn.Module):
    return {name: param.detach().cpu().clone() for name, param in module.state_dict().items()}


def write_outputs(out_dir: Path, summary: dict, arrays: dict, checkpoint: dict = None):
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "best.npz.tmp").open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    (out_dir / "best.npz.tmp").replace(out_dir / "best.npz")
    if checkpoint is not None:
        torch.save(checkpoint, out_dir / "best_model.pt.tmp")
        (out_dir / "best_model.pt.tmp").replace(out_dir / "best_model.pt")
    tmp_json = out_dir / "result.json.tmp"
    tmp_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    tmp_json.replace(out_dir / "result.json")


def run_seed(
    dataset: str,
    seed: int,
    dataset_cfg,
    slice_cfg: SliceSTConfig,
    d,
    ids: np.ndarray,
    y: np.ndarray,
    epochs: int,
    out_dir: Path,
    kmeans_n_init="auto",
    save_ckpt: bool = True,
):
    set_deterministic(seed)
    device = d.x.device

    model = SliceST(
        nfeat=d.x.shape[1],
        llm_dim=d.sem.shape[1],
        dataset_cfg=dataset_cfg,
        slice_cfg=slice_cfg,
        seed=seed,
    ).to(device)
    n_params = int(sum(p.numel() for p in model.parameters()))

    s_sem = getattr(d, "s_sem", None) if slice_cfg.use_sem_edge else None
    sem_stats = getattr(d, "sem_stats", None) if slice_cfg.use_sem_gate else None
    sem_sim = getattr(d, "sem_sim", None) if slice_cfg.sem_align_weight > 0.0 else None
    f_use = getattr(d, "f_sem", d.f) if slice_cfg.use_sem_fgraph else d.f
    sem_unit_np = getattr(d, "sem_unit_np", None)
    cluster_prior = getattr(d, "cluster_prior", None)

    debias_mode = slice_cfg.debias_mode if slice_cfg.use_debias else "none"
    debiaser = ConsensusDebiaser(
        xp=d.xp,
        sp=d.sp,
        coords=d.coords,
        edges=d.edges,
        near=d.near,
        neg=d.neg,
        seed=seed,
        mode=debias_mode,
        k=slice_cfg.debias_k,
        min_ring_distance=slice_cfg.min_ring_distance,
        positive_weight=slice_cfg.positive_weight,
        soft_strength=slice_cfg.soft_debias_strength,
        sem_unit=sem_unit_np,
        k_clusters=d.k,
        cluster_prior=cluster_prior,
        prior_pos_weight=slice_cfg.prior_pos_weight,
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=dataset_cfg.lr, weight_decay=dataset_cfg.weight_decay
    )

    best = None
    best_arrays = None
    best_ckpt = None
    trajectory = []
    start = time.monotonic()

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        z, pi, disp, mean, emb_spa, emb_feat, _ = model(
            d.x, d.s, f_use, d.sem, s_sem=s_sem, sem_stats=sem_stats
        )
        loss_zinb = ZINB(pi=pi, theta=disp, ridge_lambda=slice_cfg.ridge_lambda).loss(
            d.x, mean, mean=True
        )
        loss_spa = debiaser.spatial_loss(z, d.near)
        loss_dicr = dicr_loss(emb_spa, emb_feat)
        loss_extra = debiaser.extra_loss(z)
        loss_sem = (
            slice_cfg.sem_align_weight * semantic_relational_loss(z, sem_sim)
            if sem_sim is not None
            else 0.0
        )
        loss = (
            dataset_cfg.alpha * loss_zinb
            + dataset_cfg.gamma * loss_spa
            + dataset_cfg.beta * loss_dicr
            + loss_extra
            + loss_sem
        )
        if not torch.isfinite(loss):
            raise FloatingPointError(f"{dataset}/seed_{seed} epoch {epoch}: non-finite loss")
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            z_eval, _, _, gate_eval = model.encode(
                d.x, d.s, f_use, d.sem, s_sem=s_sem, sem_stats=sem_stats
            )
            live = z_eval.detach().cpu().numpy()
            pred = KMeans(
                n_clusters=d.k, init="k-means++", n_init=kmeans_n_init, random_state=seed
            ).fit_predict(live)

        metrics = evaluate_partition(y, pred, d.edges, d.k)
        trajectory.append(metrics["ari"])

        if best is None or metrics["ari"] > best["ari"]:
            best = {"epoch": epoch, **metrics}
            best_arrays = {
                "ids": ids,
                "prediction": np.asarray(pred, dtype=np.int32).copy(),
                "z": live.copy(),
            }
            if gate_eval is not None:
                best_arrays["spectral_gate"] = gate_eval.detach().cpu().numpy().copy()
            if model.last_view_attn is not None:
                best_arrays["view_attn"] = model.last_view_attn.detach().cpu().numpy().copy()
            if save_ckpt:
                best_ckpt = {
                    "model": cpu_state(model),
                    "epoch": epoch,
                    "dataset_cfg": dataclasses.asdict(dataset_cfg),
                    "slice_cfg": dataclasses.asdict(slice_cfg),
                }

        if epoch == 1 or epoch % 50 == 0 or epoch == epochs:
            elapsed = round(time.monotonic() - start, 1)
            print(
                f"[{dataset}][seed={seed}] epoch={epoch:4d}/{epochs} "
                f"best_ari={best['ari']:.4f} (ep={best['epoch']}) elapsed={elapsed}s",
                flush=True,
            )

    best_refined = None
    if slice_cfg.refine_k > 0:
        pred_ref = spatial_refine(
            best_arrays["prediction"], d.coords, d.k, k_nn=slice_cfg.refine_k
        )
        best_refined = {"epoch": best["epoch"], **evaluate_partition(y, pred_ref, d.edges, d.k)}
        best_arrays["prediction_refined"] = pred_ref.astype(np.int32)

    summary = {
        "model": "SliceST",
        "dataset": dataset,
        "seed": seed,
        "epochs": epochs,
        "k": d.k,
        "n_spots": len(ids),
        "n_params": n_params,
        "best": best,
        "best_refined": best_refined,
        "trajectory": trajectory,
        "slice_cfg": dataclasses.asdict(slice_cfg),
        "sem_edge_stats": getattr(d, "sem_edge_stats", None),
        "debias_stats": debiaser.stats,
        "debias_purity_audit": debiaser.audit_purity(y),
        "sklearn_version": sklearn.__version__,
        "torch_version": str(torch.__version__),
        "device": str(device),
        "seconds": time.monotonic() - start,
    }
    write_outputs(out_dir, summary, best_arrays, best_ckpt if save_ckpt else None)
    print(f"DONE {dataset} seed={seed} (params={n_params}) -> {best}", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description="Train SliceST on spatial transcriptomics slices.")
    parser.add_argument(
        "--dataset", nargs="+", choices=SUPPORTED_DATASETS, default=["151508"]
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[100])
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE_ROOT)
    parser.add_argument("--sem-root", type=Path, default=DEFAULT_SEM_ROOT)

    parser.add_argument("--no-spectral", action="store_true", help="Disable node-adaptive spectral layer.")
    parser.add_argument("--no-debias", action="store_true", help="Disable consensus distant debiasing.")
    parser.add_argument(
        "--debias-mode",
        choices=["debias", "positive", "random", "none"],
        default="debias",
    )
    parser.add_argument("--no-llm", action="store_true", help="Disable LLM guidance (overrides --llm-mode to none).")
    parser.add_argument(
        "--llm-mode",
        choices=["fsm", "spectral", "tri_attn", "none"],
        default="tri_attn",
        help="How frozen LLM semantics guide SliceST: 'tri_attn' (final), 'fsm', 'spectral', or 'none'.",
    )
    parser.add_argument(
        "--sem-ctx-alpha",
        type=float,
        default=0.50,
        help="1-hop spatial-context semantic denoising mix weight for FSM/tri_attn (0.0 disables).",
    )
    parser.add_argument("--enable-ser", action="store_true", help="Force-enable SER in any llm-mode.")
    parser.add_argument("--enable-sgsg", action="store_true", help="Force-enable SGSG in any llm-mode.")
    parser.add_argument(
        "--no-sem-edge",
        action="store_true",
        help="Disable semantic edge reweighting (SER) in spectral LLM mode.",
    )
    parser.add_argument("--edge-view", choices=["sem", "dual"], default="dual")
    parser.add_argument("--edge-sem-ctx-alpha", type=float, default=0.50)
    parser.add_argument("--edge-w-min", type=float, default=0.40)
    parser.add_argument("--edge-tau", type=float, default=1.0)
    parser.add_argument(
        "--no-sem-gate",
        action="store_true",
        help="Disable semantic-guided spectral gate (SGSG) in spectral LLM mode.",
    )
    parser.add_argument("--sem-gate-gain", type=float, default=0.30)
    parser.add_argument("--use-sem-fgraph", action="store_true", help="Fuse LLM kNN graph into FGCN feature graph.")
    parser.add_argument("--sem-fgraph-alpha", type=float, default=0.30)
    parser.add_argument("--sem-fgraph-k", type=int, default=15)
    parser.add_argument("--soft-debias-strength", type=float, default=0.0)
    parser.add_argument("--tri-attn-rank", type=int, default=64)
    parser.add_argument("--tri-attn-heads", type=int, default=4)
    parser.add_argument("--sem-align-weight", type=float, default=0.0)
    parser.add_argument("--cluster-prior-dir", type=Path, default=None)
    parser.add_argument("--prior-pos-weight", type=float, default=0.05)
    parser.add_argument(
        "--refine-k",
        type=int,
        default=15,
        help="Physical kNN size for post-hoc majority-vote refinement (0 disables).",
    )
    parser.add_argument("--residual-mix", type=float, default=0.30)
    parser.add_argument("--debias-k", type=int, default=48)
    parser.add_argument("--positive-weight", type=float, default=0.05)
    parser.add_argument(
        "--kmeans-n-init",
        default="auto",
        help="Number of KMeans centroid initializations ('auto' or integer).",
    )
    parser.add_argument(
        "--no-save-ckpt",
        action="store_true",
        help="Skip saving best_model.pt to conserve disk space during sweeps.",
    )
    return parser.parse_args()


def _parse_kmeans_n_init(value: str):
    if value == "auto":
        return "auto"
    n_init = int(value)
    if n_init < 1:
        raise ValueError(f"--kmeans-n-init must be >= 1, got {value!r}")
    return n_init


def main():
    args = parse_args()
    kmeans_n_init = _parse_kmeans_n_init(args.kmeans_n_init)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(1)

    llm_mode = "none" if args.no_llm else args.llm_mode
    use_sem_edge = (llm_mode == "spectral" and not args.no_sem_edge) or args.enable_ser
    use_sem_gate = (llm_mode == "spectral" and not args.no_sem_gate) or args.enable_sgsg

    slice_cfg = SliceSTConfig(
        use_spectral=not args.no_spectral,
        residual_mix=args.residual_mix,
        use_debias=not args.no_debias,
        debias_mode="none" if args.no_debias else args.debias_mode,
        debias_k=args.debias_k,
        positive_weight=args.positive_weight,
        use_llm=llm_mode != "none",
        llm_mode=llm_mode,
        sem_ctx_alpha=args.sem_ctx_alpha,
        use_sem_edge=use_sem_edge,
        edge_view=args.edge_view,
        edge_sem_ctx_alpha=args.edge_sem_ctx_alpha,
        edge_w_min=args.edge_w_min,
        edge_tau=args.edge_tau,
        use_sem_gate=use_sem_gate,
        sem_gate_gain=args.sem_gate_gain,
        use_sem_fgraph=args.use_sem_fgraph,
        sem_fgraph_alpha=args.sem_fgraph_alpha,
        sem_fgraph_k=args.sem_fgraph_k,
        soft_debias_strength=args.soft_debias_strength,
        tri_attn_rank=args.tri_attn_rank,
        tri_attn_heads=args.tri_attn_heads,
        sem_align_weight=args.sem_align_weight,
        prior_pos_weight=args.prior_pos_weight,
        refine_k=args.refine_k,
    )

    need_sem_signals = (
        use_sem_edge
        or use_sem_gate
        or slice_cfg.use_sem_fgraph
        or slice_cfg.soft_debias_strength > 0.0
        or slice_cfg.sem_align_weight > 0.0
    )

    with threadpool_limits(limits=1):
        for dataset in args.dataset:
            dataset_cfg, d, ids, y = load_cached_dataset(
                dataset,
                device=args.device,
                cache_root=args.cache_root,
                sem_root=args.sem_root,
            )
            if need_sem_signals:
                s_sem, sem_stats, s_unit, sem_edge_stats = build_semantic_spatial_signals(
                    d.s_raw,
                    d.sem.detach().cpu().numpy(),
                    xp=d.xp,
                    edge_view=slice_cfg.edge_view,
                    sem_ctx_alpha=slice_cfg.edge_sem_ctx_alpha,
                    w_min=slice_cfg.edge_w_min,
                    tau=slice_cfg.edge_tau,
                    device=args.device,
                )
                d.s_sem = s_sem
                d.sem_stats = sem_stats
                d.sem_edge_stats = sem_edge_stats
                d.sem_unit_np = s_unit.detach().cpu().numpy()
                if slice_cfg.use_sem_fgraph:
                    d.f_sem = build_semantic_feature_graph(
                        d.f_raw,
                        d.sem_unit_np,
                        k=slice_cfg.sem_fgraph_k,
                        alpha=slice_cfg.sem_fgraph_alpha,
                        device=args.device,
                    )
                if slice_cfg.sem_align_weight > 0.0:
                    d.sem_sim = torch.mm(s_unit, s_unit.t())

            if args.cluster_prior_dir is not None:
                pfile = args.cluster_prior_dir / f"{dataset}.npz"
                if not pfile.is_file():
                    raise FileNotFoundError(f"Cluster prior not found: {pfile}")
                with np.load(pfile, allow_pickle=False) as pkt:
                    d.cluster_prior = {
                        "cluster_ids": np.asarray(pkt["cluster_ids"], dtype=np.int64),
                        "affinity": np.asarray(pkt["affinity"], dtype=np.float32),
                    }

            epochs = dataset_cfg.epochs if args.epochs is None else args.epochs
            for seed in args.seeds:
                out_dir = args.output / dataset / f"seed_{seed}"
                run_seed(
                    dataset,
                    seed,
                    dataset_cfg,
                    slice_cfg,
                    d,
                    ids,
                    y,
                    epochs,
                    out_dir,
                    kmeans_n_init=kmeans_n_init,
                    save_ckpt=not args.no_save_ckpt,
                )


if __name__ == "__main__":
    main()
