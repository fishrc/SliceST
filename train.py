"""End-to-end training and spatial refinement entrypoint for SliceST."""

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
from slicest.data import DEFAULT_CACHE_ROOT, DEFAULT_SEM_ROOT, load_cached_dataset
from slicest.losses import ZINB, dicr_loss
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

    debiaser = ConsensusDebiaser(
        xp=d.xp,
        sp=d.sp,
        coords=d.coords,
        edges=d.edges,
        near=d.near,
        neg=d.neg,
        k=slice_cfg.debias_k,
        min_ring_distance=slice_cfg.min_ring_distance,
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

        z, pi, disp, mean, emb_spa, emb_feat, _ = model(d.x, d.s, d.f, d.sem)
        loss_zinb = ZINB(pi=pi, theta=disp, ridge_lambda=slice_cfg.ridge_lambda).loss(
            d.x, mean, mean=True
        )
        loss_spa = debiaser.spatial_loss(z, d.near)
        loss_dicr = dicr_loss(emb_spa, emb_feat)
        loss = (
            dataset_cfg.alpha * loss_zinb
            + dataset_cfg.gamma * loss_spa
            + dataset_cfg.beta * loss_dicr
        )
        if not torch.isfinite(loss):
            raise FloatingPointError(f"{dataset}/seed_{seed} epoch {epoch}: non-finite loss")
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            z_eval, _, _, gate_eval = model.encode(d.x, d.s, d.f, d.sem)
            live = z_eval.detach().cpu().numpy()
            pred = KMeans(
                n_clusters=d.k, init="k-means++", n_init="auto", random_state=seed
            ).fit_predict(live)

        metrics = evaluate_partition(y, pred, d.edges, d.k)
        trajectory.append(metrics["ari"])

        if best is None or metrics["ari"] > best["ari"]:
            best = {"epoch": epoch, **metrics}
            best_arrays = {
                "ids": ids,
                "prediction": np.asarray(pred, dtype=np.int32).copy(),
                "z": live.copy(),
                "spectral_gate": gate_eval.detach().cpu().numpy().copy(),
                "view_attn": model.last_view_attn.detach().cpu().numpy().copy(),
            }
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
    parser.add_argument("--dataset", nargs="+", choices=SUPPORTED_DATASETS, default=["151508"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[100])
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE_ROOT)
    parser.add_argument("--sem-root", type=Path, default=DEFAULT_SEM_ROOT)
    parser.add_argument("--no-save-ckpt", action="store_true", help="Skip saving best_model.pt.")
    return parser.parse_args()


def main():
    args = parse_args()
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(1)

    slice_cfg = SliceSTConfig()

    with threadpool_limits(limits=1):
        for dataset in args.dataset:
            dataset_cfg, d, ids, y = load_cached_dataset(
                dataset,
                device=args.device,
                cache_root=args.cache_root,
                sem_root=args.sem_root,
            )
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
                    save_ckpt=not args.no_save_ckpt,
                )


if __name__ == "__main__":
    main()
