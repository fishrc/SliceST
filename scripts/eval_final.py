"""Compute final 10-seed benchmark, paired ablations, Wilcoxon tests, and audits."""

import json
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.stats import wilcoxon
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

from slicest.metrics import evaluate_partition

DATASETS = ["MBA", "MVC", "HBC", "ME", "151508", "151509", "151510", "151671", "151672"]
PAPER8 = ["MBA", "MVC", "HBC", "ME", "151508", "151509", "151510", "151671"]
SEMST_PAPER = {
    "MBA": 0.5392,
    "MVC": 0.6427,
    "HBC": 0.6864,
    "ME": 0.5050,
    "151508": 0.6793,
    "151509": 0.7390,
    "151510": 0.7392,
    "151671": 0.7870,
    "151672": None,
}
CACHE_ROOT = Path("/home/liangtao/research/me/full_auto/input_cache")
OUT_ROOT = Path("/home/liangtao/research/SliceST/outputs")


def run_dir_for(group: str, ds: str, seed: int) -> Path:
    if group == "semst_author":
        return OUT_ROOT / "final_p4b" / "semst_author" / ds / f"seed_{seed}"
    if group == "slicest_author":
        base = "baseline_author_sem" if seed < 105 else "final_p4b/slicest_author_ext"
        return OUT_ROOT / base / ds / f"seed_{seed}"
    if group == "slicest_qwen35":
        base = "qwen35_p3/z20_50_ctx_s4" if seed < 105 else "final_p4b/slicest_qwen35_ext"
        return OUT_ROOT / base / ds / f"seed_{seed}"
    return OUT_ROOT / "final_p4b" / group / ds / f"seed_{seed}"


def refine_vec(pred: np.ndarray, idx: np.ndarray, k: int) -> np.ndarray:
    nbr_labels = pred[idx]
    counts = np.zeros((len(pred), k), dtype=np.int32)
    for c in range(k):
        counts[:, c] = (nbr_labels == c).sum(axis=1)
    max_c = counts.max(axis=1, keepdims=True)
    is_max = counts == max_c
    unique_winner = is_max.sum(axis=1) == 1
    orig_is_max = is_max[np.arange(len(pred)), pred]
    out = pred.copy()
    replace = (~orig_is_max) & unique_winner
    out[replace] = counts[replace].argmax(axis=1)
    return out


def main():
    with threadpool_limits(limits=1):
        ds_info = {}
        for ds in DATASETS:
            with np.load(CACHE_ROOT / ds / "features.npz", allow_pickle=False) as pkt:
                coords = pkt["coords"]
                edges = pkt["edges"]
                y = np.asarray(pkt["y"])
            k = int(len(np.unique(y)))
            idx15 = (
                NearestNeighbors(n_neighbors=16)
                .fit(coords)
                .kneighbors(coords, return_distance=False)[:, 1:]
            )
            sraw = sparse.load_npz(CACHE_ROOT / ds / "s.npz").toarray()
            bnd = np.zeros(len(y), dtype=bool)
            ie, je = edges.T
            diff = y[ie] != y[je]
            bnd[ie[diff]] = True
            bnd[je[diff]] = True

            elens = np.linalg.norm(coords[ie] - coords[je], axis=1)
            rscale = float(np.median(elens[elens > 0]))
            rng = np.random.default_rng(100)
            n = len(y)
            ii = rng.integers(0, n, size=50000)
            jj = rng.integers(0, n, size=50000)
            ok = (
                (ii != jj)
                & (sraw[ii, jj] == 0)
                & (np.linalg.norm(coords[ii] - coords[jj], axis=1) > 3.0 * rscale)
            )
            rand_purity = float(np.mean(y[ii[ok]] == y[jj[ok]]))
            ds_info[ds] = {
                "coords": coords,
                "edges": edges,
                "y": y,
                "k": k,
                "idx15": idx15,
                "bnd": bnd,
                "rand_purity": rand_purity,
            }

        # --- TABLE 1: 10-SEED MAIN BENCHMARK ---
        t1_groups = ["semst_author", "slicest_author", "slicest_qwen35"]
        t1 = {
            g: {ds: {"ari": [], "nmi": [], "bf1": [], "srec": []} for ds in DATASETS}
            for g in t1_groups
        }
        t1_ref = {
            g: {ds: {"ari": [], "nmi": [], "bf1": [], "srec": []} for ds in DATASETS}
            for g in ["slicest_author", "slicest_qwen35"]
        }

        for ds in DATASETS:
            info = ds_info[ds]
            for g in t1_groups:
                for s in range(100, 110):
                    rdir = run_dir_for(g, ds, s)
                    res = json.loads((rdir / "result.json").read_text())
                    b = res["best"]
                    t1[g][ds]["ari"].append(b["ari"])
                    t1[g][ds]["nmi"].append(b["nmi"])
                    t1[g][ds]["bf1"].append(b["boundary_f1"])
                    t1[g][ds]["srec"].append(b["small_recall"])
                    if g in t1_ref:
                        with np.load(rdir / "best.npz", allow_pickle=False) as arr:
                            pred = np.asarray(arr["prediction"], dtype=int)
                        m_ref = evaluate_partition(
                            info["y"],
                            refine_vec(pred, info["idx15"], info["k"]),
                            info["edges"],
                            info["k"],
                        )
                        t1_ref[g][ds]["ari"].append(m_ref["ari"])
                        t1_ref[g][ds]["nmi"].append(m_ref["nmi"])
                        t1_ref[g][ds]["bf1"].append(m_ref["boundary_f1"])
                        t1_ref[g][ds]["srec"].append(m_ref["small_recall"])

        print("=== TABLE 1: 10-Seed (100-109) Main ARI Comparison (Mean±Std / Best) ===")
        cols = [
            "SemST Paper",
            "SemST_author (10s)",
            "SliceST_author (10s)",
            "SliceST_author+Ref15",
            "SliceST_Qwen3.5 (10s)",
            "SliceST_Qwen3.5+Ref15",
        ]
        print("| Dataset | " + " | ".join(cols) + " |")
        print("|---|" + "|".join(["---:"] * len(cols)) + "|")
        for ds in DATASETS:
            p = f"{SEMST_PAPER[ds]:.4f}" if SEMST_PAPER[ds] is not None else "—"
            pairs = [
                t1["semst_author"][ds]["ari"],
                t1["slicest_author"][ds]["ari"],
                t1_ref["slicest_author"][ds]["ari"],
                t1["slicest_qwen35"][ds]["ari"],
                t1_ref["slicest_qwen35"][ds]["ari"],
            ]
            cells = [
                f"{np.mean(v):.4f}±{np.std(v):.3f} ({np.max(v):.4f})" for v in pairs
            ]
            print(f"| {ds} | {p} | " + " | ".join(cells) + " |")

        def grp_stats(group_ds, metric="ari"):
            p8_s = (
                np.mean([SEMST_PAPER[d] for d in group_ds if SEMST_PAPER[d] is not None])
                if all(SEMST_PAPER[d] is not None for d in group_ds)
                else None
            )
            vals = []
            for g, src in [
                ("semst_author", t1),
                ("slicest_author", t1),
                ("slicest_author+Ref15", t1_ref),
                ("slicest_qwen35", t1),
                ("slicest_qwen35+Ref15", t1_ref),
            ]:
                gg = g.replace("+Ref15", "")
                mean_v = np.mean([np.mean(src[gg][d][metric]) for d in group_ds])
                best_v = np.mean([np.max(src[gg][d][metric]) for d in group_ds])
                vals.append((g, mean_v, best_v))
            return p8_s, vals

        print("\n=== TABLE 1B: Aggregate Metrics (10 Seeds) ===")
        print("| Group / Metric | SemST Paper | SemST_author | SliceST_author | SliceST_author+Ref15 | SliceST_Qwen3.5 | SliceST_Qwen3.5+Ref15 |")
        print("|---|---:|---:|---:|---:|---:|---:|")
        for label, gds in [
            ("Paper-8 ARI Mean", PAPER8),
            ("Paper-8 ARI Best", PAPER8),
            ("All-9 ARI Mean", DATASETS),
            ("All-9 ARI Best", DATASETS),
            ("All-9 NMI Mean", DATASETS),
            ("All-9 BF1 Mean", DATASETS),
            ("All-9 SmallRec Mean", DATASETS),
        ]:
            met = (
                "ari"
                if "ARI" in label
                else ("nmi" if "NMI" in label else ("bf1" if "BF1" in label else "srec"))
            )
            is_best = "Best" in label
            p8_s, vals = grp_stats(gds, met)
            p_cell = f"{p8_s:.4f}" if (p8_s is not None and not is_best and met == "ari") else "—"
            cells = [f"{(b if is_best else m):.4f}" for (_, m, b) in vals]
            print(f"| {label} | {p_cell} | " + " | ".join(cells) + " |")

        print("\n=== Paired Wilcoxon Signed-Rank Tests (10 Seeds) ===")
        pairs_test = [
            ("SliceST_Qwen3.5 vs SemST_author", t1["slicest_qwen35"], t1["semst_author"]),
            ("SliceST_Qwen3.5+Ref15 vs SemST_author", t1_ref["slicest_qwen35"], t1["semst_author"]),
            ("SliceST_author vs SemST_author", t1["slicest_author"], t1["semst_author"]),
            ("SliceST_author+Ref15 vs SemST_author", t1_ref["slicest_author"], t1["semst_author"]),
            ("SliceST_Qwen3.5+Ref15 vs SliceST_author+Ref15", t1_ref["slicest_qwen35"], t1_ref["slicest_author"]),
            ("SliceST_Qwen3.5+Ref15 vs SliceST_Qwen3.5", t1_ref["slicest_qwen35"], t1["slicest_qwen35"]),
        ]
        for name, a_src, b_src in pairs_test:
            for met in ["ari", "nmi", "bf1", "srec"]:
                va_90 = np.concatenate([a_src[d][met] for d in DATASETS])
                vb_90 = np.concatenate([b_src[d][met] for d in DATASETS])
                diff_90 = float((va_90 - vb_90).mean())
                _, p90 = wilcoxon(va_90, vb_90)
                va_9 = np.array([np.mean(a_src[d][met]) for d in DATASETS])
                vb_9 = np.array([np.mean(b_src[d][met]) for d in DATASETS])
                _, p9 = wilcoxon(va_9, vb_9)
                print(f"{name:45s} | {met:4s} | delta={diff_90:+.4f} | p_90={p90:.3e} | p_9ds={p9:.4f}")

        # --- TABLE 2: STRICT PAIRED 5-SEED (100-104) ABLATION ---
        abl_specs = [
            ("SemST_Baseline (Qwen3.5)", "abl_semst_qwen35", False),
            ("+Spectral_only", "abl_spectral_only", False),
            ("+Debias_only", "abl_debias_only", False),
            ("SliceST_Full", "slicest_qwen35", False),
            ("SliceST_Full+Ref15", "slicest_qwen35", True),
            ("w/o_LLM", "abl_no_llm", False),
            ("Random_Mask_Control", "abl_random_mask", False),
        ]
        t2 = {
            label: {ds: {"ari": [], "nmi": [], "bf1": [], "srec": []} for ds in DATASETS}
            for label, _, _ in abl_specs
        }
        for ds in DATASETS:
            info = ds_info[ds]
            for label, grp, use_ref in abl_specs:
                for s in range(100, 105):
                    rdir = run_dir_for(grp, ds, s)
                    if not use_ref:
                        b = json.loads((rdir / "result.json").read_text())["best"]
                        t2[label][ds]["ari"].append(b["ari"])
                        t2[label][ds]["nmi"].append(b["nmi"])
                        t2[label][ds]["bf1"].append(b["boundary_f1"])
                        t2[label][ds]["srec"].append(b["small_recall"])
                    else:
                        with np.load(rdir / "best.npz", allow_pickle=False) as arr:
                            pred = np.asarray(arr["prediction"], dtype=int)
                        m_ref = evaluate_partition(
                            info["y"],
                            refine_vec(pred, info["idx15"], info["k"]),
                            info["edges"],
                            info["k"],
                        )
                        t2[label][ds]["ari"].append(m_ref["ari"])
                        t2[label][ds]["nmi"].append(m_ref["nmi"])
                        t2[label][ds]["bf1"].append(m_ref["boundary_f1"])
                        t2[label][ds]["srec"].append(m_ref["small_recall"])

        print("\n=== TABLE 2: Strict Paired 5-Seed (100-104) Ablation on z20_50_ctx_s4 ===")
        print("| Variant | Paper-8 Mean | All-9 Mean | All-9 Best | NMI | BF1 | SmallRec |")
        print("|---|---:|---:|---:|---:|---:|---:|")
        for label, _, _ in abl_specs:
            p8m = np.mean([np.mean(t2[label][d]["ari"]) for d in PAPER8])
            a9m = np.mean([np.mean(t2[label][d]["ari"]) for d in DATASETS])
            a9b = np.mean([np.max(t2[label][d]["ari"]) for d in DATASETS])
            nmi = np.mean([np.mean(t2[label][d]["nmi"]) for d in DATASETS])
            bf1 = np.mean([np.mean(t2[label][d]["bf1"]) for d in DATASETS])
            sr = np.mean([np.mean(t2[label][d]["srec"]) for d in DATASETS])
            print(f"| {label} | {p8m:.4f} | {a9m:.4f} | {a9b:.4f} | {nmi:.4f} | {bf1:.4f} | {sr:.4f} |")

        print("\n=== TABLE 2B: Per-Dataset 5-Seed Ablation Mean ARI ===")
        alabels = [x[0] for x in abl_specs]
        print("| Dataset | " + " | ".join(alabels) + " |")
        print("|---|" + "|".join(["---:"] * len(alabels)) + "|")
        for ds in DATASETS:
            cells = [f"{np.mean(t2[lb][ds]['ari']):.4f}" for lb in alabels]
            print(f"| {ds} | " + " | ".join(cells) + " |")

        # --- TABLE 3: INTERPRETABILITY AUDIT ---
        print("\n=== TABLE 3: Spectral Gate & Consensus Debiaser Interpretability Audit (SliceST_Qwen3.5, 10 seeds) ===")
        print("| Dataset | Bnd g0 (Low) | Bnd g1 (Band) | Bnd g2 (High) | Int g0 (Low) | Int g1 (Band) | Int g2 (High) | Delta g2 (Bnd-Int) | Consensus Masked | Consensus Purity | Random Distant Purity |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        agg = {"bg0": [], "bg1": [], "bg2": [], "ig0": [], "ig1": [], "ig2": [], "cp": [], "rp": []}
        for ds in DATASETS:
            info = ds_info[ds]
            bnd = info["bnd"]
            bg, ig = [], []
            mc, cp = [], []
            for s in range(100, 110):
                rdir = run_dir_for("slicest_qwen35", ds, s)
                res = json.loads((rdir / "result.json").read_text())
                mc.append(res["debias_stats"]["masked_count"])
                cp.append(res["debias_purity_audit"]["candidate_same_domain"])
                with np.load(rdir / "best.npz", allow_pickle=False) as arr:
                    gate = arr["spectral_gate"]
                bg.append(gate[bnd].mean(axis=0))
                ig.append(gate[~bnd].mean(axis=0))
            bg_m = np.mean(bg, axis=0)
            ig_m = np.mean(ig, axis=0)
            cp_m = float(np.mean(cp))
            rp_m = info["rand_purity"]
            agg["bg0"].append(bg_m[0])
            agg["bg1"].append(bg_m[1])
            agg["bg2"].append(bg_m[2])
            agg["ig0"].append(ig_m[0])
            agg["ig1"].append(ig_m[1])
            agg["ig2"].append(ig_m[2])
            agg["cp"].append(cp_m)
            agg["rp"].append(rp_m)
            print(
                f"| {ds} | {bg_m[0]:.4f} | {bg_m[1]:.4f} | {bg_m[2]:.4f} | "
                f"{ig_m[0]:.4f} | {ig_m[1]:.4f} | {ig_m[2]:.4f} | {bg_m[2]-ig_m[2]:+.4f} | "
                f"{np.mean(mc):.0f} | {cp_m:.3f} | {rp_m:.3f} |"
            )
        print(
            f"| **All-9 Mean** | {np.mean(agg['bg0']):.4f} | {np.mean(agg['bg1']):.4f} | {np.mean(agg['bg2']):.4f} | "
            f"{np.mean(agg['ig0']):.4f} | {np.mean(agg['ig1']):.4f} | {np.mean(agg['ig2']):.4f} | "
            f"{np.mean(agg['bg2'])-np.mean(agg['ig2']):+.4f} | — | {np.mean(agg['cp']):.3f} | {np.mean(agg['rp']):.3f} |"
        )


if __name__ == "__main__":
    main()
