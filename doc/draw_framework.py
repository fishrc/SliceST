"""Programmatic publication-grade vector diagram for the SliceST architecture."""

from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle


OUT_DIR = Path(__file__).resolve().parent

# Soft academic pastel palette matching SemST visual style
C_BORDER = "#4A5568"
C_MUTED = "#718096"
C_ARROW_MAIN = "#5B84B1"
C_ARROW_SUB = "#64748B"

C_GENE_DARK = "#6F94B8"
C_GENE_LIGHT = "#DCE8F4"

C_SPA_DARK = "#D98A8E"
C_SPA_LIGHT = "#FAE6E7"
C_SPA_ACCENT = "#C0392B"

C_LLM_DARK = "#9C8EC4"
C_LLM_LIGHT = "#ECE7F6"

C_MINT_DARK = "#82B89A"
C_MINT_LIGHT = "#E2F2E9"

C_GOLD_DARK = "#DFBE68"
C_GOLD_LIGHT = "#FCF5DC"

C_GRAY_BG = "#F7F8FA"
C_GRAY_BOX = "#EDF0F5"


def rbox(ax, x, y, w, h, fc="white", ec=C_BORDER, lw=1.1, ls="-", r=0.8, zorder=2):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def arrow(ax, p1, p2, color=C_ARROW_MAIN, lw=2.2, style="-|>", ls="-", rad=0.0, ms=13, zorder=4):
    arr = FancyArrowPatch(
        p1,
        p2,
        arrowstyle=style,
        mutation_scale=ms,
        linewidth=lw,
        linestyle=ls,
        color=color,
        connectionstyle=f"arc3,rad={rad}",
        zorder=zorder,
    )
    ax.add_patch(arr)
    return arr


def draw_matrix(ax, x, y, w, h, nrows, ncols, hi_cells, hi_color, edge=C_BORDER, split_x=None):
    cw = w / ncols
    ch = h / nrows
    for r in range(nrows):
        for c in range(ncols):
            fc = hi_color if (r, c) in hi_cells else "#FFFFFF"
            rect = Rectangle(
                (x + c * cw, y + (nrows - 1 - r) * ch),
                cw,
                ch,
                facecolor=fc,
                edgecolor="#94A3B8",
                linewidth=0.65,
                zorder=3,
            )
            ax.add_patch(rect)
    outer = Rectangle((x, y), w, h, fill=False, edgecolor=edge, linewidth=1.0, zorder=4)
    ax.add_patch(outer)
    if split_x is not None:
        ax.plot([split_x, split_x], [y - 0.3, y + h + 0.3], color="#C0392B", ls="--", lw=1.2, zorder=5)


def draw_vector_stack(ax, x, y, w, h, n_blocks, shades, edge=C_BORDER):
    bh = h / n_blocks
    for i in range(n_blocks):
        fc = shades[i % len(shades)]
        rect = Rectangle(
            (x, y + (n_blocks - 1 - i) * bh),
            w,
            bh,
            facecolor=fc,
            edgecolor=edge,
            linewidth=0.8,
            zorder=3,
        )
        ax.add_patch(rect)


def draw_mini_graph(ax, cx, cy, r_scale, node_color, with_bars=False):
    pts = [
        (-2.2, 1.3),
        (-0.3, 2.0),
        (1.8, 1.4),
        (-2.0, -1.2),
        (0.0, -0.2),
        (2.1, -1.1),
        (0.2, -2.1),
    ]
    edges = [(0, 1), (1, 2), (0, 3), (0, 4), (1, 4), (2, 4), (2, 5), (3, 4), (3, 6), (4, 5), (4, 6), (5, 6)]
    coords = [(cx + px * r_scale, cy + py * r_scale) for px, py in pts]
    for i, j in edges:
        ax.plot(
            [coords[i][0], coords[j][0]],
            [coords[i][1], coords[j][1]],
            color="#64748B",
            lw=0.9,
            zorder=3,
        )
    for k, (nx, ny) in enumerate(coords):
        circ = Circle((nx, ny), 0.58 * r_scale, facecolor=node_color, edgecolor=C_BORDER, lw=0.85, zorder=4)
        ax.add_patch(circ)
        if with_bars:
            bx = nx + 0.55 * r_scale
            by = ny - 0.35 * r_scale
            for b in range(3):
                bfc = node_color if (k + b) % 2 == 0 else "#FFFFFF"
                ax.add_patch(
                    Rectangle(
                        (bx, by + b * 0.25 * r_scale),
                        0.45 * r_scale,
                        0.25 * r_scale,
                        facecolor=bfc,
                        edgecolor=C_BORDER,
                        lw=0.45,
                        zorder=5,
                    )
                )


def draw_mlp(ax, x, y, w, h):
    rbox(ax, x, y, w, h, fc="#FFFFFF", ec=C_BORDER, lw=1.0, r=0.8)
    layers = [4, 5, 4]
    xs = np.linspace(x + 2.0, x + w - 2.0, len(layers))
    coords = []
    for lx, n in zip(xs, layers):
        ys = np.linspace(y + 2.6, y + h - 1.8, n)
        coords.append([(lx, ly) for ly in ys])
    for i in range(len(layers) - 1):
        for p1 in coords[i]:
            for p2 in coords[i + 1]:
                ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color="#94A3B8", lw=0.55, zorder=3)
    for layer in coords:
        for nx, ny in layer:
            ax.add_patch(Circle((nx, ny), 0.42, facecolor=C_LLM_LIGHT, edgecolor=C_BORDER, lw=0.8, zorder=4))
    ax.text(x + w / 2, y + 0.85, "MLP", ha="center", va="center", fontsize=10, fontweight="bold", color="#1E293B")


def main():
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, ax = plt.subplots(figsize=(18.5, 9.6), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 56)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # =========================================================================
    # 1. LEFT INPUT PANEL
    # =========================================================================
    rbox(ax, 1.0, 2.0, 19.2, 52.0, fc="#FFFFFF", ec=C_BORDER, lw=1.2, r=1.4, zorder=1)

    # 1a. Highly expressed genes
    rbox(ax, 1.9, 39.2, 17.4, 13.6, fc=C_GRAY_BOX, ec=C_BORDER, lw=1.0, r=1.0, zorder=2)
    gene_lines = [
        "Spot 1: Hsp90ab1, Lrba, Igf2...",
        "Spot 2: mt-Nd1, Rpl37a, Tubb5...",
        "Spot 3: Hbb-y, Rack1, Rps18...",
        "Spot 4: Peg3, Ptma, Rpl18a...",
        "...",
        "Spot N: Mest, Tmsb4x, Sem1...",
    ]
    for idx, line in enumerate(gene_lines):
        ax.text(
            2.6,
            51.2 - idx * 2.0,
            line,
            fontsize=8.2,
            ha="left",
            va="center",
            color="#1E293B",
            zorder=3,
        )
    ax.text(10.6, 37.6, "Highly expressed genes", ha="center", va="center", fontsize=10, fontweight="bold", color="#1E293B")

    # 1b. Gene view
    rbox(ax, 1.9, 20.4, 17.4, 15.2, fc="#FFFFFF", ec="#CBD5E1", lw=0.9, r=0.9, zorder=2)
    # Stylized expression icon on left
    rbox(ax, 2.4, 24.5, 5.4, 9.6, fc=C_GENE_LIGHT, ec=C_GENE_DARK, lw=0.9, r=0.6, zorder=3)
    for k in range(5):
        bar_w = [3.6, 2.2, 4.1, 1.8, 3.3][k]
        ax.add_patch(Rectangle((2.9, 32.3 - k * 1.6), bar_w, 0.9, fc=C_GENE_DARK, ec=C_BORDER, lw=0.5, zorder=4))
    ax.text(5.1, 25.5, "Count Matrix", ha="center", va="center", fontsize=7.5, color="#334155", zorder=4)

    draw_matrix(
        ax,
        8.6,
        24.6,
        10.0,
        9.4,
        nrows=5,
        ncols=5,
        hi_cells={(0, 2), (0, 4), (1, 1), (2, 0), (2, 3), (3, 4), (4, 1), (4, 2)},
        hi_color=C_GENE_DARK,
    )
    for idx, lbl in enumerate(["Spot 1", "Spot 2", "Spot 3", "...", "Spot N"]):
        ax.text(
            13.6,
            33.1 - idx * 1.88,
            lbl,
            ha="center",
            va="center",
            fontsize=7.2,
            color="#1E293B",
            bbox=dict(facecolor="#FFFFFF", alpha=0.78, edgecolor="none", pad=0.6),
            zorder=5,
        )
    ax.text(10.6, 22.1, "Gene view (X)", ha="center", va="center", fontsize=10, fontweight="bold", color="#1E293B")

    # 1c. Spatial view
    rbox(ax, 1.9, 3.0, 17.4, 15.6, fc="#FFFFFF", ec="#CBD5E1", lw=0.9, r=0.9, zorder=2)
    # Tissue slice silhouette
    slice_pts = np.array([[2.6, 9.5], [3.2, 13.8], [5.4, 16.0], [7.5, 14.5], [7.9, 10.2], [6.6, 7.2], [4.0, 7.2]])
    ax.add_patch(Polygon(slice_pts, closed=True, facecolor="#E2E8F0", edgecolor=C_BORDER, lw=1.0, zorder=3))
    inner_pts = np.array([[3.4, 10.0], [3.9, 13.0], [5.4, 14.4], [6.8, 13.2], [7.0, 10.5], [5.8, 8.6], [4.3, 8.6]])
    ax.add_patch(Polygon(inner_pts, closed=True, facecolor=C_SPA_LIGHT, edgecolor=C_SPA_DARK, lw=0.8, zorder=4))
    core_pts = np.array([[4.3, 10.5], [4.8, 12.4], [6.0, 12.3], [6.1, 10.3]])
    ax.add_patch(Polygon(core_pts, closed=True, facecolor=C_GENE_LIGHT, edgecolor=C_GENE_DARK, lw=0.7, zorder=5))

    coord_lines = [
        "Spot 1: (x1, y1)",
        "Spot 2: (x2, y2)",
        "Spot 3: (x3, y3)",
        "...",
        "Spot N: (xn, yn)",
    ]
    for idx, line in enumerate(coord_lines):
        ax.text(9.0, 15.5 - idx * 1.9, line, fontsize=8.0, ha="left", va="center", color="#1E293B", zorder=4)
    ax.text(10.6, 4.7, "Spatial view (Coords)", ha="center", va="center", fontsize=10, fontweight="bold", color="#1E293B")

    # =========================================================================
    # 2. TOP DASHED CONTAINER — LLM SEMANTIC BRANCH
    # =========================================================================
    rbox(ax, 21.8, 36.8, 77.0, 17.2, fc=C_GRAY_BG, ec=C_MUTED, lw=1.1, ls="--", r=1.4, zorder=1)
    ax.text(97.8, 52.8, "Frozen LLM Semantic Branch", ha="right", va="top", fontsize=9.5, fontweight="bold", color=C_LLM_DARK)

    # Prompts
    rbox(ax, 23.2, 39.8, 14.5, 12.2, fc="#FFFFFF", ec=C_SPA_DARK, lw=1.0, r=0.8, zorder=2)
    prompt_txt = (
        "System: Bioinformatics expert.\n"
        "Represent biological state\n"
        "from highly expressed genes\n"
        "for spatial domain clustering.\n\n"
        "User: Highly expressed genes:\n"
        "Hsp90ab1, Lrba, Igf2..."
    )
    ax.text(23.8, 46.0, prompt_txt, fontsize=7.4, ha="left", va="center", color="#1E293B", linespacing=1.25, zorder=3)
    ax.text(30.45, 38.2, "Prompts", ha="center", va="center", fontsize=10, fontweight="bold", color="#1E293B")

    # Frozen LLM cards
    rbox(ax, 40.4, 41.2, 10.6, 10.8, fc="#FFFFFF", ec=C_LLM_DARK, lw=0.95, r=0.7, zorder=2)
    rbox(ax, 41.6, 39.8, 10.6, 10.8, fc="#FFFFFF", ec=C_LLM_DARK, lw=1.1, r=0.7, zorder=3)
    ax.text(46.9, 45.4, "Frozen LLM\n(Qwen3)\n\nMean-Pool\nHidden States", ha="center", va="center", fontsize=8.3, color="#1E293B", zorder=4)
    ax.text(46.9, 38.2, r"$\mathrm{H}_{\mathrm{llm}}$ Extractor", ha="center", va="center", fontsize=10, fontweight="bold", color="#1E293B")

    # H_llm stack
    draw_vector_stack(ax, 55.2, 40.2, 2.3, 11.4, 7, ["#FFFFFF", C_LLM_LIGHT, "#FFFFFF", C_LLM_DARK, "#FFFFFF", C_LLM_LIGHT, C_LLM_DARK])
    ax.text(56.35, 38.2, r"$\mathrm{H}_{\mathrm{llm}}$", ha="center", va="center", fontsize=10.5, fontweight="bold", color="#1E293B")

    # MLP
    draw_mlp(ax, 60.5, 40.0, 12.2, 11.6)

    # Z_mod
    draw_matrix(
        ax,
        76.6,
        40.2,
        13.8,
        10.2,
        nrows=5,
        ncols=6,
        hi_cells={(0, 1), (0, 4), (1, 0), (1, 5), (2, 2), (2, 3), (3, 1), (3, 4), (4, 0), (4, 5)},
        hi_color=C_LLM_DARK,
        split_x=83.5,
    )
    ax.text(80.0, 51.6, r"$\alpha$", ha="center", va="center", fontsize=12, fontweight="bold", color="#1E293B")
    ax.text(87.0, 51.6, r"$\beta$", ha="center", va="center", fontsize=12, fontweight="bold", color="#1E293B")
    ax.text(83.5, 38.2, r"$\mathrm{Z}_{\mathrm{mod}}$", ha="center", va="center", fontsize=10.5, fontweight="bold", color="#1E293B")

    # Arrows in top branch
    arrow(ax, (19.3, 45.9), (23.1, 45.9))
    arrow(ax, (37.8, 45.9), (40.3, 45.9))
    arrow(ax, (52.3, 45.9), (55.1, 45.9))
    arrow(ax, (57.6, 45.9), (60.4, 45.9))
    arrow(ax, (72.8, 45.9), (76.5, 45.9))

    # =========================================================================
    # 3. BOTTOM DASHED CONTAINER — DUAL-GRAPH & SLICEST CORE
    # =========================================================================
    rbox(ax, 21.8, 2.0, 77.0, 33.2, fc=C_GRAY_BG, ec=C_MUTED, lw=1.1, ls="--", r=1.4, zorder=1)

    # 3a. Upper Branch: Gene Graph + GCN_fea + H_fea (y=22.4..33.4)
    rbox(ax, 23.2, 23.8, 9.6, 9.2, fc="#FFFFFF", ec=C_MUTED, lw=1.0, ls="--", r=0.9, zorder=2)
    draw_mini_graph(ax, 28.0, 28.4, 1.45, C_GENE_DARK, with_bars=False)
    ax.text(28.0, 22.1, r"$\mathrm{A}_{\mathrm{fea}}$", ha="center", va="center", fontsize=10.5, fontweight="bold", color="#1E293B")

    ax.add_patch(Circle((42.5, 28.4), 4.6, facecolor="#FFFFFF", edgecolor=C_MUTED, lw=1.0, ls="--", zorder=2))
    draw_mini_graph(ax, 42.2, 28.4, 1.35, C_GENE_DARK, with_bars=True)
    ax.text(42.5, 22.1, r"$\mathrm{GCN}_{\mathrm{fea}}$", ha="center", va="center", fontsize=10.5, fontweight="bold", color="#1E293B")

    draw_vector_stack(ax, 52.8, 23.6, 2.2, 9.4, 6, [C_GENE_LIGHT, C_GENE_DARK, "#FFFFFF", C_GENE_DARK, C_GENE_LIGHT, C_GENE_DARK])
    ax.text(53.9, 22.1, r"$\mathrm{H}_{\mathrm{fea}}$", ha="center", va="center", fontsize=10.5, fontweight="bold", color="#1E293B")

    arrow(ax, (19.3, 28.4), (23.1, 28.4), lw=1.6, ms=10, color=C_ARROW_SUB)
    arrow(ax, (32.9, 28.4), (37.8, 28.4), lw=1.6, ms=10, color=C_ARROW_SUB)
    arrow(ax, (47.2, 28.4), (52.7, 28.4), lw=1.6, ms=10, color=C_ARROW_SUB)

    # 3b. Lower Branch: SliceST Innovation 1 — Adaptive Spectral Spatial Encoder
    rbox(ax, 23.2, 5.2, 9.6, 9.2, fc="#FFFFFF", ec=C_MUTED, lw=1.0, ls="--", r=0.9, zorder=2)
    draw_mini_graph(ax, 28.0, 9.8, 1.45, C_SPA_DARK, with_bars=False)
    ax.text(28.0, 3.5, r"$\mathrm{A}_{\mathrm{spa}}$", ha="center", va="center", fontsize=10.5, fontweight="bold", color="#1E293B")

    # Highlighted Innovation 1 container
    rbox(ax, 34.8, 3.0, 23.8, 16.5, fc="#FFF5F5", ec=C_SPA_ACCENT, lw=1.4, ls="--", r=1.1, zorder=2)
    ax.text(46.7, 18.2, "Adaptive Spectral Spatial Encoder (Module 1)", ha="center", va="center", fontsize=8.8, fontweight="bold", color=C_SPA_ACCENT, zorder=3)

    # Graph Proj
    rbox(ax, 35.6, 6.2, 4.4, 8.6, fc="#FFFFFF", ec=C_SPA_DARK, lw=1.0, r=0.6, zorder=3)
    ax.text(37.8, 10.5, "Graph\nProj\n\n" + r"$X_0$", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#1E293B", zorder=4)

    # 3 Bernstein Bands
    band_specs = [
        (13.2, r"$B_0$ Low", "#DCE8F4", C_GENE_DARK),
        (9.2, r"$B_1$ Band", "#FDE8E8", C_SPA_DARK),
        (5.2, r"$B_2$ High", "#FAD2D2", C_SPA_ACCENT),
    ]
    for by, label, bfc, bec in band_specs:
        rbox(ax, 41.4, by, 6.2, 3.0, fc=bfc, ec=bec, lw=1.0, r=0.5, zorder=3)
        ax.text(44.5, by + 1.5, label, ha="center", va="center", fontsize=8.0, fontweight="bold", color="#1E293B", zorder=4)
        arrow(ax, (40.0, 10.5), (41.3, by + 1.5), color=C_SPA_ACCENT, lw=1.1, ms=8)

    # Node-Adaptive Gate
    rbox(ax, 49.2, 5.4, 8.6, 10.6, fc="#FFFFFF", ec=C_SPA_ACCENT, lw=1.1, r=0.7, zorder=3)
    ax.text(53.5, 13.7, "Node-Adaptive\nGate", ha="center", va="center", fontsize=8.2, fontweight="bold", color="#1E293B", zorder=4)
    # Mini 3-bar weights
    for idx_b, (bx, bh, bcol) in enumerate([(51.2, 2.3, C_GENE_DARK), (53.0, 1.5, C_SPA_DARK), (54.8, 2.7, C_SPA_ACCENT)]):
        ax.add_patch(Rectangle((bx, 8.5), 1.0, bh, fc=bcol, ec=C_BORDER, lw=0.6, zorder=4))
    ax.text(53.5, 6.8, r"$(w_0, w_1, w_2)$" + "\nDC Calib + Mix", ha="center", va="center", fontsize=7.0, color="#334155", zorder=4)

    for by, _, _, _ in band_specs:
        arrow(ax, (47.6, by + 1.5), (49.1, 10.7), color=C_SPA_ACCENT, lw=1.1, ms=8)

    # H_spa stack
    draw_vector_stack(ax, 60.2, 5.2, 2.2, 9.4, 6, [C_SPA_LIGHT, C_SPA_DARK, "#FFFFFF", C_SPA_DARK, C_SPA_LIGHT, C_SPA_DARK])
    ax.text(61.3, 3.5, r"$\mathrm{H}_{\mathrm{spa}}$", ha="center", va="center", fontsize=10.5, fontweight="bold", color="#1E293B")

    arrow(ax, (19.3, 9.8), (23.1, 9.8), lw=1.6, ms=10, color=C_ARROW_SUB)
    arrow(ax, (32.9, 9.8), (35.5, 10.5), lw=1.6, ms=10, color=C_SPA_ACCENT)
    arrow(ax, (57.8, 10.5), (60.1, 9.8), lw=1.6, ms=10, color=C_SPA_ACCENT)

    # 3c. Cross-view Fusion, Z_gcn, FSM, Z_final
    rbox(ax, 64.4, 15.2, 3.2, 16.5, fc=C_GRAY_BOX, ec=C_BORDER, lw=1.0, r=0.7, zorder=2)
    ax.text(66.0, 23.45, "Cross-view Fusion\n(DICR)", rotation=90, ha="center", va="center", fontsize=8.8, fontweight="bold", color="#1E293B", zorder=3)

    arrow(ax, (55.1, 28.3), (64.3, 26.0), lw=1.6, ms=10, color=C_ARROW_SUB)
    arrow(ax, (62.5, 11.2), (64.3, 19.2), lw=1.6, ms=10, color=C_ARROW_SUB, rad=0.12)

    # Z_gcn
    draw_matrix(
        ax,
        69.8,
        18.8,
        7.4,
        9.4,
        nrows=5,
        ncols=4,
        hi_cells={(0, 2), (1, 1), (2, 3), (3, 0), (4, 2)},
        hi_color=C_MINT_DARK,
    )
    ax.text(73.5, 17.0, r"$\mathrm{Z}_{\mathrm{gcn}}$", ha="center", va="center", fontsize=10.5, fontweight="bold", color="#1E293B")
    arrow(ax, (67.7, 23.5), (69.7, 23.5), lw=1.6, ms=10, color=C_ARROW_SUB)

    # FSM (aligned at x=83.5 directly below Z_mod!)
    rbox(ax, 79.6, 20.6, 7.8, 5.8, fc=C_GRAY_BOX, ec=C_BORDER, lw=1.1, r=0.8, zorder=3)
    ax.text(83.5, 24.1, "FSM", ha="center", va="center", fontsize=11, fontweight="bold", color="#1E293B", zorder=4)
    ax.text(83.5, 21.9, r"$(1+\alpha)Z_{\mathrm{gcn}}+\beta$", ha="center", va="center", fontsize=7.6, color="#334155", zorder=4)

    arrow(ax, (77.3, 23.5), (79.5, 23.5), lw=1.6, ms=10, color=C_ARROW_SUB)
    # Downward arrow from Z_mod to FSM
    arrow(ax, (83.5, 37.2), (83.5, 26.6), lw=2.3, ms=13, color=C_ARROW_MAIN)

    # Z_final
    draw_matrix(
        ax,
        90.0,
        18.8,
        7.4,
        9.4,
        nrows=5,
        ncols=4,
        hi_cells={(0, 0), (1, 2), (2, 1), (3, 3), (4, 0)},
        hi_color=C_GOLD_DARK,
    )
    ax.text(93.7, 17.0, r"$\mathrm{Z}_{\mathrm{final}}$", ha="center", va="center", fontsize=10.5, fontweight="bold", color="#1E293B")
    arrow(ax, (87.5, 23.5), (89.9, 23.5), lw=2.2, ms=12, color=C_ARROW_MAIN)

    # 3d. Bottom-Right Objectives: ZINB & Consensus Debiasing (Module 2)
    # ZINB box
    rbox(ax, 66.2, 3.6, 9.6, 8.6, fc="#FFFFFF", ec=C_BORDER, lw=1.0, r=0.9, zorder=2)
    ax.text(71.0, 9.1, "ZINB\nDecoder", ha="center", va="center", fontsize=9.8, fontweight="bold", color="#1E293B", zorder=3)
    ax.text(71.0, 5.2, r"$\mathcal{L}_{\mathrm{ZINB}}$", ha="center", va="center", fontsize=9.2, color="#334155", zorder=3)

    # Consensus Debiasing box (Module 2)
    rbox(ax, 78.2, 2.9, 19.4, 10.1, fc="#F5F3FF", ec="#6D28D9", lw=1.4, ls="--", r=1.0, zorder=2)
    ax.text(87.9, 11.7, "Consensus Debiasing (Module 2)", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#5B21B6", zorder=3)

    # Mini distant-pair illustration inside Module 2
    n1 = (80.6, 7.9)
    n2 = (86.4, 7.9)
    n3 = (83.5, 5.5)
    ax.plot([n1[0], n2[0]], [n1[1], n2[1]], color="#DC2626", ls="--", lw=1.3, zorder=3)
    ax.text(83.5, 7.9, "×", ha="center", va="center", fontsize=14, fontweight="bold", color="#DC2626", zorder=5)
    ax.add_patch(Circle(n1, 0.72, fc=C_GENE_DARK, ec=C_BORDER, lw=0.8, zorder=4))
    ax.add_patch(Circle(n2, 0.72, fc=C_GENE_DARK, ec=C_BORDER, lw=0.8, zorder=4))
    ax.add_patch(Circle(n3, 0.68, fc=C_SPA_DARK, ec=C_BORDER, lw=0.8, zorder=4))

    ax.text(
        92.4,
        7.3,
        "Dual-View\nMutual-kNN\n(Dist > 3-ring)\n\n" + r"$\mathcal{L}_{\mathrm{spa}}^{\mathrm{debias}}$",
        ha="center",
        va="center",
        fontsize=7.6,
        color="#1E293B",
        zorder=4,
    )

    # Arrows from Z_final down to ZINB and Consensus Debiasing (cleanly routed above Module 2)
    arrow(ax, (91.2, 16.0), (75.9, 11.2), lw=1.6, ms=10, color=C_ARROW_SUB, rad=0.14)
    arrow(ax, (93.7, 16.0), (93.7, 13.1), lw=2.0, ms=11, color="#5B21B6")

    # Subtle consensus arrow from Gene/LLM PCA note
    ax.text(63.2, 1.1, "Gene & LLM PCA Consensus (No Labels Used)", ha="center", va="center", fontsize=7.6, style="italic", color="#5B21B6")
    arrow(ax, (74.5, 1.3), (78.2, 4.8), lw=1.0, ms=8, color="#7C3AED", ls="--", rad=-0.1)

    fig.tight_layout(pad=0.3)
    for ext in ("png", "svg", "pdf"):
        out_path = OUT_DIR / f"framework.{ext}"
        fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
        print("Saved:", out_path)
    plt.close(fig)


if __name__ == "__main__":
    main()
