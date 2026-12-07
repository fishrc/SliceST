#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Publication Vector Architecture Diagram for SliceST (v3.0 — Rigorous Revision):
- Apple Native Typography: SF Pro (English & Sans Math) + PingFang SC (Chinese)
- Complete panel numbering (a -> b -> c -> d -> e / A -> B -> C -> D -> E)
- Rigorous mathematical notation & separated training/inference/loss routing
"""

import os
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.font_manager import FontProperties
from matplotlib.patches import (
    FancyBboxPatch, Rectangle, Circle, Polygon, FancyArrowPatch, Arc
)
from matplotlib.path import Path


# ============================================================================
# Explicit Apple Native Typography: SF Pro (English & Math) + PingFang SC (Chinese)
# ============================================================================
_FONT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")
for _fn in os.listdir(_FONT_DIR):
    if _fn.endswith((".ttf", ".otf")):
        fm.fontManager.addfont(os.path.join(_FONT_DIR, _fn))

FP_EN_B = FontProperties(fname=os.path.join(_FONT_DIR, "SFPro-Semibold.ttf"))
FP_EN_R = FontProperties(fname=os.path.join(_FONT_DIR, "SFPro-Regular.ttf"))
FP_EN_I = FontProperties(fname=os.path.join(_FONT_DIR, "SFPro-Italic.ttf"))

FP_ZH_B = FontProperties(fname=os.path.join(_FONT_DIR, "PingFangSC-Semibold.otf"))
FP_ZH_R = FontProperties(fname=os.path.join(_FONT_DIR, "PingFangSC-Medium.otf"))


def get_fp(is_zh=False, bold=False, italic=False):
    if is_zh:
        return FP_ZH_B if bold else FP_ZH_R
    if bold:
        return FP_EN_B
    if italic:
        return FP_EN_I
    return FP_EN_R


# ============================================================================
# Color Palette
# ============================================================================
PAL = {
    "bg": "#FFFFFF",
    "panel_bg": "#FAFBFD",
    "ink": "#182232",
    "muted": "#3B495E",

    # LLM / Semantic stream (Royal Violet)
    "llm_bg": "#F5F1FD",
    "llm_card": "#E7DDFB",
    "llm_stroke": "#6842EF",
    "llm_dark": "#3F2099",
    "llm_cells": ["#DDD2FE", "#B59BF0", "#8965E2", "#EDE6FE", "#C6B2FA", "#9B7BEB"],

    # Gene Feature stream (Steel Blue)
    "fea_bg": "#EDF5FC",
    "fea_card": "#D6E9FA",
    "fea_stroke": "#2B6CB0",
    "fea_dark": "#1A4473",
    "fea_cells": ["#CFE4F9", "#8BBCEB", "#478BCA", "#E5F0FC", "#6BA7E0", "#3273B5"],

    # Spatial / Spectral stream (Coral / Crimson Rose)
    "spa_bg": "#FDF2F1",
    "spa_card": "#FADAD7",
    "spa_stroke": "#C54B43",
    "spa_dark": "#85261F",
    "spa_cells": ["#F9D5D2", "#EF9C95", "#D9665D", "#FCE8E6", "#E5827A", "#C54B43"],

    # Fusion stream (Warm Amber / Gold)
    "fus_bg": "#FFFBF1",
    "fus_card": "#FDECC2",
    "fus_stroke": "#BC7A16",
    "fus_dark": "#734604",

    # Debiasing / Loss stream (Teal / Emerald)
    "deb_bg": "#EEF9F5",
    "deb_card": "#CDEFE3",
    "deb_stroke": "#1E7E66",
    "deb_dark": "#104D3E",

    # Auxiliary loss / ZINB
    "loss_bg": "#F4F6FA",
    "loss_stroke": "#52607A",
}


# ============================================================================
# Vector Drawing Primitives
# ============================================================================
def txt(ax, x, y, s, fs=11.5, bold=False, italic=False, is_zh=False,
        color="#182232", ha="center", va="center", linespacing=1.22, z=6, bbox=None):
    fp = get_fp(is_zh=is_zh, bold=bold, italic=italic)
    return ax.text(
        x, y, s, fontproperties=fp, fontsize=fs, color=color,
        ha=ha, va=va, linespacing=linespacing, zorder=z, bbox=bbox
    )


def rbox(ax, x, y, w, h, fc="#FFFFFF", ec="#94A3B8", lw=1.5, ls="-", pad=0.50, z=2, shadow=False):
    if shadow:
        sp = FancyBboxPatch(
            (x + pad + 0.22, y + pad - 0.25), w - 2 * pad, h - 2 * pad,
            boxstyle=f"round,pad={pad},rounding_size={min(1.05, pad*1.8)}",
            facecolor="#CBD5E1", edgecolor="none", alpha=0.35, zorder=z - 1
        )
        ax.add_patch(sp)
    patch = FancyBboxPatch(
        (x + pad, y + pad), w - 2 * pad, h - 2 * pad,
        boxstyle=f"round,pad={pad},rounding_size={min(1.05, pad*1.8)}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z
    )
    ax.add_patch(patch)
    return patch


def draw_star(ax, cx, cy, r_out=0.80, fc="#D97706", ec="#78350F", lw=0.75, z=8):
    """Draw a high-contrast solid 5-pointed star ★."""
    pts = []
    r_in = r_out * 0.42
    for i in range(10):
        ang = math.pi / 2 + i * math.pi / 5
        r = r_out if i % 2 == 0 else r_in
        pts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
    ax.add_patch(Polygon(pts, closed=True, facecolor=fc, edgecolor=ec, lw=lw, zorder=z))


def draw_snowflake(ax, cx, cy, r=0.76, color="#0284C7", lw=1.15, z=8):
    for k in range(3):
        ang = k * math.pi / 3
        dx, dy = r * math.cos(ang), r * math.sin(ang)
        ax.plot([cx - dx, cx + dx], [cy - dy, cy + dy], color=color, lw=lw, solid_capstyle="round", zorder=z)
    for k in range(6):
        ang = k * math.pi / 3
        bx, by = cx + 0.56 * r * math.cos(ang), cy + 0.56 * r * math.sin(ang)
        for s in (-1, 1):
            b_ang = ang + s * math.pi / 4.5
            ax.plot([bx, bx + 0.34 * r * math.cos(b_ang)],
                    [by, by + 0.34 * r * math.sin(b_ang)],
                    color=color, lw=lw * 0.85, solid_capstyle="round", zorder=z)


def pill(ax, x, y, w, h, label, fc="#EAE2FA", ec="#6842EF", tc="#3F2099",
         fs=12.0, bold=True, is_zh=False, lw=1.35, z=6, star=False, star_fc="#B45309", star_ec="#78350F"):
    pad = min(h * 0.30, 0.48)
    patch = FancyBboxPatch(
        (x + pad, y + pad), w - 2 * pad, h - 2 * pad,
        boxstyle=f"round,pad={pad},rounding_size={h*0.48}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z
    )
    ax.add_patch(patch)
    tx = x + w / 2
    if star:
        draw_star(ax, x + 1.85, y + h / 2, r_out=0.78, fc=star_fc, ec=star_ec, z=z + 2)
        tx = x + w / 2 + 1.05
    txt(ax, tx, y + h / 2 - 0.04, label, fs=fs, bold=bold, is_zh=is_zh, color=tc, z=z + 1)


def arrow(ax, x1, y1, x2, y2, color="#475569", lw=1.8, ls="-", rad=0.0, ms=12.0, style="-|>", z=5):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle=style,
        mutation_scale=ms,
        linewidth=lw,
        linestyle=ls,
        edgecolor=color,
        facecolor=color,
        zorder=z
    )
    ax.add_patch(arr)
    return arr


def ortho_arrow(ax, pts, color="#475569", lw=1.7, ls="-", ms=11.5, z=5):
    pts = np.asarray(pts, dtype=float)
    if len(pts) > 2:
        ax.plot(pts[:-1, 0], pts[:-1, 1], color=color, lw=lw, ls=ls,
                solid_capstyle="round", solid_joinstyle="round", zorder=z)
        arrow(ax, pts[-2, 0], pts[-2, 1], pts[-1, 0], pts[-1, 1],
              color=color, lw=lw, ls=ls, ms=ms, z=z)
    else:
        arrow(ax, pts[0, 0], pts[0, 1], pts[1, 0], pts[1, 1],
              color=color, lw=lw, ls=ls, ms=ms, z=z)


def draw_3d_tensor(ax, x, y, w, h, rows=6, cols=1, colors=None, ec="#1E293B",
                   dx=0.68, dy=0.52, z=6, label_top=None, label_bot=None, fs=11.4, is_zh=False):
    if colors is None:
        colors = ["#CBD5E1", "#94A3B8", "#64748B"]
    cw = w / cols
    rh = h / rows
    rng = np.random.RandomState(int(abs(x * 17 + y * 11)) % 1000)
    for r in range(rows):
        for c in range(cols):
            col = colors[(r + c * 2 + rng.randint(0, len(colors))) % len(colors)][:7]
            ax.add_patch(Rectangle((x + c * cw, y + r * rh), cw, rh,
                                   facecolor=col, edgecolor=ec, linewidth=0.9, zorder=z))
    for c in range(cols):
        x0, y0 = x + c * cw, y + h
        ax.add_patch(Polygon(
            [(x0, y0), (x0 + cw, y0), (x0 + cw + dx, y0 + dy), (x0 + dx, y0 + dy)],
            closed=True, facecolor="#F8FAFC", edgecolor=ec, linewidth=0.9, zorder=z
        ))
    for r in range(rows):
        x0, y0 = x + w, y + r * rh
        col = colors[(r + 1) % len(colors)][:7]
        ax.add_patch(Polygon(
            [(x0, y0), (x0 + dx, y0 + dy), (x0 + dx, y0 + rh + dy), (x0, y0 + rh)],
            closed=True, facecolor=col, edgecolor=ec, linewidth=0.9, alpha=0.82, zorder=z
        ))
    if label_top:
        txt(ax, x + w / 2 + dx * 0.3, y + h + dy + 0.40, label_top,
            fs=fs, bold=True, is_zh=is_zh, color="#182232", va="bottom", z=z + 2)
    if label_bot:
        txt(ax, x + w / 2 + dx * 0.2, y - 0.50, label_bot,
            fs=fs, bold=True, is_zh=is_zh, color="#182232", va="top", z=z + 2)


def draw_graph_icon(ax, cx, cy, r_bound, node_fc="#93C5FD", node_ec="#1D4ED8",
                    edge_c="#64748B", self_loops=False, z=5):
    angles = [0.25, 1.40, 2.50, 3.60, 4.80, 5.65]
    radii = [0.80, 0.82, 0.78, 0.80, 0.76, 0.18]
    pts = []
    for a, rad in zip(angles, radii):
        if rad < 0.3:
            pts.append((cx + 0.06 * r_bound, cy - 0.04 * r_bound))
        else:
            pts.append((cx + rad * r_bound * math.cos(a), cy + rad * r_bound * math.sin(a)))
    for i, j in [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0), (0, 5), (2, 5), (3, 5), (1, 5)]:
        ax.plot([pts[i][0], pts[j][0]], [pts[i][1], pts[j][1]], color=edge_c, lw=1.2, zorder=z)
    nr = r_bound * 0.17
    if self_loops:
        for px, py in pts[:5]:
            dx_out, dy_out = (px - cx) * 0.28, (py - cy) * 0.28
            ax.add_patch(Circle((px + dx_out, py + dy_out), nr * 0.85,
                                facecolor="none", edgecolor=node_ec, lw=0.95, zorder=z))
    for px, py in pts:
        ax.add_patch(Circle((px, py), nr, facecolor=node_fc, edgecolor=node_ec, lw=1.1, zorder=z + 1))


def draw_gcn_circle(ax, cx, cy, r_bound, node_fc="#93C5FD", node_ec="#1D4ED8", z=5):
    ax.add_patch(Circle((cx, cy), r_bound, facecolor="#FFFFFF", edgecolor="#94A3B8", lw=1.05, ls="--", zorder=z - 1))
    angles = [0.4, 1.6, 2.8, 4.1, 5.3]
    pts = [(cx, cy)] + [(cx + r_bound * 0.66 * math.cos(a), cy + r_bound * 0.66 * math.sin(a)) for a in angles]
    for i in range(1, len(pts)):
        ax.plot([pts[0][0], pts[i][0]], [pts[0][1], pts[i][1]], color="#64748B", lw=1.15, zorder=z)
        ax.plot([pts[i][0], pts[(i % 5) + 1][0]], [pts[i][1], pts[(i % 5) + 1][1]], color="#94A3B8", lw=0.9, zorder=z)
    nr = r_bound * 0.14
    for idx, (px, py) in enumerate(pts):
        fc = node_ec if idx == 0 else node_fc
        ax.add_patch(Circle((px, py), nr, facecolor=fc, edgecolor=node_ec, lw=1.0, zorder=z + 1))


def draw_brain_slice(ax, cx, cy, w, h, mode="histology", z=5):
    t = np.linspace(0, 2 * np.pi, 80)
    rx = w * 0.45 * (1.0 + 0.08 * np.cos(2 * t) - 0.06 * np.sin(3 * t))
    ry = h * 0.45 * (1.0 - 0.10 * np.sin(t) + 0.06 * np.cos(3 * t))
    outline = np.column_stack([cx + rx * np.cos(t), cy + ry * np.sin(t)])

    if mode == "histology":
        ax.add_patch(Polygon(outline, closed=True, facecolor="#EBD8DC", edgecolor="#7F555F", lw=1.3, zorder=z))
        s_x = np.linspace(cx - w * 0.33, cx + w * 0.33, 40)
        for off, col in [(-0.22, "#D8B4BE"), (-0.06, "#C99AA8"), (0.10, "#B87E90"), (0.24, "#DFC5CC")]:
            s_y = cy + h * off + h * 0.07 * np.sin((s_x - cx) / (w * 0.22) * np.pi)
            ax.plot(s_x, s_y, color=col, lw=2.2, solid_capstyle="round", zorder=z + 1)
        ax.annotate("", xy=(cx + w * 0.52, cy - h * 0.50), xytext=(cx - w * 0.48, cy - h * 0.50),
                    arrowprops=dict(arrowstyle="->", lw=1.05, color="#334155"), zorder=z + 2)
        ax.annotate("", xy=(cx - w * 0.48, cy + h * 0.52), xytext=(cx - w * 0.48, cy - h * 0.50),
                    arrowprops=dict(arrowstyle="->", lw=1.05, color="#334155"), zorder=z + 2)
        txt(ax, cx + w * 0.52, cy - h * 0.54, r"$x$", fs=10.0, color="#334155", va="top")
        txt(ax, cx - w * 0.52, cy + h * 0.50, r"$y$", fs=10.0, color="#334155", ha="right")
        return

    layer_colors = ["#E6615A", "#F4A261", "#E9C46A", "#52B788", "#4EA8DE", "#7B61FF", "#9E7B9B"]
    gx = np.linspace(cx - w * 0.42, cx + w * 0.42, 16)
    gy = np.linspace(cy - h * 0.42, cy + h * 0.42, 16)
    rng = np.random.RandomState(19)
    path_out = Path(outline)
    for ix, px in enumerate(gx):
        for iy, py in enumerate(gy):
            px_s = px + (0.5 * (gx[1] - gx[0]) if iy % 2 else 0.0)
            if not path_out.contains_point((px_s, py)):
                continue
            curve_val = (py - cy) / (h * 0.44) + 0.18 * math.sin((px_s - cx) / (w * 0.28) * math.pi)
            lid = int(np.clip((curve_val + 0.85) / 1.7 * len(layer_colors), 0, len(layer_colors) - 1))
            if mode == "noisy" and rng.rand() < 0.17:
                lid = rng.randint(0, len(layer_colors))
            ax.add_patch(Circle((px_s, py), min(w, h) * 0.031, facecolor=layer_colors[lid], edgecolor="none", zorder=z + 1))
    ax.add_patch(Polygon(outline, closed=True, facecolor="none", edgecolor="#475569", lw=1.1, zorder=z + 2))


def draw_dna_mrna_icon(ax, cx, cy, w, h, z=5):
    arc_x = np.linspace(cx - w * 0.45, cx + w * 0.45, 45)
    arc_y = cy - h * 0.30 + h * 0.14 * ((arc_x - cx) / (w * 0.45)) ** 2
    ax.plot(arc_x, arc_y, color="#475569", lw=1.8, zorder=z)
    sy = np.linspace(cy - h * 0.22, cy + h * 0.42, 55)
    phase = (sy - cy) / (h * 0.16) * np.pi
    sx1 = cx - w * 0.12 + w * 0.13 * np.sin(phase)
    sx2 = cx - w * 0.12 - w * 0.13 * np.sin(phase)
    ax.plot(sx1, sy, color="#2563EB", lw=1.7, zorder=z + 1)
    ax.plot(sx2, sy, color="#60A5FA", lw=1.7, zorder=z + 1)
    for k in range(4, 52, 7):
        ax.plot([sx1[k], sx2[k]], [sy[k], sy[k]], color="#93C5FD", lw=1.1, zorder=z)
    sy2 = np.linspace(cy - h * 0.16, cy + h * 0.32, 40)
    sx3 = cx + w * 0.25 + w * 0.09 * np.cos((sy2 - cy) / (h * 0.13) * np.pi)
    ax.plot(sx3, sy2, color="#0284C7", lw=1.6, zorder=z + 1)


def draw_bernstein_mini(ax, x, y, w, h, kind="low", color="#C54B43", z=6):
    ax.add_patch(Rectangle((x, y), w, h, facecolor="#FFFFFF", edgecolor="#CBD5E1", lw=0.9, zorder=z))
    lam = np.linspace(0, 1, 40)
    if kind == "low":
        val = (1 - lam) ** 2
    elif kind == "band":
        val = 2 * lam * (1 - lam) * 1.65
    else:
        val = lam ** 2
    px = x + 0.10 * w + lam * 0.80 * w
    py = y + 0.14 * h + val * 0.72 * h
    ax.fill_between(px, y + 0.14 * h, py, color=color, alpha=0.25, zorder=z + 1)
    ax.plot(px, py, color=color, lw=1.75, zorder=z + 2)


# ============================================================================
# Main Architecture Builder (v3.0)
# ============================================================================
def build_slicest_figure(lang="en", out_prefix="SliceST_Architecture_EN"):
    is_zh = (lang == "zh")
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["mathtext.fontset"] = "custom"
    plt.rcParams["mathtext.rm"] = "SFProReg"
    plt.rcParams["mathtext.bf"] = "SFProSemi"
    plt.rcParams["mathtext.it"] = "SFProItal"
    plt.rcParams["mathtext.sf"] = "SFProReg"
    plt.rcParams["mathtext.fallback"] = "stixsans"

    W, H = 166.0, 106.0
    fig, ax = plt.subplots(figsize=(16.6, 10.6), dpi=350)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.axis("off")

    # ========================================================================
    # PANEL A (LEFT COLUMN): MULTI-VIEW INPUTS (X: 1.2..28.6, Y: 1.2..104.8)
    # ========================================================================
    rbox(ax, 1.2, 1.2, 27.4, 103.6, fc="#FAFBFD", ec="#94A3B8", lw=1.7, pad=0.6, z=1, shadow=True)
    pill(ax, 2.5, 100.2, 24.8, 3.6,
         "A. 多模态切片输入" if is_zh else "a   Multi-View Inputs",
         fc="#E2E8F0", ec="#475569", tc="#182232", fs=12.8, bold=True, is_zh=is_zh)

    # --- A1: Highly Expressed Genes (Y: 69.2..98.8) ---
    rbox(ax, 2.4, 69.2, 25.0, 29.4, fc=PAL["llm_bg"], ec=PAL["llm_stroke"], lw=1.4, pad=0.5, z=2)
    rbox(ax, 3.3, 74.6, 23.2, 22.8, fc="#FFFFFF", ec="#C4B5FD", lw=1.1, pad=0.35, z=3)
    gene_rows = [
        ("Spot 1:", "Hsp90ab1, Igf2..."),
        ("Spot 2:", "mt-Nd1, Tubb5..."),
        ("Spot 3:", "Mbp, Snap25..."),
        (r"$\vdots$", r"$\vdots$"),
        ("Spot N:", "Pcp4, Rorb..."),
    ]
    for idx, (sp, gs) in enumerate(gene_rows):
        yy = 94.4 - idx * 4.35
        if idx == 3:
            txt(ax, 14.9, yy, r"$\vdots$", fs=12.0, bold=True, color=PAL["llm_dark"], z=4)
        else:
            txt(ax, 4.0, yy, sp, fs=10.0, bold=True, color=PAL["llm_dark"], ha="left", z=4)
            txt(ax, 11.3, yy, gs, fs=9.8, bold=False, color="#1E293B", ha="left", z=4)
    txt(ax, 14.9, 71.8,
        "高表达基因文本" if is_zh else "Highly Expressed Genes",
        fs=11.8 if is_zh else 11.0, bold=True, is_zh=is_zh, color=PAL["llm_dark"], z=4)

    # --- A2: Gene Expression Matrix X (Y: 36.2..67.4) — Subscript S_1..S_N [Rev #2] ---
    rbox(ax, 2.4, 36.2, 25.0, 31.2, fc=PAL["fea_bg"], ec=PAL["fea_stroke"], lw=1.4, pad=0.5, z=2)
    draw_dna_mrna_icon(ax, 7.1, 54.0, 7.4, 18.0, z=4)
    rbox(ax, 11.4, 42.4, 15.1, 23.4, fc="#FFFFFF", ec="#93C5FD", lw=1.1, pad=0.35, z=3)
    cell_pal = ["#CFE4F9", "#60A5FA", "#2563EB", "#F1F5F9", "#93C5FD"]
    for r_i, (st, ry) in enumerate(zip([r"$S_1$:", r"$S_2$:", r"$S_3$:", r"$S_N$:"], [62.4, 57.2, 52.0, 45.4])):
        txt(ax, 12.0, ry, st, fs=10.2, bold=True, color=PAL["fea_dark"], ha="left", z=4)
        for c_i in range(4):
            cc = cell_pal[(r_i * 2 + c_i) % len(cell_pal)]
            ax.add_patch(Rectangle((16.5 + c_i * 2.22, ry - 1.45), 2.08, 2.9,
                                   facecolor=cc, edgecolor="#475569", lw=0.7, zorder=4))
    txt(ax, 21.0, 48.8, r"$\vdots$", fs=11.5, bold=True, color="#475569", z=4)
    txt(ax, 14.9, 39.1,
        r"基因表达矩阵 $X$" if is_zh else r"Gene Expression ($X$)",
        fs=11.8 if is_zh else 11.4, bold=True, is_zh=is_zh, color=PAL["fea_dark"], z=4)

    # --- A3: Spatial Coordinates (Y: 2.8..34.4) — Subscript S_1..S_N [Rev #2] ---
    rbox(ax, 2.4, 2.8, 25.0, 31.6, fc=PAL["spa_bg"], ec=PAL["spa_stroke"], lw=1.4, pad=0.5, z=2)
    draw_brain_slice(ax, 8.2, 20.6, 7.5, 15.2, mode="histology", z=4)
    rbox(ax, 13.6, 9.0, 12.9, 23.8, fc="#FFFFFF", ec="#F5B7B1", lw=1.1, pad=0.35, z=3)
    for st, ry in zip([r"$S_1$: $(x_1,y_1)$", r"$S_2$: $(x_2,y_2)$", r"$S_3$: $(x_3,y_3)$", r"$S_N$: $(x_N,y_N)$"],
                      [29.4, 24.2, 19.0, 12.0]):
        txt(ax, 14.15, ry, st, fs=10.0, bold=False, color="#1E293B", ha="left", z=4)
    txt(ax, 20.1, 15.6, r"$\vdots$", fs=11.5, bold=True, color="#475569", z=4)
    txt(ax, 14.9, 5.7,
        r"空间坐标 $(x_i, y_i)$" if is_zh else r"Spatial View $(x_i, y_i)$",
        fs=11.8 if is_zh else 11.4, bold=True, is_zh=is_zh, color=PAL["spa_dark"], z=4)

    # ========================================================================
    # PANEL B (TOP-MIDDLE): SEMANTIC DENOISING & LOW-RANK BOTTLENECK
    # (X: 31.0..98.6, Y: 76.6..104.8) [Rev #1 ZH -88%, Rev #3 Qwen3-4B]
    # ========================================================================
    rbox(ax, 31.0, 76.6, 67.6, 28.2, fc=PAL["llm_bg"], ec=PAL["llm_stroke"], lw=1.6, ls="--", pad=0.55, z=1)
    pill(ax, 32.2, 100.3, 51.0, 3.6,
         "B. 空间邻域语义去噪与低秩瓶颈" if is_zh else "b   Semantic Denoising & Low-Rank Bottleneck",
         fc=PAL["llm_card"], ec=PAL["llm_stroke"], tc=PAL["llm_dark"],
         fs=12.0 if is_zh else 11.1, bold=True, is_zh=is_zh)
    pill(ax, 84.0, 100.3, 13.5, 3.6,
         "参数量 -88%" if is_zh else "-88% Params",
         fc="#DCFCE7", ec="#16A34A", tc="#166534",
         fs=10.2 if is_zh else 10.0, bold=True, is_zh=is_zh)

    arrow(ax, 27.6, 87.8, 32.0, 87.8, color=PAL["llm_stroke"], lw=2.0)

    # B1: Prompt + Qwen3-4B + Frozen Offline [Rev #3]
    rbox(ax, 32.2, 78.4, 20.0, 20.0, fc="#FFFFFF", ec=PAL["llm_stroke"], lw=1.4, pad=0.45, z=3)
    if is_zh:
        txt(ax, 42.2, 94.6, "生信提示词 + Qwen3-4B", fs=9.3, bold=True, is_zh=True, color=PAL["llm_dark"], z=4)
        pill(ax, 34.9, 86.2, 14.6, 4.2, "    离线冻结",
             fc="#E0F2FE", ec="#0284C7", tc="#0369A1", fs=10.4, bold=True, is_zh=True, z=5)
        draw_snowflake(ax, 37.0, 88.3, r=0.76, color="#0284C7", lw=1.15, z=7)
        txt(ax, 42.2, 81.4, "离线基因语义编码", fs=10.0, bold=False, is_zh=True, color="#475569", z=4)
    else:
        txt(ax, 42.2, 95.0, "Bio-Prompt & LLM", fs=10.6, bold=True, is_zh=False, color=PAL["llm_dark"], z=4)
        txt(ax, 42.2, 91.1, "Qwen3-4B", fs=10.3, bold=True, is_zh=False, color="#334155", z=4)
        pill(ax, 33.6, 84.4, 17.2, 4.1, "    Frozen Offline",
             fc="#E0F2FE", ec="#0284C7", tc="#0369A1", fs=9.6, bold=True, is_zh=False, z=5)
        draw_snowflake(ax, 35.5, 86.45, r=0.72, color="#0284C7", lw=1.1, z=7)
        txt(ax, 42.2, 81.0, "Spot Gene Semantics", fs=9.5, bold=False, is_zh=False, color="#475569", z=4)

    arrow(ax, 52.2, 88.4, 54.3, 88.4, color=PAL["llm_stroke"], lw=1.8)

    # H_llm 3D column
    draw_3d_tensor(ax, 54.5, 81.6, 2.3, 13.0, rows=6, cols=1, colors=PAL["llm_cells"],
                   ec=PAL["llm_dark"], dx=0.60, dy=0.48, z=5,
                   label_bot=r"$H_{\mathrm{llm}}$", fs=11.4)

    arrow(ax, 57.6, 88.4, 59.8, 88.4, color=PAL["llm_stroke"], lw=1.8)

    # B2: 1-Hop Spatial Denoising (X: 60.0..77.2)
    rbox(ax, 60.0, 78.4, 17.2, 20.0, fc="#FFFFFF", ec=PAL["llm_stroke"], lw=1.4, pad=0.45, z=3)
    txt(ax, 68.6, 94.8, "1-Hop Denoising" if not is_zh else "1跳邻域语义去噪",
        fs=11.0, bold=True, is_zh=is_zh, color=PAL["llm_dark"], z=4)
    txt(ax, 68.6, 87.8,
        r"$\tilde{H}_{\mathrm{llm}} = (1\!-\!\alpha)H_{\mathrm{llm}}$" + "\n" + r"$+\;\alpha\tilde{A}_{\mathrm{spa}}H_{\mathrm{llm}}$",
        fs=10.6, bold=True, color="#182232", linespacing=1.32, z=4)
    txt(ax, 68.6, 81.0, r"$\alpha = 0.5$", fs=10.4, bold=True, color="#6D28D9", z=4)

    arrow(ax, 77.4, 88.4, 79.5, 88.4, color=PAL["llm_stroke"], lw=1.8)

    # B3: Low-Rank Bottleneck (X: 79.7..91.3)
    rbox(ax, 79.7, 78.4, 11.6, 20.0, fc="#FFFFFF", ec=PAL["llm_stroke"], lw=1.4, pad=0.45, z=3)
    txt(ax, 85.5, 95.0, "Low-Rank" if not is_zh else "低秩瓶颈",
        fs=11.0, bold=True, is_zh=is_zh, color=PAL["llm_dark"], z=4)
    ax.add_patch(Polygon([(80.7, 91.2), (83.4, 89.0), (83.4, 85.4), (80.7, 83.2)],
                         closed=True, facecolor="#DDD6FE", edgecolor=PAL["llm_stroke"], lw=1.0, zorder=4))
    ax.add_patch(Polygon([(87.6, 89.0), (90.3, 91.2), (90.3, 83.2), (87.6, 85.4)],
                         closed=True, facecolor="#C4B5FD", edgecolor=PAL["llm_stroke"], lw=1.0, zorder=4))
    ax.add_patch(Rectangle((83.4, 85.2), 4.2, 4.0, facecolor="#6842EF", edgecolor="#3F2099", lw=1.0, zorder=5))
    txt(ax, 85.5, 87.2, "r=64", fs=9.6, bold=True, color="#FFFFFF", z=6)
    projection_label = "投影 + " if is_zh else "Proj. + "
    txt(ax, 85.5, 80.8, projection_label + r"$\mathrm{LN}_{\mathrm{sem}}$",
        fs=9.6, is_zh=is_zh, color="#475569", z=4)

    arrow(ax, 91.5, 88.4, 93.6, 88.4, color=PAL["llm_stroke"], lw=1.8)

    # H_sem 3D column (X: 93.8..96.1)
    draw_3d_tensor(ax, 93.8, 81.6, 2.3, 13.0, rows=6, cols=1, colors=PAL["llm_cells"],
                   ec=PAL["llm_dark"], dx=0.60, dy=0.48, z=5,
                   label_bot=r"$H_{\mathrm{sem}}$", fs=11.4)

    # ========================================================================
    # PANEL C (MIDDLE-LEFT): DUAL-GRAPH ENCODING & CORE MODULE 1
    # (X: 31.0..98.6, Y: 28.8..74.8) [Rev #1 Panel c pill, Rev #4 X & SGCN-1 & sum g_m B_m]
    # ========================================================================
    rbox(ax, 31.0, 28.8, 67.6, 46.0, fc="#FAFBFD", ec="#94A3B8", lw=1.6, ls="--", pad=0.55, z=1)

    # [Rev #1]: Complete Panel c / C Header Pill!
    pill(ax, 32.2, 70.3, 31.5, 3.5,
         "C. 双图特征编码" if is_zh else "c   Dual-Graph Encoding",
         fc="#E2E8F0", ec="#475569", tc="#182232", fs=12.0 if is_zh else 11.8, bold=True, is_zh=is_zh)

    # --- C1: Gene Expression Graph Branch (Y: 57.2..69.2) ---
    arrow(ax, 27.6, 63.2, 32.3, 63.2, color=PAL["fea_stroke"], lw=2.0)

    rbox(ax, 32.5, 57.2, 17.6, 12.0, fc="#FFFFFF", ec=PAL["fea_stroke"], lw=1.35, ls="--", pad=0.38, z=3)
    draw_graph_icon(ax, 36.8, 63.2, 3.1, node_fc="#93C5FD", node_ec=PAL["fea_stroke"], self_loops=True, z=4)
    txt(ax, 44.8, 63.2,
        "特征图\n" + r"$\tilde{A}_{\mathrm{fea}}$" if is_zh else "Feature\n" + r"$\tilde{A}_{\mathrm{fea}}$",
        fs=11.0, bold=True, is_zh=is_zh, color=PAL["fea_dark"], linespacing=1.15, z=5)

    arrow(ax, 50.3, 63.2, 54.0, 63.2, color=PAL["fea_stroke"], lw=1.85)

    # GCN_fea (X: 54.2..76.8 — leaves X=79.5 open vertical corridor!)
    rbox(ax, 54.2, 57.2, 22.6, 12.0, fc=PAL["fea_bg"], ec=PAL["fea_stroke"], lw=1.35, pad=0.38, z=3)
    draw_gcn_circle(ax, 59.5, 63.2, 3.7, node_fc="#93C5FD", node_ec=PAL["fea_stroke"], z=4)
    txt(ax, 69.8, 63.2,
        "两层图卷积\n" + r"$\mathrm{GCN}_{\mathrm{fea}}$" if is_zh else "2-Layer GCN\n" + r"$\mathrm{GCN}_{\mathrm{fea}}$",
        fs=11.2, bold=True, is_zh=is_zh, color=PAL["fea_dark"], linespacing=1.16, z=4)

    arrow(ax, 77.0, 63.2, 93.5, 63.2, color=PAL["fea_stroke"], lw=1.85)

    # H_fea 3D column (X: 93.8..96.1, Y: 57.6..68.4)
    draw_3d_tensor(ax, 93.8, 57.6, 2.3, 10.8, rows=5, cols=1, colors=PAL["fea_cells"],
                   ec=PAL["fea_dark"], dx=0.60, dy=0.48, z=5,
                   label_top=r"$H_{\mathrm{fea}}$", fs=11.4)

    # --- C2: Spatial Graph + Bypassing X + Core Module 1 (Y: 29.8..55.6) [Rev #4] ---
    # 1) Spatial View (x_i, y_i) ONLY feeds Spatial \tilde{A}_{spa}!
    ortho_arrow(ax, [(27.6, 20.6), (29.6, 20.6), (29.6, 39.2), (32.3, 39.2)],
                color=PAL["spa_stroke"], lw=2.0)

    # Spatial \tilde{A}_{spa} box (X: 32.5..43.2, Y: 30.2..47.8)
    rbox(ax, 32.5, 30.2, 10.7, 17.6, fc="#FFFFFF", ec=PAL["spa_stroke"], lw=1.35, ls="--", pad=0.38, z=3)
    draw_graph_icon(ax, 37.85, 42.0, 3.4, node_fc="#F5B7B1", node_ec=PAL["spa_stroke"], self_loops=True, z=4)
    txt(ax, 37.85, 34.4,
        "空间图\n" + r"$\tilde{A}_{\mathrm{spa}}$" if is_zh else "Spatial\n" + r"$\tilde{A}_{\mathrm{spa}}$",
        fs=10.8, bold=True, is_zh=is_zh, color=PAL["spa_dark"], linespacing=1.12, z=5)

    # 2) Gene Expression (X) blue branch BYPASSES \tilde{A}_{spa} above it (Y=50.5) and enters SGCN-1!
    ax.add_patch(Circle((29.6, 63.2), 0.45, facecolor=PAL["fea_stroke"], zorder=6))
    ortho_arrow(ax, [(29.6, 63.2), (29.6, 50.4), (44.8, 50.4), (44.8, 43.8), (46.8, 43.8)],
                color=PAL["fea_stroke"], lw=1.75, ms=10, z=5)
    txt(ax, 35.2, 51.9, r"$X$", fs=10.6, bold=True, color=PAL["fea_dark"], z=6)

    # 3) \tilde{A}_{spa} solid arrow into SGCN-1 (Y=38.8)
    arrow(ax, 43.3, 38.8, 46.8, 38.8, color=PAL["spa_stroke"], lw=1.8, ms=10, z=5)

    # 4) \tilde{A}_{spa} dashed context branch UP to 1-Hop Denoising (with crisp bridge hop over blue X at Y=50.4!)
    ax.plot([39.6, 39.6], [47.9, 49.75], color=PAL["spa_stroke"], lw=1.45, ls="--", zorder=6)
    ax.add_patch(Arc((39.6, 50.4), 1.3, 1.3, angle=0, theta1=270, theta2=90,
                     edgecolor=PAL["spa_stroke"], lw=1.45, zorder=7))
    ortho_arrow(ax, [(39.6, 51.05), (39.6, 56.2), (79.2, 56.2), (79.2, 75.2), (68.6, 75.2), (68.6, 78.2)],
                color=PAL["spa_stroke"], lw=1.45, ls="--", ms=10, z=6)

    # ZOOMED MODULE 1: Node-Adaptive Spectral Encoder (X: 45.8..91.8, Y: 29.8..55.4)
    rbox(ax, 45.8, 29.8, 46.0, 25.6, fc=PAL["spa_bg"], ec=PAL["spa_stroke"], lw=2.0, pad=0.48, z=3, shadow=True)
    pill(ax, 46.8, 51.3, 44.0, 3.4,
         "创新 1：节点自适应频谱空间编码器" if is_zh else "Module 1: Node-Adaptive Spectral Encoder",
         fc=PAL["spa_card"], ec=PAL["spa_stroke"], tc=PAL["spa_dark"],
         fs=10.0 if not is_zh else 11.1, bold=True, is_zh=is_zh, star=True, star_fc="#E11D48", star_ec="#881337")

    # Entry Capsule SGCN-1 inside Module 1 [Rev #4]
    rbox(ax, 46.8, 36.2, 6.7, 10.4, fc="#FFFFFF", ec=PAL["spa_stroke"], lw=1.3, pad=0.3, z=5)
    txt(ax, 50.15, 41.4, "SGCN-1", fs=8.3, bold=True, color=PAL["spa_dark"], z=6)

    bands = [
        (45.5, r"$B_0$ Low" if not is_zh else r"$B_0$ 低频", "low", "#2B8CBE"),
        (39.4, r"$B_1$ Band" if not is_zh else r"$B_1$ 中频", "band", "#D97706"),
        (33.3, r"$B_2$ High" if not is_zh else r"$B_2$ 高频", "high", "#C54B43"),
    ]
    for by, btitle, bkind, bcol in bands:
        ortho_arrow(ax, [(53.6, 41.4), (54.5, 41.4), (54.5, by + 2.2), (55.5, by + 2.2)],
                    color=bcol, lw=1.35, ms=8.5, z=5)
        rbox(ax, 55.7, by - 0.3, 14.1, 5.0, fc="#FFFFFF", ec=bcol, lw=1.2, pad=0.28, z=4)
        draw_bernstein_mini(ax, 56.35, by + 0.35, 3.5, 3.7, kind=bkind, color=bcol, z=5)
        txt(ax, 64.8, by + 2.2, btitle, fs=10.1, bold=True, is_zh=is_zh, color=bcol, z=5)
        arrow(ax, 69.9, by + 2.2, 71.5, by + 2.2, color=bcol, lw=1.3, ms=8.5, z=5)

    # Spot Gate & DC Calib. Box (X: 71.6..90.8, Y: 32.8..50.3) [Rev #4 formula (\sum g_m B_m)/g_0]
    rbox(ax, 71.6, 32.8, 19.2, 17.5, fc="#FFFFFF", ec=PAL["spa_stroke"], lw=1.35, pad=0.38, z=4)
    txt(ax, 81.2, 47.8,
        "自适应门控 & 校准" if is_zh else "Spot Gate & DC Calib.",
        fs=10.0, bold=True, is_zh=is_zh, color=PAL["spa_dark"], z=5)

    ax.add_patch(Rectangle((72.7, 39.0), 17.0, 6.4, facecolor="#FFF8F6", edgecolor="#E2E8F0", lw=0.85, zorder=5))
    txt(ax, 76.8, 44.0, "内部" if is_zh else "In", fs=9.5, bold=True, is_zh=is_zh, color="#2B8CBE", z=6)
    for bi, (bh, bc) in enumerate([(3.5, "#2B8CBE"), (1.3, "#D97706"), (0.7, "#C54B43")]):
        ax.add_patch(Rectangle((74.2 + bi * 1.8, 39.5), 1.4, bh, facecolor=bc, zorder=6))
    txt(ax, 85.5, 44.0, "边界" if is_zh else "Edge", fs=9.5, bold=True, is_zh=is_zh, color="#C54B43", z=6)
    for bi, (bh, bc) in enumerate([(0.9, "#2B8CBE"), (1.9, "#D97706"), (3.7, "#C54B43")]):
        ax.add_patch(Rectangle((82.9 + bi * 1.8, 39.5), 1.4, bh, facecolor=bc, zorder=6))

    txt(ax, 81.2, 35.7, r"$(\sum g_m B_m)\,/\,g_0$", fs=10.1, bold=True, color="#182232", z=6)

    # 1-Hop Residual from SGCN-1 bottom [Rev #1 ZH + 1跳空间残差]
    ortho_arrow(ax, [(50.15, 36.1), (50.15, 31.0), (81.2, 31.0), (81.2, 32.7)],
                color="#64748B", lw=1.2, ls="--", ms=8.5, z=4)
    txt(ax, 65.6, 31.0,
        "+ 1跳空间残差" if is_zh else "+ 1-Hop Res.",
        fs=9.5, bold=True, is_zh=is_zh, color="#475569",
        bbox=dict(boxstyle="round,pad=0.10", fc=PAL["spa_bg"], ec="none"), z=5)

    arrow(ax, 91.9, 41.2, 93.4, 41.2, color=PAL["spa_stroke"], lw=1.8, ms=10)

    # H_spa 3D column (X: 93.6..95.9, Y: 35.8..46.6)
    draw_3d_tensor(ax, 93.6, 35.8, 2.3, 10.8, rows=5, cols=1, colors=PAL["spa_cells"],
                   ec=PAL["spa_dark"], dx=0.60, dy=0.48, z=5,
                   label_bot=r"$H_{\mathrm{spa}}$", fs=11.4)

    # L_DICR pill cleanly inside Panel C (X: 90.8..97.6)
    arrow(ax, 94.8, 57.2, 94.8, 47.5, color="#52607A", lw=1.35, ls=":", style="<->", ms=9.5, z=5)
    pill(ax, 90.8, 50.6, 6.8, 3.4, r"$\mathcal{L}_{\mathrm{DICR}}$",
         fc="#F1F5F9", ec="#52607A", tc="#1E293B", fs=10.2, bold=True, z=6)

    # ========================================================================
    # PANEL D (CENTER-RIGHT): MODULE 2 — GATED TRI-VIEW ATTENTION
    # (X: 104.8..164.8, Y: 44.2..104.8) [Rev #1 solid ★, Rev #5 all 4 sub-items]
    # ========================================================================
    rbox(ax, 104.8, 44.2, 60.0, 60.6, fc=PAL["fus_bg"], ec=PAL["fus_stroke"], lw=2.0, pad=0.6, z=1, shadow=True)
    pill(ax, 106.2, 100.3, 57.2, 3.6,
         "创新 2：低秩门控三视图注意力融合" if is_zh else "Module 2: Gated Tri-View Attention",
         fc=PAL["fus_card"], ec=PAL["fus_stroke"], tc=PAL["fus_dark"],
         fs=12.2 if is_zh else 12.2, bold=True, is_zh=is_zh,
         star=True, star_fc="#B45309", star_ec="#78350F")

    # --- D1: Tri-View Token Stack (X: 106.2..130.6, Y: 74.8..98.6) ---
    rbox(ax, 106.2, 74.8, 24.4, 23.8, fc="#FFFFFF", ec="#D97706", lw=1.35, pad=0.45, z=3)
    txt(ax, 118.4, 95.7,
        "三视图序列 " + r"$T_i$" if is_zh else "Tri-View Tokens " + r"$T_i$",
        fs=11.4, bold=True, is_zh=is_zh, color=PAL["fus_dark"], z=4)

    tok_bars = [
        (88.7, "Spa", r"$\mathrm{LN}_{\mathrm{spa}}(H_{\mathrm{spa},i})$", "#FEE2E2", PAL["spa_stroke"], PAL["spa_dark"]),
        (82.8, "Fea", r"$\mathrm{LN}_{\mathrm{fea}}(H_{\mathrm{fea},i})$", "#E0F2FE", PAL["fea_stroke"], PAL["fea_dark"]),
        (76.9, "Sem", r"$\mathrm{LN}_{\mathrm{sem}}(U_{\mathrm{sem},i})$", "#EDE9FE", PAL["llm_stroke"], PAL["llm_dark"]),
    ]
    for ty, view, formula, tfc, tec, ttc in tok_bars:
        rbox(ax, 107.5, ty, 21.8, 4.5, fc=tfc, ec=tec, lw=1.25, pad=0.25, z=4)
        txt(ax, 109.5, ty + 2.25, view, fs=10.5, bold=True, color=ttc, ha="left", z=5)
        txt(ax, 114.4, ty + 2.25, formula, fs=10.5, bold=True, color=ttc, ha="left", z=5)

    # Line hops in the gutter keep crossed wires distinct in stack order [Spa, Fea, Sem].
    ortho_arrow(ax, [(97.0, 91.0), (99.6, 91.0), (99.6, 79.15), (107.3, 79.15)],
                color=PAL["llm_stroke"], lw=1.75, ms=10, z=5)

    ax.plot([97.0, 101.4], [63.2, 63.2], color=PAL["fea_stroke"], lw=1.65, zorder=5)
    ax.add_patch(Circle((101.4, 63.2), 0.44, facecolor=PAL["fea_stroke"], zorder=6))
    ax.plot([101.4, 101.4], [63.2, 78.5], color=PAL["fea_stroke"], lw=1.65, zorder=5)
    ax.add_patch(Arc((101.4, 79.15), 1.3, 1.3, theta1=270, theta2=90,
                     edgecolor=PAL["fea_stroke"], lw=1.65, zorder=6))
    ortho_arrow(ax, [(101.4, 79.8), (101.4, 85.05), (107.3, 85.05)], color=PAL["fea_stroke"], lw=1.65, ms=10, z=5)
    ortho_arrow(ax, [(101.4, 63.2), (101.4, 57.0), (106.0, 57.0)], color=PAL["fea_stroke"], lw=1.65, ms=10, z=5)

    ax.plot([97.0, 103.0], [41.2, 41.2], color=PAL["spa_stroke"], lw=1.65, zorder=5)
    ax.plot([103.0, 103.0], [41.2, 51.0], color=PAL["spa_stroke"], lw=1.65, zorder=5)
    ax.add_patch(Circle((103.0, 51.0), 0.44, facecolor=PAL["spa_stroke"], zorder=6))
    ax.plot([103.0] * 5, [51.0, 78.5, np.nan, 79.8, 84.4], color=PAL["spa_stroke"], lw=1.65, zorder=5)
    for crossing_y in (79.15, 85.05):
        ax.add_patch(Arc((103.0, crossing_y), 1.3, 1.3, theta1=270, theta2=90,
                         edgecolor=PAL["spa_stroke"], lw=1.65, zorder=6))
    ortho_arrow(ax, [(103.0, 85.7), (103.0, 90.95), (107.3, 90.95)], color=PAL["spa_stroke"], lw=1.65, ms=10, z=5)
    ortho_arrow(ax, [(103.0, 51.0), (106.0, 51.0)], color=PAL["spa_stroke"], lw=1.65, ms=10, z=5)

    arrow(ax, 130.8, 86.7, 134.2, 86.7, color=PAL["fus_stroke"], lw=1.85)

    # --- D2: 4-Head View Self-Attention in [Spa, Fea, Sem] order ---
    rbox(ax, 134.5, 74.8, 28.9, 23.8, fc="#FFFFFF", ec="#D97706", lw=1.35, pad=0.45, z=3)
    txt(ax, 148.95, 95.7,
        "4头视图自注意力" if is_zh else "4-Head View Self-Attn",
        fs=11.4 if is_zh else 11.1, bold=True, is_zh=is_zh, color=PAL["fus_dark"], z=4)

    attn_mat = np.array([
        [0.48, 0.22, 0.30],  # Spa row
        [0.20, 0.42, 0.38],  # Fea row
        [0.24, 0.26, 0.50],  # Sem row
    ])
    mx0, my0, mcell = 141.6, 78.4, 4.35
    vlabels = ["Spa", "Fea", "Sem"]
    for r in range(3):
        txt(ax, mx0 - 0.65, my0 + (2 - r + 0.5) * mcell, vlabels[r],
            fs=10.0, bold=True, color="#1E293B", ha="right", z=5)
        txt(ax, mx0 + (r + 0.5) * mcell, my0 + 3 * mcell + 0.35, vlabels[r],
            fs=10.0, bold=True, color="#1E293B", va="bottom", z=5)
        for c in range(3):
            v = attn_mat[r, c]
            fc = "#D97706" if v >= 0.45 else ("#F59E0B" if v >= 0.35 else ("#FDE68A" if v >= 0.25 else "#FEF3C7"))
            tc = "#FFFFFF" if v >= 0.42 else "#78350F"
            ax.add_patch(Rectangle((mx0 + c * mcell, my0 + (2 - r) * mcell), mcell, mcell,
                                   facecolor=fc, edgecolor="#92400E", lw=0.9, zorder=5))
            txt(ax, mx0 + (c + 0.5) * mcell, my0 + (2 - r + 0.5) * mcell, f"{v:.2f}",
                fs=9.7, bold=True, color=tc, z=6)
    txt(ax, 148.95, 76.3, r"$3 \times 3\; A_{\mathrm{view}} \rightarrow T_{\mathrm{attn}}$",
        fs=10.5, bold=True, color=PAL["fus_dark"], z=5)

    # Middle Split Pill: Flatten & Project -> (Gate G, Shift V)
    arrow(ax, 148.95, 74.6, 148.95, 72.5, color=PAL["fus_stroke"], lw=1.75, ms=10, z=5)
    pill(ax, 118.5, 68.5, 43.5, 3.8,
         r"展平投影拆分 $\rightarrow$ (门控 $G$, 偏移 $V$)" if is_zh else r"Flatten & Project $T_{\mathrm{attn}} \rightarrow$ (Gate $G$, Shift $V$)",
         fc="#FEF3C7", ec=PAL["fus_stroke"], tc=PAL["fus_dark"], fs=10.6 if is_zh else 9.8, bold=True, is_zh=is_zh, z=5)

    # --- D3: Baseline Z_gcn + Bounded Gated Residual + Fusion MLP (2d->d) + Z_final [Rev #5] ---
    rbox(ax, 106.2, 45.8, 10.8, 20.6, fc="#FFFFFF", ec="#64748B", lw=1.3, pad=0.35, z=3)
    txt(ax, 111.6, 63.4, r"$Z_{\mathrm{gcn}}$", fs=11.6, bold=True, color="#182232", z=4)
    txt(ax, 111.6, 60.1, r"$[H_{\mathrm{spa}}\|H_{\mathrm{fea}}]$", fs=9.4, bold=False, color="#334155", z=4)
    draw_3d_tensor(ax, 109.1, 47.6, 2.1, 10.4, rows=5, cols=1, colors=PAL["spa_cells"], ec=PAL["spa_dark"], dx=0.0, dy=0.0, z=5)
    draw_3d_tensor(ax, 111.3, 47.6, 2.1, 10.4, rows=5, cols=1, colors=PAL["fea_cells"], ec=PAL["fea_dark"], dx=0.52, dy=0.42, z=5)

    # Bounded Gated Residual Box (X: 118.6..148.4, w=29.8)
    rbox(ax, 118.6, 45.8, 29.8, 20.6, fc="#FFFFFF", ec=PAL["fus_stroke"], lw=1.5, pad=0.42, z=3)
    arrow(ax, 133.5, 68.4, 133.5, 66.5, color=PAL["fus_stroke"], lw=1.75, ms=10, z=5)
    txt(ax, 133.5, 63.3,
        "有界门控残差融合" if is_zh else "Bounded Gated Residual",
        fs=11.3, bold=True, is_zh=is_zh, color=PAL["fus_dark"], z=4)

    rbox(ax, 119.5, 52.0, 28.0, 8.0, fc="#FFFBEB", ec="#F59E0B", lw=1.2, pad=0.3, z=4)
    txt(ax, 133.5, 56.0,
        r"$Z_{\mathrm{fused}} = Z_{\mathrm{gcn}}\odot(1\!+\!0.5\tanh G)+V$",
        fs=9.0, bold=True, color="#182232", z=5)
    txt(ax, 133.5, 48.7,
        r"增益 $\in [0.5, 1.5]$" if is_zh else r"Gain $\in [0.5, 1.5]$",
        fs=10.3, bold=True, is_zh=is_zh, color="#475569", z=5)

    arrow(ax, 117.1, 55.2, 119.4, 55.2, color="#475569", lw=1.7, ms=9.5, z=5)

    # Arrow from Bounded Gated Residual -> Z_final with external Fusion MLP (2d->d) capsule above! [Rev #5]
    arrow(ax, 148.5, 54.0, 158.3, 54.0, color=PAL["fus_stroke"], lw=1.95, ms=11, z=5)
    rbox(ax, 148.8, 56.0, 9.2, 6.2, fc="#FEF3C7", ec=PAL["fus_stroke"], lw=1.2, pad=0.28, z=6)
    txt(ax, 153.4, 60.3, "融合 MLP" if is_zh else "Fusion MLP",
        fs=8.3 if not is_zh else 9.0, bold=True, is_zh=is_zh, color=PAL["fus_dark"], z=7)
    txt(ax, 153.4, 57.6, r"$(2d\!\rightarrow\!d)$", fs=8.8, bold=True, color="#182232", z=7)

    # Final Latent Embedding Z_final (X: 158.5..162.8, Y: 48.6..60.8)
    final_pal = ["#EF9C95", "#8BBCEB", "#B59BF0", "#74C69D", "#F6BD60", "#D9665D"]
    draw_3d_tensor(ax, 158.5, 48.6, 4.3, 12.0, rows=6, cols=2, colors=final_pal,
                   ec="#182232", dx=0.68, dy=0.50, z=6,
                   label_top=r"$Z_{\mathrm{final}}$", fs=11.6, is_zh=is_zh)

    # ========================================================================
    # PANEL E (BOTTOM ZONE): MODULE 3, PANEL d (ZINB & LOSS), PANEL e (REFINEMENT)
    # Clean vertical corridors:
    # - X in [98.2, 104.2]: Loss & Training Embedding Corridor (6.0 units wide!)
    # - X in [133.2, 136.2]: Inference Corridor (3.0 units wide!)
    # - Y in [38.0, 44.2]: Horizontal Training vs Inference Split Band (6.2 units tall!)
    # ========================================================================

    # --- MODULE 3 (Bottom-Left/Center, X: 31.0..97.6, Y: 1.2..27.4) [Rev #6] ---
    rbox(ax, 31.0, 1.2, 66.6, 26.2, fc=PAL["deb_bg"], ec=PAL["deb_stroke"], lw=2.0, pad=0.55, z=1, shadow=True)
    pill(ax, 32.1, 23.1, 64.4, 3.5,
         r"创新 3：双视图共识远端去偏对比 ($\mathcal{L}_{\mathrm{spa}}^{\mathrm{debias}}$，零额外参数)" if is_zh else
         r"Module 3: Consensus-Debiased Contrast ($\mathcal{L}_{\mathrm{spa}}^{\mathrm{debias}}$, 0 Params)",
         fc=PAL["deb_card"], ec=PAL["deb_stroke"], tc=PAL["deb_dark"],
         fs=11.1 if not is_zh else 11.2, bold=True, is_zh=is_zh, star=True, star_fc="#10B981", star_ec="#065F46")

    # E1-Left: Mutual k-NN Venn + Far Filter + Offline Source Note (X: 32.2..63.1, Y: 2.6..22.1)
    rbox(ax, 32.2, 2.6, 30.9, 19.5, fc="#FFFFFF", ec=PAL["deb_stroke"], lw=1.3, pad=0.38, z=3)
    c1 = Circle((39.4, 14.5), 4.9, facecolor="#93C5FD", edgecolor=PAL["fea_stroke"], lw=1.3, alpha=0.42, zorder=4)
    c2 = Circle((46.3, 14.5), 4.9, facecolor="#C4B5FD", edgecolor=PAL["llm_stroke"], lw=1.3, alpha=0.42, zorder=4)
    ax.add_patch(c1)
    ax.add_patch(c2)
    txt(ax, 37.1, 14.5, "Gene\nPCA\n" + r"$k$=48", fs=9.3, bold=True, color=PAL["fea_dark"], linespacing=1.10, z=5)
    txt(ax, 48.6, 14.5, "LLM\nPCA\n" + r"$k$=48", fs=9.3, bold=True, color=PAL["llm_dark"], linespacing=1.10, z=5)
    txt(ax, 42.85, 14.5, r"$\cap$", fs=12.4, bold=True, color="#0F172A", z=6)

    # Label below Venn: Mutual k-NN / 双向互近邻 [Rev #6]
    txt(ax, 42.85, 7.8,
        "双向互近邻" if is_zh else r"Mutual $k$-NN",
        fs=9.9, bold=True, is_zh=is_zh, color=PAL["llm_dark"], z=5)

    # Far Filter with d_ij > 3 d_ring [Rev #6]
    txt(ax, 57.6, 17.5, "远距过滤" if is_zh else "Far Filter",
        fs=10.4, bold=True, is_zh=is_zh, color=PAL["deb_dark"], z=5)
    txt(ax, 57.6, 12.8, r"$d_{ij} > 3d_{\mathrm{ring}}$", fs=10.2, bold=True, color="#182232", z=5)
    txt(ax, 57.6, 7.8,
        "远端同类" if is_zh else "Far Pairs",
        fs=9.8, bold=True, is_zh=is_zh, color="#0F766E", z=5)

    # Concise Offline Data Source Note along bottom of E1-Left [Rev #6]
    txt(ax, 47.6, 4.3,
        r"离线构建（源自 $X, H_{\mathrm{llm}}, (x_i, y_i)$）" if is_zh else
        r"Offline from $X,\, H_{\mathrm{llm}},\, (x_i, y_i)$",
        fs=8.8, bold=False, is_zh=is_zh, color="#64748B", z=5)

    arrow(ax, 63.3, 12.4, 65.4, 12.4, color=PAL["deb_stroke"], lw=1.85)

    # E1-Right: 5x5 Debiased Repulsion Mask Matrix (X: 65.6..96.5, Y: 2.6..22.1) [Rev #6]
    rbox(ax, 65.6, 2.6, 30.9, 19.5, fc="#FFFFFF", ec=PAL["deb_stroke"], lw=1.3, pad=0.38, z=3)
    gx0, gy0, gc = 66.7, 5.0, 2.75
    punched = {(0, 3), (3, 0), (1, 4), (4, 1)}
    neighbors = {(0, 1), (1, 0), (1, 2), (2, 1), (3, 4), (4, 3)}
    for r in range(5):
        for c in range(5):
            cx_m, cy_m = gx0 + c * gc, gy0 + (4 - r) * gc
            if r == c or (r, c) in neighbors:
                ax.add_patch(Rectangle((cx_m, cy_m), gc, gc, facecolor="#FDBA74", edgecolor="#9A3412", lw=0.8, zorder=5))
                if r == c:
                    txt(ax, cx_m + gc / 2, cy_m + gc / 2, "+", fs=10.2, bold=True, color="#7C2D12", z=6)
            elif (r, c) in punched:
                ax.add_patch(Rectangle((cx_m, cy_m), gc, gc, facecolor="#FFFFFF", edgecolor="#16A34A", lw=1.35, ls="--", zorder=6))
                txt(ax, cx_m + gc / 2, cy_m + gc / 2, r"$\times$", fs=11.2, bold=True, color="#16A34A", z=7)
            else:
                ax.add_patch(Rectangle((cx_m, cy_m), gc, gc, facecolor="#CBD5E1", edgecolor="#64748B", lw=0.7, zorder=5))
                txt(ax, cx_m + gc / 2, cy_m + gc / 2, r"$-$", fs=10.2, bold=True, color="#334155", z=6)

    lx = 81.3
    txt(ax, lx, 18.4, "+ 近邻拉近" if is_zh else "+ Positives", fs=9.8, bold=True, is_zh=is_zh, color="#9A3412", ha="left", z=5)
    txt(ax, lx, 14.5, r"$-$ 异类推开" if is_zh else r"$-$ Negatives", fs=9.8, bold=True, is_zh=is_zh, color="#334155", ha="left", z=5)
    txt(ax, lx, 10.6,
        r"$\times$ 假负例掩蔽" if is_zh else r"$\times$ Masked False Neg.",
        fs=9.8 if is_zh else 8.3, bold=True, is_zh=is_zh, color="#15803D", ha="left", z=5)
    pill(ax, 81.8, 4.2, 13.6, 3.8,
         "远端去偏" if is_zh else "Distant Debias",
         fc="#FEF3C7", ec="#D97706", tc="#92400E", fs=9.7 if is_zh else 9.2, bold=True, is_zh=is_zh, z=6)

    # --- PANEL d / D (Bottom-Center, X: 104.2..133.2, Y: 1.2..37.8) [Rev #8 ZH localization] ---
    rbox(ax, 104.2, 1.2, 29.0, 36.6, fc=PAL["loss_bg"], ec=PAL["loss_stroke"], lw=1.6, pad=0.52, z=1, shadow=True)
    pill(ax, 105.3, 33.4, 26.8, 3.5,
         "D. ZINB 与联合损失" if is_zh else "d   ZINB & Joint Loss",
         fc="#E2E8F0", ec="#475569", tc="#182232", fs=11.6, bold=True, is_zh=is_zh)

    rbox(ax, 105.3, 14.0, 26.8, 18.5, fc="#FFFFFF", ec="#64748B", lw=1.25, pad=0.38, z=3)
    txt(ax, 118.7, 30.3,
        r"ZINB 解码器 ($\mathcal{L}_{\mathrm{ZINB}}$)" if is_zh else r"ZINB Decoder ($\mathcal{L}_{\mathrm{ZINB}}$)",
        fs=10.8, bold=True, is_zh=is_zh, color="#182232", z=4)

    l1_y = np.linspace(16.8, 27.0, 4)
    l2_y = np.linspace(18.2, 25.6, 3)
    x_l1, x_l2 = 108.2, 113.8
    for y1 in l1_y:
        for y2 in l2_y:
            ax.plot([x_l1, x_l2], [y1, y2], color="#94A3B8", lw=0.8, zorder=4)
    for y1 in l1_y:
        ax.add_patch(Circle((x_l1, y1), 0.90, facecolor="#38BDF8", edgecolor="#0369A1", lw=0.9, zorder=5))
    for y2 in l2_y:
        ax.add_patch(Circle((x_l2, y2), 0.90, facecolor="#818CF8", edgecolor="#4338CA", lw=0.9, zorder=5))

    zinb_heads = (
        [(26.6, r"零膨胀 $\pi$", "#FDE68A", "#B45309"),
         (21.9, r"离散度 $\theta$", "#BAE6FD", "#0369A1"),
         (17.2, r"均值 $\mu$", "#BBF7D0", "#15803D")]
        if is_zh else
        [(26.6, r"Dropout $\pi$", "#FDE68A", "#B45309"),
         (21.9, r"Disp. $\theta$", "#BAE6FD", "#0369A1"),
         (17.2, r"Mean $\mu$", "#BBF7D0", "#15803D")]
    )
    for hy, hlbl, hfc, hec in zinb_heads:
        for y2 in l2_y:
            ax.plot([x_l2 + 0.9, 118.4], [y2, hy], color="#CBD5E1", lw=0.75, zorder=4)
        pill(ax, 118.6, hy - 1.9, 12.4, 3.8, hlbl, fc=hfc, ec=hec, tc="#182232",
             fs=10.2, bold=True, is_zh=is_zh, z=5)

    # Joint Objective Box (Y: 2.6..11.6) + L_ZINB dashed link down from ZINB Decoder!
    arrow(ax, 118.7, 13.9, 118.7, 11.7, color="#0369A1", lw=1.35, ls="--", ms=9, z=5)
    rbox(ax, 105.3, 2.6, 26.8, 9.0, fc="#FFFFFF", ec="#475569", lw=1.3, pad=0.35, z=3)
    txt(ax, 118.7, 9.1, "联合监督目标" if is_zh else "Joint Objective",
        fs=10.5, bold=True, is_zh=is_zh, color="#0F172A", z=4)
    txt(ax, 118.7, 5.1,
        r"$\mathcal{L}_{\mathrm{ZINB}} + \lambda_1\mathcal{L}_{\mathrm{spa}}^{\mathrm{debias}} + \lambda_2\mathcal{L}_{\mathrm{DICR}}$",
        fs=10.5, bold=True, color="#182232", z=5)

    # --- PANEL e / E (Bottom-Right, X: 136.2..164.8, Y: 1.2..37.8) [Rev #8/#9 Vote Pill] ---
    rbox(ax, 136.2, 1.2, 28.6, 36.6, fc="#FAFBFD", ec="#64748B", lw=1.6, pad=0.52, z=1, shadow=True)
    pill(ax, 137.3, 33.4, 26.4, 3.5,
         "E. 聚类与空间精修" if is_zh else "e   Spatial Refinement",
         fc="#E2E8F0", ec="#475569", tc="#182232", fs=11.6, bold=True, is_zh=is_zh)

    rbox(ax, 137.4, 21.2, 26.2, 11.3, fc="#FFFFFF", ec="#94A3B8", lw=1.2, pad=0.35, z=3)
    draw_brain_slice(ax, 142.6, 26.85, 8.6, 9.1, mode="noisy", z=4)
    txt(ax, 155.3, 26.85,
        "1. K-means\n初始空间聚类" if is_zh else "1. K-means\nInitial Clusters",
        fs=10.4, bold=True, is_zh=is_zh, color="#334155", z=4)

    arrow(ax, 150.5, 21.0, 150.5, 14.8, color="#334155", lw=1.65, ms=10, z=5)
    pill(ax, 137.6, 16.0, 25.8, 3.9,
         r"邻域众数精修 ($k$=15)" if is_zh else r"$k$-NN Mode Vote ($k$=15)",
         fc="#EDE9FE", ec=PAL["llm_stroke"], tc=PAL["llm_dark"], fs=10.3, bold=True, is_zh=is_zh, z=6)

    rbox(ax, 137.4, 2.6, 26.2, 11.9, fc="#FFFFFF", ec="#1E7E66", lw=1.45, pad=0.35, z=3)
    draw_brain_slice(ax, 142.6, 8.55, 8.6, 9.1, mode="refined", z=4)
    txt(ax, 155.3, 8.55,
        "2. 最终空间域\n边界清晰连贯" if is_zh else "2. Final Domains\nSharp Borders",
        fs=10.4, bold=True, is_zh=is_zh, color="#104D3E", z=4)

    # ========================================================================
    # RIGOROUS 4-WAY SEPARATED ROUTING [Rev #7]
    # (1) Z_final (solid)  -> Panel d ZINB Decoder (computes L_ZINB)
    # (2) Z_final (solid)  -> Module 3 (computes L_spa^debias), then
    #     Module 3 (fine dashed) -> Joint Objective
    # (3) Panel c L_DICR (fine dashed) -> Joint Objective
    # (4) Z_final (dashed, labeled Inference / 推理阶段) -> Panel e K-means
    # ========================================================================

    # --- (1) & (2): Z_final Training Solid Bus (Left port X=159.5 -> Y=42.5 -> X=102.2) ---
    ax.plot([159.5, 159.5], [48.4, 42.5], color="#182232", lw=1.9, zorder=6)
    ax.plot([102.2, 159.5], [42.5, 42.5], color="#182232", lw=1.9, zorder=6)
    ax.plot([102.2, 102.2], [42.5, 22.0], color="#182232", lw=1.9, zorder=6)
    ax.add_patch(Circle((102.2, 22.0), 0.48, facecolor="#182232", zorder=7))

    # (1) Solid branch right into ZINB Decoder (Y=22.0)
    ortho_arrow(ax, [(102.2, 22.0), (107.0, 22.0)], color="#0369A1", lw=1.8, ms=10.5, z=6)

    # (2a) Solid branch continuing down to Y=16.5 and entering Module 3 (pointing LEFT!)
    ortho_arrow(ax, [(102.2, 22.0), (102.2, 16.5), (96.6, 16.5)],
                color="#182232", lw=1.8, ms=10.5, z=6)

    # (2b) Fine dashed loss output from Module 3 (Y=4.6) -> Joint Objective!
    ortho_arrow(ax, [(96.6, 4.6), (105.2, 4.6)],
                color=PAL["deb_stroke"], lw=1.35, ls="--", ms=9.5, z=6)
    txt(ax, 100.9, 6.2, r"$\mathcal{L}_{\mathrm{spa}}^{\mathrm{debias}}$",
        fs=8.6, bold=True, color=PAL["deb_dark"],
        bbox=dict(boxstyle="round,pad=0.06", fc="#FFFFFF", ec="none", alpha=0.85), z=7)

    # --- (3): Fine dashed loss line from Panel C L_DICR -> Joint Objective (Y=9.4) ---
    ax.plot([97.6, 99.4], [52.3, 52.3], color="#52607A", lw=1.3, ls="--", zorder=5)
    ax.plot([99.4, 99.4], [52.3, 17.15], color="#52607A", lw=1.3, ls="--", zorder=5)
    ax.add_patch(Arc((99.4, 16.5), 1.3, 1.3, angle=0, theta1=90, theta2=270,
                     edgecolor="#52607A", lw=1.3, zorder=7))
    ortho_arrow(ax, [(99.4, 15.85), (99.4, 9.4), (105.2, 9.4)],
                color="#52607A", lw=1.3, ls="--", ms=9.5, z=6)
    txt(ax, 102.1, 10.9, r"$\mathcal{L}_{\mathrm{DICR}}$", fs=8.5, bold=True, color="#52607A",
        bbox=dict(boxstyle="round,pad=0.06", fc="#FFFFFF", ec="none", alpha=0.85), z=7)

    # --- (4): Z_final Inference Dashed Branch (Right port X=161.6 -> Y=39.6 -> X=134.7 -> Panel e) ---
    ortho_arrow(ax, [(161.6, 48.4), (161.6, 39.6), (134.7, 39.6), (134.7, 26.85), (137.3, 26.85)],
                color=PAL["llm_stroke"], lw=1.65, ls="--", ms=10.5, z=6)
    pill(ax, 143.2, 38.0, 12.2, 3.1,
         "推理阶段" if is_zh else "Inference",
         fc="#EDE9FE", ec=PAL["llm_stroke"], tc=PAL["llm_dark"],
         fs=9.6 if is_zh else 9.4, bold=True, is_zh=is_zh, lw=1.15, z=7)

    # Export PDF, SVG, High-Res PNG, and lightweight JPG preview
    pdf_path = f"{out_prefix}.pdf"
    svg_path = f"{out_prefix}.svg"
    png_path = f"{out_prefix}.png"
    jpg_path = f"{out_prefix}.jpg"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.08)
    fig.savefig(svg_path, format="svg", bbox_inches="tight", pad_inches=0.08)
    fig.savefig(png_path, format="png", dpi=340, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    try:
        from PIL import Image
        with Image.open(png_path) as im:
            rgb = im.convert("RGB")
            max_w = 1600
            if rgb.width > max_w:
                new_h = int(round(rgb.height * max_w / rgb.width))
                rgb = rgb.resize((max_w, new_h), Image.Resampling.LANCZOS)
            rgb.save(jpg_path, format="JPEG", quality=90, optimize=True)
    except ImportError:
        jpg_path = None
    print(f"Saved v3.1: {png_path}, {pdf_path}, {svg_path}" + (f", {jpg_path}" if jpg_path else ""))


if __name__ == "__main__":
    out_dir = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(out_dir, exist_ok=True)
    build_slicest_figure("en", os.path.join(out_dir, "SliceST_Architecture_EN"))
    build_slicest_figure("zh", os.path.join(out_dir, "SliceST_Architecture_ZH"))
