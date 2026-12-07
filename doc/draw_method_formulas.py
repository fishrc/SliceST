"""Generate a publication-grade companion Method & Formula Reference Diagram for SliceST (Chinese).

1-to-1 matched in module letters (A, B, C/创新1, 创新2, 创新3, D, E) and color coding
with the SliceST architecture diagram. Uses genuine Noto Sans CJK SC + STIX math fonts.
"""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT_DIR = Path(__file__).resolve().parent

# Load genuine Simplified Chinese fonts (prefer local doc/fonts PingFang SC, fallback to Noto Sans CJK SC)
def _pick_font(*candidates):
    for p in candidates:
        if Path(p).exists():
            return fm.FontProperties(fname=str(p))
    raise FileNotFoundError(f"None of the font candidates exist: {candidates}")


_LOCAL_FONTS = OUT_DIR / "fonts"
FONT_REG = _pick_font(_LOCAL_FONTS / "PingFangSC-Regular.otf", "/tmp/NotoSansCJKSC-Regular.otf")
FONT_MED = _pick_font(_LOCAL_FONTS / "PingFangSC-Medium.otf", "/tmp/NotoSansCJKSC-Medium.otf")
FONT_BOLD = _pick_font(_LOCAL_FONTS / "PingFangSC-Semibold.otf", "/tmp/NotoSansCJKSC-Bold.otf")

plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["svg.fonttype"] = "path"
plt.rcParams["pdf.fonttype"] = 42

# Palette 1-to-1 matched with the SliceST Architecture Diagram
BG_CANVAS = "#F8FAFC"
C_TEXT = "#0F172A"
C_SUB = "#475569"
C_MUTED = "#64748B"
C_SHADOW = "#E2E8F0"

PAL = {
    "slate":  ("#475569", "#E2E8F0", "#F8FAFC", "#1E293B"),
    "purple": ("#7C3AED", "#EDE9FE", "#FAF5FF", "#5B21B6"),
    "blue":   ("#2563EB", "#DBEAFE", "#EFF6FF", "#1D4ED8"),
    "red":    ("#DC2626", "#FEE2E2", "#FEF2F2", "#B91C1C"),
    "amber":  ("#D97706", "#FEF3C7", "#FFFBEB", "#B45309"),
    "green":  ("#059669", "#D1FAE5", "#ECFDF5", "#047857"),
    "indigo": ("#4F46E5", "#E0E7FF", "#EEF2FF", "#3730A3"),
}


def rbox(ax, x, y, w, h, fc="white", ec="#CBD5E1", lw=1.2, ls="-", r=0.9, zorder=2, alpha=1.0):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        alpha=alpha,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def card(ax, x, y, w, h, theme, title, badge=None, badge_theme=None):
    ec, hdr_fc, soft_fc, title_c = PAL[theme]
    # Soft shadow
    rbox(ax, x + 0.24, y - 0.24, w, h, fc=C_SHADOW, ec="none", r=1.0, zorder=1, alpha=0.65)
    # Main card body
    rbox(ax, x, y, w, h, fc="#FFFFFF", ec=ec, lw=1.45, r=1.0, zorder=2)
    # Header strip
    hh = 2.60
    rbox(ax, x + 0.12, y + h - hh - 0.08, w - 0.24, hh, fc=hdr_fc, ec="none", r=0.85, zorder=3)
    ax.add_patch(
        FancyBboxPatch(
            (x + 0.12, y + h - hh - 0.08),
            w - 0.24,
            0.85,
            boxstyle="square,pad=0",
            facecolor=hdr_fc,
            edgecolor="none",
            zorder=3,
        )
    )
    ax.plot([x + 0.12, x + w - 0.12], [y + h - hh - 0.08, y + h - hh - 0.08], color=ec, lw=0.75, alpha=0.45, zorder=4)

    ax.text(
        x + 1.05,
        y + h - hh / 2 - 0.10,
        title,
        fontproperties=FONT_BOLD,
        fontsize=11.2,
        color=title_c,
        va="center",
        ha="left",
        zorder=5,
    )
    if badge:
        bec, _, _, btc = PAL[badge_theme or theme]
        bw = max(5.2, len(badge) * 0.72 + 1.45)
        rbox(ax, x + w - bw - 0.85, y + h - hh + 0.36, bw, 1.74, fc="#FFFFFF", ec=bec, lw=1.0, r=0.85, zorder=5)
        ax.text(
            x + w - bw / 2 - 0.85,
            y + h - hh / 2 - 0.08,
            badge,
            fontproperties=FONT_BOLD,
            fontsize=8.4,
            color=btc,
            va="center",
            ha="center",
            zorder=6,
        )
    return soft_fc, ec, title_c


def fbox(ax, x, y, w, h, fc="#F8FAFC", ec="#E2E8F0", lw=0.9, r=0.55):
    return rbox(ax, x, y, w, h, fc=fc, ec=ec, lw=lw, r=r, zorder=3)


def step_label(ax, x, y, num_txt, label_txt, color):
    rbox(ax, x, y - 0.58, 1.80, 1.16, fc=color, ec="none", r=0.42, zorder=4)
    ax.text(x + 0.90, y, num_txt, fontproperties=FONT_BOLD, fontsize=7.6, color="white", va="center", ha="center", zorder=5)
    ax.text(x + 2.22, y, label_txt, fontproperties=FONT_MED, fontsize=8.9, color=C_TEXT, va="center", ha="left", zorder=5)


def arrow(ax, x1, y1, x2, y2, color="#475569", lw=1.5, ls="-", rad=0.0, zorder=8):
    arr = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        connectionstyle=f"arc3,rad={rad}",
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(arr)


def pill_tag(ax, x, y, text, fc="white", ec="#64748B", tc="#1E293B", fs=7.6, is_math=False):
    bbox = dict(boxstyle="round,pad=0.18,rounding_size=0.35", facecolor=fc, edgecolor=ec, linewidth=0.85)
    if is_math:
        ax.text(x, y, text, fontsize=fs, color=tc, va="center", ha="center", bbox=bbox, zorder=9)
    else:
        ax.text(x, y, text, fontproperties=FONT_BOLD, fontsize=fs, color=tc, va="center", ha="center", bbox=bbox, zorder=9)


def main():
    fig, ax = plt.subplots(figsize=(23.0, 16.5), dpi=300)
    fig.patch.set_facecolor(BG_CANVAS)
    ax.set_facecolor(BG_CANVAS)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 72.8)
    ax.axis("off")

    # =========================================================================
    # TOP HEADER + FLOW BREADCRUMB RIBBON
    # =========================================================================
    rbox(ax, 1.4, 64.8, 97.2, 6.8, fc="#FFFFFF", ec="#CBD5E1", lw=1.2, r=1.0, zorder=2)
    rbox(ax, 1.4, 64.8, 0.85, 6.8, fc="#1E293B", ec="none", r=0.4, zorder=3)

    ax.text(
        3.3, 69.75,
        "SliceST 方法流程与核心数学公式对照图",
        fontproperties=FONT_BOLD, fontsize=18.5, color=C_TEXT, va="center", ha="left", zorder=4,
    )
    ax.text(
        3.3, 67.75,
        "与模型架构图模块（A → B / C·★ 创新 1 → ★ 创新 2 → ★ 创新 3 / D → E）严格一一对应  ·  方案 A 最终锁定版（冻结 Qwen3-4B，2560 维语义）",
        fontproperties=FONT_REG, fontsize=9.7, color=C_SUB, va="center", ha="left", zorder=4,
    )

    ribbon = [
        (3.3,  11.6, "slate",  "A. 多模态输入与构图"),
        (16.6, 15.2, "purple", "B. 语义去噪与低秩瓶颈"),
        (33.5, 16.5, "red",    "C. 双图编码 · ★ 创新 1"),
        (51.7, 15.4, "amber",  "★ 创新 2 三视图注意力融合"),
        (68.8, 15.6, "green",  "★ 创新 3 去偏 + D 联合损失"),
        (86.4, 11.1, "indigo", "E. 聚类与空间精修"),
    ]
    for i, (rx, rw, th, txt) in enumerate(ribbon):
        ec, fc, _, tc = PAL[th]
        rbox(ax, rx, 65.25, rw, 1.55, fc=fc, ec=ec, lw=1.0, r=0.65, zorder=4)
        ax.text(rx + rw / 2, 66.02, txt, fontproperties=FONT_BOLD, fontsize=7.9, color=tc, va="center", ha="center", zorder=5)
        if i < len(ribbon) - 1:
            nx = ribbon[i + 1][0]
            ls = "--" if i == 4 else "-"
            ac = PAL["indigo"][0] if i == 4 else "#64748B"
            arrow(ax, rx + rw + 0.15, 66.02, nx - 0.15, 66.02, color=ac, lw=1.25, ls=ls, zorder=5)
            if i == 4:
                ax.text((rx + rw + nx) / 2, 67.08, "推理", fontproperties=FONT_BOLD, fontsize=7.0, color=PAL["indigo"][3], va="center", ha="center", zorder=6)

    # =========================================================================
    # ROW 1: CARD A (INPUTS) + CARD B (SEMANTIC DENOISING & BOTTLENECK)
    # =========================================================================
    ax_a, ay_a, aw_a, ah_a = 1.4, 49.6, 44.2, 13.7
    card(ax, ax_a, ay_a, aw_a, ah_a, "slate", "A. 多模态切片输入与图归一化", badge="离线输入")

    mods = [
        ("purple", "高表达基因文本", r"$H_{\mathrm{llm}} \in \mathbb{R}^{N \times 2560}$", "冻结 Qwen3-4B 离线编码"),
        ("blue",   "基因表达矩阵",   r"$X \in \mathbb{R}^{N \times F}$",              "构建特征近邻图（特征视图）"),
        ("red",    "物理空间坐标",   r"$P = \{(x_i, y_i)\}_{i=1}^{N}$",                "构建空间邻接图（空间视图）"),
    ]
    mw = 13.5
    for idx, (mth, mtitle, mmath, mdesc) in enumerate(mods):
        mx = ax_a + 1.0 + idx * (mw + 0.85)
        my = ay_a + 5.75
        mec, _, msoft, mtc = PAL[mth]
        fbox(ax, mx, my, mw, 4.95, fc=msoft, ec=mec, lw=0.95, r=0.55)
        ax.text(mx + mw / 2, my + 4.10, mtitle, fontproperties=FONT_BOLD, fontsize=8.7, color=mtc, va="center", ha="center", zorder=5)
        ax.text(mx + mw / 2, my + 2.45, mmath, fontsize=10.2, color=C_TEXT, va="center", ha="center", zorder=5)
        ax.text(mx + mw / 2, my + 0.85, mdesc, fontproperties=FONT_REG, fontsize=7.5, color=C_SUB, va="center", ha="center", zorder=5)

    fbox(ax, ax_a + 1.0, ay_a + 0.90, aw_a - 2.0, 4.20, fc="#F8FAFC", ec="#CBD5E1", lw=0.95)
    step_label(ax, ax_a + 1.60, ay_a + 4.12, "A1", "自环行归一化邻接矩阵（供表达图分支、频谱空间编码器与语义去噪使用）", PAL["slate"][0])
    ax.text(
        ax_a + aw_a / 2, ay_a + 2.15,
        "空间图 " + r"$\tilde{A}_{\mathrm{spa}} = D_{\mathrm{spa}}^{-1}(A_{\mathrm{spa}} + I)$" + "    ·    特征图 " + r"$\tilde{A}_{\mathrm{fea}} = D_{\mathrm{fea}}^{-1}(A_{\mathrm{fea}} + I)$",
        fontproperties=FONT_MED, fontsize=11.0, color=C_TEXT, va="center", ha="center", zorder=5,
    )

    ax_b, ay_b, aw_b, ah_b = 49.4, 49.6, 49.2, 13.7
    soft_b, _, tc_b = card(ax, ax_b, ay_b, aw_b, ah_b, "purple", "B. 空间邻域语义去噪与低秩瓶颈投影", badge="参数量 -88%", badge_theme="green")

    fbox(ax, ax_b + 1.0, ay_b + 5.95, aw_b - 2.0, 4.75, fc=soft_b, ec="#DDD6FE", lw=0.95)
    step_label(ax, ax_b + 1.60, ay_b + 9.68, "B1", "1 跳空间邻域语义去噪（抑制单点测序 dropout 引起的语义抖动，残差权重 0.5）", PAL["purple"][0])
    ax.text(
        ax_b + aw_b / 2, ay_b + 7.48,
        "去噪语义 " + r"$\tilde{H}_{\mathrm{llm}} = (1 - \alpha_{\mathrm{ctx}})\,H_{\mathrm{llm}} + \alpha_{\mathrm{ctx}}\,\tilde{A}_{\mathrm{spa}} H_{\mathrm{llm}}$" + "   （残差权重 " + r"$\alpha_{\mathrm{ctx}} = 0.5$" + "）",
        fontproperties=FONT_MED, fontsize=10.8, color=C_TEXT, va="center", ha="center", zorder=5,
    )

    fbox(ax, ax_b + 1.0, ay_b + 0.90, aw_b - 2.0, 4.50, fc=soft_b, ec="#DDD6FE", lw=0.95)
    step_label(ax, ax_b + 1.60, ay_b + 4.40, "B2", "紧凑低秩语义瓶颈（2560 维 → 秩 64 → 潜维 d，取代高参 FiLM，防高维过拟合）", PAL["purple"][0])
    ax.text(
        ax_b + aw_b / 2, ay_b + 2.25,
        "语义 Token  " + r"$H_{\mathrm{sem}} = \mathrm{LN}\!\left(\mathrm{GELU}\!\left(\mathrm{LN}\!\left(\tilde{H}_{\mathrm{llm}} W_{s1} + b_{s1}\right)\right) W_{s2} + b_{s2}\right) \in \mathbb{R}^{N \times d}$",
        fontproperties=FONT_MED, fontsize=10.8, color=C_TEXT, va="center", ha="center", zorder=5,
    )

    # Arrow A -> B (clean wider corridor 45.6 -> 49.4)
    arrow(ax, ax_a + aw_a + 0.15, ay_a + ah_a * 0.50, ax_b - 0.15, ay_b + ah_b * 0.50, color=PAL["purple"][0], lw=1.8)
    pill_tag(ax, (ax_a + aw_a + ax_b) / 2, ay_a + ah_a * 0.50 + 1.40, r"$H_{\mathrm{llm}},\,\tilde{A}_{\mathrm{spa}}$", fc="#FAF5FF", ec=PAL["purple"][0], tc=tc_b, fs=7.8, is_math=True)

    # =========================================================================
    # ROW 2: CARD C / INNOVATION 1  +  CARD INNOVATION 2
    # =========================================================================
    ax_c, ay_c, aw_c, ah_c = 1.4, 20.6, 50.6, 27.0
    soft_c, _, tc_c = card(ax, ax_c, ay_c, aw_c, ah_c, "red", "C. 双图编码与 ★ 创新 1：节点自适应频谱空间编码器", badge="局部·近处保边")

    # C1: Feature Graph Branch
    fbox(ax, ax_c + 1.0, ay_c + 20.50, aw_c - 2.0, 3.45, fc=PAL["blue"][2], ec="#BFDBFE", lw=0.95)
    step_label(ax, ax_c + 1.60, ay_c + 23.12, "C1", "表达特征图分支（两层图卷积聚合表达谱相似的 spot，捕获全局表达共性）", PAL["blue"][0])
    ax.text(
        ax_c + aw_c / 2, ay_c + 21.52,
        "表达表征 " + r"$H_{\mathrm{fea}} = \tilde{A}_{\mathrm{fea}}\,\mathrm{ReLU}\!\left(\tilde{A}_{\mathrm{fea}} X W_{f1} + b_{f1}\right) W_{f2} + b_{f2} \in \mathbb{R}^{N \times d}$",
        fontproperties=FONT_MED, fontsize=10.5, color=C_TEXT, va="center", ha="center", zorder=5,
    )

    # C2: Spatial Layer 1 + multi-hop
    fbox(ax, ax_c + 1.0, ay_c + 16.65, aw_c - 2.0, 3.45, fc=soft_c, ec="#FECACA", lw=0.95)
    step_label(ax, ax_c + 1.60, ay_c + 19.27, "C2", "空间一层降维去噪与 0/1/2 跳邻域平均（仅需 2 次稀疏图乘，无需特征分解）", PAL["red"][0])
    ax.text(
        ax_c + aw_c / 2, ay_c + 17.68,
        "邻域算子 " + r"$S=\tilde{A}_{\mathrm{spa}}$" + "   ·   " + r"$H^{(1)}=\mathrm{ReLU}(S X W_{p1}+b_{p1})$" + "   ·   0/1/2跳 " + r"$X_0=H^{(1)}W_{p2},\; X_1=SX_0,\; X_2=SX_1$",
        fontproperties=FONT_MED, fontsize=9.2, color=C_TEXT, va="center", ha="center", zorder=5,
    )

    # C3: 2nd-order Bernstein 3-band decomposition via two-pass smooth/detail split
    fbox(ax, ax_c + 1.0, ay_c + 10.90, aw_c - 2.0, 5.35, fc=soft_c, ec="#FECACA", lw=0.95)
    step_label(ax, ax_c + 1.60, ay_c + 15.45, "C3", "二阶 Bernstein 三频带拆解（两遍「平滑 P / 细节 Q」拆分：低频去噪 · 中频条带 · 高频保边）", PAL["red"][0])
    ax.text(
        ax_c + aw_c / 2, ay_c + 13.82,
        "平滑 " + r"$P = \frac{X_0 + X_1}{2}$" + "，细节 " + r"$Q = \frac{X_0 - X_1}{2}$" + r" $\;\Longrightarrow\;$ " + "一跳平滑 " + r"$SP = \frac{X_1 + X_2}{2}$" + "，一跳细节 " + r"$SQ = \frac{X_1 - X_2}{2}$",
        fontproperties=FONT_MED, fontsize=9.6, color=C_SUB, va="center", ha="center", zorder=5,
    )
    ax.text(
        ax_c + aw_c / 2, ay_c + 11.90,
        "低频 " + r"$B_0 = \frac{P+SP}{2} = \frac{X_0+2X_1+X_2}{4}$" + "   中频 " + r"$B_1 = \frac{P-SP}{2}+\frac{Q+SQ}{2} = \frac{X_0-X_2}{2}$" + "   高频 " + r"$B_2 = \frac{Q-SQ}{2} = \frac{X_0-2X_1+X_2}{4}$",
        fontproperties=FONT_MED, fontsize=9.2, color=C_TEXT, va="center", ha="center", zorder=5,
    )

    # C4: Node-Adaptive Gate (left main formula 1-line + right labeled parameter card)
    fbox(ax, ax_c + 1.0, ay_c + 4.75, aw_c - 2.0, 5.75, fc=soft_c, ec="#FECACA", lw=0.95)
    step_label(ax, ax_c + 1.60, ay_c + 9.75, "C4", "节点级自适应门控（6 维局部频带统计 + 高频自驱动防退化偏置 + 5% 均匀保底）", PAL["red"][0])

    # Left: Main formula (single crisp line with label above/prefix)
    ax.text(
        ax_c + 15.8, ay_c + 8.20,
        "三频带自适应权重（低 / 中 / 高）",
        fontproperties=FONT_MED, fontsize=8.1, color=PAL["red"][3], va="center", ha="center", zorder=5,
    )
    ax.text(
        ax_c + 15.8, ay_c + 6.70,
        r"$g_i = (1-\varepsilon)\,\mathrm{softmax}\!\left(\pi_0 + \eta[-h_i,0,h_i] + \kappa\tanh(\mathrm{MLP}_{\mathrm{gate}}(s_i))\right) + \frac{\varepsilon}{3}\mathbf{1}$",
        fontsize=9.6, color=C_TEXT, va="center", ha="center", zorder=5,
    )

    # Right: Clean white parameter & symbol definition card (4 labeled rows)
    rbox(ax, ax_c + 30.2, ay_c + 5.05, 18.8, 4.10, fc="#FFFFFF", ec="#FECACA", lw=0.85, r=0.45, zorder=4)
    c4_rx = ax_c + 30.75
    c4_rows = [
        (8.58, "强度占比", r"$r_{i,m}=\mathrm{RMS}(B_{m,i}),\; f_{i,m}=r_{i,m}/(r_{i,0}+r_{i,1}+r_{i,2})$"),
        (7.56, "方向对齐", r"$a_{i,m}=\cos(B_{m,i},X_{0,i}),\; s_i=[f_i,a_i]\!\in\!\mathbb{R}^6$"),
        (6.54, "高频/先验", r"$h_i=f_{i,1}+f_{i,2},\; \pi_0=(0.4,-0.2,-0.8)$"),
        (5.52, "门控超参", r"$\eta=0.5,\; \kappa=0.6,\; \varepsilon=0.05,\; \mathrm{MLP}:6\!\to\!12\!\to\!3$"),
    ]
    for ry, rlbl, rtxt in c4_rows:
        ax.text(c4_rx, ay_c + ry, rlbl, fontproperties=FONT_BOLD, fontsize=7.6, color=PAL["red"][3], va="center", ha="left", zorder=5)
        ax.text(c4_rx + 3.85, ay_c + ry, rtxt, fontsize=7.6, color=C_SUB, va="center", ha="left", zorder=5)

    # C5: DC Calibration + 1-hop Residual
    fbox(ax, ax_c + 1.0, ay_c + 0.70, aw_c - 2.0, 3.65, fc="#FFF5F5", ec=PAL["red"][0], lw=1.05)
    step_label(ax, ax_c + 1.60, ay_c + 3.55, "C5", "单位直流增益校准（保证均质区域幅值不漂移）+ 1 跳空间残差融合（混合比 0.30）", PAL["red"][0])
    ax.text(
        ax_c + aw_c / 2, ay_c + 1.92,
        "直流校准 " + r"$H_{\mathrm{spec}, i} = \frac{1}{g_{i,0}}\sum_{m=0}^{2} g_{i,m} B_{m,i}$" + "     ·     空间表征 " + r"$H_{\mathrm{spa}} = (1 - \rho) X_1 + \rho H_{\mathrm{spec}} + b_{p2} \in \mathbb{R}^{N \times d}$",
        fontproperties=FONT_MED, fontsize=10.0, color=C_TEXT, va="center", ha="center", zorder=5,
    )

    # --- Card Innovation 2 ---
    ax_2, ay_2, aw_2, ah_2 = 55.8, 20.6, 42.8, 27.0
    soft_2, _, tc_2 = card(ax, ax_2, ay_2, aw_2, ah_2, "amber", "★ 创新 2：低秩门控三视图注意力融合", badge="融合·跨模态交互")

    fbox(ax, ax_2 + 1.0, ay_2 + 19.60, aw_2 - 2.0, 4.35, fc=soft_2, ec="#FDE68A", lw=0.95)
    step_label(ax, ax_2 + 1.60, ay_2 + 23.02, "F1", "三视图 Token 序列构造（显式模态对齐，彻底取代黑盒 FiLM）", PAL["amber"][0])
    ax.text(
        ax_2 + aw_2 / 2, ay_2 + 21.02,
        "三视图序列 " + r"$T_i = \left[\mathrm{LN}(H_{\mathrm{spa}, i}),\;\; \mathrm{LN}(H_{\mathrm{fea}, i}),\;\; H_{\mathrm{sem}, i}\right] \in \mathbb{R}^{3 \times d}$",
        fontproperties=FONT_MED, fontsize=10.8, color=C_TEXT, va="center", ha="center", zorder=5,
    )

    fbox(ax, ax_2 + 1.0, ay_2 + 13.75, aw_2 - 2.0, 5.25, fc=soft_2, ec="#FDE68A", lw=0.95)
    step_label(ax, ax_2 + 1.60, ay_2 + 18.08, "F2", "4 头确定性视图自注意力（动态生成可解释 3×3 跨视图权重矩阵）", PAL["amber"][0])
    ax.text(
        ax_2 + aw_2 / 2, ay_2 + 15.65,
        "视图权重 " + r"$A_i^{(h)} = \mathrm{softmax}\!\left(\frac{Q_i^{(h)} (K_i^{(h)})^\top}{\sqrt{d_h}}\right) \in \mathbb{R}^{3 \times 3}$" + "   交互 " + r"$T_{\mathrm{attn}, i} = \mathrm{Concat}_{h=1}^{4}\!\left(A_i^{(h)} V_i^{(h)}\right) \in \mathbb{R}^{3 \times d}$",
        fontproperties=FONT_MED, fontsize=9.6, color=C_TEXT, va="center", ha="center", zorder=5,
    )

    fbox(ax, ax_2 + 1.0, ay_2 + 8.75, aw_2 - 2.0, 4.40, fc=soft_2, ec="#FDE68A", lw=0.95)
    step_label(ax, ax_2 + 1.60, ay_2 + 12.22, "F3", "按 Token 顺序展平为 3d 维，再投影拆分为门控项 G 与偏移项 V（各 2d 维）", PAL["amber"][0])
    ax.text(
        ax_2 + aw_2 / 2, ay_2 + 10.22,
        "门控/偏移 " + r"$[G_i \,\|\, V_i] = \mathrm{vec}_{\mathrm{row}}\!\left(T_{\mathrm{attn}, i}\right) W_{\mathrm{out}} + b_{\mathrm{out}} \in \mathbb{R}^{4d}$" + "   双图基线 " + r"$Z_{\mathrm{gcn}} = [H_{\mathrm{spa}} \,\|\, H_{\mathrm{fea}}]$",
        fontproperties=FONT_MED, fontsize=9.5, color=C_TEXT, va="center", ha="center", zorder=5,
    )

    fbox(ax, ax_2 + 1.0, ay_2 + 0.70, aw_2 - 2.0, 7.45, fc="#FFFBEB", ec=PAL["amber"][0], lw=1.05)
    step_label(ax, ax_2 + 1.60, ay_2 + 7.22, "F4", "有界门控残差更新（增益严格受限于 [0.5, 1.5]）与融合 MLP 降维", PAL["amber"][0])
    ax.text(
        ax_2 + aw_2 / 2, ay_2 + 4.95,
        "门控融合  " + r"$Z_{\mathrm{fused}} = Z_{\mathrm{gcn}} \odot \left(1 + 0.5\,\tanh(G)\right) + V$",
        fontproperties=FONT_MED, fontsize=11.4, color=C_TEXT, va="center", ha="center", zorder=5,
    )
    ax.text(
        ax_2 + aw_2 / 2, ay_2 + 2.30,
        "最终潜表示  " + r"$Z_{\mathrm{final}} = \mathrm{MLP}_{\mathrm{fuse}}(Z_{\mathrm{fused}}) \in \mathbb{R}^{N \times d}$",
        fontproperties=FONT_MED, fontsize=11.0, color=tc_2, va="center", ha="center", zorder=5,
    )

    # Arrows Row 1 -> Row 2 and C -> Innovation 2 (wider corridor 52.0 -> 55.8)
    arrow(ax, 23.5, ay_a - 0.1, 23.5, ay_c + ah_c + 0.1, color=PAL["blue"][0], lw=1.8)
    pill_tag(ax, 23.5, (ay_a + ay_c + ah_c) / 2, r"$X,\,\tilde{A}_{\mathrm{fea}},\,\tilde{A}_{\mathrm{spa}}$", fc="#EFF6FF", ec=PAL["blue"][0], tc=PAL["blue"][3], fs=8.0, is_math=True)

    arrow(ax, 76.8, ay_b - 0.1, 76.8, ay_2 + ah_2 + 0.1, color=PAL["purple"][0], lw=1.8)
    pill_tag(ax, 76.8, (ay_b + ay_2 + ah_2) / 2, r"$H_{\mathrm{sem}}$", fc="#FAF5FF", ec=PAL["purple"][0], tc=tc_b, fs=8.3, is_math=True)

    arrow(ax, ax_c + aw_c + 0.15, ay_c + ah_c * 0.50, ax_2 - 0.15, ay_2 + ah_2 * 0.50, color=PAL["red"][0], lw=1.8)
    pill_tag(ax, (ax_c + aw_c + ax_2) / 2, ay_c + ah_c * 0.50 + 1.45, r"$H_{\mathrm{spa}},\,H_{\mathrm{fea}}$", fc="#FEF2F2", ec=PAL["red"][0], tc=tc_c, fs=7.8, is_math=True)

    # =========================================================================
    # ROW 3: INNOVATION 3 (DEBIAS)  +  CARD D (ZINB & JOINT LOSS)  +  CARD E (INFERENCE)
    # =========================================================================
    ax_3, ay_3, aw_3, ah_3 = 1.4, 1.7, 36.8, 16.5
    soft_3, _, tc_3 = card(ax, ax_3, ay_3, aw_3, ah_3, "green", "★ 创新 3：双视图共识远端去偏对比", badge="全局·0 额外参数")

    fbox(ax, ax_3 + 1.0, ay_3 + 9.05, aw_3 - 2.0, 4.40, fc=soft_3, ec="#A7F3D0", lw=0.95)
    step_label(ax, ax_3 + 1.55, ay_3 + 12.60, "G1", "离线识别高置信远端同类（双视图 PCA 双向互近邻 k=48 + 远距过滤）", PAL["green"][0])
    ax.text(
        ax_3 + aw_3 / 2, ay_3 + 11.05,
        "共识同类集 " + r"$\mathcal{C} = \{(i,j) \mid j \in \mathcal{N}_{48}^{\mathrm{mut}}(X_{\mathrm{pca}}, i) \cap \mathcal{N}_{48}^{\mathrm{mut}}(S_{\mathrm{pca}}, i),$",
        fontproperties=FONT_MED, fontsize=9.4, color=C_TEXT, va="center", ha="center", zorder=5,
    )
    ax.text(
        ax_3 + aw_3 / 2, ay_3 + 9.75,
        "远距过滤 " + r"$\|p_i - p_j\|_2 > 3\,d_{\mathrm{ring}},\;\; A_{\mathrm{spa}, ij} = 0\}$",
        fontproperties=FONT_MED, fontsize=9.4, color=C_TEXT, va="center", ha="center", zorder=5,
    )

    fbox(ax, ax_3 + 1.0, ay_3 + 5.55, aw_3 - 2.0, 3.05, fc=soft_3, ec="#A7F3D0", lw=0.95)
    step_label(ax, ax_3 + 1.55, ay_3 + 7.75, "G2", "假负例掩蔽矩阵（仅撤除远端错误排斥，不强行拉近）", PAL["green"][0])
    ax.text(
        ax_3 + aw_3 / 2, ay_3 + 6.40,
        "负例掩码 " + r"$M^{\mathrm{neg}}_{ij} = 0\;\mathrm{if}\;(i,j)\in\mathcal{C}\;\mathrm{or}\;A_{\mathrm{spa},ij}=1,\;\; \mathrm{else}\;1$",
        fontproperties=FONT_MED, fontsize=9.6, color=C_TEXT, va="center", ha="center", zorder=5,
    )

    fbox(ax, ax_3 + 1.0, ay_3 + 0.70, aw_3 - 2.0, 4.40, fc="#ECFDF5", ec=PAL["green"][0], lw=1.05)
    step_label(ax, ax_3 + 1.55, ay_3 + 4.25, "G3", "去偏空间对比损失（基于潜表示余弦相似度激活概率）", PAL["green"][0])
    ax.text(
        ax_3 + aw_3 / 2, ay_3 + 2.35,
        "对比损失 " + r"$\mathcal{L}_{\mathrm{spa}}^{\mathrm{debias}} = -\frac{1}{2N^2}\sum_{i,j}\left[A_{\mathrm{spa}, ij}\log P_{ij} + M^{\mathrm{neg}}_{ij}\log(1 - P_{ij})\right]$",
        fontproperties=FONT_MED, fontsize=9.6, color=tc_3, va="center", ha="center", zorder=5,
    )
    ax.text(
        ax_3 + aw_3 / 2, ay_3 + 1.10,
        "相似概率 " + r"$P_{ij} = \sigma(\cos(Z_{\mathrm{final}, i},\, Z_{\mathrm{final}, j}))\;(i \neq j),\quad P_{ii} = \sigma(0) = \frac{1}{2}$",
        fontproperties=FONT_MED, fontsize=8.3, color=C_SUB, va="center", ha="center", zorder=5,
    )

    # --- Card D (ZINB & Joint Objective) ---
    ax_d, ay_d, aw_d, ah_d = 41.8, 1.7, 33.4, 16.5
    soft_d, _, tc_d = card(ax, ax_d, ay_d, aw_d, ah_d, "blue", "D. ZINB 重构与三重联合损失", badge="端到端训练")

    fbox(ax, ax_d + 1.0, ay_d + 9.00, aw_d - 2.0, 4.45, fc=soft_d, ec="#BFDBFE", lw=0.95)
    step_label(ax, ax_d + 1.55, ay_d + 12.60, "D1", "ZINB 表达重构（解码零膨胀分布参数，岭正则 0.05）", PAL["blue"][0])
    ax.text(
        ax_d + aw_d / 2, ay_d + 10.65,
        "重构损失 " + r"$\mathcal{L}_{\mathrm{ZINB}} = -\frac{1}{NF}\sum_{i,g}\log P_{\mathrm{ZINB}}(X_{ig};\,\pi_{ig},\theta_{ig},\mu_{ig}) + \frac{\lambda_r}{NF}\|\pi\|_F^2$",
        fontproperties=FONT_MED, fontsize=9.3, color=C_TEXT, va="center", ha="center", zorder=5,
    )

    fbox(ax, ax_d + 1.0, ay_d + 4.35, aw_d - 2.0, 4.20, fc=soft_d, ec="#BFDBFE", lw=0.95)
    step_label(ax, ax_d + 1.55, ay_d + 7.68, "D2", "双图通道去相关（按列 L2 归一化的跨视图相关矩阵）", PAL["blue"][0])
    ax.text(
        ax_d + aw_d / 2, ay_d + 5.95,
        "相关阵 " + r"$S_{\mathrm{corr}} = \hat{H}_{\mathrm{spa}}^\top \hat{H}_{\mathrm{fea}}$" + "   " + r"$\mathcal{L}_{\mathrm{DICR}} = \frac{1}{d}\sum_{k=1}^{d}(S_{\mathrm{corr},kk}-1)^2 + \frac{1}{d(d-1)}\sum_{k\neq l} S_{\mathrm{corr},kl}^2$",
        fontproperties=FONT_MED, fontsize=8.8, color=C_TEXT, va="center", ha="center", zorder=5,
    )

    fbox(ax, ax_d + 1.0, ay_d + 0.70, aw_d - 2.0, 3.20, fc="#EFF6FF", ec=PAL["blue"][0], lw=1.25)
    step_label(ax, ax_d + 1.55, ay_d + 3.10, "D3", "三重联合监督总目标（端到端更新编码与融合参数，LLM 冻结）", PAL["blue"][0])
    ax.text(
        ax_d + aw_d / 2, ay_d + 1.58,
        "总损失 " + r"$\mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{ZINB}} + \lambda_1\,\mathcal{L}_{\mathrm{spa}}^{\mathrm{debias}} + \lambda_2\,\mathcal{L}_{\mathrm{DICR}}$",
        fontproperties=FONT_MED, fontsize=11.0, color=tc_d, va="center", ha="center", zorder=5,
    )

    # --- Card E (Clustering & Spatial Refinement) ---
    ax_e, ay_e, aw_e, ah_e = 77.6, 1.7, 21.0, 16.5
    soft_e, _, tc_e = card(ax, ax_e, ay_e, aw_e, ah_e, "indigo", "E. 聚类与空间精修", badge="推理阶段")

    fbox(ax, ax_e + 0.9, ay_e + 9.95, aw_e - 1.8, 3.50, fc=soft_e, ec="#C7D2FE", lw=0.95)
    step_label(ax, ax_e + 1.45, ay_e + 12.60, "E1", "初始空间域聚类（标准 k-means++）", PAL["indigo"][0])
    ax.text(
        ax_e + aw_e / 2, ay_e + 11.00,
        "初始标签 " + r"$\hat{y}^{(0)} = \mathrm{KMeans}(Z_{\mathrm{final}},\, K)$",
        fontproperties=FONT_MED, fontsize=10.6, color=C_TEXT, va="center", ha="center", zorder=5,
    )

    fbox(ax, ax_e + 0.9, ay_e + 2.55, aw_e - 1.8, 6.85, fc="#EEF2FF", ec=PAL["indigo"][0], lw=1.05)
    step_label(ax, ax_e + 1.45, ay_e + 8.55, "E2", "k=15 物理邻域唯一众数精修", PAL["indigo"][0])
    ax.text(
        ax_e + aw_e / 2, ay_e + 6.55,
        "众数 " + r"$c^* = \arg\max_c \sum_{j \in \mathcal{N}_{15}^{\mathrm{phy}}(i)} \mathbb{I}(\hat{y}_j^{(0)} = c)$",
        fontproperties=FONT_MED, fontsize=9.8, color=C_TEXT, va="center", ha="center", zorder=5,
    )
    ax.text(
        ax_e + aw_e / 2, ay_e + 4.35,
        "精修 " + r"$\hat{y}_i = c^* \;\; (\mathrm{unique}\;c^*\;\mathrm{and}\;\hat{y}_i^{(0)} \neq c^*)$",
        fontproperties=FONT_MED, fontsize=8.8, color=tc_e, va="center", ha="center", zorder=5,
    )
    ax.text(
        ax_e + aw_e / 2, ay_e + 3.20,
        "平票或原标签已为最高票时保持原标签不变",
        fontproperties=FONT_REG, fontsize=7.6, color=C_SUB, va="center", ha="center", zorder=5,
    )

    rbox(ax, ax_e + 0.9, ay_e + 0.70, aw_e - 1.8, 1.40, fc="#F8FAFC", ec="#CBD5E1", lw=0.8, r=0.45, zorder=3)
    ax.text(
        ax_e + aw_e / 2, ay_e + 1.40,
        "主实验口径：训练与聚类严格同种子",
        fontproperties=FONT_MED, fontsize=7.7, color=C_SUB, va="center", ha="center", zorder=4,
    )

    # =========================================================================
    # CLEAN CORRIDOR ARROWS CONNECTING ROW 2 -> ROW 3
    # =========================================================================
    bus_y = 19.40
    ax.plot([68.0, 68.0], [ay_2 - 0.05, bus_y], color="#1E293B", lw=1.7, zorder=7)
    ax.plot([28.0, 68.0], [bus_y, bus_y], color="#1E293B", lw=1.7, zorder=7)
    arrow(ax, 28.0, bus_y, 28.0, ay_3 + ah_3 + 0.1, color="#1E293B", lw=1.7)
    arrow(ax, 68.0, bus_y, 68.0, ay_d + ah_d + 0.1, color="#1E293B", lw=1.7)
    pill_tag(ax, 68.0, bus_y + 0.02, r"$Z_{\mathrm{final}}$", fc="#FFFFFF", ec="#1E293B", tc=C_TEXT, fs=8.6, is_math=True)

    # Dashed Inference arrow from Innovation 2 -> E
    ax.plot([88.1, 88.1], [ay_2 - 0.05, bus_y], color=PAL["indigo"][0], lw=1.65, ls="--", zorder=7)
    arrow(ax, 88.1, bus_y, 88.1, ay_e + ah_e + 0.1, color=PAL["indigo"][0], lw=1.65, ls="--")
    pill_tag(ax, 88.1, bus_y + 0.02, "推理阶段", fc="#EEF2FF", ec=PAL["indigo"][0], tc=tc_e, fs=7.8, is_math=False)

    # Dashed DICR arrow from C -> D
    arrow(ax, 46.8, ay_c - 0.05, 46.8, ay_d + ah_d + 0.1, color=PAL["blue"][0], lw=1.45, ls="--")
    pill_tag(ax, 46.8, bus_y + 0.02, r"$H_{\mathrm{spa}}, H_{\mathrm{fea}} \to \mathcal{L}_{\mathrm{DICR}}$", fc="#EFF6FF", ec=PAL["blue"][0], tc=tc_d, fs=7.5, is_math=True)

    # Short dashed loss arrow from Innovation 3 -> D (wider corridor 38.2 -> 41.8)
    arrow(ax, ax_3 + aw_3 + 0.15, ay_3 + 2.30, ax_d - 0.15, ay_d + 2.30, color=PAL["green"][0], lw=1.7, ls="--")
    pill_tag(ax, (ax_3 + aw_3 + ax_d) / 2, ay_3 + 3.65, r"$\mathcal{L}_{\mathrm{spa}}^{\mathrm{debias}}$", fc="#ECFDF5", ec=PAL["green"][0], tc=tc_3, fs=8.0, is_math=True)

    # Subtle bottom footnote
    ax.text(
        50.0, 0.72,
        "符号约定：r = 64 专指低秩语义瓶颈维度，物理邻域中位环间距记为 d_ring（无符号冲突）；N 为 spot 数量，F 为高变基因数，d 为潜表示维度，K 为空间域类别数。",
        fontproperties=FONT_REG, fontsize=8.1, color=C_MUTED, va="center", ha="center", zorder=4,
    )

    for ext in ("png", "pdf", "svg"):
        out = OUT_DIR / f"SliceST_method_formulas_zh.{ext}"
        fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.18, facecolor=BG_CANVAS)
        print("Saved:", out)
    plt.close(fig)


if __name__ == "__main__":
    main()
