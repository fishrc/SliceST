# SliceST 模型架构图与论文图注指南（严谨修订版 v3.1）

以下展示了按 9 处学术严谨性要求精准修订并同步更新归一化特征图记号（$\tilde{A}_{\text{fea}}$）后的 **SliceST** 架构图（采用 Apple 原生 **SF Pro** 与 **苹方 PingFang SC** 字体排版）：

### 英文期刊版（EN）
![SliceST Architecture (English SCI Journal Version)](SliceST_Architecture_EN.png)

### 中文大论文版（ZH）
![SliceST 整体架构图（中文大论文/顶刊版）](SliceST_Architecture_ZH.png)

---

## 导出文件清单（无损矢量 PDF / SVG + 340 DPI PNG + 轻量 JPG）

所有最新文件均保存在当前 `doc/` 目录：

| 版本 | 矢量 PDF（LaTeX 直接插入） | 矢量 SVG（Illustrator / Visio 可编辑） | 高清 PNG（340 DPI，Word / PPT） | 轻量 JPG（README 预览） |
| :--- | :--- | :--- | :--- | :--- |
| **英文期刊版 (EN)** | [SliceST_Architecture_EN.pdf](SliceST_Architecture_EN.pdf) | [SliceST_Architecture_EN.svg](SliceST_Architecture_EN.svg) | [SliceST_Architecture_EN.png](SliceST_Architecture_EN.png) | [SliceST_Architecture_EN.jpg](SliceST_Architecture_EN.jpg) |
| **中文大论文版 (ZH)** | [SliceST_Architecture_ZH.pdf](SliceST_Architecture_ZH.pdf) | [SliceST_Architecture_ZH.svg](SliceST_Architecture_ZH.svg) | [SliceST_Architecture_ZH.png](SliceST_Architecture_ZH.png) | [SliceST_Architecture_ZH.jpg](SliceST_Architecture_ZH.jpg) |
| **源码与字重** | [draw_slicest.py](draw_slicest.py) ｜ `fonts/`（已加入 `.gitignore`） | | | |

> [!TIP]
> 在 LaTeX 双栏论文中插入时，推荐使用 `\includegraphics[width=\textwidth]{SliceST_Architecture_EN.pdf}`，所有公式、跳线桥弧（line-hop arc）与 3D 体素张量均为纯矢量图元。直接运行 `python3 doc/draw_slicest.py` 即可在 `doc/` 下重新生成全套图件。

---

## 同步修订后的论文图注模板（Figure Captions）

### English Caption
> **Figure 1. Overview of the SliceST framework.** **(a)** Multi-view slice inputs across spots $S_1 \dots S_N$: top expressed gene symbols, gene expression matrix $X$, and spatial coordinates $(x_i, y_i)$. **(b)** Semantic denoising and low-rank bottleneck: offline spot gene semantics $H_{\text{llm}}$ extracted from frozen **Qwen3-4B** undergo 1-hop spatial smoothing ($\alpha = 0.5$) via $\tilde{A}_{\text{spa}}$ and rank-$64$ bottleneck projection with a final LayerNorm to obtain $H_{\text{sem}}$ ($-88\%$ fusion parameters). **(c)** Dual-graph encoding with a 2-layer feature GCN ($\text{GCN}_{\text{fea}}$) on $\tilde{A}_{\text{fea}}$ and **Module 1 (Node-Adaptive Spectral Encoder)**, where $(X, \tilde{A}_{\text{spa}})$ enter `SGCN-1` followed by a 2nd-order Bernstein filter bank ($B_0$ low, $B_1$ band, $B_2$ high), spot-adaptive spectral gating with unit DC calibration $(\sum_m g_m B_m)/g_0$, and a 1-hop spatial residual. **(d)** In **Module 2 (Gated Tri-View Attention)**, token stack $T_i = [\text{LN}_{\text{spa}}(H_{\text{spa},i}), \text{LN}_{\text{fea}}(H_{\text{fea},i}), H_{\text{sem},i}]$ interacts via 4-head view self-attention ($3\times 3$ matrix $A_{\text{view}}$), flattened across views and projected into gate $G$ and shift $V$ for bounded gated residual modulation ($\text{gain} \in [0.5, 1.5]$) of $Z_{\text{gcn}}$, followed by a Fusion MLP ($2d \to d$) to produce $Z_{\text{final}}$. End-to-end training jointly optimizes ZINB reconstruction ($\mathcal{L}_{\text{ZINB}}$), cross-view decorrelation ($\mathcal{L}_{\text{DICR}}$), and **Module 3 (Consensus-Debiased Contrast, $\mathcal{L}_{\text{spa}}^{\text{debias}}$)**, which masks out far-field false negatives ($d_{ij} > 3d_{\text{ring}}$) identified offline via mutual $k$-NN ($k=48$) between Gene PCA and LLM PCA. **(e)** During inference, $Z_{\text{final}}$ is clustered by K-means and refined via spatial $k$-NN mode voting ($k=15$).

### 中文图注
> **图 1：SliceST 整体模型架构图。** **(A)** 多模态切片输入（位点 $S_1 \dots S_N$）：包含高表达基因文本、基因表达矩阵 $X$ 与空间坐标 $(x_i, y_i)$。**(B)** 空间邻域语义去噪与低秩瓶颈：利用离线冻结的 **Qwen3-4B** 提取生信提示词引导的基因语义 $H_{\text{llm}}$，结合归一化空间图 $\tilde{A}_{\text{spa}}$ 执行 1 跳邻域去噪（$\alpha=0.5$），再经 $r=64$ 低秩瓶颈投影，最后一层 LayerNorm 输出 $H_{\text{sem}}$（融合参数量削减 $88\%$）。**(C)** 双图特征编码：包含基于归一化特征图 $\tilde{A}_{\text{fea}}$ 的表达特征图分支 $\text{GCN}_{\text{fea}}$ 与**创新 1（节点自适应频谱空间编码器）**，后者将 $(X, \tilde{A}_{\text{spa}})$ 送入首层空间图卷积 `SGCN-1`，经二阶 Bernstein 滤波器拆解低频 $B_0$、中频 $B_1$ 与高频 $B_2$，执行节点自适应门控与直流增益校准 $(\sum_m g_m B_m)/g_0$ 并叠加 1 跳空间残差输出 $H_{\text{spa}}$。**创新 2（低秩门控三视图注意力融合）**对三视图序列 $T_i=[\text{LN}_{\text{spa}}(H_{\text{spa},i}), \text{LN}_{\text{fea}}(H_{\text{fea},i}), H_{\text{sem},i}]$ 执行 4 头视图自注意力交互（$3\times 3$ 方阵 $A_{\text{view}}$），按视图展平并投影拆分为门控 $G$ 与偏移 $V$ 对 $Z_{\text{gcn}}$ 作有界增益（$[0.5, 1.5]$）调制，再经融合 MLP（$2d \to d$）输出最终潜表示 $Z_{\text{final}}$。**(D)** 联合训练阶段融合 ZINB 解码器损失 $\mathcal{L}_{\text{ZINB}}$（预测零膨胀 $\pi$、离散度 $\theta$、均值 $\mu$）、跨视图去相关损失 $\mathcal{L}_{\text{DICR}}$ 以及**创新 3（双视图共识远端去偏对比损失 $\mathcal{L}_{\text{spa}}^{\text{debias}}$）**——训练前基于 $X$、$H_{\text{llm}}$ 与 $(x_i, y_i)$ 离线求取双向互近邻（$k=48$）并结合远距过滤（$d_{ij} > 3d_{\text{ring}}$）掩蔽假负例点对。**(E)** 推理阶段对 $Z_{\text{final}}$ 执行 K-means 初始聚类与邻域众数精修（$k=15$），输出边界清晰连贯的空间域划分结果。
