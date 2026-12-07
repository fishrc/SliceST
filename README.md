# SliceST

**SliceST** (**S**pectral-Adaptive **L**LM-Guided **I**dentification with **C**onsensus-Debiased **E**mbeddings for **S**patial **T**ranscriptomics) 是一个面向空间转录组空间域识别的轻量级端到端图表示学习框架。

借助冻结大语言模型（`Qwen3-4B`）为基因符号注入生物医学先验，SliceST 同时解决空间图学习中的三个底层瓶颈：

1. **近处保边：节点自适应多频带谱滤波（`NodeAdaptiveBernsteinLayer`）**
   用二阶 Bernstein 多项式将空间图信号无损拆解为低通（$`B_0`$）、带通（$`B_1`$）与高通（$`B_2`$）三个频带，结合先验、局部高频能量自驱动与轻量门控网络，让每个 spot 自适应决定“去噪”与“保边”的比例，并做单位直流增益校准。
2. **跨模态融合：低秩门控三视图注意力（`TriViewSemanticAttention`）**
   对冻结语义做 1 跳空间去噪（$`\alpha_{\mathrm{ctx}} = 0.5`$）与低秩瓶颈（$`r = 64`$）投影，与空间、表达两视图构成长度为 3 的 Token 序列，经 4 头自注意力显式交互，再以有界门控残差融合。相比 FiLM 调制头削减约 **88%** LLM 融合参数量，且 $`3 \times 3`$ 视图注意力可解释。
3. **远处去偏：双视图共识远端假负去偏（`ConsensusDebiaser`）**
   在基因表达 PCA 与 LLM 语义 PCA 两个视图中同时寻找 $`k = 48`$ 双向互近邻、且物理距离超过 $`3\,d_{\mathrm{ring}}`$ 的远端同类对，将其从空间对比损失的负样本排斥掩码中剔除（零额外参数）。

> 语义来源：SemST 官方提取的 `Qwen/Qwen3-4B-Thinking-2507` 2560 维 spot 级嵌入，训练全程冻结。

---

## 模型架构与公式对照图

![SliceST 模型架构图](doc/SliceST_Architecture_ZH.jpg)

| 文件 | 说明 |
| :--- | :--- |
| [doc/SliceST_Architecture_ZH.jpg](doc/SliceST_Architecture_ZH.jpg) / [PDF](doc/SliceST_Architecture_ZH.pdf) | 模型架构图（中文 v3.0，源码 [doc/draw_slicest.py](doc/draw_slicest.py)） |
| [doc/SliceST_Architecture_EN.jpg](doc/SliceST_Architecture_EN.jpg) / [PDF](doc/SliceST_Architecture_EN.pdf) | 模型架构图（英文 v3.0） |
| [doc/SliceST_method_formulas_zh.png](doc/SliceST_method_formulas_zh.png) / [PDF](doc/SliceST_method_formulas_zh.pdf) | 方法流程与核心公式对照图（中文，另有 `.svg`，源码 [doc/draw_method_formulas.py](doc/draw_method_formulas.py)） |

---

## 方法流程详述

1. **多模态输入与构图**：输入基因表达矩阵 $`X`$、空间坐标 $`(x_i, y_i)`$ 与冻结 `Qwen3-4B` 离线语义 $`H_{\mathrm{llm}} \in \mathbb{R}^{N \times 2560}`$，构建加自环并经行归一化的空间邻接图 $`\tilde{A}_{\mathrm{spa}}`$ 与表达特征图 $`\tilde{A}_{\mathrm{fea}}`$。

2. **语义邻域去噪与低秩瓶颈**（$`\alpha_{\mathrm{ctx}} = 0.5`$，低秩 $`r = 64`$）：

$$
\tilde{H}_{\mathrm{llm}} = (1 - \alpha_{\mathrm{ctx}}) H_{\mathrm{llm}} + \alpha_{\mathrm{ctx}} \tilde{A}_{\mathrm{spa}} H_{\mathrm{llm}}
$$

再经 $`2560 \to 64 \to d`$ 低秩瓶颈映射为语义 Token $`H_{\mathrm{sem}}`$。

3. **双图特征编码**：表达图分支经两层 GCN 输出 $`H_{\mathrm{fea}}`$；空间分支在第一层空间投影得到 $`X_0`$ 后，记 $`S = \tilde{A}_{\mathrm{spa}}`$、$`X_1 = S X_0`$、$`X_2 = S X_1`$，对 $`X_0`$ 连续做两遍「平滑 $`P = (X_0+X_1)/2`$ / 细节 $`Q = (X_0-X_1)/2`$」拆分，即得到二阶 Bernstein 三频带：

$$
B_0 = \frac{P + SP}{2} = \frac{X_0 + 2X_1 + X_2}{4}, \qquad
B_1 = \frac{P - SP}{2} + \frac{Q + SQ}{2} = \frac{X_0 - X_2}{2}, \qquad
B_2 = \frac{Q - SQ}{2} = \frac{X_0 - 2X_1 + X_2}{4}
$$

随后对每个 spot 提取 6 维局部统计 $`s_i = [f_{i,0}, f_{i,1}, f_{i,2},\; a_{i,0}, a_{i,1}, a_{i,2}]`$（其中 $`f_{i,m}`$ 为三频带均方根强度占比，$`a_{i,m} = \cos(B_{m,i}, X_{0,i})`$ 为与原始特征的方向对齐度，中高频总占比 $`h_i = f_{i,1} + f_{i,2}`$），经节点自适应门控（$`\pi_0=(0.4,-0.2,-0.8)`$、$`\eta=0.5`$、$`\kappa=0.6`$、$`\varepsilon=0.05`$）与单位直流增益校准（与 1 跳响应按 $`\rho = 0.30`$ 残差混合）输出 $`H_{\mathrm{spa}}`$：

$$
g_i = (1 - \varepsilon)\,\mathrm{softmax}\!\left(\pi_0 + \eta\,[-h_i,\, 0,\, h_i] + \kappa\,\tanh(\mathrm{MLP}_{\mathrm{gate}}(s_i))\right) + \frac{\varepsilon}{3}\,\mathbf{1}, \qquad
H_{\mathrm{spec}, i} = \frac{1}{g_{i,0}}\sum_{m=0}^{2} g_{i,m} B_{m,i}
$$

4. **低秩门控三视图注意力融合**：构造三视图序列并经 4 头视图自注意力交互，投影拆分为门控项 $`G`$ 与偏移项 $`V`$，再做有界门控残差更新并经融合 MLP 输出最终潜表示 $`Z_{\mathrm{final}}`$：

$$
T_i = \big[\mathrm{LN}(H_{\mathrm{spa}, i}),\; \mathrm{LN}(H_{\mathrm{fea}, i}),\; H_{\mathrm{sem}, i}\big], \qquad Z_{\mathrm{fused}} = Z_{\mathrm{gcn}} \odot \big(1 + 0.5\tanh(G)\big) + V
$$

5. **联合训练目标**：

$$
\mathcal{L} = \mathcal{L}_{\mathrm{ZINB}} + \lambda_1 \mathcal{L}_{\mathrm{spa}}^{\mathrm{debias}} + \lambda_2 \mathcal{L}_{\mathrm{DICR}}
$$

6. **推理与空间精修**：对 $`Z_{\mathrm{final}}`$ 执行 K-means 聚类，再以 $`k = 15`$ 物理近邻唯一众数投票（平票保留原标签）输出最终空间域划分。

---

## 目录结构

```text
SliceST/
├── slicest/
│   ├── __init__.py      # 包导出接口
│   ├── config.py        # 16 个数据集预设（12 DLPFC + HBC/MBA/ME/MVC）与模型超参数
│   ├── data.py          # 缓存数据加载与冻结 LLM 语义提取工具
│   ├── debias.py        # 双视图共识远端假负去偏模块（0 额外参数）
│   ├── losses.py        # ZINB 重构、空间对比与 DICR 去相关损失
│   ├── metrics.py       # ARI/NMI/边界 F1/小域召回与 k=15 物理邻域精修
│   ├── model.py         # SliceST 主干（双图 GCN + 频谱层 + 三视图注意力 + ZINB）
│   └── spectral.py      # 节点自适应二阶 Bernstein 多频带谱滤波层
├── doc/
│   ├── SliceST_Architecture_ZH.{jpg,pdf}       # 中文架构图 v3.0
│   ├── SliceST_Architecture_EN.{jpg,pdf}       # 英文架构图 v3.0
│   ├── draw_slicest.py                         # 架构图矢量绘图源码
│   ├── SliceST_method_formulas_zh.{png,pdf,svg}# 方法与公式对照图
│   ├── draw_method_formulas.py                 # 公式对照图矢量绘图源码
│   └── clustering_and_dynamics_report.md       # 30 种子主实验与数学分析报告
├── train.py             # 确定性端到端训练与推理入口
├── requirements.txt     # 依赖清单
└── README.md
```

---

## 快速开始

```bash
pip install -r requirements.txt   # PyTorch >= 2.1, scikit-learn >= 1.3

CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python train.py --dataset 151508 --seeds 100 101 102 --output outputs/slicest
```

默认读取数据缓存（`--cache-root`）`/home/liangtao/research/me/full_auto/input_cache` 与语义矩阵（`--sem-root`）`/home/liangtao/research/SemST/data/npys`。

输出位于 `outputs/slicest/<dataset>/seed_<seed>/`：
* `result.json`：ARI 轨迹、最优轮指标（`best` 与精修后 `best_refined`）及去偏纯度审计
* `best.npz`：`ids`、`prediction`、`prediction_refined`、潜表示 `z`、`spectral_gate`、`view_attn`
* `best_model.pt`：最优轮模型权重（加 `--no-save-ckpt` 可跳过）
