# SliceST

**SliceST** (**S**pectral-Adaptive **L**LM-Guided **I**dentification with **C**onsensus-Debiased **E**mbeddings for **S**patial **T**ranscriptomics) 是一个面向空间转录组空间域识别的轻量级端到端图表示学习框架。

借助冻结大语言模型（Qwen3-4B）为基因符号注入生物医学先验，SliceST 同时解决空间图学习中的三个底层瓶颈：

1. **近处防糊边界：节点自适应多频带谱滤波（`NodeAdaptiveBernsteinLayer`）**
   用二阶 Bernstein 多项式将空间图信号无损拆解为低通（$B_0$）、带通（$B_1$）与高通（$B_2$）三个频带，结合先验、局部高频能量自驱动与轻量门控网络，让每个 spot 自适应决定“去噪”与“保边”的比例，并做直流增益校准。
2. **语义融合：低秩门控三视图注意力（`TriViewSemanticAttention`，取代 FiLM）**
   对冻结语义做 1 跳空间去噪与低秩瓶颈（$r=64$）投影，与空间、表达两视图构成长度为 3 的 Token 序列，经 4 头自注意力显式交互，再以有界门控残差融合。LLM 融合参数量相比 FiLM 减少约 88%，且 $3\times3$ 视图注意力可解释。
3. **远处防拆同类：双视图共识远端假负去偏（`ConsensusDebiaser`）**
   在基因表达 PCA 与 LLM 语义 PCA 两个视图中同时寻找 $k=48$ 双向互近邻、且物理距离超过 $3\times$ 一圈邻域间距的远端同类对，将其从空间对比损失的负样本排斥掩码中剔除（不引入额外参数）。

> 语义来源：SemST 官方提取的 `Qwen/Qwen3-4B-Thinking-2507` 2560 维 spot 级嵌入，训练全程冻结。

---

## 模型架构

模型架构图（v3.0 中英文矢量版）与方法公式对照图：

| 文件 | 说明 |
| :--- | :--- |
| [doc/SliceST_Architecture_ZH.jpg](doc/SliceST_Architecture_ZH.jpg) / [PDF](doc/SliceST_Architecture_ZH.pdf) | 模型架构图（中文 v3.0，源码 [doc/draw_slicest.py](doc/draw_slicest.py)） |
| [doc/SliceST_Architecture_EN.jpg](doc/SliceST_Architecture_EN.jpg) / [PDF](doc/SliceST_Architecture_EN.pdf) | 模型架构图（英文 v3.0） |
| [doc/SliceST_method_formulas_zh.png](doc/SliceST_method_formulas_zh.png) / [PDF](doc/SliceST_method_formulas_zh.pdf) | 方法流程与核心公式对照图（中文，另有 `.svg`，源码 [doc/draw_method_formulas.py](doc/draw_method_formulas.py)） |

```mermaid
flowchart LR
    X["基因表达 X"] --> SGCN1
    X --> FGCN["特征图分支 GCN_fea"]
    LLM["冻结 Qwen3-4B 语义 H_llm"] --> DEN["1 跳空间语义去噪 + 低秩瓶颈 r=64"]

    subgraph ASSE["节点自适应频谱空间编码器"]
        SGCN1["空间投影层"] --> SPEC["二阶 Bernstein 三频带 + 节点门控 + 直流校准"]
    end

    SPEC --> TRI["三视图 Token [Spa, Fea, Sem]"]
    FGCN --> TRI
    DEN --> TRI
    TRI --> ATT["4 头视图自注意力 + 有界门控残差"]
    ATT --> Z["潜表示 Z"]

    Z --> ZINB["ZINB 重构损失"]
    Z --> SPA["共识去偏空间对比"]
    SPEC --> DICR["双分支去相关 DICR"]
    FGCN --> DICR
    Z --> KM["K-means"]
    KM --> REF["k=15 物理邻域众数精修"]
```

---

## 方法流程详述

### 1. 模型输入
1. **基因表达矩阵 $X$**：用于构建表达相似性图 $A_{\text{fea}}$（特征 KNN 图）。
2. **空间坐标 $(x_i, y_i)$**：用于构建空间邻接图 $A_{\text{spa}}$（加自环并行归一化为 $\tilde{A}_{\text{spa}}$）。
3. **高表达基因文本**：每个 spot 的高表达基因名列表，套入生信 Prompt 后由冻结 LLM 离线编码为 $H_{\text{llm}} \in \mathbb{R}^{N \times 2560}$。

### 2. 语义邻域去噪与低秩瓶颈
* 1 跳空间邻域去噪（$\alpha_{\text{ctx}}=0.5$）：$\tilde{H}_{\text{llm}} = (1-\alpha_{\text{ctx}})H_{\text{llm}} + \alpha_{\text{ctx}}\tilde{A}_{\text{spa}}H_{\text{llm}}$
* 低秩瓶颈：$\text{Linear}(2560\!\to\!64)\to\text{LN}\to\text{GELU}\to\text{Linear}(64\!\to\!d)\to\text{LN}$，得到语义 Token $H_{\text{sem}}$。

### 3. 双图特征编码
* **表达特征图分支**：在 $A_{\text{fea}}$ 上经两层 GCN 得到 $H_{\text{fea}}$。
* **节点自适应频谱空间编码器**：第一层空间投影后，用二阶 Bernstein 滤波器组将信号拆为 $B_0$（低频去噪）、$B_1$（中频条带）、$B_2$（高频保边）；每个 spot 依据三频带能量占比与余弦对齐度动态预测权重 $(g_0, g_1, g_2)$，加权求和后除以 $g_0$ 做直流增益校准，再与 1 跳聚合按 $\rho=0.3$ 残差混合，得到 $H_{\text{spa}}$。

### 4. 低秩门控三视图注意力融合
* 三视图 Token：$T_i = [\text{LN}(H_{\text{spa},i}),\ \text{LN}(H_{\text{fea},i}),\ H_{\text{sem},i}]$。
* 4 头自注意力得到每个 spot 的 $3\times3$ 视图权重 $A_{\text{view}}$，输出拆分为门控项 $G$ 与偏移项 $V$。
* 有界门控残差：$Z_{\text{fused}} = Z_{\text{gcn}} \odot (1 + 0.5\tanh G) + V$，其中 $Z_{\text{gcn}}=[H_{\text{spa}}\|H_{\text{fea}}]$；再经融合 MLP 得到 $Z_{\text{final}}$。

### 5. 训练目标
$$\mathcal{L} = \mathcal{L}_{\text{ZINB}} + \lambda_1 \mathcal{L}_{\text{spa}}^{\text{debias}} + \lambda_2 \mathcal{L}_{\text{DICR}}$$
1. **$\mathcal{L}_{\text{ZINB}}$**：零膨胀负二项解码器重构表达矩阵。
2. **$\mathcal{L}_{\text{spa}}^{\text{debias}}$**：空间对比损失，负样本掩码中已剔除双视图互近邻识别出的远端假负例。
3. **$\mathcal{L}_{\text{DICR}}$**：约束 $H_{\text{spa}}$ 与 $H_{\text{fea}}$ 的特征通道去冗余。

### 6. 推理与空间精修
在 $Z_{\text{final}}$ 上运行 K-means 得到初始划分，再对每个 spot 统计其 $k=15$ 个物理近邻的标签：仅当存在**唯一最高票**类别且与当前标签不同时才替换，平票保持原标签。

---

## 目录结构

```text
SliceST/
├── slicest/
│   ├── config.py        # 数据集预设（DLPFC/HBC/MBA/ME/MVC）与模型配置
│   ├── data.py          # 缓存数据加载与冻结 LLM 语义提取工具
│   ├── debias.py        # 双视图共识远端假负去偏（debias/positive/random/none）
│   ├── losses.py        # ZINB、空间对比与 DICR 损失
│   ├── metrics.py       # ARI/NMI/边界 F1/小域召回与空间邻域精修
│   ├── model.py         # SliceST 主干（SGCN + Spectral + FGCN + 三视图注意力 / FiLM + ZINB）
│   └── spectral.py      # 节点自适应二阶 Bernstein 多频带滤波层
├── scripts/             # 语义抽取与 LLM 推理先验等实验脚本
├── doc/                 # 架构图、公式对照图与实验报告
├── train.py             # 确定性端到端训练与消融 CLI 入口
├── requirements.txt
└── README.md
```

实验报告：
* [doc/clustering_and_dynamics_report.md](doc/clustering_and_dynamics_report.md)：30 种子主结果、聚类方法对比、潜空间几何与训练动力学分析
* [doc/fsm_replacement_report.md](doc/fsm_replacement_report.md)：FiLM 替代方案对比

---

## 环境与数据准备

```bash
pip install -r requirements.txt   # PyTorch >= 2.1, scikit-learn >= 1.3
```

默认读取：
* 数据缓存（`--cache-root`）：`/home/liangtao/research/me/full_auto/input_cache`
* 语义矩阵（`--sem-root`）：`/home/liangtao/research/SemST/data/npys`

如需用其他大模型重新提取语义，可调用 `slicest.data.extract_llm_embeddings`。

---

## 快速开始

### 1. 运行最终版 SliceST

`train.py` 与 `slicest/config.py` 已默认配置为最终版 SliceST（`--llm-mode tri_attn --tri-attn-rank 64 --tri-attn-heads 4 --sem-ctx-alpha 0.50 --refine-k 15`），直接运行即可：

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python train.py --dataset 151508 --seeds 100 101 102 --output outputs/slicest
```

输出位于 `outputs/slicest/<dataset>/seed_<seed>/`：
* `result.json`：ARI 轨迹、最优轮指标（ARI / NMI / 边界 F1 / 小域召回）、`best_refined`（精修后指标）与去偏统计
* `best.npz`：`ids`、`prediction`、`prediction_refined`、潜表示 `z`、`spectral_gate`、`view_attn`
* `best_model.pt`：最优轮模型权重（加 `--no-save-ckpt` 可跳过）

训练与 K-means 使用同一个 `seed`（严格同种子口径）。

### 2. 消融实验

```bash
# 基线（关闭 spectral 与 debias）
python train.py --dataset 151508 --seeds 100 --no-spectral --no-debias --output outputs/baseline

# 仅节点自适应谱滤波 / 仅远端去偏
python train.py --dataset 151508 --seeds 100 --no-debias --output outputs/spectral_only
python train.py --dataset 151508 --seeds 100 --no-spectral --output outputs/debias_only

# 语义融合方式对照：FiLM（旧）/ 三视图注意力（最终版）/ 不用 LLM
python train.py --dataset 151508 --seeds 100 --llm-mode fsm --output outputs/film
python train.py --dataset 151508 --seeds 100 --llm-mode tri_attn --tri-attn-rank 64 --output outputs/tri_attn
python train.py --dataset 151508 --seeds 100 --no-llm --output outputs/no_llm
```
