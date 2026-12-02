# SliceST

**SliceST** (**S**pectral-Adaptive **L**LM-Guided **I**dentification with **C**onsensus-Debiased **E**mbeddings for **S**patial **T**ranscriptomics) 是一个面向空间转录组空间域识别的轻量级端到端图表示学习框架。

在利用大语言模型（LLM）赋予基因符号生物学语义的基础上，SliceST 同时修复了传统双图框架中一对对称的结构偏差——**近处防糊边界 + 远处防拆同类**：

1. **近处纠偏：节点自适应多频带谱滤波（`NodeAdaptiveBernsteinLayer`）**
   用二阶 Bernstein 多项式将空间图信号无损拆解为低通（$B_0$）、带通（$B_1$）与高通（$B_2$）三个频带，结合先验、局部高频能量自驱动与轻量门控网络，让每个 spot 自适应决定“磨皮去噪”与“锐化保边”的比例，并进行直流增益校准。
2. **远处纠偏：双视图共识远端假负去偏（`ConsensusDebiaser`）**
   在基因表达与 LLM 语义双空间的 32 维表征中同时寻找 $k=48$ 双向互近邻、且物理距离超过 $3\times$ 一圈邻域间距的远端同类对，将其从空间对比损失的负样本排斥掩码中剔除（不引入额外参数或迭代求解器）。

---

## 模型架构

```mermaid
flowchart LR
    X["基因表达矩阵 X"] --> SGCN1
    X --> FGCN["特征图分支 FGCN"]
    LLM["冻结 LLM 基因语义 S"] --> FiLM["FiLM 语义仿射调制"]

    subgraph ASSE["自适应频谱空间编码器 (Adaptive Spectral Spatial Encoder)"]
        SGCN1["初始空间投影层 (Graph Projection)"] --> SPEC["节点自适应多频带谱滤波层 (Bernstein Spectral)"]
    end

    SPEC --> CAT["双分支拼接"]
    FGCN --> CAT
    CAT --> FiLM
    FiLM --> Z["融合潜表示 Z"]

    Z --> ZINB["ZINB 重构损失"]
    Z --> SPA["共识去偏空间对比 (debias)"]
    SPEC --> DICR["双分支去相关 (DICR)"]
    FGCN --> DICR
    Z --> KM["K-means 空间域划分"]
```

---

## 方法流程详述

### 1. 模型输入
每张组织切片提供三类输入信息：
1. **基因表达矩阵 $X$**：记录每个 spot 上高变基因的表达数值，用于构建基因表达相似性图 $A_{\text{fea}}$（特征 KNN 图）。
2. **空间坐标 $(x_i, y_i)$**：记录每个 spot 的物理位置，用于构建空间邻接图 $A_{\text{spa}}$。
3. **高表达基因文本**：为每个 spot 提取表达量最高的前 $K$ 个基因名并按序拼接为文本列表（如 `Spot 1: Hsp90ab1, Lrba, Igf2...`）。

### 2. 冻结大模型语义分支（LLM Semantic Branch）
* 将高表达基因文本套入生信提示词（Prompt）送入**冻结的开源大语言模型（如 Qwen3）**，对最后一层隐藏状态做非 padding 平均池化，离线提取 spot 级语义向量 $H_{\text{llm}}$（训练过程中不微调大模型）。
* $H_{\text{llm}}$ 经语义投影头与调制 MLP 生成仿射参数矩阵 $Z_{\text{mod}}$，拆分为逐通道缩放系数 $\alpha$ 与偏移系数 $\beta$，用于下游细粒度调制。

### 3. 双图特征编码（Dual-Graph Encoding）
* **表达特征图分支**：在基因表达图 $A_{\text{fea}}$ 上经标准两层图卷积网络（$\text{GCN}_{\text{fea}}$）聚合特征相似的 spot，得到表达图表示 $H_{\text{fea}}$。
* **自适应频谱空间编码器（Adaptive Spectral Spatial Encoder）**：
  * 第一层（初始空间投影层）先将高维稀疏表达投影降维并做基础去噪，输出 $X_0$。
  * 第二层（节点自适应多频带谱滤波层）用**二阶 Bernstein 多项式滤波器组**将 $X_0$ 无损拆解为三个频带（仅需 2 次稀疏图乘法，无需特征分解）：
    * **低频 $B_0$（Low-pass）**：捕获大块均质区域内的平滑一致信号（去噪）。
    * **中频 $B_1$（Band-pass）**：捕获中等尺度的细窄条带与薄层结构。
    * **高频 $B_2$（High-pass）**：捕获锐利的组织边界与局部突变（保边）。
  * **节点级自适应门控**：每个 spot 根据自身三频带的能量占比与余弦对齐度，结合低通先验、局部高频能量自驱动偏置与轻量门控 MLP，动态计算专属权重 $(w_0, w_1, w_2)$；加权求和并做直流增益校准（除以 $w_0$）后，与常规 1 跳空间聚合做残差融合，输出空间图表示 $H_{\text{spa}}$。

### 4. 跨视图融合与语义调制（Cross-view Fusion & FSM）
* 将 $H_{\text{spa}}$ 与 $H_{\text{fea}}$ 拼接得到 $Z_{\text{gcn}}$，同时对两分支特征施加去相关约束（$\mathcal{L}_{\text{DICR}}$）。
* 利用大模型语义预测的 $\alpha, \beta$ 对双图融合特征做细粒度语义调制（FSM / FiLM）：$(1 + \alpha) \odot Z_{\text{gcn}} + \beta$，再经融合 MLP 输出最终潜表示 $Z_{\text{final}}$。

### 5. 训练目标与双视图共识远端去偏（Consensus Debiasing）
$Z_{\text{final}}$ 受三项损失联合监督：
1. **基因表达重构（ZINB Decoder, $\mathcal{L}_{\text{ZINB}}$）**：重构原始表达矩阵 $X$。
2. **双视图共识去偏空间对比损失（$\mathcal{L}_{\text{spa}}^{\text{debias}}$）**：训练前在基因表达 PCA 与 LLM 语义 PCA 双空间同时求 $k=48$ 双向互近邻，结合物理距离 $> 3\times$ 一圈邻域间距的无监督过滤条件，识别高置信度“远端同类 spot 对”，并将其从空间对比损失的负样本排斥掩码中剔除，防止把隔得远的同一组织强行拆散。
3. **跨视图去相关损失（$\mathcal{L}_{\text{DICR}}$）**：降低空间与特征两分支间的特征通道冗余。

训练完成后，直接在 $Z_{\text{final}}$ 上运行 **K-means** 得到空间域聚类结果。

---

## 目录结构

```text
SliceST/
├── slicest/
│   ├── __init__.py      # 包导出接口
│   ├── config.py        # 16 个数据集预设（DLPFC/HBC/MBA/ME/MVC）与模型配置
│   ├── data.py          # 缓存数据加载器与冻结 LLM 语义提取工具
│   ├── debias.py        # 双视图共识远端假负去偏模块（支持 debias/positive/random/none）
│   ├── losses.py        # ZINB 重构损失、空间对比损失与 DICR 损失
│   ├── metrics.py       # ARI、NMI、物理边界 F1 与小域召回率评估
│   ├── model.py         # SliceST 主干网络（SGCN + Spectral + FGCN + FiLM + ZINB）
│   └── spectral.py      # 节点自适应二阶 Bernstein 多频带滤波层
├── train.py             # 确定性端到端训练与消融 CLI 入口
├── requirements.txt     # 依赖清单
└── README.md
```

---

## 环境与数据准备

推荐使用项目虚拟环境 `/home/liangtao/research/.venv/bin/python`（PyTorch >= 2.1, scikit-learn >= 1.3）：

```bash
pip install -r requirements.txt
```

默认读取已准备好的 16 个数据集缓存与 SemST 官方 LLM 语义矩阵：
* 缓存路径（可通过 `--cache-root` 修改）：`/home/liangtao/research/me/full_auto/input_cache`
* 语义路径（可通过 `--sem-root` 修改）：`/home/liangtao/research/SemST/data/npys`

如需使用新大模型（如 `/home/liangtao/models/Qwen3.5-9B`）重新提取语义特征，可调用 `slicest.data.extract_llm_embeddings`。

---

## 快速开始

### 1. 运行完整 SliceST（`spectral` + `debias`）

```bash
CUDA_VISIBLE_DEVICES=0 /home/liangtao/research/.venv/bin/python train.py \
  --dataset 151508 --seeds 100 101 102 103 104 --output outputs/slicest
```

训练完成后会在 `outputs/slicest/<dataset>/seed_<seed>/` 下保存：
* `result.json`：完整 ARI 轨迹、最优轮全部指标（ARI / NMI / 边界 F1 / 小域召回）、去偏统计与纯度审计
* `best.npz`：spot 条码 `ids`、最优预测标签 `prediction`、潜表示 `z` 以及每节点频谱门控权重 `spectral_gate`（可直接用于切片边界热力图可视化）
* `best_model.pt`：最优轮模型权重与配置快照

### 2. 2×2 正交消融实验

```bash
# 基线（关闭 spectral 与 debias）
python train.py --dataset 151508 --seeds 100 --no-spectral --no-debias --output outputs/baseline

# 仅启用节点自适应谱滤波
python train.py --dataset 151508 --seeds 100 --no-debias --output outputs/spectral_only

# 仅启用远端假负去偏
python train.py --dataset 151508 --seeds 100 --no-spectral --output outputs/debias_only

# 额外对照：远端去偏 + 弱正向拉近 / 同距离随机掩码对照
python train.py --dataset 151508 --seeds 100 --debias-mode positive --output outputs/slicest_pos
python train.py --dataset 151508 --seeds 100 --debias-mode random --output outputs/slicest_rand
```
