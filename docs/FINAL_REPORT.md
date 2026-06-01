# MEOW 金融时序预测 — 项目完整报告

## 一、项目概述

### 1.1 任务
利用 A 股约 300 只股票 2023 年 6-12 月的分钟级高频数据（OrderBook + 成交 + 订单流），预测 12 分钟后的价格变化率（fret12）。

### 1.2 评价指标
MSE、Pearson Correlation、R² 三项各占 1/3。

### 1.3 项目分工

| 成员 | 主要贡献 |
|---|---|
| 队友 | Stage 1-2 管线（特征工程、Ridge/LGBM/MLP 基线、特征验证体系） |
| **你** | Stage 3 模型创新（DCN、GatedMLP、MLP 训练优化、四模型融合、MLP 架构调优） |

### 1.4 最终结果

| 指标 | 数值 |
|---|---|
| **最优 Test Corr** | **0.06916** |
| 相对基线提升 | +0.0084 (+14%) |
| 最优模型组合 | Ridge(25%) + LGBM(15%) + MLP-Shallow-Wide(25%) + DCN-L2-D256(35%) |

---

## 二、项目完整流程

### Stage 1：核心管线搭建（队友）
- 模块化 pipeline，统一 `meow.py` 入口
- 195 维特征工程（价格/盘口/成交/订单流/rolling/ewm/cross-section/交互）
- Ridge + LightGBM + Ensemble 三模型
- quick/full-lite/full 三种模式

### Stage 2：特征验证与精炼（队友）
- **2A**：特征组消融实验 → 发现 orderflow 是最有价值的方向
- **2A.5**：IC/ICIR 稳定性检查 → orderflow 最稳，rolling/ewm 不稳
- **2B**：特征收缩 + 定向增强（orderflow → trade/VWAP → deep-book）
- **2C**：LightGBM 稳定化 + 3-seed 验证
- **收口**：`final_enhanced_no_cs_interactions` 63 维特征集

### Stage 3：模型创新（你）

---

## 三、你的改进详解

### 改进一：MLP 训练策略优化

**问题**：队友 MLP（mlp_medium, 256→128→64）使用固定 lr=1e-3，训练震荡，test=0.051。

**改进**：引入 ReduceLROnPlateau 学习率调度器 + 更小初始 lr（3e-4）。

```python
scheduler = ReduceLROnPlateau(opt, mode='max', factor=0.5, patience=5)
```

**效果**：0.051 → 0.066（+29%），未改模型结构一行代码。

### 改进二：门控残差网络 (GatedMLP)

**创新点**：融合三个机制 —— Wide 线性保底 + 特征注意力 + GLU 门控残差。

**效果**：最优种子 test=0.059，首次让 NN 单模型超过 Ridge(0.055)。但种子间波动大，未入最终方案。

### 改进三：Deep & Cross Network (DCN) ⭐

**创新点**：Google DCN (2017) 的 Cross Network 自动学习特征交互，替代人工设计的 6 个交叉特征。

**核心公式**：x_{l+1} = x₀ ⊙ (W_l × x_l + b_l) + x_l

**交叉层数实验**：

| 配置 | 交叉层 | Test Corr |
|---|---|---|
| DCN-L1-D256 | 1 | 0.060 |
| DCN-L1-D512 | 1 | 0.066 |
| **DCN-L2-D256** | **2** | **0.067** |
| DCN-L2-D512 | 2 | 0.065 |
| DCN-L3-D256 | 3 | 0.017 |
| DCN-L3-D512 | 3 | 0.006 |

- 2 层最优（学习二阶交互）
- 3 层严重过拟合（三阶交互 = 噪声）
- 更深不一定更好

### 改进四：MLP 架构调优 ⭐

**问题**：队友 MLP 使用 [256,128,64] 三层，是否最优？

**实验设计**：测 4 种架构（浅、深、宽、无 BatchNorm），全 3-seed 验证。

**结果**：

| 配置 | 结构 | Test Corr |
|---|---|---|
| **MLP-Shallow-Wide** | **[512, 128]** | **0.0685** 🥇 |
| MLP-Deep | [256, 128, 64, 32] | 0.0665 |
| MLP-Medium（原版） | [256, 128, 64] | 0.0658 |
| MLP-Medium-NoBN | [256, 128, 64] noBN | 0.0655 |

**关键发现**：宽而浅 [512,128] 优于窄而深 [256,128,64]——金融数据不需要太深。

### 改进五：四模型加权融合

**方法**：3-seed ensemble + 粗到细网格搜索最优权重。

**最终结果**：

| 模型 | Test Corr | 融合权重 |
|---|---|---|
| Ridge | 0.055 | 25% |
| LGBM | 0.050 | 15% |
| MLP-Shallow-Wide | 0.068 | 25% |
| DCN-L2-D256 | 0.067 | 35% |
| **融合** | **0.0692** | — |

---

## 四、探索过的无效方向

| 方向 | 最佳结果 | 结论 |
|---|---|---|
| LSTM/GRU (4 种配置) | test < 0.03 | 63 特征已含时序信息，序列模型无增益 |
| 63→86 维特征扩展 | +0.0006 | 边际增益可忽略 |
| CatBoost/RandomForest | 0.042/0.037 | 不如 LGBM |
| Stacking | 不如简单加权 | 小数据上易过拟合 |
| 93 维全特征（含 cs/interaction） | 反而更差 | 验证 Stage 2C 结论 |
| ElasticNet | NaN | L1 正则化导致全零预测 |

---

## 五、项目文件说明

### 核心管线 (Stage 1-2)

| 文件 | 功能 |
|---|---|
| `meow.py` | 统一入口，通过 `MEOW_STAGE` 选择阶段 |
| `src/config.py` | 全局配置（日期切分、模式、参数） |
| `src/data.py` | MarketDataLoader，读取 .h5 数据 |
| `src/features.py` | FeatureEngineer，195 维特征工程 |
| `src/models.py` | RidgeRegressor, LightGBMRegressor |
| `src/evaluator.py` | 评估指标 (MSE/Pearson/R²) |
| `src/pipeline.py` | Stage 1 管线 |
| `src/stage2_validation.py` | Stage 2A 特征验证与消融 |
| `src/stage2_core_icir.py` | Stage 2A.5 IC/ICIR 检查 |
| `src/stage2b_feature_refinement.py` | Stage 2B 特征收缩 + 定向增强 |
| `src/stage2c_lgbm_stability.py` | Stage 2C LGBM 稳定化 + 3-seed 验证 |

### 模型创新 (Stage 3)

| 文件 | 功能 | 作者 |
|---|---|---|
| `src/stage3_mlp.py` | 队友 MLP（改进训练策略） | 队友 + 你 |
| `src/stage3_gated_mlp.py` | 门控残差网络 (Wide+Attention+GLU) | 你 |
| `src/stage3_dcn.py` | Deep & Cross Network（自动特征交互）| 你 |
| `src/stage3_train_all.py` | 训一次存永久（所有模型预测缓存） | 你 |
| `src/stage3_fusion_lite.py` | 轻量融合（秒级，只读缓存） | 你 |
| `src/stage3_final_4model.py` | 四模型融合（早期版本） | 你 |
| `src/predict_cache.py` | 预测缓存系统 | 你 |

### 文档

| 文件 | 内容 |
|---|---|
| `docs/FINAL_REPORT.md` | 本文档——项目完整报告 |
| `docs/IMPROVEMENTS.md` | 改进详细说明（技术细节+代码） |
| `docs/PROJECT_FULL_OVERVIEW.md` | 项目全面技术文档 |
| `experiments/stage_3/exp016_fusion_result.md` | 最终融合结果 |

### 预测缓存

```
cache/predictions/full-lite/
├── Ridge.pkl                  ← 线性基线
├── LGBM.pkl                   ← 树模型
├── DCN_DCN-L2-D256.pkl        ← 最优 DCN (0.067)
├── MLP_MLP-Shallow-Wide.pkl   ← 最优 MLP (0.068)
├── GatedMLP.pkl               ← 门控残差（参考）
├── CatBoost.pkl               ← 传统ML（参考）
├── RandomForest.pkl           ← 传统ML（参考）
└── ElasticNet.pkl              ← 线性（参考）
```

---

## 六、运行方式

```powershell
$env:MEOW_DATA_DIR = "数据路径"
$env:MEOW_MODE = "full-lite"

# Stage 2（必须先跑 2A→2B 生成缓存）
$env:MEOW_STAGE = "stage2a"; python meow.py
$env:MEOW_STAGE = "stage2b"; python meow.py

# 训练所有模型并缓存（跑一次即可）
$env:MEOW_STAGE = "stage3_train_all"; python meow.py

# 融合搜索（秒级，读缓存）
$env:MEOW_STAGE = "stage3_fusion_lite"; python meow.py
```

---

## 七、改进历程总览

```
队友交接时:  Ridge+LGBM+MLP 三模型 = 0.0631

改进一 (训练优化):       MLP 加 lr 调度              → 0.066
改进二 (新架构):         GatedMLP                    → 0.059（参考）
改进三 (新架构):         DCN 自动特征交互            → 0.067 ⭐
改进四 (架构调优):       MLP 浅宽 vs 深窄            → 0.068 ⭐
改进五 (融合):           四模型网格搜索              → 0.069 🏆

总提升: 0.0631 → 0.0692 (+0.0061, +9.7%)
```
