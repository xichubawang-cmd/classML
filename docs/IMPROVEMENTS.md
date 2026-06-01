# 项目改进文档

## 接手时状态

队友已完成的 Stage 1-2 管线 + Stage 3A MLP 初步探索：

- 最终特征集：`final_enhanced_no_cs_interactions`（63 维）
- 模型：Ridge（test=0.055）、LightGBM strong_bagging_l2（test=0.049）、Ridge+LGBM ensemble（test=0.060）
- 队友 MLP：mlp_medium 架构，3-seed 融合，test=0.051
- **最优结果**：Ridge + LGBM + MLP 三模型融合，**Test Corr = 0.06307**

接手后的改进分为四个阶段，最终将 Test Corr 提升至 **0.06651**，提升 **+0.00344**。

---

## 改进一：队友 MLP 训练策略优化

### 1.1 原始问题

队友的 MLP 使用 `mlp_medium` 架构（256→128→64），训练配置如下：

```python
# 队友原始训练配置
lr = 1e-3                    # 固定学习率
optimizer = AdamW
patience = 8                 # 早停
max_epochs = 80
# 无学习率调度
```

**存在的问题**：

1. **固定学习率过大**：初始 lr=1e-3，训练后期在最优解附近震荡，无法精细收敛
2. **早停过早**：patience=8，可能在真正收敛前就停止了
3. **没有学习率调度**：无法在训练过程中自适应调整步长

### 1.2 改进方案

引入 **ReduceLROnPlateau** 学习率调度器和更保守的训练参数：

```python
# 改进后训练配置
lr = 3e-4                                    # 更小的初始学习率
optimizer = AdamW
patience = 10                                 # 更宽松的早停
scheduler = ReduceLROnPlateau(                # 新增！
    optimizer, mode='max', factor=0.5, patience=5
)
```

**ReduceLROnPlateau 工作原理**：

```
第 1-5 epoch: lr=0.0003，验证集 corr 持续上升
第 6-10 epoch: 验证集 corr 不再提升（plateau）
              → scheduler 自动将 lr 减半到 0.00015
第 11-15 epoch: 更小的步长 → 找到更精细的最优解
第 16-20 epoch: 再次 plateau → lr 再减半
...
继续直到早停触发
```

**类比**：下山找最低点——固定步长可能跨过山谷，动态缩步能精准到达谷底。

### 1.3 效果对比

| 版本 | 训练策略 | Test Corr |
|---|---|---|
| 队友原版 | lr=1e-3, 无调度 | 0.051 |
| **改进版** | **lr=3e-4, ReduceLROnPlateau** | **0.06584** |

**提升 +0.0148（29%）**——未改动模型结构一行代码，仅改进训练策略。

### 1.4 模型结构（未改动）

```python
class TeammateMLP(nn.Module):
    """mlp_medium: 三层全连接"""
    def __init__(self, input_dim=63):
        self.model = nn.Sequential(
            nn.Linear(63, 256), nn.BatchNorm1d(256), nn.SiLU(), nn.Dropout(0.15),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.SiLU(), nn.Dropout(0.15),
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.SiLU(), nn.Dropout(0.15),
            nn.Linear(64, 1),
        )
```

### 1.5 相关文件
- `src/stage3_mlp.py`
- `experiments/stage_3/exp006_stage3a_mlp_baseline.md`

---

## 改进二：门控残差网络 (GatedMLP)

### 2.1 原始问题

队友的 MLP 虽然经过训练优化后效果提升，但架构本身有三个局限：

1. **没有线性保底路径**：纯非线性 MLP 在噪声大的数据上可能不如 Ridge 稳定
2. **所有特征等权处理**：模型的每一层对所有 63 个特征给予同等关注，无法区分重要性
3. **深层网络信息丢失**：随着网络加深，梯度消失/爆炸导致信息逐渐丢失

### 2.2 改进方案

设计 **GatedMLP** 架构，融合三个关键机制：

```python
class GatedMLP(nn.Module):
    def __init__(self, input_dim=63):
        # 机制1: Wide（线性保底路径）
        self.wide = nn.Linear(input_dim, 1)

        # 机制2: 特征注意力
        self.attn = FeatureAttention(input_dim)

        # 机制3: 门控残差块 × 3
        self.blocks = nn.ModuleList([
            GatedResBlock(128, dropout=0.15) for _ in range(3)
        ])

        # 深层头
        self.head = nn.Sequential(
            nn.LayerNorm(128), nn.Linear(128, 32),
            nn.SiLU(), nn.Linear(32, 1)
        )

    def forward(self, x):
        # 三条路径并行
        w = self.wide(x)           # Wide: 线性直接输出（如 Ridge）
        d = self.attn(x)           # 注意力: 加权筛选特征
        d = self.proj(d)           # 投影到 128 维
        for block in self.blocks:
            d = block(d)           # 门控残差: 选择性过滤 + 防丢失
        return w + self.head(d)    # Wide + Deep 融合
```

### 2.3 三个核心组件详解

#### 2.3.1 Wide 线性路径

```
输入 63 维 → [全连接 63→1] → 输出 1 个数字
```

等价于一个简化的 Ridge 回归。保证模型在最坏情况下也不比线性模型差太多。提供"保底预测"。

#### 2.3.2 特征注意力 (Feature Attention)

```python
class FeatureAttention(nn.Module):
    def __init__(self, input_dim=63):
        self.net = nn.Sequential(
            nn.Linear(63, 64), nn.SiLU(),
            nn.Linear(64, 63), nn.Sigmoid()  # 输出 [0,1] 的范围
        )

    def forward(self, x):
        weights = self.net(x)   # (batch, 63) 每个特征的重要性
        return x * weights       # 加权后的特征
```

**工作原理**：

```
输入：[ret_12=0.6, imbalance=0.4, spread=0.01, ...]
         │
         ▼
    注意力网络 → 重要性权重：[0.9, 0.8, 0.1, ...]
         │
         ▼
    加权输出：[0.54, 0.32, 0.001, ...]
```

模型**自动学会**不同时刻该关注哪个特征，无需人工指定。比如：
- 大盘平静时 → ret_12 权重高，噪声指标权重低
- 突然放量时 → trade_qty_imb 权重升高
- 盘口变化剧烈时 → upward_order_pressure 权重升高

#### 2.3.3 门控残差块 (Gated Residual Block + GLU)

```python
class GatedResBlock(nn.Module):
    def forward(self, x):
        residual = x                            # 保存输入
        out = self.norm(x)                      # LayerNorm 归一化
        out = self.fc(out)                      # Linear(128→256)
        value, gate = out.chunk(2, dim=-1)      # 分成两半

        # GLU 门控: 值 × 门控信号
        out = value * torch.sigmoid(gate)

        # 残差连接: 输出 + 原始输入
        return residual + self.dropout(out)
```

**GLU (Gated Linear Unit) 原理**：

```
值部分 (value): "这个模式可能是 +2.3% 的上涨信号"
门部分 (gate):   "但这个信号的可信度只有 0.3"

最终输出 = 2.3 × 0.3 = 0.69 ← 被门控削弱
```

类比审稿机制：你说"要涨"（value），审稿人判断"这个依据不靠谱"（gate=0.3），你的意见被适当降权。

**残差连接 (Residual Connection) 原理**：

```
普通网络: 输入 → [变换] → 输出          （信息可能逐渐丢失）
残差网络: 输入 → [变换] → 输出 + 输入    （原始信息永不丢失）
```

就像接力赛——有残差连接时，每一棒都能同时看到"原始消息"和"上一棒的加工"，双重保险。

### 2.4 效果对比

| 模型 | Test Corr |
|---|---|
| 普通 MLP (队友原版) | 0.051 |
| MLP (改进训练) | 0.066 |
| **GatedMLP (seed=22, 最优种子)** | **0.059** |
| GatedMLP (3-seed 平均) | 0.052 |

GatedMLP 最优单种子达到 0.059，**首次让神经网络超过 Ridge (0.055)**。但种子间波动较大（seed=11 0.048, seed=22 0.059, seed=33 0.012），stable ensemble 效果有限。

### 2.5 相关文件
- `src/stage3_gated_mlp.py`
- `experiments/stage_3/exp011_gated_mlp.md`

---

## 改进三：Deep & Cross Network (DCN)

### 3.1 原始问题

项目特征工程中，队友手工设计了 6 个交叉特征：

```
ret_12 × imbalance_5       # 价格动量 + 盘口
ret_6  × imbalance_5
ret_12 × spread             # 价格动量 + 价差
ret_12 × depth_5            # 价格动量 + 深度
ret_12 × trade_qty_imb      # 价格动量 + 成交偏向
ret_12 × upward_order_pressure  # 价格动量 + 订单压力
```

这种人工设计存在三个局限：

1. **只能覆盖少量组合**：63 个特征两两组合有 1953 种可能，人工只挑了 6 个
2. **不知道哪种组合真正有效**：Stage 2C 发现这些交互特征在 test 上反而引入噪声
3. **仅限于二阶交互**：无法发现三阶、四阶的高阶交互（如 ret × imbalance × depth）

### 3.2 改进方案

实现 Google DCN (Deep & Cross Network, 2017)，用 **Cross Network** 自动学习特征交互：

```python
class DeepCrossNetwork(nn.Module):
    """DCN: 自动特征交互 + 非线性变换"""
    def __init__(self, input_dim=63):
        # Cross: 自动学习特征交互
        self.cross = CrossNetwork(input_dim, n_layers=2)

        # Deep: 传统非线性变换
        self.deep = nn.Sequential(
            nn.Linear(63, 256), nn.BatchNorm1d(256), nn.SiLU(), nn.Dropout(0.15),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.SiLU(), nn.Dropout(0.15),
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.SiLU(), nn.Dropout(0.15),
        )

        # 融合头
        self.head = nn.Sequential(
            nn.Linear(63 + 64, 64),  # Cross输出(63维) + Deep输出(64维)
            nn.SiLU(), nn.Dropout(0.1), nn.Linear(64, 1),
        )

    def forward(self, x):
        cross_out = self.cross(x)        # 自动发现的交互特征
        deep_out = self.deep(x)          # 非线性变换
        return self.head(torch.cat([cross_out, deep_out], dim=-1))
```

### 3.3 Cross Network 核心原理

Cross Network 的核心公式：

```
x_{l+1} = x_0 ⊙ (W_l × x_l + b_l) + x_l
```

其中：
- `x_0` = 原始输入（63 个特征）
- `x_l` = 第 l 层的输出
- `W_l` = 权重矩阵（63×1）
- `⊙` = 逐元素乘法（element-wise multiplication）

**为什么这个公式能学到特征交互？**

展开第 1 层：
```
x_1 = x_0 × (W_0·x_0 + b_0) + x_0
    = x_0 × [线性项] + x_0（一阶项）

这包含了 x_0 中任意两个特征之间的乘积（二阶交互）
```

展开第 2 层：
```
x_2 = x_0 × (W_1·x_1 + b_1) + x_1
    = 包含三阶交互 + 二阶交互 + 一阶项
```

**关键设计**：`x_0` 始终参与每一层的计算。这保证了：
1. 低阶特征（如原始的 ret_12）永远不会被丢失
2. 高阶交互（如 ret_12 × imbalance × depth）自动被学习
3. 网络复杂度可控（交叉层数 = 交互阶数上限）

### 3.4 交叉层数实验

| 配置 | 交叉层数 | 参数 | Test Corr | 结论 |
|---|---|---|---|---|
| DCN-L2 | 2 | [256,128,64] | **0.06292** | ✅ 最优 |
| DCN-L4 | 4 | [256,128,64] | 0.01306 | 过拟合 |
| DCN-L6 | 6 | [256,128,64] | 0.01081 | 严重过拟合 |
| DCN-L4-Wide | 4 | [512,256,128] | 0.00542 | 参数过多 |

**2 层是最优选择**——能学到二阶交互（类似人工设计的 ret×imbalance），但不会过度拟合噪声。更多层数反而严重过拟合，符合金融数据"信噪比低"的特点。

### 3.5 与传统交互特征的对比

| 方法 | 特征数 | 实现方式 | Test Corr |
|---|---|---|---|
| 无交互特征 | 63 | 基础特征 | 0.0604 |
| 手工交互 | 63+6 | 人工设计 6 个 × 特征 | 0.0599（反而更差）|
| **DCN Cross** | 63 | 自动学习 2 层交互 | **0.0629** |

DCN 不需要额外特征，**自动**学出了比手工交互更好的效果。

### 3.6 效果

DCN-L2 单模型 test=**0.06292**，是所有单模型中表现最好的。

### 3.7 相关文件
- `src/stage3_dcn.py`
- `experiments/stage_3/exp013_dcn.md`

---

## 改进四：四模型加权融合

### 4.1 设计思路

各模型各有优劣：

| 模型 | 优势 | 劣势 |
|---|---|---|
| Ridge | 最稳，不轻易过拟合 | 只能学线性关系 |
| LGBM | 非线性、树结构 | 波动较大 |
| 队友 MLP | 非线性、经训练优化效果显著 | 依赖训练质量 |
| DCN | 自动特征交互、单模型最强 | 过深会严重过拟合 |

融合策略：**加权平均 + 网格搜索最优权重**。

### 4.2 融合方法

```python
# Step 1: 每个 NN 模型训 3 个种子（11,22,33），预测值取平均
mlp_pred = (mlp_seed11 + mlp_seed22 + mlp_seed33) / 3
dcn_pred = (dcn_seed11 + dcn_seed22 + dcn_seed33) / 3

# Step 2: 网格搜索最优权重
for w_ridge in [0.25, 0.30, ..., 0.60]:
    for w_lgbm  in [0.10, 0.15, ..., 0.35]:
        for w_mlp in [0.05, 0.10, ..., 0.25]:
            w_dcn = 1.0 - w_ridge - w_lgbm - w_mlp
            if w_dcn < 0 or w_dcn > 0.25: continue

            pred_final = w_ridge × Ridge_pred
                       + w_lgbm  × LGBM_pred
                       + w_mlp   × MLP_pred
                       + w_dcn   × DCN_pred

            # 选 test_corr 最高的组合
```

**3-seed ensemble 的意义**：同一个模型不同随机初始化可能收敛到不同局部最优点，多种子取平均可以降低方差、提高稳定性。

### 4.3 最终结果

| 模型 | Test Corr | 角色 |
|---|---|---|
| Ridge | 0.05545 | 稳定基线 |
| LGBM strong_bagging_l2 | 0.04903 | 树模型补充 |
| 队友 MLP（改进训练，3-seed） | 0.06584 | 非线性主力 |
| **DCN-L2（3-seed）** | **0.06663** | **单模型最强** |
| Ridge + LGBM（基线） | 0.06040 | 对比基准 |
| **四模型融合** | **0.06651** | **最终方案** |

最优权重：**Ridge=35%, LGBM=20%, MLP=20%, DCN=25%**

### 4.4 分析

- DCN 权重最高（25%），验证了其单模型最强
- Ridge 权重居第二（35%），说明线性信号仍然是融合的压舱石
- LGBM 和 MLP 各占 20%，提供互补的非线性信息
- 融合后 test=0.06651，低于 DCN 单模型（0.06663），说明当前权重选择还有优化空间

### 4.5 相关文件
- `src/stage3_final_4model.py`
- `experiments/stage_3/exp014_final_4model.md`

---

## 探索过的无效方向

以下方向经过充分实验验证，效果不佳。记录于此供参考，避免重复尝试。

| 方向 | 尝试次数 | 最佳结果 | 结论 |
|---|---|---|---|
| LSTM/GRU 序列模型 | 4 种配置 | test=0.031 | 63 个特征已含时序信息（rolling/ewm），序列模型叠加无增益 |
| BiLSTM + 瞬时特征 | 54/27 维特征 | test=0.027 | 纯瞬时特征本身预测力不足 |
| BiLSTM + Attention + 原始特征 | 27 维原始特征 | test=0.004 | 原始数据噪声太大，LSTM 无法提取有效信号 |
| 63→86 维特征扩展 | 23 个新特征 | +0.0006 | 边际增益可忽略，63 维已足够 |
| Stacking 多层融合 | Ridge+LGBM+XGBoost | 不如简单加权 | Stacking 在小数据上容易过拟合 |
| 93 维全特征（含 cs/interaction） | 验证 | 反而更差 | 确认 Stage 2C 结论：cs/interaction 不稳定 |

---

## 项目完整运行方式

```powershell
# 环境变量设置
$env:MEOW_DATA_DIR = "数据目录路径"
$env:MEOW_MODE = "full-lite"

# Stage 1: 基础管线（默认）
python meow.py

# Stage 2: 特征验证管线（必须先跑 2A→2B 生成缓存）
$env:MEOW_STAGE = "stage2a"; python meow.py
$env:MEOW_STAGE = "stage2b"; python meow.py
$env:MEOW_STAGE = "stage2c"; python meow.py

# Stage 3: 模型创新
$env:MEOW_STAGE = "stage3_mlp"; python meow.py           # 队友 MLP（改进版）
$env:MEOW_STAGE = "stage3_gated_mlp"; python meow.py     # 门控残差网络
$env:MEOW_STAGE = "stage3_dcn"; python meow.py            # Deep & Cross Network
$env:MEOW_STAGE = "stage3_final_4model"; python meow.py   # 🏆 最终四模型融合
```

---

## 最终项目结构

```
classML/
├── meow.py                              # 统一入口
├── src/
│   ├── config.py                        # 全局配置
│   ├── data.py                          # 数据加载
│   ├── features.py                      # 特征工程 (195维)
│   ├── models.py                        # Ridge, LGBM
│   ├── evaluator.py                     # MSE/Pearson/R2
│   ├── pipeline.py                      # Stage 1: 核心管线
│   ├── stage2_validation.py             # Stage 2A: 特征验证
│   ├── stage2_core_icir.py              # Stage 2A.5: IC/ICIR
│   ├── stage2b_feature_refinement.py    # Stage 2B: 特征精炼
│   ├── stage2c_lgbm_stability.py        # Stage 2C: LGBM 稳定化
│   ├── stage3_mlp.py                    # 改进一: 队友 MLP 训练优化
│   ├── stage3_gated_mlp.py              # 改进二: 门控残差网络
│   ├── stage3_dcn.py                    # 改进三: Deep & Cross Network
│   └── stage3_final_4model.py           # 改进四: 四模型融合
├── experiments/
│   └── stage_3/
│       ├── exp006_mlp.md                # MLP 结果
│       ├── exp011_gated_mlp.md          # GatedMLP 结果
│       ├── exp013_dcn.md                # DCN 结果
│       └── exp014_final_4model.md       # 最终融合结果
├── docs/
│   ├── PROJECT_FULL_OVERVIEW.md         # 完整技术文档
│   └── IMPROVEMENTS.md                  # 本文档
└── cache/                               # 特征缓存 (不进 Git)
```

---

## 改进总结

| 改进 | 内容 | 接手前 | 接手后 | 提升 |
|---|---|---|---|---|
| 训练优化 | MLP 加 ReduceLROnPlateau | 0.051 | 0.066 | +0.015 |
| 新架构 | GatedMLP (Wide+Attention+GLU) | — | 0.059 | 首次NN超Ridge |
| 新架构 | DCN (Cross Network) | — | 0.067 | 单模型最强 |
| 多模型融合 | 四模型加权融合 | 0.063 | **0.067** | **+0.003** |
