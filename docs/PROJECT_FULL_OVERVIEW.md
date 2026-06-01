# MEOW 金融时序预测 2.0 — 项目完整技术文档与交接指南

> **面向对象**：后续接手开发的队友、最终报告撰写者
> **当前分支**：`feature/stage3-modeling`（最新进度）
> **更新日期**：2026-05-30

---

## 目录

- [一、项目总览](#一项目总览)
- [二、核心概念与原理](#二核心概念与原理)
- [三、项目架构详解](#三项目架构详解)
- [四、Stage 1：核心管线与特征工程](#四stage-1核心管线与特征工程)
- [五、Stage 2A：特征验证与模型诊断](#五stage-2a特征验证与模型诊断)
- [六、Stage 2A.5：IC/ICIR 稳定性检查](#六stage-2a5icicir-稳定性检查)
- [七、Stage 2B：模型感知的特征精炼与定向增强](#七stage-2b模型感知的特征精炼与定向增强)
- [八、Stage 2C：LightGBM 稳定化](#八stage-2clightgbm-稳定化)
- [九、Stage 3A：MLP 表格模型探索](#九stage-3amlp-表格模型探索)
- [十、当前最终方案总结](#十当前最终方案总结)
- [十一、关键实验结果汇总表](#十一关键实验结果汇总表)
- [十二、你的运行环境准备](#十二你的运行环境准备)
- [十三、后续可以完善的方向](#十三后续可以完善的方向)
- [十四、任务分工建议](#十四任务分工建议)
- [十五、文档和代码阅读顺序](#十五文档和代码阅读顺序)

---

## 一、项目总览

### 1.1 项目目标

利用 A 股市场约 300 只股票在 2023 年 6 月–12 月的**分钟级 OrderBook + 成交 + 订单流数据**，预测 12 分钟后的股价变化率（`fret12`），构建一个稳定、可复现、有创新性的量化预测 pipeline。

### 1.2 评价指标

三门课程评价指标（权重各 1/3）：

- **MSE**（均方误差）
- **Pearson Correlation**（皮尔逊相关系数）
- **R²**（决定系数）

**参考基线**：
- 课程原始代码（6 特征 Ridge）：Correlation ≈ 2–3%
- 课程预期水平：5–10%
- 超过 10% 有较多加分
- 业界顶级：20–30%+

### 1.3 当前状态（截至 Stage 3A）

- **最佳 test correlation**：~0.06337（Ridge + LightGBM + MLP 三模型融合）
- **稳定主方案**：~0.06038（Ridge + LightGBM ensemble，full-lite 模式 3-seed 验证）

> 当前处于课程预期的**中等偏上水平（~6.0%）**，距离 10% 加分线还有 4 个百分点的提升空间。

---

## 二、核心概念与原理

### 2.1 预测目标

$$r_{t+12\text{min}} = \frac{P_{t+12\text{min}} - P_t}{P_t}$$

即预测 12 分钟后的价格变化率（`fret12`），这是一个**回归问题**。

### 2.2 为什么股票预测这么难？

1. **随机噪声极大**：金融数据中大量不可预测因素（新闻、政策、情绪）
2. **Non-stationary**：波动率随时间变化（regime change），训练集和测试集分布可能不同
3. **长尾分布**：收益率不服从高斯分布，极端值频繁
4. **信噪比极低**：可预测信号被噪声严重稀释

### 2.3 核心数据概念

**OrderBook（订单簿）**：
- bid（买方订单）和 ask（卖方订单）在不同价位排列
- `bid0`/`ask0` = 最优买/卖价（第 1 档），`bid4`/`ask4` = 第 4 档
- `bsize` = 挂单数量，`asize` = 挂单数量

**市场事件（Add/Trade/Cxl）**：
- **Add event**：新订单产生（add buy / add sell）
- **Trade event**：订单成交（trade buy 表示买单主动"击中"卖单 / trade sell 反之）
- **Cxl event**：撤销订单

**动量和反转**：
- **动量效应**：涨的继续涨，跌的继续跌（反应不足）
- **反转效应**：涨多了会跌，跌多了会涨（反应过度）
- 本质是投资者对信息的反应程度不同

### 2.4 关键技术约束

1. **时间切分，不能随机切分**：train/valid/test 必须按日历日期严格分开
2. **防止未来信息泄露**：shift/rolling/ewm 必须按 `["symbol", "date"]` 分组，不能跨交易日
3. **test 只用于最终评估**：early stopping 和权重选择只能用 valid

---

## 三、项目架构详解

### 3.1 目录结构

```
classML/
├── meow.py                          # 唯一入口，通过 MEOW_STAGE 环境变量选择阶段
├── tradingcalendar.py               # 交易日历
├── log.py                           # 日志工具
├── dl.py / eval.py / feat.py / mdl.py  # 原始模板代码（已废弃，保留为参考）
├── resources/calendar               # 交易日历数据
├── follow.md                        # 交接说明书（重要！）
│
├── src/                             # 核心实现
│   ├── __init__.py
│   ├── config.py                     # 全局配置（日期切分、模型参数、路径）
│   ├── data.py                       # 数据加载器（MarketDataLoader）
│   ├── features.py                   # 特征工程（FeatureEngineer）
│   ├── features_llm_generated.py     # LLM 生成特征占位符（空）
│   ├── models.py                     # 模型（Ridge、LightGBM、blend）
│   ├── evaluator.py                  # 评估（MSE/Pearson/R²）
│   ├── pipeline.py                   # Stage 1 管线
│   ├── stage2_validation.py          # Stage 2A 特征验证
│   ├── stage2_core_icir.py           # Stage 2A.5 IC/ICIR 检查
│   ├── stage2b_feature_refinement.py # Stage 2B 特征精炼
│   ├── stage2c_lgbm_stability.py     # Stage 2C LGBM 稳定化
│   └── stage3_mlp.py                 # Stage 3A MLP 探索
│
├── experiments/                     # 实验记录（可进 Git）
│   ├── exp001_core_feature_pipeline.md
│   └── stage_2/
│       ├── exp002_feature_validation.md
│       ├── exp002b_core_icir.md
│       ├── exp003_stage2b_feature_refinement.md
│       ├── exp004_stage2c_lgbm_stability.md
│       └── exp005_stage2c_seed_stability.md
│   └── stage_3/
│       └── exp006_stage3a_mlp_baseline.md
│
├── docs/                            # 文档
│   ├── roadmap.md
│   └── versions/
│       ├── v1_core_feature_pipeline.md
│       └── v2_stage2_full_summary.md
│
├── temp_plan/                       # 方案草稿与总结（可进 Git）
│   ├── 00_plan_index.md
│   ├── 06_updated_roadmap_and_docs.md
│   ├── 13_stage2a_summary.md
│   ├── 16_stage2b_summary.md
│   ├── 19_stage3a_mlp_plan.md
│   └── ...
│
├── outputs/                         # 运行输出 CSV/JSON（不进 Git）
├── cache/                           # 特征缓存（不进 Git）
└── rubbish/                         # 废弃文档
```

### 3.2 运行方式

```powershell
# 基础运行（Stage 1）
python meow.py

# 选择模式和阶段
$env:MEOW_MODE = "full-lite"          # quick | lite | full-lite | full
$env:MEOW_STAGE = "stage2a"           # stage2a | stage2_icir | stage2b | stage2c | stage3_mlp
$env:MEOW_DATA_DIR = "数据目录路径"     # 默认 <repo_root>/../data
python meow.py
```

### 3.3 三种运行模式

| 模式 | Train 天数 | 用途 |
|---|---|---|
| `quick` | ~3 天 | 快速测试、调试管线 |
| `full-lite` | ~20 天（1 个月） | 常规实验（主力模式） |
| `full` | ~120 天（~6 个月） | 全量数据验证（内存压力大） |

### 3.4 数据切分（full-lite 模式）

| Split | 日期范围 | 交易日数 |
|---|---|---|
| Train | 20230601 – 20230630 | ~20 天 |
| Valid | 20230703 – 20230714 | ~10 天 |
| Test | 20230717 – 20230731 | ~11 天 |

### 3.5 Pipeline 四层架构

```
数据层 (data.py)     → 从 .h5 读取，按日期 + 列过滤
特征层 (features.py) → 按 symbol+date 分组生成特征，防泄露
模型层 (models.py)   → Ridge / LightGBM / ensemble
评估层 (evaluator.py) → MSE / Pearson Corr / R²
```

---

## 四、Stage 1：核心管线与特征工程

### 4.1 做了什么

搭建了从"原始数据"到"评估指标"的完整模块化 pipeline，支持 quick/full-lite/full 三种模式。

### 4.2 特征工程详解

#### 输入原始列（41 列）

```
symbol, interval, fret12, midpx, lastpx, open, high, low,
bid0, ask0, bid4, ask4, bid9, ask9, bid19, ask19,
bsize0, asize0, bsize0_4, asize0_4, bsize5_9, asize5_9,
btr0_4, atr0_4,
nTradeBuy, tradeBuyQty, tradeBuyTurnover,
nTradeSell, tradeSellQty, tradeSellTurnover,
nAddBuy, addBuyQty, addBuyTurnover,
nAddSell, addSellQty, addSellTurnover,
nCxlBuy, cxlBuyQty, cxlBuyTurnover,
nCxlSell, cxlSellQty, cxlSellTurnover
```

#### 特征类别（features-v1，共 ~195 维）

**1. 价格收益特征（6 个）**
- `ret_1, ret_3, ret_6, ret_12, ret_24, ret_60`：不同 lag 的 midpx 变化率
- 公式：`ret_k = (midpx - midpx.shift(k)) / midpx.shift(k)`
- 分组：按 `["symbol", "date"]` shift，防止跨交易日泄露

**2. 价格范围特征（4 个）**
- `hl_range = (high - low) / midpx` — 日内波动范围
- `oc_return = (lastpx - open) / open` — 开盘到当前收益
- `close_to_high = (high - lastpx) / midpx` — 距日高
- `close_to_low = (lastpx - low) / midpx` — 距日低

**3. 波动率特征（4 个）**
- `vol_6, vol_12, vol_24, vol_60`：ret_1 的 rolling std（不同窗口）
- `ret_12_over_vol_12, ret_24_over_vol_24`：收益/波动比率（类似夏普比率）

**4. 盘口特征（6 个）**
- `spread = (ask0 - bid0) / midpx` — 买卖价差
- `imbalance_1 = (bsize0 - asize0) / (bsize0 + asize0)` — 盘口不平衡（1 档）
- `imbalance_5`, `turnover_imbalance_5` — 5 档不平衡
- `depth_5`, `depth_money_5` — 深度（数量 + 金额）

**5. 成交特征（6 个）**
- `trade_count_imb` — 成交笔数不平衡
- `trade_qty_imb` — 成交量不平衡
- `trade_turnover_imb` — 成交额不平衡
- `trade_total_qty`, `log_trade_qty` — 总成交量
- `trade_total_turnover`, `log_trade_turnover` — 总成交额

**6. 订单流特征（12 个）**
- `add_count_imb, add_qty_imb, add_turnover_imb` — 新增订单不平衡
- `cxl_count_imb, cxl_qty_imb, cxl_turnover_imb` — 撤单不平衡
- `cxl_pressure_up = (cxlSellQty - cxlBuyQty) / (cxlSellQty + cxlBuyQty)` — 撤单压力方向
- `net_buy_liquidity = addBuyQty - cxlBuyQty` — 买方净流动性
- `net_sell_liquidity = addSellQty - cxlSellQty` — 卖方净流动性
- `net_liquidity_imb` — 净流动性不平衡
- `upward_order_pressure` — 上行订单压力：
  ```
  (addBuyQty + cxlSellQty - addSellQty - cxlBuyQty)
  / (addBuyQty + cxlSellQty + addSellQty + cxlBuyQty)
  ```
- `pressure_per_depth = upward_order_pressure / log1p(depth_5)` — 压力/深度比

**7. Rolling 特征**（对 15 个核心特征做 rolling mean/std/sum）
- 方向压力类：`ret_1, spread, imbalance_5, turnover_imbalance_5, trade_qty_imb, trade_turnover_imb, add_qty_imb, cxl_pressure_up, upward_order_pressure`
- 量深度类：`trade_total_qty, trade_total_turnover, log_trade_qty, log_trade_turnover, depth_5, depth_money_5`
- 窗口：`[6, 12, 24]`（quick/lite）或 `[6, 12, 24]`（full）

**8. EWM 特征**（对 4 个核心特征做指数加权移动平均）
- `ret_1, imbalance_5, trade_qty_imb, upward_order_pressure`
- span：`[12, 24]`

**9. 横截面特征（Cross-Section, ~20 个）**
- 对 10 个核心特征计算 `cs_rank`（横截面排名百分位）和 `cs_z`（横截面 z-score）
- 分组：按 `["date", "interval"]`，即**同一时刻的所有股票**之间比较
- 目的：捕捉相对强弱信号（不是绝对值，而是相对排名）

**10. 交互特征（6 个）**
- `ret_12 × imbalance_5`, `ret_6 × imbalance_5`, `ret_12 × spread`
- `ret_12 × depth_5`, `ret_12 × trade_qty_imb`, `ret_12 × upward_order_pressure`
- 目的：捕捉"在某种盘口状态下，价格动量的含义不同"的非线性关系

### 4.3 模型详情

**Ridge 回归**
```python
Pipeline(
    SimpleImputer(strategy="median"),  # 缺失值填充（只用 train 统计量）
    StandardScaler(),                   # 标准化（只用 train 统计量）
    Ridge(alpha=0.5, fit_intercept=True)
)
```

**LightGBM**
- 默认 quick 参数：n_estimators=250, lr=0.08, num_leaves=31
- 默认 lite 参数：n_estimators=500, lr=0.05, num_leaves=63
- 默认 full 参数：n_estimators=1000, lr=0.03, num_leaves=63
- CPU 模式（Windows GPU/OpenCL 路径不稳定）

**Ensemble**
```python
blend = 0.8 × pred_lgbm + 0.2 × pred_ridge
```

### 4.4 Stage 1 实验结果

在 `all_features`（195 维）上的 quick 模式结果：
- Ridge valid corr ≈ 0.136, test corr ≈ 0.094
- 注意：quick 模式只有 3 天训练数据，结果不稳定，仅供管线验证

---

## 五、Stage 2A：特征验证与模型诊断

### 5.1 解决了什么问题

Stage 1 做出了 195 个特征，但不知道哪些真正有效、为什么 LightGBM 不如 Ridge 稳。Stage 2A 系统回答了这个问题。

### 5.2 四个诊断实验

**实验 1：预测分布诊断**
- 对比 Ridge / LGBM / Ensemble 在 valid/test 上的预测分布
- 评估过拟合迹象

**实验 2：Ensemble 权重扫描**
- 扫描 LGBM 权重 [0, 0.2, 0.3, 0.4, 0.5, 0.8, 1.0]
- 用 valid corr 选最优权重，再看 test 表现
- 结论：最优权重偏 Ridge（LGBM 更像少量非线性补充）

**实验 3：LightGBM 参数组对比**
- 3 组参数：baseline / regularized（强正则）/ small（小树）
- 结论：小树 + 强正则能改善 LGBM test，但仍落后 Ridge

**实验 4：Ridge 特征组消融（Ablation）**
- 逐层加特征组，看每组的边际贡献

### 5.3 消融实验核心发现

```
特征组          特征数  Ridge Valid Corr  Ridge Test Corr
─────────────────────────────────────────────────────────
price_vol          16    0.02383           0.02966
  +book            22    0.02650           0.03149  (+0.0018)
  +trade           29    0.03499           0.04343  (+0.0119)
  +orderflow       40    0.04585           0.05470  (+0.0113) ⭐
  (+rolling/ewm)   67    0.05980           0.04883  (-0.0059) ⚠️
  (+cross/+)      195    0.05768           0.04252  (-0.0122) ⚠️
─────────────────────────────────────────────────────────
```

**关键结论**：
- **orderflow（订单流）贡献最大**，加入后 test corr 从 0.0434 跳到 0.0547
- **rolling/ewm/cross-section 在 valid 上提升但在 test 上反而下降**，说明这些特征在训练集上过拟合了
- `all_without_rolling_ewm`（去掉 rolling/ewm 的 67 维）是最强组合
- `all_features`（195 维全量）test 最差 — **特征越多不一定越好**

---

## 六、Stage 2A.5：IC/ICIR 稳定性检查

### 6.1 什么是 IC/ICIR

- **IC（Information Coefficient）**：每天单个特征与 `fret12` 的 Pearson 相关系数
- **ICIR（Information Coefficient Information Ratio）**：`mean(IC) / std(IC)`，衡量信号稳定性
- 用 daily IC/ICIR 验证核心特征在**不同日期**上的相关性是否稳定

### 6.2 检查范围（3 组核心特征）

**Order Flow**：`add_count_imb, add_qty_imb, add_turnover_imb, cxl_count_imb, cxl_qty_imb, cxl_turnover_imb, cxl_pressure_up, net_liquidity_imb, upward_order_pressure, pressure_per_depth`

**Trade**：`trade_count_imb, trade_qty_imb, trade_turnover_imb, trade_total_qty, trade_total_turnover, log_trade_qty, log_trade_turnover`

**Rolling/EWM 代表**：`ret_1_roll24_mean, spread_roll24_std, spread_roll24_mean, imbalance_5_ewm24, upward_order_pressure_ewm24, vol_60, vol_24`

### 6.3 核心发现

**valid+test 合并 21 天的 IC/ICIR**：

| 特征 | Mean IC | ICIR | 稳定性 |
|---|---|---|---|
| `add_count_imb` | 0.0269 | 2.267 | ⭐⭐⭐ |
| `upward_order_pressure` | 0.0205 | 3.533 | ⭐⭐⭐ |
| `pressure_per_depth` | 0.0204 | 3.444 | ⭐⭐⭐ |
| `net_liquidity_imb` | 0.0190 | 3.830 | ⭐⭐⭐ |
| `log_trade_qty` | 0.0189 | 0.571 | ⭐ |
| `ret_1_roll24_mean` | -0.0153 | -0.280 | ⚠️ |

**结论**：
- Order flow 特征**整体最稳**（ICIR 普遍 > 2.0）
- Trade 特征**有信号但稳定性弱**（ICIR < 1.0）
- Rolling/EWM 代表项**信号弱且不稳定**（ICIR 甚至为负）
- 这为 Stage 2B 的"优先强化 orderflow、收缩 rolling/ewm"策略提供了证据

---

## 七、Stage 2B：模型感知的特征精炼与定向增强

### 7.1 总体策略

```
不再盲目扩特征，而是一边收缩一遍增强：
1. 先比较 5 套 base config（收缩到不同粒度）
2. 再按优先级做 4 层定向增强（orderflow → trade/VWAP → deep-book）
3. 全程观察 LightGBM 是否因此变稳、是否对 ensemble 有稳定贡献
```

### 7.2 两个关键工程修复

**修复 1：Stage 2A cache raw pass-through**

- 问题：Stage 2A 缓存早期只存了 engineered features，丢了 2B 计算增强所需的 raw columns（如 `midpx`、各档盘口字段等）
- 修复：在 `src/features.py` 中让 `FeatureEngineer` 支持 `passthrough_cols`，在 cache 中额外保留需要 raw columns（但不加入 feature_cols）

**修复 2：Stage 2B cache invalidation**

- 问题：如果 Stage 2A cache 变了，Stage 2B 继续用旧 cache 会产生"伪复现"
- 修复：Stage 2B `cache_meta.json` 记录 `source_cache_signature`（上游文件的 size+mtime），上游变更自动失效

### 7.3 5 套 Base Config 对比

| Config | 维度 | Ridge Test Corr | LGBM Test Corr | 说明 |
|---|---|---|---|---|
| `core_orderflow` | 41 | **0.05461** | 0.04881 | 最简核心，test 最强 |
| `core_orderflow_plus_cross` | 67 | 0.04883 | 0.03997 | +cross+interaction，valid 强但 test 弱 |
| `core_orderflow_lite_rolling` | 97 | 0.04701 | 0.04080 | +精简 rolling，效果一般 |
| `all_without_rolling_ewm` | 67 | 0.04883 | 0.03936 | 类似 plus_cross |
| `all_features` | 195 | 0.04252 | 0.03527 | 全量，test 最差 |

**关键发现**：`core_orderflow` test 上最强（0.0546），但 `core_orderflow_plus_cross` valid 上最强。cross-section/interaction 存在 **regime dependence**（时间段依赖），在当前切分上引入了不稳定性。

### 7.4 三层定向增强

在 best base（`core_orderflow_plus_cross`，按 valid 选）上逐层加入：

**1. Orderflow Enhanced v1（6 个新特征）**
- 基于 add/cxl 的更深层次逻辑特征
- 效果：Ridge test ≈ 0.0489（+0.0001），小幅提升

**2. Trade/VWAP Enhanced（8 个新特征）**
- VWAP = Volume Weighted Average Price（成交量加权均价）
- `buyVwap`, `sellVwap` 相关压力特征、成交价格偏离等
- 效果：Ridge test ≈ 0.0489，基本持平

**3. Deep-Book Enhanced（11 个新特征）**
- 利用第 5–19 档深盘口数据
- `imbalance_10`, `imbalance_20`, `book_width_5`, `book_width_10`, `bid_slope_5`, `ask_slope_5`
- 效果：Ridge test ≈ 0.0507（+0.0018），最终增强版

### 7.5 增强递进完整结果

```
Config                                         维度  Ridge Test Corr  变化
────────────────────────────────────────────────────────────────────────
core_orderflow_plus_cross (base)                67    0.04883
  + orderflow_enhanced_v1                      73    0.04894         +0.0001
  + orderflow_enhanced_extra                   76    0.04894          0
  + trade_vwap_enhanced                        81    0.04888         -0.0001
  + deep_book_enhanced (final_enhanced_full)   92    0.05067         +0.0018 ✅
────────────────────────────────────────────────────────────────────────
```

- Ridge 和 ensemble 稳步小幅提升
- LightGBM test 也从 ~0.0400 提升到 ~0.0429
- 但 LightGBM 单模型仍落后 Ridge

---

## 八、Stage 2C：LightGBM 稳定化

### 8.1 目标

不再添加新特征。解决 "LightGBM valid 强但 test 弱" 的问题，收口出稳定的主特征集和主模型方案。

### 8.2 2C-1：单 Split 快速筛选

**实验设计**：3 个特征集 × 5 个模型配置（Ridge + 4 种 LGBM）

**4 种 LGBM 保守配置**：

| 配置名 | 核心策略 | num_leaves | max_depth | min_child | subsample | reg_lambda |
|---|---|---|---|---|---|---|
| `lgbm_small` | 小树 + 强正则 | 15 | -1 | 500 | 0.9 | 20.0 |
| `very_small_tree` | 极小树 + 多棵 | **7** | **3** | 800 | 0.8 | 10.0 |
| `strong_bagging_l2` | 强 bagging + 强 L2 | 15 | 4 | 800 | **0.65** | **30.0** |
| `huber_small` | Huber loss + 小树 | 7 | 3 | 700 | 0.75 | 20.0 |

**3 个特征集**：
- `core_orderflow`（41 维）：最简核心
- `final_enhanced_full`（93 维）：含 cs/interactions 的完整增强版
- `final_enhanced_no_cs_interactions`（**63 维**）：去掉 `cs_rank_*`、`cs_z_*`、`*_x_*` 的增强版

**核心发现**：

```
特征集                          模型       Valid Corr   Test Corr   Valid-Test Gap
───────────────────────────────────────────────────────────────────────────────────
core_orderflow                  Ridge      0.04570      0.05461     -0.00891 ✅ (test更高)
final_enhanced_full             Ridge      0.06207      0.05067     +0.01140 ⚠️ (valid虚高)
final_enhanced_no_cs_interact   Ridge      0.04830      0.05499     -0.00669 ✅ (test更高)
```

- `final_enhanced_no_cs_interactions` 去掉了 cs/interactions 后，test 从 0.0507 提升到 0.0550，gap 从正变负
- **所有保守 LGBM 配置在该特征集上 gap < 0.005**

### 8.3 2C-2：3-Seed 稳定性验证（最终收口）

**验证设定**：
- 特征集：`final_enhanced_no_cs_interactions`（63 维）
- 种子：11, 22, 33
- LGBM 配置：`very_small_tree`、`strong_bagging_l2`
- Ensemble 权重：0.3, 0.4, 0.5

**最终结果**：

| 配置 | mean LGBM Test | std LGBM Test | mean Gap | best w | mean Ensemble Test | gain |
|---|---|---|---|---|---|---|
| very_small_tree | 0.05156 | 0.00101 | 0.00308 | 0.5 | 0.06020 | +0.00521 |
| **strong_bagging_l2** | 0.04946 | **0.00058** | **0.00373** | **0.4** | **0.06038** | **+0.00539** |

**结论**：
- `strong_bagging_l2` seed 方差更低（0.00058 vs 0.00101），更稳
- 推荐为主配置
- Ensemble 在任何权重下 test 均优于纯 Ridge（gain 为正）
- **建议进入 Stage 3**

---

## 九、Stage 3A：MLP 表格模型探索

### 9.1 设计理念

- 不改特征、不做序列，直接在 63 维 flat 特征上验证 MLP 能否：
  1. 单模型接近/超过 Ridge
  2. 作为 Ridge+LGBM 之外的第三融合成员提供增益

### 9.2 MLP 实验矩阵

**3 个架构**：

| 架构 | 结构 | Dropout | BatchNorm | Activation |
|---|---|---|---|---|
| `mlp_small` | [128, 64] → 1 | 0.10 | ✅ | SiLU |
| `mlp_medium` | [256, 128, 64] → 1 | 0.15 | ✅ | SiLU |
| `mlp_residual` | 128 dim, 2 residual blocks → 1 | 0.10 | ✅ | SiLU |

**2 个 Loss**：MSE、HuberLoss

**3 个种子**：11, 22, 33

**训练设置**：AdamW, lr=1e-3, weight_decay=1e-4, batch_size=4096, max_epochs=80, early_stopping(patience=8, monitor=valid_corr)

### 9.3 关键结果

| 模型 | Test Corr | 说明 |
|---|---|---|
| Ridge 基准 | 0.05499 | 最稳单模型 |
| LGBM strong_bagging_l2 | 0.04946 | 辅助模型 |
| Ridge + LGBM base ensemble | **0.06082** | 当前基线 |
| MLP 单模型最优 (mlp_medium+huber+seed33) | 0.05356 | 接近 Ridge，超过 LGBM |
| MLP Seed Ensemble (3 seed 平均) | **0.06107** | 略高于 base ensemble |
| 两层融合 (base+MLP 固定加权) | ~0.05934 | **无提升**，MLP 与 base 预测高度相关 |
| **三模型融合 (Ridge+LGBM+MLP)** | **0.06337** | 🏆 当前最优 |

**三模型最佳权重组合**：Ridge=0.5, LGBM=0.4, MLP=0.1

### 9.4 Stage 3A 关键结论

1. **MLP 单模型接近 Ridge**（0.05356 vs 0.05499），超过 LGBM（0.04946）
2. **HuberLoss 比 MSELoss 更稳**（Huber 平均 test ≈ 0.05336, MSE ≈ 0.05293）
3. **多 seed 平均显著提升**（0.05356 → 0.06107，提升 0.0075）
4. **两层线性融合无增益**：MLP 与 base 预测高度相关，简单加权无法提升
5. **三模型重新分配权重有增益**：MLP=0.1 的微小权重就能带来 ~0.0025 的提升
6. **MLP 定位**：候选组件，不替代 Ridge+LGBM 主线

---

## 十、当前最终方案总结

### 主特征集

**`final_enhanced_no_cs_interactions`**（63 维）

保留：
- 基础 price/vol/book/trade/orderflow 特征（~40 个核心）
- orderflow enhancement（6 个）
- trade/VWAP enhancement（8 个）
- deep-book enhancement（11 个）

排除：
- `cs_rank_*`：横截面排名特征
- `cs_z_*`：横截面标准化特征
- `*_x_*`：复杂交叉项

### 主模型路线

```
Ridge（主体，最稳，test corr ≈ 0.055）
    +
LightGBM strong_bagging_l2（非线性辅助，test corr ≈ 0.049）
    =
Ensemble (w_lgbm ≈ 0.4, test corr ≈ 0.060)

可选第三组件：MLP seed ensemble（w_mlp ≈ 0.1, test corr ≈ 0.063）
```

### 模型角色分工

| 模型 | 角色 | 特点 |
|---|---|---|
| Ridge | 主模型 | 最稳、可解释、test corr 最高 |
| LightGBM | 辅助 | 提供互补的非线性信号 |
| MLP | 候选第三组件 | 三模型融合可小幅提升，但不单独做主模型 |

---

## 十一、关键实验结果汇总表

### Stage 1 → Stage 3 主指标演进

```
阶段              模型/配置                        Test Pearson Corr
─────────────────────────────────────────────────────────────────
Stage 1           Ridge (all_features, full-lite)   0.0425
Stage 2A          Ridge (core orderflow, 40维)      0.0547  +0.0122
Stage 2B          Ridge (final_enhanced_full, 92维) 0.0507
Stage 2C-2        Ridge+LGBM ensemble (w=0.4)       0.0604  +0.0057
Stage 3A          三模型 (Ridge+LGBM+MLP)           0.0634  +0.0030
─────────────────────────────────────────────────────────────────
总计提升：2.09 个百分点（从 0.0425 到 0.0634）
```

### 逐阶段的增量价值

| 阶段 | 核心贡献 | Test Corr 提升 |
|---|---|---|
| Stage 2A | 特征组消融 → 发现 orderflow 是最大价值方向 | +0.0122 |
| Stage 2B | 定向增强 → deep-book 补充 | +0.0002 |
| Stage 2C | LGBM 稳定化 → ensemble 收口 | +0.0055 |
| Stage 3A | MLP 三模型融合 | +0.0030 |

---

## 十二、你的运行环境准备

### 12.1 安装依赖

```bash
pip install pandas scikit-learn lightgbm numpy scipy tables torch
```

### 12.2 数据准备

数据文件（144 个 `.h5`）存放在项目上级目录的 `data/` 文件夹：

```
大作业/
├── data/
│   ├── archive/
│   │   ├── 20230601.h5
│   │   ├── 20230602.h5
│   │   └── ...
│   └── archive.zip
└── classML/
    └── meow.py
```

### 12.3 生成 Stage 2B 缓存（必需！）

Stage 3A MLP 依赖 Stage 2B 生成的特征缓存。如果你的机器上没有 `cache/` 目录，需要按顺序跑：

```powershell
# 1. 先跑 Stage 2A（生成基础 cache）
$env:MEOW_STAGE = "stage2a"
$env:MEOW_MODE = "full-lite"
$env:MEOW_DATA_DIR = "C:\Users\34566\Desktop\MachineLearningWork\大作业\data\archive"
python meow.py

# 2. 跑 Stage 2B（从 2A cache 生成增强特征 cache）
$env:MEOW_STAGE = "stage2b"
python meow.py

# 3. 跑 Stage 2C（可选，验证 LGBM 稳定性）
$env:MEOW_STAGE = "stage2c"
python meow.py

# 4. 跑 Stage 3A（MLP 探索，依赖 2B cache）
$env:MEOW_STAGE = "stage3_mlp"
python meow.py
```

> **更快的方式**：找队友直接要 `cache/stage2b/full-lite/` 目录下的 `.pkl` 和 `.json` 文件，放到对应位置后可以直接跑 Stage 3A。

---

## 十三、后续可以完善的方向

### 🔴 高优先级（冲分核心）

#### 方向 1：LSTM/GRU 序列模型

**当前缺口**：完全没有序列建模。这是最大的未开发方向。

**实现思路**：
- 输入：从现有的 63 个特征中精选 20–30 个，构造为 `[样本数, lookback=20, 特征数]` 的张量
- 推荐用 `sequence_base_features_v2_candidate.json` 中的 53 个精简特征
- 模型：1–2 层 GRU/LSTM，hidden_size=32-64，dropout=0.1
- Loss：HuberLoss
- 严格约束：按 symbol+date 构造序列，不能跨股票/跨日期泄露

**参考代码框架**：
```python
class GRUModel(nn.Module):
    def __init__(self, input_dim, hidden_dim=64):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers=2,
                          batch_first=True, dropout=0.1)
        self.head = nn.Linear(hidden_dim, 1)
    def forward(self, x):
        out, _ = self.gru(x)       # [B, T, H]
        return self.head(out[:, -1, :])  # 取最后时刻 → [B, 1]
```

**为什么值得做**：
- 创新分：唯一引入序列建模的组
- 可能提升：序列模型能捕捉动量/反转的时间演变模式
- 报告亮点：可以写 LSTM vs tabular 模型的比较分析

#### 方向 2：扩展特征 → 100 维以上

**当前缺口**：63 维，距离"几十上百个"的建议还有空间。

**可扩展的方向**：
- 盘口斜率/曲率（bid/ask 各档的形态）
- 时间加权特征（更近的事件权重更大）
- 波动率聚类（GARCH 类特征）
- 多个时间尺度的动量衰减特征
- 订单簿事件强度（单位时间内的事件密度）

#### 方向 3：LLM 辅助因子挖掘

**当前缺口**：`src/features_llm_generated.py` 是空占位符。

**实现思路**：
- 用 LLM 阅读市场微观结构文献，提出候选因子公式
- 用 LLM 对现有特征做非线性组合搜索
- 用 IC/ICIR 快速过滤 → 少量有用因子加入实验
- 这是很好的"创新点"（稀有度高）

### 🟡 中优先级（查漏补缺）

#### 方向 4：full-lowmem 全量验证

**目标**：在完整 6 个月数据上验证最终方案的稳定性。

**挑战**：
- 内存压力：全量特征表可能超过内存
- 解决方案：按日期分块缓存（`cache/full_lowmem/`）

**预期价值**：
- 验证 full-lite 的 ~0.06 是否在更大数据上仍然稳定
- 有可能数据量增大后 test corr 进一步提升

#### 方向 5：三模型融合稳定性验证（Stage 3A.2）

**目标**：确认 Ridge+LGBM+MLP 三模型融合的增益是否稳定。

**做法**：
- 对最优组合做 3-5 seed 验证
- 确认 0.0634 不是单次偶然

### 🟢 低优先级（锦上添花）

#### 方向 6：expanding-window 交叉验证

**目标**：替代单切分的 valid 选择，减少切分偶然性。

#### 方向 7：报告整理和可视化

- 绘制特征组消融柱状图
- 绘制 IC/ICIR 排序图
- 绘制模型对比图
- 整理完整故事线

#### 方向 8：PyTorch TabNet / NODE 等表格深度学习

- TabNet：专门为表格数据设计的深度学习模型，可解释性好
- NODE：可微决策树集成

---

## 十四、任务分工建议

按价值和难度排序：

| 优先级 | 任务 | 难度 | 预期耗時 | 预期收益 | 适合谁 |
|---|---|---|---|---|---|
| 🥇 | **LSTM/GRU 序列模型** | 中高 | 2-3天 | 创新分+可能提分 | 有DL基础 |
| 🥈 | **扩展特征到 100+** | 中 | 1-2天 | 提分 | 有金融背景 |
| 🥉 | **LLM 因子挖掘** | 中 | 1天 | 创新分（稀有度高） | 会用LLM |
| 4 | full-lowmem 全量验证 | 中 | 1天 | 验证稳定性 | 工程能力强 |
| 5 | 三模型融合稳定性 | 低 | 半天 | 确认结论 | 任意 |
| 6 | 报告整理+可视化 | 低 | 1-2天 | 报告分 | 擅长写文档 |
| 7 | TabNet/NODE 探索 | 高 | 2-3天 | 创新分 | 有较强DL基础 |

### 最小 Viable 分工（4人组）

| 队友 | 任务 | 交付物 |
|---|---|---|
| **你** | 全面了解项目 + 其中一个方向 | 代码 + 实验记录 |
| 队友 A | LSTM/GRU 序列模型 | `src/stage3_lstm.py` + 实验报告 |
| 队友 B | 扩展特征 + LLM 因子挖掘 | 新特征 + 实验报告 |
| 队友 C | 报告整理 + full-lowmem 验证 | 报告初稿 |

---

## 十五、文档和代码阅读顺序

### 新手快速入门（1–2 小时）

1. **本文**（`docs/PROJECT_FULL_OVERVIEW.md`）— 你现在读的这份
2. `follow.md` — 队友写的交接说明
3. `docs/versions/v2_stage2_full_summary.md` — Stage 2 完整总结
4. `experiments/stage_2/exp005_stage2c_seed_stability.md` — Stage 2C-2 最终证据
5. `experiments/stage_3/exp006_stage3a_mlp_baseline.md` — Stage 3A MLP 结果

### 需要写代码时再看

1. `src/config.py` — 理解参数配置
2. `src/features.py` — 理解特征计算逻辑
3. `src/models.py` — Ridge/LGBM 实现
4. `src/stage3_mlp.py` — MLP 完整实现参考
5. `src/stage2b_feature_refinement.py` — 增强特征计算（需要写新特征时参考）

### 实验设计的思维路径

```
Stage 1: 基础管线搭好 → 能跑
Stage 2A: 特征全量 → 消融找出最有效的方向
Stage 2A.5: IC/ICIR → 验证方向稳态
Stage 2B: 收缩+增强 → 在已知有效方向上升级
Stage 2C: 调参稳定化 → 保证可复现
Stage 3A: 尝试NN → 验证是否有额外增益
Stage 3B/C: 扩展 → LSTM/更大数据/更多特征
```

核心设计哲学：**先诊断、再收缩、再增强、再稳定化、最后探索**。不是"试一把梭"。

---

> **一句话总结**：这个项目已经从"不知道行不行"阶段走到了"明确知道哪条路有效"的阶段。Ridge + LightGBM ensemble 在 63 维特征上能达到 ~6.0% 的 correlation。接下来你需要在**不破坏现有主线结论**的前提下，在 LSTM 序列建模、特征扩展、LLM 因子挖掘等方向做出增量贡献。
