# 阶段二总览：Validation 与 Enhancement

更新时间：2026-05-27

## 当前背景

- 阶段一 `Core Feature Pipeline` 已完成。
- `src/` 模块化 pipeline 已经建立。
- `python meow.py` 入口保持兼容。
- features-v1 已经能完整生成。
- `full-lite` 已经跑通。
- 当前 `full-lite` 特征数约 `195`。
- 当前 Ridge 暂时优于 LightGBM。
- 当前 full 全量模式由于本机内存压力，暂时不强行运行。
- 当前默认研究验证模式使用 `MEOW_MODE=full-lite`。

## 阶段二总体划分

阶段二拆成两个部分：

- `2A: Feature Validation & Model Diagnosis`
- `2B: Feature Enhancement`

当前轮次只实现 `2A`。

当前不在阶段二做的事情：

- 不立刻大规模新增特征
- 不做 MLP
- 不做 LSTM
- 不做 LLM 因子挖掘
- 不强行运行 full

## 2A：Feature Validation & Model Diagnosis

### 目标

先验证 features-v1 里面哪些部分真的有效，并诊断为什么当前 LightGBM 暂时不如 Ridge。

### 2A 主要回答的问题

1. 当前 features-v1 中，哪些特征组真的带来收益？
2. rolling / ewm 是否有帮助，还是引入了噪声？
3. add/cxl order flow 是否真的有边际贡献？
4. LightGBM 为什么暂时不如 Ridge？
5. LightGBM 是不是预测幅度过大、过小、均值偏移，或者极端预测过多？
6. ensemble 权重是否应该从固定 `0.8 * LGBM + 0.2 * Ridge` 改为基于 valid 自动选择？
7. 是否应该先筛特征、调 LightGBM，再进入增强特征开发？

### 2A 主要产出

- prediction diagnostics
- ensemble 权重扫描
- LightGBM 参数扫描
- Ridge feature group ablation
- LightGBM feature importance
- `experiments/exp002_feature_validation.md`

### 2A 工程原则

- 不能重复生成 `full-lite` 特征。
- 必须一次性构建 `train / valid / test` 特征表。
- 后续 diagnostics / weight scan / param scan / ablation / importance 全部复用同一批特征。
- `outputs/` 放机器产物，不进入 Git。
- `experiments/exp002_feature_validation.md` 进入 Git。
- 子实验失败时记录原因，但不允许整个 2A 流程崩掉。

### 2A 建议实现入口

建议新增：

- `src/stage2_validation.py`

入口约定建议为：

- 默认：`MEOW_STAGE=stage1`
- 阶段二诊断：`MEOW_STAGE=stage2a`

运行示例：

```powershell
$env:MEOW_STAGE="stage2a"
$env:MEOW_MODE="full-lite"
F:\anaconda3\envs\pytorch_env\python.exe meow.py
```

### 2A 当前默认模式

继续使用：

- `MEOW_MODE=full-lite`

原因：

- `full-lite` 已经覆盖中等规模数据
- full 当前存在内存风险
- 2A 的目标是验证方向和诊断模型，不需要立刻 full

## 2B：Feature Enhancement

### 目标

在 2A 结果基础上，有针对性地增加增强特征，而不是盲目堆特征。

### 当前轮次状态

2B 暂时不在本轮实现，只在文档与 `exp002` 的结论里预留方向。

### 2B 可能的增强方向

#### 深度盘口

- `imbalance_10`
- `imbalance_20`
- `book_width_5`
- `book_width_10`
- `book_width_20`
- `bid_slope_5`
- `ask_slope_5`

#### VWAP / 成交价格压力

- `buy_vwap`
- `sell_vwap`
- `buy_price_pressure`
- `sell_price_pressure`
- `trade_buy_range`
- `trade_sell_range`

#### order flow 增强

- 更多 add/cxl turnover pressure
- `pressure_per_depth` 变种
- 更细窗口的 order flow rolling

### 2B 进入条件

- 如果 2A 显示 book 类特征有明显贡献，优先增加深度盘口特征。
- 如果 2A 显示 trade 类特征有明显贡献，优先增加 VWAP 和成交价格压力。
- 如果 2A 显示 order flow 有明显贡献，优先增加 order flow 变种和更细压力特征。
- 如果 rolling / ewm 拖后腿，先缩减窗口或关闭部分 rolling sum，而不是继续扩特征。
- 如果 LightGBM 仍然明显弱于 Ridge，应优先调参和筛特征，不急着加复杂模型。

## 当前结论

阶段二应该先做 `2A`，先把“为什么 LGBM 暂时弱于 Ridge”讲明白，再决定 2B 往哪一类特征增强。

这意味着：

- 当前最佳动作不是继续加特征
- 当前最佳动作是做诊断、消融、参数扫描和重要性分析
- 2B 的方向要由 2A 的结果来决定
