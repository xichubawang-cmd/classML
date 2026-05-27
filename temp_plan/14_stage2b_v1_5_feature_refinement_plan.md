# Stage 2B-v1.5 Feature Refinement Plan

## 1. 定位

Stage 2B-v1.5 的定位是：

Model-aware Feature Refinement & Targeted Enhancement。

这一阶段不再盲目堆特征，而是基于 Stage 2A 和 Core IC/ICIR 的证据，做分层、可归因的特征优化。

核心目标：

- 保留 Ridge 作为稳定线性参照。
- 重点观察 LightGBM small 是否从更干净、更有结构的特征中受益。
- 用 valid-selected ensemble 作为最终候选。
- 找到一套 stable tabular features v2 candidate。
- 为 Stage 3 的 MLP / LSTM / GRU 预留 sequence base features v2 candidate。

当前关键证据：

- Ridge 当前是最稳定的单模型。
- baseline LightGBM 弱于 Ridge，但 small / regularized LightGBM 明显好于 baseline LightGBM。
- ensemble 最优权重偏 Ridge，目前约为 0.2 LGBM + 0.8 Ridge。
- order flow 在 ablation 和 IC/ICIR 中最稳定。
- trade 有信号，但稳定性弱于 order flow。
- rolling / ewm 不是越多越好，部分 rolling / ewm 特征可能带来噪声。

## 2. 执行原则

Stage 2B-v1.5 保留四段结构：

1. 2B-1: Base feature config comparison
2. 2B-2: Order-flow enhanced v1
3. 2B-3: Trade / VWAP enhanced
4. 2B-4: Deep book enhanced + innovation preview

执行原则：

- 默认使用 `MEOW_MODE=full-lite`。
- 不强行 full。
- 尽量复用 Stage 2A cache。
- 不训练 MLP / LSTM。
- 不实现完整 LLM factor mining。
- 不使用 `fret12` 构造任何特征。
- 字段缺失时跳过并记录，不中断主流程。
- 每一步递进对比，不把所有增强特征一次性混成大包。

## 3. 2B-1: Base Feature Config Comparison

### 3.1 目的

先比较不同基础特征配置，确认最稳的 base config。

这里不是新增特征，而是通过收缩和组合，判断：

- cross-section 是否有帮助。
- existing interaction 是否有帮助。
- 收缩版 rolling 是否有帮助。
- all_features 是否仍值得作为候选。

### 3.2 五套基础配置

#### A. core_orderflow

包含：

- price
- vol
- book
- trade
- orderflow

排除：

- rolling
- ewm
- cross-section
- interaction

作用：

- 最干净的核心基线。
- 对应 Stage 2A 中 test 表现较好的核心组。

#### B. core_orderflow_plus_cross

包含：

- core_orderflow
- cross-section rank / zscore
- existing interaction features

排除：

- rolling
- ewm

作用：

- 测试横截面和现有交叉特征在不引入 rolling 噪声时是否有帮助。

#### C. core_orderflow_lite_rolling

包含：

- core_orderflow_plus_cross
- limited rolling

限制：

- rolling windows: 12, 24
- rolling stats: mean only by default
- no rolling sum
- no rolling 60
- avoid broad rolling std unless explicitly selected

作用：

- 测试收缩版 rolling 是否比完全不用 rolling 更好。

#### D. all_without_rolling_ewm

包含：

- Stage 2A 中 valid-best 的 compact config。

作用：

- 紧凑强基线。

#### E. all_features

包含：

- 原 features-v1 全部特征。

作用：

- 旧 reference baseline。
- 不作为默认候选，只用于比较。

### 3.3 评估模型

每个 config 评估：

- Ridge
- lgbm_small
- valid-selected ensemble

ensemble 扫描：

```text
pred = w * pred_lgbm + (1 - w) * pred_ridge
w = 0.0, 0.1, ..., 1.0
```

重点新增诊断指标：

```text
valid_lgbm_gain_over_ridge = valid_corr_lgbm - valid_corr_ridge
test_lgbm_gain_over_ridge = test_corr_lgbm - test_corr_ridge
```

说明：

- `lgbm_gain_over_ridge` 在同一 config 下由 `lgbm_small` corr 减 Ridge corr 得到。
- 如果 CSV 每行是 `config_name, model, ...`，该字段可只填在 `lgbm_small` 行，或额外生成 `config_summary` 行。
- Ridge 行和 ensemble 行可以留空，避免赋予该指标不自然的含义。

目的：

- 判断新配置是否真的帮助 LightGBM。
- 避免只看到整体 ensemble 提升，却不知道树模型是否改善。

输出：

```text
outputs/stage2b_feature_config_compare.csv
```

字段：

- config_name
- model
- num_features
- valid_mse
- valid_corr
- valid_r2
- test_mse
- test_corr
- test_r2
- best_ensemble_weight_lgbm
- valid_lgbm_gain_over_ridge
- test_lgbm_gain_over_ridge

## 4. 2B-2: Order-Flow Enhanced v1

### 4.1 目的

order flow 是当前证据最强的方向，因此第一批增强特征围绕 Order-Flow Pressure Family 展开。

核心思想：

- 不只看静态盘口。
- 也看新增单和撤单如何改变买卖力量。
- 再结合 depth、spread 和真实成交方向，构造更适合 LightGBM 的非线性结构。

### 4.2 orderflow_enhanced_v1

在 2B-1 找到的 best_base_config 上新增以下特征。

如果必需字段缺失，则跳过对应特征并记录 skipped list。

#### upward_turnover_pressure

```text
upward_turnover_pressure =
(addBuyTurnover + cxlSellTurnover - addSellTurnover - cxlBuyTurnover)
/
(addBuyTurnover + cxlSellTurnover + addSellTurnover + cxlBuyTurnover + eps)
```

含义：

- 用金额而不是数量衡量综合向上订单压力。

#### order_pressure_per_depth_money

```text
order_pressure_per_depth_money =
upward_order_pressure / (log1p(depth_money_5) + eps)
```

含义：

- 同样的订单压力，在盘口金额深度更薄时可能影响更强。

#### turnover_pressure_per_depth_money

```text
turnover_pressure_per_depth_money =
upward_turnover_pressure / (log1p(depth_money_5) + eps)
```

含义：

- 金额版订单压力相对于盘口金额深度的强度。

#### order_pressure_x_trade_qty_imb

```text
order_pressure_x_trade_qty_imb =
upward_order_pressure * trade_qty_imb
```

含义：

- 挂单压力偏多，同时真实成交也偏主买时，信号更可信。

#### order_pressure_x_spread

```text
order_pressure_x_spread =
upward_order_pressure * spread
```

含义：

- spread 较大时，同样订单压力可能更容易推动价格。

#### net_liquidity_per_depth

```text
net_liquidity_per_depth =
net_liquidity_imb / (log1p(depth_5) + eps)
```

含义：

- 净流动性变化相对于盘口深度的强度。

### 4.3 orderflow_enhanced_extra

如果字段存在，可额外新增，但必须单独标记为 `orderflow_enhanced_extra`，不要和 v1 混淆。

候选：

- add_turnover_pressure
- cxl_turnover_pressure_up
- order_pressure_x_trade_turnover_imb

### 4.4 对比方式

递进比较：

1. best_base_config
2. best_base_config + orderflow_enhanced_v1
3. best_base_config + orderflow_enhanced_v1 + orderflow_enhanced_extra, if available

`best_base_config` 默认只按 valid corr 选择。

local test 只用于最终报告和稳定性检查，不参与配置选择，避免本地 test 参与调参。

每组评估：

- Ridge
- lgbm_small
- valid-selected ensemble

输出追加到：

```text
outputs/stage2b_enhancement_compare.csv
```

## 5. 2B-3: Trade / VWAP Enhanced

### 5.1 目的

trade 类特征在 2A 中有贡献，但稳定性弱于 order flow。

这一组特征的目标是判断：

- 成交价格是否提供额外信息。
- 成交活跃度和成交方向结合后是否更稳定。
- trade 特征能否帮助 LightGBM 学到更清晰的非线性结构。

### 5.2 字段检查

先检查 sell 侧和 high / low 字段是否完整。

完整字段包括：

- tradeBuyTurnover
- tradeBuyQty
- tradeSellTurnover
- tradeSellQty
- tradeBuyHigh
- tradeBuyLow
- tradeSellHigh
- tradeSellLow

如果字段完整，使用 full trade_vwap_enhanced。

如果 sell 字段或 high / low 不完整，使用 buy-only fallback。

### 5.3 full trade_vwap_enhanced

新增：

```text
buy_vwap = tradeBuyTurnover / (tradeBuyQty + eps)
sell_vwap = tradeSellTurnover / (tradeSellQty + eps)
buy_price_pressure = (buy_vwap - midpx) / midpx
sell_price_pressure = (sell_vwap - midpx) / midpx
buy_sell_vwap_gap = (buy_vwap - sell_vwap) / midpx
trade_buy_range = (tradeBuyHigh - tradeBuyLow) / midpx
trade_sell_range = (tradeSellHigh - tradeSellLow) / midpx
trade_activity_x_qty_imb = log_trade_qty * trade_qty_imb
```

### 5.4 buy-only fallback

如果 sell 字段缺失，至少新增：

```text
buy_vwap = tradeBuyTurnover / (tradeBuyQty + eps)
buy_price_pressure = (buy_vwap - midpx) / midpx
trade_activity_x_qty_imb = log_trade_qty * trade_qty_imb
```

### 5.5 对比方式

递进比较：

1. best_base + orderflow_enhanced_v1
2. best_base + orderflow_enhanced_v1 + trade_vwap_enhanced

每组评估：

- Ridge
- lgbm_small
- valid-selected ensemble

输出追加到：

```text
outputs/stage2b_enhancement_compare.csv
```

## 6. 2B-4: Deep Book Enhanced

### 6.1 目的

deep book 是第三优先级。

它不是当前主线，但如果字段齐全，可以测试更深层流动性结构是否对 LightGBM 有帮助。

### 6.2 字段检查

先检查是否存在：

- bsize5_9
- asize5_9
- bsize10_19
- asize10_19
- bid9
- ask9
- bid19
- ask19

字段适配规则：

- 如果存在 `bsize5_9` / `asize5_9` / `bsize10_19` / `asize10_19` 这类汇总字段，优先使用汇总字段。
- 如果不存在汇总字段，但存在逐档字段，例如 `bid5` 到 `bid9`、`ask5` 到 `ask9`、`bsize5` 到 `bsize9`、`asize5` 到 `asize9`，允许由逐档字段安全求和生成 10 档或 20 档聚合量。
- 如果汇总字段和逐档字段都不存在，则跳过对应 deep book 特征并记录 missing columns。

如果字段不齐：

- 不阻塞主线。
- 记录 missing columns。
- 在 exp003 中说明 deep book skipped。

### 6.3 deep_book_enhanced

字段齐全时新增：

```text
bid_size_10 = bsize0_4 + bsize5_9
ask_size_10 = asize0_4 + asize5_9
imbalance_10 = (bid_size_10 - ask_size_10) / (bid_size_10 + ask_size_10 + eps)

bid_size_20 = bsize0_4 + bsize5_9 + bsize10_19
ask_size_20 = asize0_4 + asize5_9 + asize10_19
imbalance_20 = (bid_size_20 - ask_size_20) / (bid_size_20 + ask_size_20 + eps)

book_width_5 = (ask4 - bid4) / midpx
book_width_10 = (ask9 - bid9) / midpx
book_width_20 = (ask19 - bid19) / midpx

bid_slope_5 = (bid0 - bid4) / midpx
ask_slope_5 = (ask4 - ask0) / midpx
```

### 6.4 对比方式

递进比较：

1. best_base + orderflow_enhanced_v1 + trade_vwap_enhanced
2. best_base + orderflow_enhanced_v1 + trade_vwap_enhanced + deep_book_enhanced

输出追加到：

```text
outputs/stage2b_enhancement_compare.csv
```

## 7. Innovation Handling

本轮重点写两个创新点。

### 7.1 Order-Flow Pressure Family

说明：

- 基于 add / cxl 构造订单流压力族因子。
- 包括数量压力、金额压力、压力 / 深度、压力 x 成交、压力 x spread。
- 从微观结构角度刻画新增买盘、撤卖单、新增卖盘、撤买单对未来价格方向的影响。

报告表达：

```text
我们不仅使用静态盘口和成交特征，还进一步基于新增单和撤单行为构造订单流压力族因子，并将压力与盘口深度、spread、真实成交方向结合，形成更适合非线性模型学习的微观结构特征。
```

### 7.2 Model-aware Feature Refinement

说明：

- 不是盲目堆特征。
- 基于 Stage 2A ablation、LightGBM diagnostics、IC/ICIR 结果反向设计特征。
- 同时观察 Ridge、LightGBM、ensemble。
- 记录 `lgbm_gain_over_ridge`，判断特征是否真正帮助 LightGBM。

### 7.3 LLM factor mining preview

本轮不实现完整 LLM factor mining。

只保留接口：

```python
def add_llm_generated_features(df, feature_cols):
    # TODO: Stage 3
    return df, feature_cols
```

说明：

- Stage 3 可让 LLM 基于 order flow、trade、deep book 原子字段生成候选公式。
- 后续用 IC/ICIR 与 valid/test 指标筛选。

## 8. Feature List Outputs

输出：

```text
outputs/stable_tabular_features_v2_candidate.json
outputs/sequence_base_features_v2_candidate.json
```

### 8.1 stable_tabular_features_v2_candidate

用途：

- Ridge
- LightGBM
- MLP
- CatBoost

内容：

- 最佳 Stage 2B feature set。
- 保留有效 base features。
- 保留有效 enhanced features。
- 只保留少量经过验证的 rolling / ewm。

### 8.2 sequence_base_features_v2_candidate

用途：

- LSTM
- GRU
- 其他序列模型

原则：

- 更偏分钟级原始状态特征。
- 保留 core orderflow / trade / book。
- 保留少量增强 orderflow / trade_vwap。
- 避免 long rolling、rolling std、rolling sum、过多 ewm。

原因：

- 序列模型本身会从历史窗口中学习时间结构，过多人造 rolling 可能重复或引入噪声。

## 9. Documentation

新增：

```text
experiments/exp003_stage2b_feature_refinement.md
```

需要包含：

1. Stage 2A 与 IC/ICIR 背景。
2. 为什么 Stage 2B 采用 model-aware feature refinement。
3. Base feature config comparison。
4. Orderflow enhanced results。
5. Trade / VWAP enhanced results。
6. Deep book enhanced results or skipped reason。
7. LightGBM-focused analysis。
8. Stable feature recommendation。
9. Sequence feature recommendation。
10. Next step。

LightGBM-focused analysis 至少回答：

- lgbm_small 是否超过 Stage 2A lgbm_small。
- `valid_lgbm_gain_over_ridge` 是否改善。
- `test_lgbm_gain_over_ridge` 是否改善。
- best ensemble 的 LGBM weight 是否提高。

## 10. Outputs

必须输出：

```text
outputs/stage2b_feature_config_compare.csv
outputs/stage2b_enhancement_compare.csv
outputs/stable_tabular_features_v2_candidate.json
outputs/sequence_base_features_v2_candidate.json
experiments/exp003_stage2b_feature_refinement.md
```

可选输出：

```text
temp_plan/15_stage2b_implementation_notes.md
```

用于记录：

- 实际做了哪些文件改动。
- 哪些字段缺失。
- 哪些增强组被跳过。
- 哪个配置最优。
- LightGBM 是否改善。
- 下一轮建议。

## 11. Success Criteria

Stage 2B-v1.5 完成后，应能回答：

1. 哪个基础配置最稳。
2. orderflow_enhanced_v1 是否带来提升。
3. orderflow_enhanced_extra 是否值得保留。
4. trade_vwap_enhanced 是否带来提升。
5. deep_book_enhanced 是否可运行，是否值得保留。
6. rolling / ewm 应该保留多少。
7. LightGBM 是否比 Stage 2A 改善。
8. ensemble 是否比 Stage 2A 改善。
9. stable_tabular_features_v2_candidate 应该包含什么。
10. sequence_base_features_v2_candidate 应该包含什么。

## 12. Recommended Implementation Notes

建议实现方式：

- 新增 `src/stage2b_feature_refinement.py`。
- 在 `meow.py` 中新增 `MEOW_STAGE=stage2b` 分流。
- 优先读取 Stage 2A cache。
- 对缓存 DataFrame 做新增特征和特征选择。
- 不重新从 h5 构造 features-v1。
- 不训练 MLP / LSTM。
- Ridge / lgbm_small / ensemble 评估逻辑可复用 Stage 2A 中已有模型封装。

建议运行方式：

```powershell
$env:MEOW_STAGE="stage2b"
$env:MEOW_MODE="full-lite"
F:\anaconda3\envs\pytorch_env\python.exe meow.py
```

## 13. Final Summary

Stage 2B-v1.5 的核心不是继续堆特征，而是基于 Stage 2A 与 IC/ICIR 证据做定向增强：

- order flow 是主线。
- trade / VWAP 是辅助。
- deep book 是扩展。
- rolling / ewm 做收缩。
- LightGBM 是重点观察对象。
- Ridge 是稳定参照。
- ensemble 是最终候选。
- Stage 3 需要 tabular 和 sequence 两套候选特征接口。
