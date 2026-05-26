# 更新后的项目路线与文档规范

更新时间：2026-05-26

## Git 与仓库边界

- GitHub 只管理 `MLall/classML` 这个代码库。
- `MLall/data`、`MLall/original_meow` 等外层目录不进入 Git。
- 当前开发分支：`feat/new-pipeline`
- 主分支：`main`
- `temp_plan/` 可以提交到 `feat/new-pipeline`，作为“初步探索”和方案记录。
- 正式代码、实验记录和说明文档都应位于 `classML` 内。

## Markdown 文档体系

后续实现时建议新增统一说明目录：

```text
classML/
  docs/
    README_PROJECT.md
    roadmap.md
    versions/
      v1_core_feature_pipeline.md
      v2_feature_validation_enhancement.md
      v3_innovation_model_ensemble.md
```

### `docs/README_PROJECT.md`

用途：给自己、队友和助教快速理解整个项目。

建议内容：

- 项目任务简介
- 如何运行：`python meow.py`
- 当前默认运行模式：quick/full 在哪里改
- 目录结构说明
- 每个 `.py` 文件负责什么
- 数据不进 Git 的说明
- 当前主模型与核心特征简介

### `docs/roadmap.md`

用途：记录总体方案路线和后续改进方向。

建议内容：

- 三阶段路线
- 每阶段目标
- 每阶段输入/输出
- 计划做但暂缓的内容
- 后续报告可写的创新点

### `docs/versions/v1_core_feature_pipeline.md`

用途：说明第一版强 baseline。

必须记录：

- v1 的设计目标
- features-v1 包含哪些特征组
- Ridge、LightGBM、ensemble 的作用
- 时间切分方式
- quick/full 差异
- 每个代码文件职责
- 已知限制和下一版改进方向

### `docs/versions/v2_feature_validation_enhancement.md`

用途：说明第二阶段验证、筛选和增强。

必须记录：

- feature group ablation 设计
- 单因子 IC / ICIR
- LightGBM feature importance
- 如何删除无效/不稳定特征
- 新增增强特征的动机

### `docs/versions/v3_innovation_model_ensemble.md`

用途：说明第三阶段创新和模型增强。

必须记录：

- LLM-assisted factor mining 思路
- 多 seed LightGBM ensemble
- MLP 小模型
- LSTM 小实验
- 哪些结果进入最终方案，哪些只写入探索过程

## 更新后的三阶段总路线

### 阶段一：Core Feature Pipeline

目标：强 baseline 一步到位。

核心要求：

1. 保持 `python meow.py` 入口兼容。
2. 新增 `src/` 模块化管线。
3. 实现 quick/full 模式。
4. 实现按时间切分验证。
5. 自动输出 MSE、Pearson Corr、R2。
6. 自动生成实验记录。
7. 实现 Ridge。
8. 实现 LightGBM。
9. 实现 `0.8 * LGBM + 0.2 * Ridge` 简单 ensemble。
10. 一次性实现完整核心微观结构特征。

阶段一不是弱 baseline，而是直接建立可复现、可解释、可扩展的强 baseline。

阶段一文档不要拖慢实现。最低要求先完成：

- `docs/roadmap.md`
- `experiments/exp001_core_feature_pipeline.md`

`docs/README_PROJECT.md` 和 `docs/versions/` 下的版本说明可以在 pipeline 跑通后补充。

### 阶段二：Feature Validation & Enhancement

目标：从“特征做出来了”变成“知道哪些特征真的有用”。

重点：

1. feature group ablation
2. 单因子 IC / ICIR
3. LightGBM feature importance
4. 删除明显无效或不稳定特征
5. 加少量更深盘口、VWAP、盘口斜率增强特征

阶段二不是无脑继续堆特征，而是验证、筛选、增强。

### 阶段三：Innovation & Model Ensemble

目标：冲报告创新分，并尝试最后提分。

方向：

1. LLM-assisted factor mining
2. 多 seed LightGBM ensemble
3. MLP 小模型
4. LSTM 小实验

这部分主要服务于创新性、探索度和最终提分，不影响第一阶段主线稳定运行。

## 阶段一 features-v1 定版

过去收益特征命名暂时保持 `ret_*`，不改成 `bret_*`。这里的 `ret_*` 表示当前时刻可见的历史收益，必须通过历史 `shift` 计算，不能使用未来价格或 `fret12`。

### A. 价格收益

- `ret_1`
- `ret_3`
- `ret_6`
- `ret_12`
- `ret_24`
- `ret_60`
- `hl_range`
- `oc_return`
- `close_to_high`
- `close_to_low`

### B. 波动率

- `vol_6`
- `vol_12`
- `vol_24`
- `vol_60`
- `ret_12_over_vol_12`
- `ret_24_over_vol_24`

### C. 盘口

- `spread`
- `imbalance_1`
- `imbalance_5`
- `turnover_imbalance_5`
- `depth_5`
- `depth_money_5`

### D. 成交流

- `trade_count_imb`
- `trade_qty_imb`
- `trade_turnover_imb`
- `trade_total_qty`
- `trade_total_turnover`
- `log_trade_qty`
- `log_trade_turnover`

### E. add/cxl 订单流

- `add_count_imb`
- `add_qty_imb`
- `add_turnover_imb`
- `cxl_count_imb`
- `cxl_qty_imb`
- `cxl_turnover_imb`
- `cxl_pressure_up`
- `net_buy_liquidity`
- `net_sell_liquidity`
- `net_liquidity_imb`
- `upward_order_pressure`

实现要求：

- add/cxl 订单流保留在阶段一。
- 但实现必须支持字段缺失降级：如果 add/cxl 必需列不存在，则跳过对应特征并记录日志，不中断主流程。

核心因子：

```python
upward_order_pressure = (
    addBuyQty + cxlSellQty - addSellQty - cxlBuyQty
) / (
    addBuyQty + cxlSellQty + addSellQty + cxlBuyQty + 1e-9
)
```

解释：

- `addBuyQty`：新增买盘，偏利多。
- `cxlSellQty`：卖单撤掉，偏利多。
- `addSellQty`：新增卖盘，偏利空。
- `cxlBuyQty`：买单撤掉，偏利空。

这个因子可以作为报告中的核心微观结构因子之一，因为它把新增委托和撤单行为合成了一个“向上订单压力”。

### F. rolling

rolling 变量分成两类。

第一类：方向/压力类变量。

这些变量表示“买方强还是卖方强”“向上压力还是向下压力”：

- `ret_1`
- `spread`
- `imbalance_5`
- `turnover_imbalance_5`
- `trade_qty_imb`
- `trade_turnover_imb`
- `add_qty_imb`
- `cxl_pressure_up`
- `upward_order_pressure`

这些默认做 rolling `mean/std`。rolling `sum` 可以保留，表示累计方向压力，但不是报告中的主解释对象。

第二类：数量/金额/深度类变量。

这些变量表示“市场活不活跃”“成交多不多”“盘口厚不厚”：

- `trade_total_qty`
- `trade_total_turnover`
- `log_trade_qty`
- `log_trade_turnover`
- `depth_5`
- `depth_money_5`

这些可以做 rolling `mean/std/sum`。

窗口：

- `3`
- `6`
- `12`
- `24`
- `60`

统计：

- `mean`
- `std`

其中以下方向/压力类变量可额外做 `sum`：

- `trade_qty_imb`
- `trade_turnover_imb`
- `add_qty_imb`
- `upward_order_pressure`

注意：

- rolling 默认窗口保留 `3, 6, 12, 24, 60`。
- 如果特征数量或运行时间过大，优先保留窗口 `6, 12, 24`。
- 窗口 `3` 和 `60` 作为可选扩展。
- 如果运行压力大，优先减少 rolling/ewm 的窗口数量，而不是删除核心特征组。
- rolling 只能对核心变量做，避免特征数量爆炸。

### G. ewm

变量：

- `ret_1`
- `imbalance_5`
- `trade_qty_imb`
- `upward_order_pressure`

span：

- `6`
- `12`
- `24`

统计：

- ewm mean

### H. 横截面 rank/zscore

分组键：

- `date`
- `interval`

变量：

- `ret_12`
- `ret_24`
- `imbalance_5`
- `spread`
- `turnover_imbalance_5`
- `depth_5`
- `trade_qty_imb`
- `trade_turnover_imb`
- `add_qty_imb`
- `upward_order_pressure`

对每个变量做：

- `rank_变量名`
- `z_变量名`

### I. 交叉特征

- `ret_12_x_imbalance_5`
- `ret_6_x_imbalance_5`
- `ret_12_x_spread`
- `ret_12_x_depth`
- `pressure_per_depth`
- `ret_12_x_trade_qty_imb`
- `ret_12_x_upward_order_pressure`

`pressure_per_depth` 明确为：

```python
pressure_per_depth = upward_order_pressure / (np.log1p(depth_5) + 1e-9)
```

解释：同样的向上订单压力，如果盘口深度更薄，可能对价格产生更强影响。

## 暂不进入阶段一的特征

以下放到阶段二：

- `imbalance_10`
- `imbalance_20`
- `book_width_5`
- `book_width_10`
- `book_width_20`
- `bid_slope_5`
- `ask_slope_5`
- `buy_vwap`
- `sell_vwap`
- `buy_price_pressure`
- `sell_price_pressure`
- `trade_buy_range`
- `trade_sell_range`
- 更复杂的成交价格分布特征

原因：

1. 对字段完整性要求更高。
2. 缺失处理更麻烦。
3. 阶段一要先保证主线跑通。
4. 有 baseline 后再判断是否值得加入。

## 阶段二消融设计

建议 ablation 顺序：

1. price only
2. price + book
3. price + book + trade
4. price + book + trade + order flow
5. all + rolling/ewm
6. all + cross-section
7. all + cross features
8. ensemble

每组都记录：

- 特征组
- 模型
- 日期切分
- MSE
- Pearson Corr
- R2
- 结论

## 实现注意

- 禁止使用 `fret12` 构造特征。
- 所有 `shift`、`rolling`、`ewm` 默认必须按 `["symbol", "date"]` 分组，避免跨交易日把前一天收盘和后一天开盘直接接起来。
- 横截面必须按 `["date", "interval"]`。
- 所有比值分母加 `1e-9`。
- 若字段不存在，跳过该特征并记录日志，不报错。
- `feature_cols` 必须排除 `symbol`、`date`、`interval`、`fret12` 和非特征列。
- 默认用 `pytorch_env` 运行，不用 base 环境判断依赖。
- features-v1 特征数量要适当控制，但不要砍太狠。第一阶段目标是强 baseline，不是极简 baseline。

## 给执行 AI 的简版指令

第一阶段直接实现强 baseline：

- 新 `src/` 管线。
- `quick/full` 配置。
- 时间切分。
- Ridge、LightGBM、`0.8 LGBM + 0.2 Ridge` ensemble。
- 自动实验记录。
- features-v1 包含价格、波动率、盘口、成交流、add/cxl 订单流、rolling、ewm、横截面和少量交叉特征。

第一阶段最低要求先完成：

- `docs/roadmap.md`
- `experiments/exp001_core_feature_pipeline.md`

`docs/README_PROJECT.md` 和 `docs/versions/v1_core_feature_pipeline.md` 可以在 pipeline 跑通后补充。

第一阶段不做：

- 深度盘口增强。
- VWAP 压力增强。
- 盘口斜率。
- MLP/LSTM。
- LLM 自动因子挖掘。

## 阶段一模型训练设计

阶段一包含三个模型：

1. Ridge
   - 作用：作为线性 baseline 和 sanity check。
   - 训练前需要对特征做缺失值填充和 `StandardScaler`。
   - 用于判断 features-v1 在线性模型下是否已经有基本预测能力。

2. LightGBM
   - 作用：阶段一主模型。
   - 适合表格型金融微观结构特征，可以学习非线性关系和特征交互。
   - 对缺失值和异常值相对稳健。
   - 输出 feature importance，供阶段二分析。

3. Ensemble
   - 公式：`pred = 0.8 * pred_lgbm + 0.2 * pred_ridge`
   - 作用：利用 Ridge 的线性稳定性和 LightGBM 的非线性表达能力，降低单模型波动。

训练流程：

1. 读取数据并按时间切分：
   - Train: `2023-06-01` ~ `2023-11-15`
   - Valid: `2023-11-16` ~ `2023-11-30`
   - Local Test: `2023-12-01` ~ `2023-12-31`

2. 在训练集上完成缺失值填充策略拟合。
   - Ridge 使用训练集统计值填充，并做 `StandardScaler`。
   - LightGBM 可以保留 `NaN` 或使用统一填充策略，但 `inf` 必须转为 `NaN`。

3. 分别训练 Ridge 和 LightGBM。

4. 在 valid/local test 上输出：
   - MSE
   - Pearson Corr
   - R2

5. 保存实验记录：
   - `run_mode`
   - 日期切分
   - 模型参数
   - 特征数量
   - 指标结果
   - 简短结论
