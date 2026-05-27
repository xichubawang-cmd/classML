# 阶段二 2A 详细任务清单

更新时间：2026-05-27

## 任务定位

当前只实现：

- `2A: Feature Validation & Model Diagnosis`

当前不实现：

- `2B: Feature Enhancement`
- MLP
- LSTM
- LLM 因子挖掘
- 大规模新增特征

## 本轮目标

在不破坏 `python meow.py` 入口的前提下，实现阶段二 `2A`。

不要重构整个项目。
不要覆盖阶段一实验记录。

新增实验记录：

- `experiments/exp002_feature_validation.md`

新增输出文件统一放到：

- `outputs/`

`outputs/` 不进入 Git。

## 2A 执行结构

### 必须遵守的核心原则

2A 不能重复生成 `full-lite` 特征。

必须设计为：

1. 调用现有数据读取和 features-v1 生成逻辑。
2. 一次性构建 `full-lite` 的 `train / valid / test` 特征表。
3. 得到：
   - `X_train, y_train`
   - `X_valid, y_valid`
   - `X_test, y_test`
   - `feature_cols`
4. 后续所有 2A 子任务复用这批数据：
   - prediction diagnostics
   - ensemble weight scan
   - LightGBM parameter scan
   - Ridge feature group ablation
   - LightGBM feature importance

禁止每个子任务都重新读取 H5、重新生成特征。

### 缓存说明

如果需要缓存，可以将中间特征缓存到：

- `cache/`

但：

- `cache/` 必须被 `.gitignore` 覆盖
- `cache/` 不进入 Git

## 建议实现入口

建议新增：

- `src/stage2_validation.py`

用于组织 2A 诊断逻辑。

入口控制建议：

- 默认：阶段一正常训练入口
- 本地诊断：阶段二 `2A`

运行示例：

```powershell
$env:MEOW_STAGE="stage2a"
$env:MEOW_MODE="full-lite"
F:\anaconda3\envs\pytorch_env\python.exe meow.py
```

如当前代码已有其他阶段控制方式，可以沿用现有风格，但默认行为不能影响阶段一。

## 任务 1：Prediction Diagnostics

为 Ridge、LightGBM、ensemble 在 valid 和 local test 上输出预测分布诊断。

保存到：

- `outputs/prediction_diagnostics.csv`

每行包含：

- `split`
- `model`
- `y_mean`
- `y_std`
- `y_min`
- `y_p01`
- `y_p50`
- `y_p99`
- `y_max`
- `pred_mean`
- `pred_std`
- `pred_min`
- `pred_p01`
- `pred_p50`
- `pred_p99`
- `pred_max`
- `mse`
- `pearson_corr`
- `r2`

要求：

- valid 和 local test 都要输出
- Ridge、baseline LightGBM、fixed ensemble 都要输出
- 如果后续新增 `best_valid_ensemble`，也要输出
- 分位数使用 `1% / 50% / 99%`
- 所有指标保留足够小数，不要把 MSE 显示成 `0.00`

目的：

- 判断 LightGBM 是否预测幅度过大
- 判断 LightGBM 是否预测幅度过小
- 判断 LightGBM 是否预测均值偏移
- 判断 LightGBM 是否极端预测过多
- 判断 LightGBM 是否“相关性低但 MSE 接近”

## 任务 2：Ensemble 权重扫描

当前固定 ensemble 为：

```python
pred = 0.8 * pred_lgbm + 0.2 * pred_ridge
```

由于当前 Ridge 暂时优于 LightGBM，需要新增基于 valid 的 ensemble 权重扫描。

扫描权重：

- `w = 0.0, 0.1, 0.2, ..., 1.0`

公式：

```python
pred = w * pred_lgbm + (1 - w) * pred_ridge
```

其中：

- `w = 0.0` 表示纯 Ridge
- `w = 1.0` 表示纯 LightGBM

对 valid 计算：

- `MSE`
- `Pearson Corr`
- `R2`

保存到：

- `outputs/ensemble_weight_scan.csv`

要求：

- 不删除原来的固定 ensemble
- 固定 ensemble 命名清晰，例如：`ensemble_fixed_0.8_lgbm_0.2_ridge`
- 新增 `ensemble_best_valid`
- 用 valid `Pearson Corr` 选择最优 `w`
- 用该 `w` 在 local test 上计算指标

`exp002_feature_validation.md` 中记录：

- valid 最优 `w`
- valid 指标
- test 指标
- 是否优于 Ridge / LGBM / fixed ensemble

注意：

- 如果最优 `w = 0.0`，即纯 Ridge，不要强行混合
- `best_valid_ensemble` 必须同时报告 valid 和 test 表现

## 任务 3：LightGBM 参数扫描

当前 LightGBM 暂时不如 Ridge，不要直接认为 LGBM 无效，先测试更保守的参数。

保留当前参数作为：

- `baseline_lgbm`

新增两个参数组：

### `lgbm_regularized`

```python
{
    "objective": "regression",
    "n_estimators": 800,
    "learning_rate": 0.03,
    "num_leaves": 31,
    "max_depth": -1,
    "min_child_samples": 300,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.7,
    "reg_alpha": 1.0,
    "reg_lambda": 10.0,
    "random_state": 42,
    "n_jobs": -1,
    "verbosity": -1,
    "device_type": "cpu"
}
```

### `lgbm_small`

```python
{
    "objective": "regression",
    "n_estimators": 500,
    "learning_rate": 0.03,
    "num_leaves": 15,
    "max_depth": -1,
    "min_child_samples": 500,
    "subsample": 0.9,
    "subsample_freq": 1,
    "colsample_bytree": 0.7,
    "reg_alpha": 2.0,
    "reg_lambda": 20.0,
    "random_state": 42,
    "n_jobs": -1,
    "verbosity": -1,
    "device_type": "cpu"
}
```

每组输出 valid 和 local test 的：

- `MSE`
- `Pearson Corr`
- `R2`

保存到：

- `outputs/lgbm_param_scan.csv`

每行至少包含：

- `param_group`
- `split`
- `num_features`
- `mse`
- `pearson_corr`
- `r2`
- `n_estimators`
- `learning_rate`
- `num_leaves`
- `min_child_samples`
- `subsample`
- `colsample_bytree`
- `reg_alpha`
- `reg_lambda`

目的：

- 判断 LightGBM 当前不如 Ridge，是否是因为树太复杂
- 判断正则是否不够
- 判断 `min_child_samples` 是否太小
- 判断特征噪声是否过多
- 判断是否对短期局部关系过拟合

本轮只跑三组：

- `baseline_lgbm`
- `lgbm_regularized`
- `lgbm_small`

不要继续扩网格，不做大规模参数搜索。

## 任务 4：Feature Group Ablation

先只对 Ridge 做小型特征组消融，避免所有组都跑 LightGBM 导致耗时过长。

保存到：

- `outputs/feature_group_ablation.csv`

分组如下：

### 1. `price_vol`

包含：

- 价格收益特征
- 波动率特征

典型前缀 / 名称包括：

- `ret_`
- `vol_`
- `hl_range`
- `oc_return`
- `close_to_high`
- `close_to_low`

### 2. `price_vol_book`

包含：

- `price_vol`
- 盘口特征

典型名称包括：

- `spread`
- `imbalance_1`
- `imbalance_5`
- `turnover_imbalance_5`
- `depth_5`
- `depth_money_5`

### 3. `price_vol_book_trade`

包含：

- `price_vol_book`
- 成交流特征

典型名称包括：

- `trade_count_imb`
- `trade_qty_imb`
- `trade_turnover_imb`
- `trade_total_qty`
- `trade_total_turnover`
- `log_trade_qty`
- `log_trade_turnover`

### 4. `price_vol_book_trade_orderflow`

包含：

- `price_vol_book_trade`
- add/cxl 订单流特征

典型名称包括：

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

### 5. `all_without_rolling_ewm`

包含：

- 所有基础特征
- 横截面特征
- 交叉特征

但不包含：

- `roll`
- `ewm`

即排除所有名称中包含：

- `_roll`
- `_ewm`

的特征。

### 6. `all_features`

包含：

- features-v1 全部特征

每组记录：

- `group_name`
- `model`
- `num_features`
- `valid_mse`
- `valid_corr`
- `valid_r2`
- `test_mse`
- `test_corr`
- `test_r2`

要求：

- 每组使用 Ridge
- Ridge 仍然使用训练集缺失值填充 + `StandardScaler` + Ridge
- 不使用 valid/test 统计量做训练阶段填充
- 如果某组没有特征或特征数异常少，记录日志并跳过，不中断全流程

目的：

- 判断 price/vol 是否已经提供主要信号
- 判断 book 是否有边际贡献
- 判断 trade 是否有边际贡献
- 判断 order flow 是否有边际贡献
- 判断 rolling/ewm 是否有帮助还是引入噪声
- 判断全特征是否优于精简特征

## 任务 5：LightGBM Feature Importance

对每个 LightGBM 参数组输出 feature importance。

保存到：

- `outputs/feature_importance_lgbm_<param_group>.csv`

至少包含：

- `feature`
- `importance_gain`
- `importance_split`

要求：

- 至少输出 `baseline_lgbm`、`lgbm_regularized`、`lgbm_small`
- 按 `importance_gain` 降序保存
- 如果某组训练失败，记录失败原因，不中断其他组

实现要求：

- 不能只依赖 sklearn 的 `feature_importances_`
- 必须显式从 booster 提取：

```python
booster = model.booster_
gain = booster.feature_importance(importance_type="gain")
split = booster.feature_importance(importance_type="split")
```

目的：

- 判断 LightGBM 是否主要依赖波动率
- 判断是否主要依赖 spread
- 判断是否过度依赖 rolling 特征
- 判断是否主要依赖 order flow
- 判断是否主要依赖 depth
- 判断是否主要依赖 cross-section

如果 top features 过度集中在少数不稳定 rolling 特征上，阶段 `2B` 需要考虑筛掉部分噪声特征或收缩 rolling/ewm 窗口。

## 任务 6：实验记录 exp002

新增并自动更新：

- `experiments/exp002_feature_validation.md`

建议结构：

### `Exp 002 - Feature Validation & Model Diagnosis`

#### Run Summary

- `run_mode`
- `total_seconds`
- `peak_rss_mb`
- `data_dir`

#### Background

- 阶段一 `full-lite` 发现 Ridge 暂时优于 LightGBM
- 本实验目标是诊断原因，而不是新增大规模特征

#### Time Split

- train dates
- valid dates
- test dates

#### Feature Count

- total feature count

#### Prediction Diagnostics Summary

- 简要解释 Ridge / LGBM / ensemble 的预测分布差异

#### Ensemble Weight Scan

- valid 最优 `w`
- valid 指标
- local test 指标
- 是否优于 fixed ensemble

#### LightGBM Param Scan

- 各参数组 valid/test 指标表
- 哪组最好
- 是否缩小了与 Ridge 的差距

#### Feature Group Ablation

- 每组特征数和 valid/test 指标
- 哪些特征组有边际贡献
- rolling/ewm 是否有帮助

#### LightGBM Feature Importance

- 每组 top 30 gain features

#### Conclusion

- 当前最可靠模型
- 当前最有效特征组
- LightGBM 不如 Ridge 的可能原因
- 阶段 `2B` 应该优先加什么或删什么

#### Next Step: Stage 2B

- 根据 2A 结论，决定是否加入深度盘口 / VWAP / 盘口斜率 / order flow 增强

注意：

- `exp001` 不要覆盖
- `exp002` 要能读懂，方便后续直接转进报告
- 如果某些子任务因为运行时间或内存未完成，要在 `exp002` 中明确说明

## full / full-lite 策略

当前默认继续使用：

- `MEOW_MODE=full-lite`

不要强行 full。

原因：

- `full-lite` 已经覆盖中等规模数据
- full 当前存在内存风险
- 2A 的目标是验证方向和诊断模型，不需要立刻 full

如需新增 `full-lowmem`，只做配置预留，不作为本轮硬性要求。

可预留思路：

- `rolling_windows = [12, 24]`
- `ewm_spans = [24]`
- disable rolling sum
- 保留核心基础特征、cross-section、主要 order flow

## Git 与输出约束

必须保持：

- `outputs/` 不进入 Git
- `cache/` 不进入 Git
- `models/` 不进入 Git
- `experiments/exp002_feature_validation.md` 进入 Git

2A 生成的 csv 文件放在 `outputs/`，不提交。
实验总结 markdown 放在 `experiments/`，可以提交。

## 失败处理

如果某个子实验失败，例如某个 LGBM 参数组训练失败：

- 记录失败原因
- 继续跑其他子实验
- 在 `exp002` 中说明该子实验失败

不要让整个 2A pipeline 因一个子任务失败而崩掉。

## 实现约束

请继续遵守：

- 不破坏 `python meow.py` 入口
- 不重构整个项目
- 不新增大规模特征
- 不做 MLP
- 不做 LSTM
- 不做 LLM 因子挖掘
- 不覆盖 `exp001`
- 新增 `exp002`
- valid 和 local test 都必须只用 train split 训练出的模型评估
- MSE 使用科学计数法或至少 8 位小数，避免显示成 `0.00`
- `feature_cols` 不包含 `symbol`、`date`、`interval`、`fret12`
- 禁止使用 `fret12` 构造任何特征

## 本轮完成标准

完成后应该得到：

- `experiments/exp002_feature_validation.md`
- `outputs/prediction_diagnostics.csv`
- `outputs/ensemble_weight_scan.csv`
- `outputs/lgbm_param_scan.csv`
- `outputs/feature_group_ablation.csv`
- `outputs/feature_importance_lgbm_baseline_lgbm.csv`
- `outputs/feature_importance_lgbm_lgbm_regularized.csv`
- `outputs/feature_importance_lgbm_lgbm_small.csv`

并且：

- `python meow.py` 默认行为仍然正常
- 使用 `MEOW_STAGE=stage2a` 时运行 2A
- 2A 不重复生成特征
- 不新增大规模特征
- 不做 MLP / LSTM / LLM 因子挖掘

## 当前结论

2A 本质上是：

- 一次生成特征
- 多次复用
- 先做诊断
- 先回答“为什么 LGBM 暂时不如 Ridge”
- 再决定 2B 往哪类特征增强
