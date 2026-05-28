# Stage 2 Summary (2A -> 2B -> 2C) (Up To 2026-05-28)

本文用于团队同步与报告沉淀：总结 Stage 2（含 2A/2B/2C）我们做了什么、为什么这么做、得到了哪些关键结论、结果看哪些文件、如何复现查看。默认实验模式为 `MEOW_MODE=full-lite`。

## 0. Stage 2 的一句话目标

在不盲目堆特征、不引入深度模型的前提下，把工程跑稳、把特征集“做出来”升级成“知道哪些稳”，并让 LightGBM 从“valid 看起来强、test 不稳”变成“作为 Ridge 的稳定辅助模型能带来可复现增益”，最终收口出可进入 Stage 3 的主特征集与主模型方案。

## 1. Stage 2 的输入/约束

- 入口保持：`python meow.py`（通过 `MEOW_STAGE` 选择阶段）。
- 禁止：用 `fret12` 构造特征；random split；跨交易日泄露（shift/rolling/ewm 按 `["symbol", "date"]`）。
- 本阶段默认只在 `full-lite` 上做验证（避免 full 模式内存压力）。
- 输出约定：
  - `outputs/`、`cache/` 不进 Git
  - `experiments/`、`temp_plan/` 的 md 进 Git（作为实验记录/方案沉淀）

## 2. Stage 2A：Feature Validation & Model Diagnosis

### 2A 要解决什么问题

Stage 1/2B 前的第一问是：我们做出来的 features-v1 里，哪些部分真的有效？为什么 LightGBM 一度不如 Ridge？以及 ensemble 权重到底该怎么选？

### 2A 做了什么（高层）

- 预测分布诊断：Ridge / LGBM / ensemble 在 valid/test 的预测分布、误差、相关性对比。
- ensemble 权重扫描：用 valid 选最优权重，并报告同权重在 test 的表现。
- LightGBM 参数组对比（小范围，非网格）：baseline / regularized / small。
- Ridge 特征组消融：price/vol -> +book -> +trade -> +orderflow -> (+rolling/ewm/+cross/+cross features)。
- LightGBM feature importance（gain + split）。

### 2A 关键结论（作为 2B/2C 的前置证据）

- Ridge 单模型最稳（当时 LGBM 更容易过拟合、valid 好但 test 掉）。
- rolling/ewm 并非越多越好：`all_features` 往往不如 `all_without_rolling_ewm`。
- order flow（add/cxl）贡献更稳定，是最值得强化的方向。
- ensemble 权重倾向偏 Ridge（LGBM 更像“少量非线性补充”）。

### 2A 看哪些文件

- 实验记录：`experiments/exp002_feature_validation.md`
- 输出（不进 Git）：`outputs/prediction_diagnostics.csv`、`outputs/ensemble_weight_scan.csv`、`outputs/lgbm_param_scan.csv`、`outputs/feature_group_ablation.csv`、`outputs/feature_importance_lgbm_*.csv`
- 实现入口：`src/stage2_validation.py`（`MEOW_STAGE=stage2a`）

## 3. Stage 2A.5：Core IC/ICIR Check（轻量）

### 目的

在进入 2B 之前，用轻量 IC/ICIR 验证“核心方向特征”在不同日期上的相关性是否稳定（只做少量核心特征，不做全量 195 特征 IC）。

### 关键结论（作为 2B 优先级依据）

- order flow 相关特征整体更稳定（IC/ICIR 更可靠）。
- trade 特征有信号但稳定性弱一些（适合第二优先级增强）。
- rolling/ewm 有些代表项不稳，支持“收缩 rolling/ewm”的策略。

### 看哪些文件

- 实验记录：`experiments/exp002b_core_icir.md`
- 输出（不进 Git）：`outputs/feature_icir_core.csv`
- 实现入口：`src/stage2_core_icir.py`（`MEOW_STAGE=stage2_icir`）

## 4. Stage 2B：Model-aware Feature Refinement & Targeted Enhancement

### 2B 总体策略

不再无脑扩特征，而是：

1. 先做 base feature config 对比（收缩）
2. 再按优先级做增强（orderflow -> trade/VWAP -> deep book）
3. 全程盯住 LightGBM：它是否更稳、是否对 ensemble 有稳定贡献

### 2B 发生过的关键工程问题与修复

#### 问题：Stage 2B 增强特征需要 raw columns，但 Stage 2A cache 早期只缓存了 engineered features

表现：
- trade/VWAP 与 deep-book 增强会因为 cache 缺 raw columns 而跳过（cache-limited run）。

修复 1：Stage 2A raw pass-through cache
- 在 Stage 2A cache 中额外保留 Stage 2B 所需 raw columns（但不加入 feature_cols）。
- 相关文件：`src/config.py`、`src/features.py`、`src/stage2_validation.py`

修复 2：Stage 2B cache invalidation
- Stage 2B cache meta 记录 Stage 2A cache signature（size+mtime），上游变化则自动失效重建。
- 相关文件：`src/stage2b_feature_refinement.py`

### 2B 关键结果（full-lite）

1) base config 对比显示：
- `core_orderflow_plus_cross` valid 更强，但 `core_orderflow` local test 更强。
- 这意味着 cross-section / interaction 可能存在 regime dependence，需要后续稳定性验证。

2) 增强递进对比显示：
- 逐层加入 `orderflow_enhanced_v1` -> `trade_vwap_enhanced` -> `deep_book_enhanced`，Ridge 与 ensemble 的 valid/test 都能稳步上升。
- 但 LightGBM 单模型 test 仍落后 Ridge（树模型还不够稳）。

### 2B 看哪些文件

- 实验记录：`experiments/exp003_stage2b_feature_refinement.md`
- 方案与实现 notes：
  - `temp_plan/14_stage2b_v1_5_feature_refinement_plan.md`
  - `temp_plan/15_stage2b_implementation_notes.md`
  - `temp_plan/16_stage2b_summary.md`
- 输出（不进 Git）：
  - `outputs/stage2b_feature_config_compare.csv`
  - `outputs/stage2b_enhancement_compare.csv`
  - `outputs/stable_tabular_features_v2_candidate.json`
  - `outputs/sequence_base_features_v2_candidate.json`
- 实现入口：`src/stage2b_feature_refinement.py`（`MEOW_STAGE=stage2b`）

## 5. Stage 2C：LightGBM Stability & Conservative Tuning

### 2C 的定位

Stage 2B 证明了增强特征有价值，但 LightGBM 仍“valid 强、test 弱”。Stage 2C 不再加特征，而是做两轮式稳定化：

- 2C-1：单 split 快速筛选（不做 folds）
- 2C-2：只对 2C-1 入围组合做 3-seed 稳定性验证

### 2C-1：快速筛选（结论）

结论要点（你们已确认）：
- `core_orderflow` 比 `final_enhanced_full` 更稳；
- `final_enhanced_no_cs_interactions` 比 `final_enhanced_full` 更好；
- 说明 `cs/interactions` 确实在当前 split 上引入不稳定；
- 按 valid 选出来的 ensemble 权重在 test 上也真实优于 Ridge（不是“只涨 valid 的假提升”）。

对应文件：
- 实验记录：`experiments/exp004_stage2c_lgbm_stability.md`
- 输出（不进 Git）：`outputs/stage2c_lgbm_stability_compare.csv`、`outputs/stage2c_ensemble_weight_compare.csv`、`outputs/stage2c_feature_set_ablation.csv`
- 实现入口：`src/stage2c_lgbm_stability.py`（`MEOW_STAGE=stage2c`，默认跑 2C-1）

### 2C-2：3-seed 稳定性验证（最终收口证据）

验证设定：
- 特征集：`final_enhanced_no_cs_interactions`（63 维）
- seeds：`11, 22, 33`
- LGBM configs：`very_small_tree`、`strong_bagging_l2`
- ensemble weights：`0.3, 0.4, 0.5`

核心结论（你们已确认）：
- `very_small_tree`：单模型 mean test corr 更高，但 seed 方差更大。
- `strong_bagging_l2`：seed 方差更低（更稳），且 ensemble mean test corr 略更高。
- 因此推荐作为 Stage 3 tabular 主线：
  - 特征主线：`final_enhanced_no_cs_interactions`
  - 模型主线：Ridge 主体 + LightGBM 辅助
  - ensemble：LGBM 权重约 `0.4` 更稳（以 strong_bagging_l2 为主配置）

对应文件：
- 实验记录：`experiments/exp005_stage2c_seed_stability.md`
- 输出（不进 Git）：`outputs/stage2c_seed_stability_compare.csv`、`outputs/stage2c_2_candidate_summary.csv`
- 实现入口：`src/stage2c_lgbm_stability.py`（`STAGE2C_MODE=seed_stability`）

## 6. Stage 2 最终推荐（进入 Stage 3 前的结论）

推荐进入 Stage 3，并保留如下“主线 + 备选”：

- 主特征集（Stage 3 主线）：`final_enhanced_no_cs_interactions`
- tabular 主体模型：`Ridge`
- tabular 非线性辅助：`LightGBM strong_bagging_l2`
- 最终候选：`Ridge + LightGBM ensemble`（LGBM weight ~ `0.4`）
- 备选：保留 `very_small_tree` 作为“略高单模型 test corr”的对照配置，但不作为最稳主配置。

## 7. 如何复现/查看（最小路径）

不建议重新跑 Stage 2 全部，只需查看结果文件即可。

建议阅读顺序：

1. 2A 诊断结论：`experiments/exp002_feature_validation.md`
2. 2B 结果收口：`experiments/exp003_stage2b_feature_refinement.md`
3. 2C-1 稳定化筛选：`experiments/exp004_stage2c_lgbm_stability.md`
4. 2C-2 多 seed 最终证据：`experiments/exp005_stage2c_seed_stability.md`

关键 csv/json（不进 Git，需本机查看）：

- `outputs/stage2b_feature_config_compare.csv`
- `outputs/stage2b_enhancement_compare.csv`
- `outputs/stage2c_feature_set_ablation.csv`
- `outputs/stage2c_2_candidate_summary.csv`

如需复现运行（建议用 `pytorch_env`）：

- 2A：`MEOW_STAGE=stage2a`
- 2A.5：`MEOW_STAGE=stage2_icir`
- 2B：`MEOW_STAGE=stage2b`
- 2C-1：`MEOW_STAGE=stage2c`
- 2C-2：`MEOW_STAGE=stage2c` 且 `STAGE2C_MODE=seed_stability`
