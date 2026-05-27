# 阶段二 2B 总结（截至 2026-05-27）

本文面向队友阅读：总结我们在完成 2A / 2A.5 后，2B 做了什么、遇到的工程问题如何解决、最终跑通了哪些增强、以及结果怎么解读。核心目标是让后续讨论 LightGBM 优化时有共同事实基础。

## 0. 当前状态

- 代码仓库：只提交 `classML/`。
- 默认实验模式：`MEOW_MODE=full-lite`。
- 已完成：
  - Stage 1：core pipeline + features-v1
  - Stage 2A：Feature Validation & Model Diagnosis（`MEOW_STAGE=stage2a`）
  - Stage 2A.5：Core IC/ICIR（`MEOW_STAGE=stage2_icir`）
- Stage 2B 目标：在不盲目堆特征的前提下，做“面向模型的特征收缩 + 定向增强”，并重点观察是否能改善 LightGBM。

## 1. 2B 一开始遇到的卡点（cache-limited）

现象：
- 初版 2B 能跑基础配置对比，也能跑一部分 orderflow 增强；
- 但 `trade/VWAP` 与 `deep_book` 增强会因为缺 raw columns 而被跳过。

根因：
- Stage 2A 的 cache 早期只缓存了 `meta + target + engineered features`，丢掉了 2B 计算增强所需的 raw columns（比如 `midpx`、`tradeBuyTurnover`、逐档盘口字段等）。

## 2. 工程修复 1：Stage 2A raw pass-through cache

修复目标：
- 让 Stage 2A 的 cached split 表在保留 engineered features 的同时，额外保留 2B 计算增强所需的一小批 raw columns。
- 注意：raw pass-through 只“随表保存”，但不加入 `feature_cols`，避免它们不小心变成模型特征。

实现要点（只记结论，不展开代码细节）：
- `src/config.py`：增加 Stage2 raw passthrough 列表配置。
- `src/features.py`：`FeatureEngineer` 支持 `passthrough_cols`，最终输出 = `meta_df + passthrough_df + feature_df`。
- `src/stage2_validation.py`：提升 Stage2A cache version，强制旧 cache 失效，并写入 `cache_meta.json`。

结果：
- 重新跑 Stage 2A 后，`cache/stage2a/full-lite/*.pkl` 变成 GB 级是预期现象（因为多存了 raw columns）。

## 3. 工程修复 2：Stage 2B cache invalidation

问题：
- Stage 2B 也会缓存自己的 split 表；如果 Stage 2A cache 变了，Stage 2B 继续用旧 cache 会产生“伪复现”。

修复：
- Stage 2B `cache_meta.json` 记录 `source_cache_signature`（Stage 2A cache 文件的 size+mtime）。
- Stage 2B 启动时对比签名，不一致就自动 invalidation 并重建。

## 4. Stage 2B-v1.5 这次到底跑了什么

入口：
- `MEOW_STAGE=stage2b`
- `MEOW_MODE=full-lite`

流程（递进对比，不混成大杂烩）：
1. 先做 5 套 base config 对比（valid 选 best，test 只做报告）：
   - `core_orderflow`
   - `core_orderflow_plus_cross`
   - `core_orderflow_lite_rolling`
   - `all_without_rolling_ewm`
   - `all_features`（参考线）
2. 在 best_base_config 上逐层加增强：
   - `orderflow_enhanced_v1`
   - `orderflow_enhanced_extra`
   - `trade_vwap_enhanced`
   - `deep_book_enhanced`

产物：
- CSV（不进 Git）：`outputs/stage2b_feature_config_compare.csv`、`outputs/stage2b_enhancement_compare.csv`、2 个 candidate json
- 记录（可进 Git）：`experiments/exp003_stage2b_feature_refinement.md`

## 5. 核心结果与解读（corr）

### 5.1 Base config 对比：valid 与 test 的分歧

选择规则：
- `best_base_config` 一律按 **valid corr** 选（避免把 test 用于选择）。
- local test 仅用于“稳定性报告”。

现象（最重要的一句）：
- `core_orderflow_plus_cross` 在 valid 上最强，但 `core_orderflow` 在 local test 上更强。
- 这说明 cross-section / interaction 这一层可能更依赖具体时间段的 regime，泛化稳定性需要继续观察。

代表性数据（corr）：
- `core_orderflow`
  - ridge valid/test: `0.0457002 / 0.0546122`
  - lgbm_small valid/test: `0.0568088 / 0.0488069`
  - ensemble valid/test: `0.0586574 / 0.0548404`
- `core_orderflow_plus_cross`（best valid）
  - ridge valid/test: `0.0597977 / 0.0488266`
  - lgbm_small valid/test: `0.0632639 / 0.0399654`
  - ensemble valid/test: `0.0676018 / 0.0484371`
- `all_features`（参考）
  - ridge valid/test: `0.0576799 / 0.0425219`
  - lgbm_small valid/test: `0.0556072 / 0.0352740`
  - ensemble valid/test: `0.0622630 / 0.0427480`

结论：
- 对 LightGBM 来说，“compact non-rolling” 比 `all_features` 明显更好（valid/test 都改善）。
- 但 LightGBM 的 local test 仍明显落后 Ridge（尤其在 `core_orderflow_plus_cross`）。

### 5.2 增强递进：最终 best(valid) 的提升路径

best_base_config（valid）：`core_orderflow_plus_cross`

增强层级（corr）：
- `+orderflow_enhanced_v1`
  - ridge valid/test: `0.0606080 / 0.0489389`
  - lgbm_small valid/test: `0.0631209 / 0.0396236`
  - ensemble valid/test: `0.0679970 / 0.0483678`
- `+orderflow_enhanced_extra`
  - ridge valid/test: `0.0606080 / 0.0489392`
  - lgbm_small valid/test: `0.0630144 / 0.0414684`
  - ensemble valid/test: `0.0679687 / 0.0493710`
- `+trade_vwap_enhanced`
  - ridge valid/test: `0.0609251 / 0.0488806`
  - lgbm_small valid/test: `0.0625919 / 0.0416276`
  - ensemble valid/test: `0.0677450 / 0.0493822`
- `+deep_book_enhanced`（最终 best_final_config by valid）
  - ridge valid/test: `0.0620683 / 0.0506732`
  - lgbm_small valid/test: `0.0626569 / 0.0429117`
  - ensemble valid/test: `0.0686359 / 0.0512609`

结论：
- 这轮增强对 Ridge / ensemble 是“稳步小幅提升”。
- LightGBM 的 test 也有提升（从 base `~0.03997` 到 final `~0.04291`），但仍落后 Ridge test（`~0.05067`）。
- `orderflow_enhanced_v1` 更像是在提升 Ridge/ensemble 的稳定信号，对 LightGBM 的单独改善不明显。

### 5.3 为什么我们还盯着 `0.0547` 这条线

Stage 2A 的一条本地参考线：
- `price_vol_book_trade_orderflow` local test corr 约 `0.0547`

Stage 2B best ensemble local test corr：
- `~0.05126`（仍低于 `0.0547`）

解读：
- 2B 把“按 valid 选最优”这条路线做得更强了，但目前最强的 local test 仍更偏向简洁的 `core_orderflow` 分支。

## 6. 产出的两套候选特征（供后续模型复用）

- `outputs/stable_tabular_features_v2_candidate.json`
  - `92` 个特征：允许包含 `cs_*`、交叉项、增强项（用于 Ridge / LightGBM / tabular 模型）
- `outputs/sequence_base_features_v2_candidate.json`
  - `53` 个特征：不等同于 stable set，刻意更干净
  - 尽量避免 `cs_*`、复杂交叉、广泛 rolling/ewm
  - 只保留少量 deep-book：`imbalance_10`、`imbalance_20`、`book_width_5`、`book_width_10`、`bid_slope_5`、`ask_slope_5`

## 7. LightGBM 仍落后 Ridge 的可能原因（待验证假设）

- 当前分割下信号更偏“弱线性稳定”，树更容易追噪声。
- cross-section / interaction 在 valid 有用但在 local test 不稳（可能 regime 依赖更强）。
- LGBM 参数仍需要更强 shrinkage / bagging（不是扩网格，而是小步扫更强正则与更小模型）。
- 单一 valid/test 切分不足以稳健调树，后续需要 expanding window folds 做稳定选择。

## 8. 下一步建议（专注 LightGBM 提升）

- 做小型 LightGBM sweep（不做大网格）：
  - 提高 `min_child_samples`
  - 收缩 `num_leaves`
  - 进一步降低 `colsample_bytree` / `subsample`
  - 加强 `reg_lambda`（必要时配合 `reg_alpha`）
  - 多 seed（例如 3 个）取平均，观察 test 是否更稳
- 在“简洁稳定分支”上对照：以 `core_orderflow` 作为稳定 anchor。
- 引入 expanding-window folds 做选择：避免某一段 valid 切分的偶然性。
