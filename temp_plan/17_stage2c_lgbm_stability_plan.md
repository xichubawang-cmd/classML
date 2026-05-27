# Stage 2C 方案：LightGBM 稳定化与候选特征集验证

## 0. 阶段定位

Stage 2B 已经完成“特征收缩 + 定向增强”的主体工作。当前最重要的问题不再是继续扩特征，而是：

- `LightGBM` 为什么在 valid 上能抓到信号，但在 local test 上明显不如 `Ridge` 稳；
- `cross-section / interaction` 到底是真提升，还是更偏向 valid split 的局部噪声；
- 最终进入 Stage 3 的主特征集，到底应该更靠近：
  - `core_orderflow`
  - 还是 `final_enhanced_full`
  - 还是去掉 `cs/interactions` 的增强版。

因此，Stage 2C 的目标不是追求更高的单点 valid，而是：

- 提升 `LightGBM` 的 local test corr；
- 缩小 `valid 高、test 低` 的不稳定现象；
- 明确 Stage 3 的候选特征集和模型配置。

## 1. 总体策略

Stage 2C 采用两轮式结构：

### 2C-1：单 split 快速稳定化筛选

目标：
- 用当前已有 split 快速判断方向；
- 不做大实验矩阵；
- 先判断 `LightGBM` 的问题更像是：
  - 模型太灵活；
  - 还是特征结构本身不稳。

### 2C-2：高价值验证

目标：
- 只对 2C-1 里最值得保留的 1-2 个组合做更强验证；
- 判断它是不是“这一轮 split 运气好”，还是确实更稳；
- 为 Stage 3 决定最终输入。

## 2. 2C-1：单 split 快速筛选

### 2.1 候选特征集

只比较 3 套主分支，不再继续扩特征：

1. `core_orderflow`
   - 作为当前 local test 最稳的 anchor。

2. `final_enhanced_full`
   - 即 Stage 2B valid 最优增强版：
   - `core_orderflow_plus_cross + orderflow_enhanced_v1 + trade_vwap_enhanced + deep_book_enhanced`

3. `final_enhanced_no_cs_interactions`
   - 从 `final_enhanced_full` 中去掉：
     - `cs_rank_*`
     - `cs_z_*`
     - 复杂 interaction（例如 `*_x_*`）
   - 用于验证：是不是 `cross-section / interaction` 导致 valid 强、test 弱。

### 2.2 比较模型

每个 feature set 上比较：

1. `Ridge`
   - 继续作为稳定线性参照。

2. `current_lgbm_small`
   - Stage 2B 当前使用的 `lgbm_small`。

3. `very_small_tree`
   - 用极小树测试：当前是不是树太灵活、过拟合噪声。

4. `strong_bagging_l2`
   - 用更强 bagging + 更强 L2 测试：当前是不是高方差问题。

5. `huber_small`
   - 用一个小规模 robust objective 测试：target 尾部 / 尖刺是否对 LGBM 伤害较大。

注意：
- 第一轮不做大网格。
- 只保留 baseline + 3 个 conservative 方向（固定参数，不展开成范围/网格）。
- `fair` 暂不进入第一轮。

### 2.3 建议的 LightGBM 方向

#### A. `current_lgbm_small`

作为基线，不改。

#### B. `very_small_tree`

目标：
- 测试是否因为树太复杂而导致 test 不稳。

方向：
- 更小 `num_leaves`
- 更浅 `max_depth`
- 更大 `min_child_samples`

#### C. `strong_bagging_l2`

目标：
- 测试是否因为方差过高、对局部样本和局部特征过度依赖。

方向：
- 更低 `subsample`
- 更低 `colsample_bytree`
- 更高 `reg_lambda`
- 保持较慢学习率与更多树数

#### D. `huber_small`

目标：
- 测试 target 长尾或异常波动是否让普通 L2 目标函数更不稳。

方向：
- `objective = huber`
- 参数规模维持保守，不额外做复杂结构

## 3. 2C-1 的 ensemble 设计

不追求让 `LightGBM` 拿高权重，而是检验它是否具备“稳定辅助”价值。

只比较：

- `Ridge only`
- `0.2 * LGBM + 0.8 * Ridge`
- `0.3 * LGBM + 0.7 * Ridge`
- `0.4 * LGBM + 0.6 * Ridge`
- `0.5 * LGBM + 0.5 * Ridge`
- `LGBM only`

说明：
- 不做 `0.6` 以上的 LGBM 权重尝试。
- 以当前结果看，LGBM 还没有足够证据支撑更高权重。

## 4. 2C-1 重点输出指标

Stage 2C-1 不急着设计复杂综合 score，先把关键稳定性指标看清楚：

1. `valid_corr`
2. `test_corr`
3. `valid_test_gap = valid_corr - test_corr`
4. `ridge_lgbm_gap = ridge_test_corr - lgbm_test_corr`
5. `ensemble_gain_over_ridge = ensemble_test_corr - ridge_test_corr`

重点判断逻辑：

- `valid` 很高但 `test` 掉很多：不稳
- `valid` 略低但 `test` 更高：更值得保留
- ensemble 只有在 test 上真实优于 Ridge 时才算有价值

## 5. 2C-2：高价值验证

### 5.1 进入条件

从 2C-1 中选出最值得保留的 1-2 个组合：

- `feature_set + lgbm_config`

筛选优先级：

- `test_corr` 较高
- `valid_test_gap` 较小
- `ensemble_gain_over_ridge` 为正且稳定

### 5.2 2C-2 做什么

只对这些少数配置做：

1. `3-seed average`
   - 例如 `seed = 11, 22, 33`
   - 观察单 seed 波动与平均后 test 是否更稳

2. 如果成本允许，再做 `expanding-window folds`
   - 不需要一开始就全量铺开
   - 只给最有希望的配置做

### 5.3 2C-2 重点输出

1. `mean_test_corr`
2. `std_test_corr`
3. `mean_valid_test_gap`
4. `ensemble` 是否稳定优于 `Ridge`
5. `LightGBM` 权重是否能从 `0.2/0.3` 提升到 `0.4/0.5`

## 6. 特征侧约束

Stage 2C 明确做“减法”，不再扩特征。

### 保持不变

- 不新增大规模特征组
- 不回到 `all_features` 主线
- 不重新铺广泛 `rolling/ewm`
- 不引入深度模型

### 允许的轻量操作

- 做 `final_enhanced_no_cs_interactions`
- 做少量不稳层的开关实验
- 如果必要，可在 LGBM 分支中删掉明显高度相似、替代性强的特征组代表

## 7. Stage 2C 最终要回答的问题

Stage 2C 完成后，至少应该能明确回答：

1. `core_orderflow` 和 `final_enhanced_full` 谁更稳？
2. `cross-section / interaction` 是否导致 valid 高但 test 弱？
3. conservative `LightGBM` 是否能明显改善 local test corr？
4. 多 seed average 是否能降低 `LightGBM` 方差？
5. `ensemble` 的最佳 LGBM 权重大概落在哪个区间？
6. Stage 3 的主输入更应该用：
   - `core_orderflow`
   - `final_enhanced_no_cs_interactions`
   - 还是 `final_enhanced_full` 作为增强备选。

## 8. 建议输出

如果进入实现，建议产出：

- `outputs/stage2c_lgbm_stability_compare.csv`
- `outputs/stage2c_ensemble_weight_compare.csv`
- `outputs/stage2c_feature_set_ablation.csv`
- `experiments/exp004_stage2c_lgbm_stability.md`

## 8.1 建议实现入口

为了不破坏已有 Stage 2A / 2B 复现，Stage 2C 建议新增独立入口：

- `MEOW_STAGE=stage2c`

建议新增文件：

- `src/stage2c_lgbm_stability.py`

职责：

- 读取 Stage 2B cache 或 Stage 2A/2B 已产出的增强特征表
- 构造 2C 所需的 3 套 feature set
- 跑 Ridge / conservative LightGBM / ensemble 对比
- 输出 Stage 2C 的 csv 和实验记录

默认行为保持不变：

- 不设置 `MEOW_STAGE` 时，仍走现有默认入口
- `stage2a` / `stage2_icir` / `stage2b` 不能被破坏

## 8.2 缓存策略建议

Stage 2C 第一版不创建新的大体积 split cache，不复制大 DataFrame。

数据来源顺序：
1. 优先读取 `cache/stage2b/full-lite/`（训练/验证/测试表 + feature_cols）
2. 如果 Stage 2B cache 不存在或版本不匹配：
   - 明确提示先运行 `MEOW_STAGE=stage2b`
   - 不要静默回退到从 H5 重建 features-v1

如需要缓存，只允许缓存轻量元信息（不复制 DataFrame）：
- feature set 名称
- feature_cols
- cache meta（例如运行时间、参数名、最优权重）

## 9. 2C-1 详细执行方案

### 9.1 三套 feature set 的精确定义

#### `core_orderflow`

包含：

- price / vol / book / trade / orderflow 基础特征

不包含：

- `cs_rank_*`
- `cs_z_*`
- `*_x_*`
- broad rolling / ewm

#### `final_enhanced_full`

对应 Stage 2B 当前最完整增强版：

- `core_orderflow_plus_cross`
- `orderflow_enhanced_v1`
- `trade_vwap_enhanced`
- `deep_book_enhanced`

#### `final_enhanced_no_cs_interactions`

从 `final_enhanced_full` 中去掉：

- 所有 `cs_rank_*`
- 所有 `cs_z_*`
- 所有 `*_x_*`
- 如有明显由 cross-section 派生的 interaction，也一起去掉

保留：

- orderflow 增强
- trade_vwap 增强
- deep_book 增强
- 基础 price / vol / book / trade / orderflow

### 9.2 模型组定义

#### Ridge

沿用当前实现：

- 缺失值填充
- `StandardScaler`
- `Ridge`

#### LGBM baseline

沿用 `current_lgbm_small`

#### Conservative config A: `very_small_tree`（固定参数）

目标：

- 验证“树太灵活”是否是主因

固定参数（建议）：

{
  "objective": "regression",
  "n_estimators": 2000,
  "learning_rate": 0.03,
  "num_leaves": 7,
  "max_depth": 3,
  "min_child_samples": 800,
  "subsample": 0.80,
  "subsample_freq": 1,
  "colsample_bytree": 0.80,
  "reg_alpha": 0.0,
  "reg_lambda": 10.0,
  "random_state": 42,
  "n_jobs": -1,
  "verbosity": -1,
  "device_type": "cpu"
}

#### Conservative config B: `strong_bagging_l2`（固定参数）

目标：

- 验证“高方差 / 依赖局部样本”是否是主因

固定参数（建议）：

{
  "objective": "regression",
  "n_estimators": 3000,
  "learning_rate": 0.02,
  "num_leaves": 15,
  "max_depth": 4,
  "min_child_samples": 800,
  "subsample": 0.65,
  "subsample_freq": 1,
  "colsample_bytree": 0.65,
  "reg_alpha": 0.0,
  "reg_lambda": 30.0,
  "random_state": 42,
  "n_jobs": -1,
  "verbosity": -1,
  "device_type": "cpu"
}

#### Conservative config C: `huber_small`（固定参数）

目标：

- 验证 target 尾部 / 异常波动是否明显伤害 LGBM

固定参数（建议）：

{
  "objective": "huber",
  "alpha": 0.9,
  "n_estimators": 3000,
  "learning_rate": 0.02,
  "num_leaves": 7,
  "max_depth": 3,
  "min_child_samples": 700,
  "subsample": 0.75,
  "subsample_freq": 1,
  "colsample_bytree": 0.75,
  "reg_alpha": 0.0,
  "reg_lambda": 20.0,
  "random_state": 42,
  "n_jobs": -1,
  "verbosity": -1,
  "device_type": "cpu"
}

### 9.3 Ensemble 权重

只比较以下权重：

- `0.0`（Ridge only）
- `0.2`
- `0.3`
- `0.4`
- `0.5`
- `1.0`（LGBM only）

说明：

- 其中 `w` 表示 LGBM 权重
- 公式：
  - `pred = w * pred_lgbm + (1 - w) * pred_ridge`

### 9.4 2C-1 输出表建议

#### `outputs/stage2c_lgbm_stability_compare.csv`

每行建议包含：

- `feature_set`
- `model_name`
- `num_features`
- `seed`
- `valid_mse`
- `valid_corr`
- `valid_r2`
- `test_mse`
- `test_corr`
- `test_r2`
- `valid_test_gap`
- `ridge_lgbm_gap`
- `status`
- `notes`

其中：

- `valid_test_gap = valid_corr - test_corr`
- `ridge_lgbm_gap` 仅对 LGBM 行有意义：
  - `ridge_test_corr - lgbm_test_corr`

#### `outputs/stage2c_ensemble_weight_compare.csv`

每行建议包含：

- `feature_set`
- `lgbm_config`
- `lgbm_weight`
- `num_features`
- `valid_corr`
- `test_corr`
- `ensemble_gain_over_ridge`
- `lgbm_weight_selected_by_valid`
- `status`

其中：

- `ensemble_gain_over_ridge = ensemble_test_corr - ridge_test_corr`

#### `outputs/stage2c_feature_set_ablation.csv`

用于汇总 3 套 feature set 在：

- Ridge
- baseline LGBM
- best conservative LGBM
- best ensemble

上的对比结果。

## 10. 2C-2 详细执行方案

### 10.1 入围规则

从 2C-1 中选出最值得保留的 1-2 个组合，优先参考：

1. `test_corr` 较高
2. `valid_test_gap` 较小
3. `ensemble_gain_over_ridge` 为正
4. `LGBM` 不只是 valid 高，而是对 test 真有帮助

### 10.2 3-seed average

只对入围组合做：

- `seed = 11, 22, 33`

输出建议新增字段：

- `mean_valid_corr`
- `mean_test_corr`
- `std_test_corr`
- `mean_valid_test_gap`

### 10.3 Expanding-window folds（可选）

如果运行成本允许，再补：

- expanding-window 或 rolling month-based folds

目的：

- 判断配置是否只是当前 split 偶然有效

如果第一版成本过高，可先只实现 3-seed，不强制 folds。

## 10.4 明确执行边界

- Stage 2C-1：只做当前 split 的快速筛选，不做 folds。
- Stage 2C-2：等 2C-1 结果出来后，再选 1-2 个组合做 3-seed / expanding-window。

## 11. 实验记录要求

建议新增：

- `experiments/exp004_stage2c_lgbm_stability.md`

必须回答：

1. `core_orderflow` 和 `final_enhanced_full` 谁更稳？
2. `final_enhanced_no_cs_interactions` 是否优于 full enhanced？
3. conservative `LightGBM` 是否提升了 local test corr？
4. `huber_small` 是否有帮助？
5. `ensemble` 的最佳 LGBM 权重大概落在哪个区间？
6. Stage 3 更推荐哪个 feature set 和哪个 tabular baseline？

建议写清：

- 选择标准不是“最高 valid corr”
- 更看重：
  - `test_corr`
  - `valid_test_gap`
  - `ensemble_gain_over_ridge`
  - seed / fold 稳定性

## 12. 对 Copilot 的实现边界

如果交给 Copilot，建议明确以下边界：

- 不要新增特征工程主线
- 不要重新生成大量 rolling/ewm
- 不要引入深度模型
- 不要重写 Stage 2B 主流程
- 不要做大规模 LightGBM 网格搜索
- 尽量复用：
  - `src/models.py`
  - `src/evaluator.py`
  - `src/stage2b_feature_refinement.py` 中已有的 cache / split 组织方式
- 如果 Stage 2C 使用新的 cache：
  - 也要写 `cache_meta.json`
  - 并保证不会误用旧 cache

## 13. 当前建议

当前不立刻改代码主流程，先按本文方案统一思路。

下一步实现建议顺序：

1. 先实现 `2C-1`
2. 看结果后再决定 `2C-2` 的 1-2 个入围组合
3. 再做多 seed / folds

一句话总结：

Stage 2C 的核心不是继续堆特征，而是让 `LightGBM` 先“变钝、变稳、少记噪声”，同时判断 `core_orderflow` 与增强版候选集谁更适合进入 Stage 3。
