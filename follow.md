# follow.md - 项目交接说明（Stage 1 -> Stage 3A）

面向对象：后续接手/扩展的队友、最终报告撰写者。

目标：从零开始读本仓库时，快速知道：

1. 项目整体结构与入口在哪里；
2. Stage 1/2/3 做了什么、为什么这么做；
3. 最终选定的特征集与模型主线是什么；
4. 关键实验结果与证据在哪里看；
5. 为什么目前主要跑 full-lite、full 还没跑；
6. 下一步队友怎么继续推进（full-lowmem / 三模型融合验证 / LSTM 等）。

注意：`outputs/`、`cache/` 是机器产物（大文件），不进 Git；实验结论与过程沉淀在 `experiments/` 与 `temp_plan/`。
**如果需要 cache 特征表缓存或 outputs 实验输出文件**（如 Stage 2B/2C 缓存、模型对比 CSV、预测结果等），这些文件体积较大未上传 GitHub，请直接找我要压缩包。

---

## 一、当前项目进度总览

目前项目已经完成了从基础 pipeline 到 Stage 2C（第二阶段C：稳定性验证）的主要实验工作，并已进入 Stage 3（第三阶段：模型扩展）前期。

| 阶段                           | 状态    | 说明                                      |
| ------------------------------ | ------- | ----------------------------------------- |
| Stage 1：基础 pipeline         | ✅ 完成 | 模块化训练流水线，`meow.py` 统一入口    |
| Stage 2A：特征与模型诊断       | ✅ 完成 | ablation、ensemble 扫描、LGBM 参数对比    |
| Stage 2A.5：IC/ICIR            | ✅ 完成 | 核心因子 daily IC/ICIR 稳定性检查         |
| Stage 2B：特征收缩与定向增强   | ✅ 完成 | orderflow → trade/VWAP → deep-book 增强 |
| Stage 2C-1：LGBM 稳定性初筛    | ✅ 完成 | 定位 cs/interactions 不稳                 |
| Stage 2C-2：多 seed 稳定性验证 | ✅ 完成 | 收口出主特征集与主模型路线                |
| Stage 3A：MLP 探索             | ✅ 完成 | 表格 NN 探索与三模型融合潜力              |
| Stage 3B：full-lowmem          | ⏳ 待做 | 大日期量上验证最终方案稳定性              |
| Stage 3C：LSTM/GRU             | 🔲 可选 | 序列模型创新探索                          |

**当前主线分支建议：** `main` 中合并后的 Stage 2C 稳定版本为基准，再从 `feature/stage3-modeling` 继续 Stage 3 扩展。

---

## 二、当前已经确定的主要结论

### 2.1 最终主特征集

**`final_enhanced_no_cs_interactions`**（去掉横截面和复杂交叉后的增强特征，63 维）

保留：

- 基础 price / vol / book / trade / orderflow 特征
- orderflow enhancement（订单流增强）
- trade/VWAP enhancement（成交均价与成交价格压力增强）
- deep-book enhancement（深度盘口增强）

去掉：

- `cs_rank_*`（横截面排名特征）
- `cs_z_*`（横截面标准化特征）
- `*_x_*`（复杂交叉特征）

**原因：** Stage 2C 发现完整增强版 `final_enhanced_full` 在 valid 上表现更好，但 local test 不够稳；去掉 cs/interactions 后 test 更稳。

### 2.2 当前主模型判断

| 模型                       | 角色                     | test corr 参考                     |
| -------------------------- | ------------------------ | ---------------------------------- |
| Ridge                      | **主模型（最稳）** | ~0.05499                           |
| LightGBM strong_bagging_l2 | 辅助模型                 | ~0.04946                           |
| Ridge + LGBM ensemble      | **最终推荐**       | ~0.06038（LGBM 权重 0.4 较稳）     |
| MLP seed ensemble          | 候选组件                 | ~0.06107（三模型扫描可达 0.06337） |

**当前表格模型主线：**

```
特征集: final_enhanced_no_cs_interactions
模型:   Ridge (0.6) + LightGBM strong_bagging_l2 (0.4)
```

### 2.3 MLP 初步探索结论

- MLP 单模型接近 Ridge（test corr 0.05356 vs 0.05499），超过 LGBM 单模型（0.05013）。
- HuberLoss 整体比 MSELoss 更稳。
- 多 seed 平均后效果明显改善（0.05356 → 0.06107）。
- 两层融合（base ensemble + MLP 固定加权）无明显提升。
- 但三模型权重扫描（Ridge/LGBM/MLP 重新分配）中，部分组合超过 Stage 2C base ensemble（最高 0.06337）。
- **定位：** 暂不直接推荐 MLP 单模型作为主模型，但 MLP 可以作为三模型 ensemble 的候选组件继续验证。

---

## 三、目前已经完成的主要贡献

1. 搭建并跑通新的模块化训练 pipeline，保留 `python meow.py` 统一入口。
2. 完成 Ridge / LightGBM / ensemble 的基础训练与验证体系。
3. 完成 full-lite 模式下的阶段性实验。
4. 完成特征组 ablation（消融实验），明确哪些特征组有效。
5. 完成 IC/ICIR 检查，确认 orderflow 方向稳定。
6. 设计并实现 orderflow enhancement、trade/VWAP enhancement、deep-book enhancement。
7. 修复 Stage 2 cache raw pass-through 问题，使增强特征真正可运行。
8. 完成 Stage 2C 多 seed 稳定性验证，收口主特征集与主模型。
9. 完成 Stage 3A MLP 探索，明确 MLP 的三模型融合候选定位。

**当前项目不再处于"找方向"阶段，而是进入"最终优化、扩展与报告收尾"阶段。**

---

## 0. 项目入口与仓库结构

统一入口：

- `python meow.py`

阶段选择（通过环境变量）：

- `MEOW_STAGE`：选择要跑的阶段脚本
- `MEOW_MODE`：选择数据规模模式（常用 `full-lite`）

典型运行方式（PowerShell，pytorch_env）：

```powershell
$env:MEOW_MODE="full-lite"
F:\anaconda3\envs\pytorch_env\python.exe meow.py
```

Stage 相关入口（示例）：

```powershell
$env:MEOW_STAGE="stage2b"
$env:MEOW_MODE="full-lite"
F:\anaconda3\envs\pytorch_env\python.exe meow.py
```

核心目录：

- `src/`：数据读取、特征工程、模型、评估、各 Stage runner
- `experiments/`：阶段性实验记录（md，建议进 Git）
- `temp_plan/`：方案、过程记录、交接文档（md，建议进 Git）
- `outputs/`：运行输出 csv/json（不进 Git，找我要压缩包）
- `cache/`：特征/中间数据缓存（不进 Git，找我要压缩包）

---

## 1. Stage 1（Core Feature Pipeline）

Stage 1 目标：

- 在不破坏 `python meow.py` 入口前提下，完成可复现的特征工程与训练流水线。
- 产出强 baseline（不是极简 baseline），并能跑 Ridge / LightGBM / 简单融合。

Stage 1 关键实现点（你可以在代码里看到的工程决策）：

- 特征生成严格避免未来信息泄露：
  - `shift/rolling/ewm` 默认按 `["symbol", "date"]` 分组，避免跨交易日拼接。
  - 横截面特征按 `["date", "interval"]` 分组。
- Ridge 训练做了：
  - train-only 缺失值填充（统计量来自 train）
  - train-only `StandardScaler`
- LightGBM 训练走 CPU（Windows GPU/OpenCL 路径不稳定，阶段 1 先保证可复现）。

Stage 1 主要参考与记录：

- 方案与路标：`temp_plan/06_updated_roadmap_and_docs.md`
- Stage 1/2 总结索引：`temp_plan/00_plan_index.md`

---

## 2. Stage 2：从“特征做出来”到“知道哪些稳”

Stage 2 分为 2A / 2A.5 / 2B / 2C，核心思路是“证据驱动的收缩与增强”，不是继续堆特征。

### 2A：Feature Validation & Model Diagnosis

目的：

- 找出 features-v1 里哪些组有效（ablation）。
- 诊断 LightGBM 为何不如 Ridge 稳（预测分布/过拟合迹象）。
- 做小范围 LGBM 参数对比 + ensemble 权重扫描。

产物（看这些）：

- 实验记录：`experiments/exp002_feature_validation.md`
- 输出（不进 Git）：`outputs/ensemble_weight_scan.csv`、`outputs/lgbm_param_scan.csv`、`outputs/feature_group_ablation.csv`、`outputs/feature_importance_lgbm_*.csv`
- 方案细节：`temp_plan/10_stage2a_task_details.md`
- 过程记录：`temp_plan/11_stage2a_implementation_notes.md`

2A 的关键结论（用于指导后续）：

- Ridge 单模型最稳。
- order flow（add/cxl）方向更稳定、更值得强化。
- rolling/ewm 不是越多越好（`all_features` 往往更差）。

### 2A.5：Core IC/ICIR（轻量）

目的：

- 在进入 2B 之前，对少量核心特征做 daily IC/ICIR，验证“方向是否稳定”。

产物：

- 实验记录：`experiments/exp002b_core_icir.md`
- 输出（不进 Git）：`outputs/feature_icir_core.csv`
- notes：`temp_plan/12_stage2_core_icir_notes.md`

### 2B：特征收缩 + 定向增强（orderflow -> trade/VWAP -> deep book）

目的：

- 不再盲目扩特征，而是：
  1) 先比较 base feature configs；
  2) 再按证据定向增强 orderflow/trade/deep-book；
  3) 重点观察 LightGBM 是否因此变稳、是否对 ensemble 有稳定贡献。

2B 的关键工程修复（非常重要，后续要懂）：

1) Stage 2A cache 增加 raw pass-through

- 早期 2B 会因为 Stage 2A cache 缺 raw columns 导致 trade/VWAP 与 deep-book 增强被跳过。
- 为此我们在 Stage 2A cache 中透传必要 raw columns（但不把它们加入 feature_cols）。

2) Stage 2B cache invalidation

- Stage 2B cache 会记录 Stage 2A cache signature（size+mtime），上游变了则自动失效重建，避免“吃旧 cache”产生伪复现。

2B 产物（看这些）：

- 实验记录：`experiments/exp003_stage2b_feature_refinement.md`
- 方案：`temp_plan/14_stage2b_v1_5_feature_refinement_plan.md`
- 过程记录：`temp_plan/15_stage2b_implementation_notes.md`
- 总结：`temp_plan/16_stage2b_summary.md`
- 输出（不进 Git）：`outputs/stage2b_feature_config_compare.csv`、`outputs/stage2b_enhancement_compare.csv`
- 候选特征 json（不进 Git）：
  - `outputs/stable_tabular_features_v2_candidate.json`
  - `outputs/sequence_base_features_v2_candidate.json`

2B 的关键结论（为 2C 铺垫）：

- `core_orderflow_plus_cross` valid 更强，但 local test 不如 `core_orderflow` 稳，提示 cs/interactions 可能有不稳定性。
- 定向增强能稳步提高 Ridge/ensemble，但 LightGBM 单模型 test 仍落后 Ridge。

### 2C：LightGBM 稳定化（2C-1 快速筛选 + 2C-2 多 seed 证据）

目的：

- 不再加特征，专注解决：
  - LightGBM “valid 看起来强，但 test 不稳”的问题；
  - cs/interactions 是否引入不稳定；
  - 收口出进入 Stage 3 的主特征集与主模型组合。

2C-1（单 split 快速筛选）结论：

- `core_orderflow` 比 `final_enhanced_full` 更稳。
- `final_enhanced_no_cs_interactions` 比 `final_enhanced_full` 更好，说明 cs/interactions 在该 split 上确实不稳。

2C-2（多 seed 稳定性验证）结论（最终收口证据）：

- 特征集：`final_enhanced_no_cs_interactions`（63 维）
- 最终建议：
  - 主模型：Ridge
  - 辅助：LightGBM `strong_bagging_l2`
  - 融合：Ridge + LGBM（权重约 `0.6/0.4` 更稳）

2C 产物（看这些）：

- 方案：`temp_plan/17_stage2c_lgbm_stability_plan.md`
- 2C-1 实验记录：`experiments/exp004_stage2c_lgbm_stability.md`
- 2C-2 实验记录：`experiments/exp005_stage2c_seed_stability.md`
- 2C 输出（不进 Git）：`outputs/stage2c_*.csv`

Stage 2 全量总结（推荐给新人先读）：

- `temp_plan/18_stage2_full_summary.md`

---

## 3. Stage 3：模型探索（目前完成 3A：MLP）

Stage 3 当前只完成了 3A（MLP 表格 NN），还没有做 LSTM/GRU。

### 3A：MLP Tabular 探索

目的：

- 在不改特征、不做序列建模的前提下，验证 MLP 是否能：
  - 单模型接近 Ridge；
  - 或者在融合层面补充 Ridge+LGBM。

使用特征集：

- 固定 `final_enhanced_no_cs_interactions`

产物（看这些）：

- 计划：`temp_plan/19_stage3a_mlp_plan.md`
- 实验记录：`experiments/stage_3/exp006_stage3a_mlp_baseline.md`
- 输出（不进 Git）：
  - `outputs/stage3a_mlp_model_compare.csv`
  - `outputs/stage3a_mlp_predictions.csv`
  - `outputs/stage3a_mlp_seed_ensemble_compare.csv`
  - `outputs/stage3a_three_model_ensemble_compare.csv`

3A 关键结论（你需要在报告中表达的版本）：

- MLP 单模型接近 Ridge、超过 LGBM 单模型。
- 多 seed 平均后 MLP 表现能提升。
- 但 MLP 与 Ridge+LGBM 预测高度相关，简单加权难以继续提升最终 base ensemble。
- 因此 MLP 更适合作为“探索证据/备选组件”，不作为当前主线替换。

---

## 4. 我们最终选定的主特征集与主模型（当前主线）

### 最终主特征集（Stage 2C 收口）

`final_enhanced_no_cs_interactions`：

- 保留：基础 price/vol/book/trade/orderflow + orderflow/trade_vwap/deep_book 增强
- 去掉：`cs_rank_*`、`cs_z_*`、`*_x_*`

如何拿到“最终特征列清单”：

- 查看 Stage 2B 产生的候选 json（不进 Git，但本机可看）：
  - `outputs/stable_tabular_features_v2_candidate.json`
  - `outputs/sequence_base_features_v2_candidate.json`
- 查看 Stage 2C runner 中构造该 feature set 的逻辑（代码更权威）：
  - `src/stage2c_lgbm_stability.py`

### 最终主模型路线（Stage 2C-2 多 seed 证据）

- Ridge：主模型（最稳）
- LightGBM（strong_bagging_l2）：辅助模型（低方差，适合融合）
- 融合：Ridge + LGBM，LGBM 权重约 0.4 更稳

证据位置：

- `experiments/exp005_stage2c_seed_stability.md`（多 seed 稳定性）

---

## 5. 为什么主要跑 full-lite，full 还没跑？

原因是工程成本与机器资源约束：

- full 全量数据下特征表与 cache 体积非常大，本机内存与运行时间压力明显。
- Stage 2 的目标是“先把方向跑稳、把不稳定因素识别出来”，因此优先 full-lite 快速迭代。
- 我们已经用 2C-2 的多 seed 结果把“特征集与模型角色”收口成稳定证据链，这使得后续 full 验证更有意义（不会在明显不稳的配置上浪费算力）。

后续建议：

- 队友优先做 `full-lowmem`（按日期分块缓存/训练）验证稳定性，而不是直接硬上 full 一把梭。

---

## 6. LSTM/GRU 还没做，原因与建议

原因：

- 序列模型需要重新组织数据形态（lookback window），工程量较大；
- 需要严格保证不跨 symbol、不跨 date、不泄露未来；
- 在 Stage 2 尚未收口前做序列容易走偏（缺少稳定 baseline 参照）。

建议：

- 现在已经有稳定特征集与稳定融合 baseline（0.06038 量级），可以开始考虑序列模型作为创新与潜在增益来源。
- 但请优先使用 `sequence_base_features_v2_candidate.json` 的思路做精简序列输入，不要把大量 rolling/ewm/cs 特征塞进序列模型。

---

## 6.5 后续可分派给队友的任务概览

下面这些任务可以继续分给组员做，既能补充项目完整度，也能体现多人协作贡献。

每个任务包含：目标、约束、输出要求、报告需要回答的问题。

---

### 任务 A：full-lowmem（低内存全量训练）缓存与训练

**任务定位：** 当前最值得分派的工程任务。目前大部分实验使用 full-lite，还未在更多日期上验证最终方案是否稳定。

**任务目标：**
基于最终主特征集 `final_enhanced_no_cs_interactions`，生成 full-lowmem cache，并训练：

1. Ridge
2. LightGBM strong_bagging_l2
3. Ridge + LightGBM ensemble

**强约束：**

1. 不新增特征、不重新做特征筛选。
2. 不跑 `all_features`、不使用 `final_enhanced_full`。
3. 不重新引入 `cs_rank_*`、`cs_z_*`、`*_x_*`。
4. 不使用 `fret12` 构造任何特征，feature_cols 里不能包含 `fret12`。
5. train / valid / test 必须按时间切分，不能随机切分，日期不能重叠。
6. 特征尽量转为 float32。
7. cache/ 和 outputs/ 不进 Git（需要已有缓存/输出文件找我要压缩包）。

**推荐缓存结构：**

```text
cache/full_lowmem/final_enhanced_no_cs_interactions_v1/
    manifest.json
    feature_cols.json
    train/   → <date>.pkl 或 <date>.parquet
    valid/   → <date>.pkl 或 <date>.parquet
    test/    → <date>.pkl 或 <date>.parquet
```

每个日期缓存只保留：`symbol, date, interval, fret12` + `final_enhanced_no_cs_interactions` 对应的 feature columns。不要保存全部原始列。

**必须输出：**

```text
outputs/full_lowmem_model_compare.csv
outputs/full_lowmem_ensemble_compare.csv
experiments/stage_3/exp007_full_lowmem_baseline.md
```

**报告需要回答：**

1. full-lowmem cache 是否成功生成？使用了多少 train / valid / test 日期？
2. 行数和特征数是多少？
3. Ridge 在 full-lowmem 上是否更稳？
4. LightGBM 在 full-lowmem 上是否改善？
5. Ridge + LightGBM ensemble 是否超过 full-lite 参考值（test corr ~0.06038）？
6. 内存是否足够？如果不足，失败点在哪里？
7. 后续是否需要按月模型 ensemble 或进一步分块训练？

---

### 任务 B：Stage 3A.2 三模型融合稳定性验证

**任务定位：** MLP 已初步跑过，结果显示它不是最强单模型，但可能作为 Ridge + LightGBM 之外的第三个融合成员有价值。需要小范围稳定性验证。

**任务目标：**
验证 Ridge + LightGBM + MLP 三模型 ensemble 是否稳定超过当前 Ridge + LightGBM 双模型融合。

**推荐候选组合（特征集固定为 `final_enhanced_no_cs_interactions`）：**

1. Ridge + LightGBM strong_bagging_l2 + mlp_medium_huber
2. Ridge + LightGBM strong_bagging_l2 + mlp_residual_huber
3. Ridge + LightGBM strong_bagging_l2 + mlp_residual_mse

**推荐权重扫描范围（权重和 = 1）：**

```text
Ridge weight:    0.5 / 0.6
LightGBM weight: 0.2 / 0.3 / 0.4
MLP weight:      0.1 / 0.2
```

参考起点：Ridge 0.5 / LGBM 0.3 / MLP 0.2

**必须输出：**

```text
outputs/stage3a2_three_model_stability.csv
experiments/stage_3/exp006b_stage3a2_three_model_ensemble.md
```

**报告需要回答：**

1. MLP 是否稳定提升 Ridge + LightGBM ensemble？
2. 三模型融合是否超过当前 0.06038 左右的参考线？
3. MLP 在三模型融合中的合理权重是多少？
4. 是否推荐最终模型从双模型融合升级为三模型融合？如果不推荐，原因是什么？

---

### 任务 C：LSTM / GRU 序列模型探索

**任务定位：** 模型创新探索任务，难度比 MLP 高，工程量更大。不是必须，但如果有人想做深度学习方向贡献可以接。

**输入特征：** 不要重新发明特征。从现有特征中整理 `sequence_base_features_v2`。建议保留 `ret_1/3/6`、`spread`、`imbalance_1/5`、`depth_5`、`depth_money_5`、`trade_qty_imb`、`trade_turnover_imb`、`log_trade_qty/turnover`、`add/cxl` 相关、`cxl_pressure_up`、`net_liquidity_imb`、`upward_order_pressure`、`pressure_per_depth` 等。减少或避免 `ret_60`、`vol_60`、大量 cs 特征、复杂交叉、rolling/ewm。

**数据格式要求：**

```text
X = [样本数, lookback窗口长度, 特征数]
y = 当前样本的 fret12
lookback = 20 或 30
```

必须注意：同一 symbol 内构造序列、同一 date 内构造序列、不能跨股票、不能跨日期、不能打乱时间顺序、valid/test 不能泄露未来信息。

**推荐模型（最小版即可）：**

```text
1 层 GRU 或 LSTM
hidden_size = 32 或 64
dropout = 0.1
loss = HuberLoss
optimizer = AdamW
early stopping = valid_corr
```

**必须输出：**

```text
outputs/stage3_lstm_compare.csv
experiments/stage_3/exp008_lstm_sequence_model.md
```

**报告需要回答：**

1. LSTM/GRU 是否超过 Ridge？是否超过 Ridge + LightGBM ensemble？
2. 序列模型是否有明显增益？工程复杂度是否值得？
3. 是否推荐进入最终模型？

---

### 任务 D：最终报告整理与实验脉络总结

**任务定位：** 文档任务，适合熟悉实验结果的人做。

**目标：** 把目前所有阶段串起来——Stage 1 基础 pipeline、Stage 2A 诊断、Stage 2A.5 IC/ICIR、Stage 2B 特征收缩增强、Stage 2C 稳定性验证、Stage 3A MLP 探索、后续 full-lowmem / LSTM 扩展。

**建议输出：**

```text
docs/versions/v3_stage3_summary.md
docs/final_report_outline.md
```

**报告主线建议：**

> 我们不是盲目堆特征，而是通过 ablation、IC/ICIR 和 multi-seed validation 逐步收缩特征集，最终确定 `final_enhanced_no_cs_interactions` 作为稳定主特征集。模型上，Ridge 是稳定主模型，LightGBM 作为辅助模型提供非线性补充，MLP 作为进一步探索的第三模型组件。

---

## 7. 后续任务建议（交给队友）

按价值和紧急程度排序：

### 第一优先级：full-lowmem 验证

- 在更多日期、更大数据量验证主线是否稳定。
- 这是当前最值得分派的工程任务。

### 第二优先级：三模型融合稳定性验证

- 评估 MLP 是否在更稳的验证设置/不同权重策略下对 Ridge+LGBM 有增益。
- MLP 已经显示出一定融合潜力，需要确认是否稳定。

### 第三优先级：最终报告整理

- 目前实验已经很多，需要整理成清晰故事线，避免报告显得零散。

### 第四优先级：LSTM/GRU 序列模型探索

- 有创新性，但工程量大，不一定能超过当前表格模型。适合作为扩展探索，不适合作为当前主线依赖。

### 建议分工

| 队友   | 任务                                     | 预计交付       |
| ------ | ---------------------------------------- | -------------- |
| 队友 A | full-lowmem cache 与最终 Ridge/LGBM 验证 | CSV + 实验报告 |
| 队友 B | 三模型融合稳定性验证                     | CSV + 实验报告 |
| 队友 C | LSTM/GRU 序列模型探索                    | CSV + 实验报告 |
| 队友 D | 最终报告整理和图表汇总                   | 文档 md        |

### 当前阶段一句话总结

> 当前项目已经完成了主要特征筛选与稳定模型基线构建。下一步不是继续盲目加特征，而是围绕已经确定的主特征集 `final_enhanced_no_cs_interactions`，分别做 full-lowmem 验证、三模型融合稳定性验证、LSTM/GRU 序列探索和最终报告整理。

---

## 8. 个人贡献

本项目主线已经主导完成并收口，核心贡献包括：

- 重新搭建并跑通模块化训练 pipeline，保持 `python meow.py` 入口兼容。
- 完成 Stage 2A：诊断体系（prediction diagnostics / ensemble scan / LGBM scan / ablation / importance）。
- 完成 Stage 2A.5：核心特征 IC/ICIR 稳定性验证（轻量、可复现）。
- 完成 Stage 2B：特征收缩 + 定向增强（orderflow -> trade/VWAP -> deep-book），并给出可解释的“Order-Flow Pressure Family”增强族设计。
- 修复关键工程阻塞：
  - Stage 2A cache raw pass-through（让 2B trade/VWAP/deep-book 真正可跑）
  - Stage 2B cache invalidation（防止上游变更导致吃旧 cache 的伪复现）
- 完成 Stage 2C：
  - 2C-1 快速筛选（定位 cs/interactions 不稳）
  - 2C-2 多 seed 稳定性验证（收口出主特征集与主模型路线：Ridge 主体 + LGBM 辅助 + 0.4 权重更稳）
- 完成 Stage 3A（MLP 表格 NN）探索与报告，明确其角色定位（探索证据与备选组件，而非当前主线替换）。

---

## 9. 新队友从零开始的阅读顺序（建议）

1. 先读 Stage 2 总结：`temp_plan/18_stage2_full_summary.md`
2. 看 Stage 2C-2 最终证据：`experiments/exp005_stage2c_seed_stability.md`
3. 看 Stage 2B 增强过程：`experiments/exp003_stage2b_feature_refinement.md`
4. 看 Stage 3A 计划与结果：
   - `temp_plan/19_stage3a_mlp_plan.md`
   - `experiments/stage_3/exp006_stage3a_mlp_baseline.md`
5. 需要改代码时再看 runner：
   - `src/stage2b_feature_refinement.py`
   - `src/stage2c_lgbm_stability.py`
   - `src/stage3_mlp.py`
