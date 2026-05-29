# classML

模式识别与机器学习大作业。目标是构建分钟级股价收益预测 pipeline（目标变量 `fret12`）。

> 📖 **项目交接与队友任务分配**：完整的项目进度总览、已确定结论、队友任务分工（full-lowmem / 三模型融合 / LSTM / 报告整理）详见 **`follow.md`**。

## 全局说明

### 方案


第一阶段前确定的详细路线：`temp_plan/06_updated_roadmap_and_docs.md`。



### 运行

- Python >= 3.8
- 推荐环境：conda/venv，自行安装 `pandas`、`scikit-learn`，`lightgbm` 可选

快速跑通：

```bash
python meow.py
```

指定模式（Windows PowerShell）：

```powershell
$env:MEOW_MODE="quick"   # quick | full-lite | full
python meow.py
```

### 数据

- 数据目录不进入 Git，默认位于 `G:/claude-code-workspace/MLall/data`
- 每天一个 `.h5` 文件，key 为 `/h5`

### 备注

- 文档与实验记录会持续更新。
- 系统默认实验模式为 `full-lite`，如需切回 quick 模式测试可设 `MEOW_MODE=quick`。
- 推荐使用 `pytorch_env` 环境运行（含 lightgbm），通过以下 PowerShell 命令激活：
  ```powershell
  $env:MEOW_STAGE="stage2c"; $env:MEOW_MODE="full-lite"; $env:PYTHONPATH="$PWD"; F:\anaconda3\envs\pytorch_env\python.exe meow.py
  ```

## 第一阶段：Core Feature Pipeline

### 当前进展（2026-05-26）

- 阶段一 Core Feature Pipeline 已实现：数据读取、特征生成、训练、评估、实验记录。
- quick 模式稳定可跑通；full-lite 有阶段性结果；full 仍需在更充足内存或更省内存方案下压测。
- Ridge / LightGBM / Ensemble 已接入，实验记录会自动写入 `experiments/`。
- 项目路线与版本说明已补充到 `docs/`。

### 如何看这个项目

1. 入口：`meow.py` 是唯一运行入口。
2. 核心配置：`src/config.py` 负责 quick/full/full-lite 的日期切分和参数。
3. 管线主逻辑：`src/pipeline.py` 组织数据、特征、训练、评估与记录。
4. 特征实现：`src/features.py`（features-v1）。
5. 模型实现：`src/models.py`（Ridge、LightGBM、Ensemble）。
6. 评估：`src/evaluator.py`（MSE / Pearson Corr / R2）。

### 文档与记录

- 路线与版本文档：`docs/roadmap.md`、`docs/versions/v1_core_feature_pipeline.md`。
- 第一阶段中间记录：`temp_plan/07_copilot_review_round1.md`、`temp_plan/08_full_mode_feasibility.md`。
- 实验记录：`experiments/exp001_core_feature_pipeline.md`（第一轮）。

## 第二阶段：特征验证、精炼与稳定化（Stage 2A → 2B → 2C）

### 一句话总结

> 在不盲目堆特征、不引入深度模型的前提下，完成特征验证→定向增强→LightGBM 稳定化全流程，最终收口出可进入 Stage 3 的**主特征集 `final_enhanced_no_cs_interactions`** 与**主模型方案（Ridge + LightGBM ensemble）**。

### 阶段二总结果

完整的阶段二总结文档（含所有结论、证据链、推荐方案）见：

**`docs/versions/v2_stage2_full_summary.md`**

以下为各子阶段摘要。

---

### Stage 2A：特征验证与模型诊断

**目的**：在 Stage 1 产出的 features-v1 上做诊断，搞清 Ridge 为什么比 LightGBM 稳、哪些特征组真正有效。

**核心做法**：预测分布诊断、ensemble 权重扫描、LightGBM 参数组对比、Ridge 特征组消融（price/vol → +book → +trade → +orderflow）、LightGBM 特征重要性。

**关键结论**：
- Rolling/ewm 并非越多越好；`all_without_rolling_ewm` 往往优于 `all_features`。
- Order flow（add/cxl）是最值得强化的方向。
- Ensemble 权重偏 Ridge，LGBM 更像少量非线性补充。

**运行**：`MEOW_STAGE=stage2a`

**相关文件**：
- 实验记录：`experiments/stage_2/exp002_feature_validation.md`
- 输出（不进 Git）：`outputs/prediction_diagnostics.csv`、`outputs/ensemble_weight_scan.csv`、`outputs/lgbm_param_scan.csv`、`outputs/feature_group_ablation.csv`、`outputs/feature_importance_lgbm_*.csv`
- 实现：`src/stage2_validation.py`

---

### Stage 2A.5：Core IC/ICIR 检查

**目的**：进入 2B 前用轻量 IC/ICIR 验证核心方向特征在不同日期上的相关性是否稳定。

**关键结论**：Order flow 特征最稳；trade 特征信号有但稳定性弱一些；rolling/ewm 部分不稳，支持"收缩 rolling/ewm"策略。

**运行**：`MEOW_STAGE=stage2_icir`

**相关文件**：
- 实验记录：`experiments/stage_2/exp002b_core_icir.md`
- 输出（不进 Git）：`outputs/feature_icir_core.csv`
- 实现：`src/stage2_core_icir.py`

---

### Stage 2B：模型感知的特征精炼与定向增强

**目的**：在 2A 诊断基础上做"收缩 + 增强"——先收缩到稳定的核心特征集，再按优先级注入 orderflow / trade-VWAP / deep-book 增强特征。

**关键结论**：
- `core_orderflow_plus_cross` valid 更强，但 `core_orderflow` test 更稳——cs/interactions 存在局部噪声。
- 增强特征（orderflow → trade-VWAP → deep-book）逐层加入后 Ridge 与 ensemble 稳步上升。
- LightGBM 单模型 test 仍落后 Ridge。

**运行**：
```powershell
$env:MEOW_STAGE="stage2b"; $env:MEOW_MODE="full-lite"; F:\anaconda3\envs\pytorch_env\python.exe meow.py
```

**相关文件**：
- 实验记录：`experiments/stage_2/exp003_stage2b_feature_refinement.md`
- 方案与实现 notes：`temp_plan/14_stage2b_v1_5_feature_refinement_plan.md`、`temp_plan/15_stage2b_implementation_notes.md`、`temp_plan/16_stage2b_summary.md`
- 输出（不进 Git）：`outputs/stage2b_feature_config_compare.csv`、`outputs/stage2b_enhancement_compare.csv`、`outputs/stable_tabular_features_v2_candidate.json`、`outputs/sequence_base_features_v2_candidate.json`
- 实现：`src/stage2b_feature_refinement.py`

---

### Stage 2C-1：LightGBM 稳定化快速筛选

**目的**：不再堆特征，而是用 3 个特征集 × 4 个 LGBM 配置做快速筛选，判断 LGBM 的问题出在模型灵活性还是特征结构。

**关键结论**：
- `core_orderflow` 比 `final_enhanced_full` 更稳；`final_enhanced_no_cs_interactions` 去掉 cs/interactions 后进一步改善 test。
- 保守 LGBM 配置（`very_small_tree`、`strong_bagging_l2`、`huber_small`）在 `final_enhanced_no_cs_interactions` 上 gap 均缩小到 <0.005。
- Ensemble 权重在 test 上真实优于 Ridge（gain 为正），不是"只涨 valid 的假提升"。

**运行**：
```powershell
$env:MEOW_STAGE="stage2c"; $env:MEOW_MODE="full-lite"; F:\anaconda3\envs\pytorch_env\python.exe meow.py
```
（默认行为，无需额外环境变量）

**相关文件**：
- 实验记录：`experiments/stage_2/exp004_stage2c_lgbm_stability.md`
- 输出（不进 Git）：`outputs/stage2c_lgbm_stability_compare.csv`、`outputs/stage2c_ensemble_weight_compare.csv`、`outputs/stage2c_feature_set_ablation.csv`

---

### Stage 2C-2：3-Seed 稳定性验证（最终收口）

**目的**：对 2C-1 选出的两个最佳组合（`final_enhanced_no_cs_interactions` + `very_small_tree` / `strong_bagging_l2`）做 3-seed 平均验证，确认稳定性。

**验证设定**：
- 种子：11、22、33
- 集成权重：0.3 / 0.4 / 0.5

**核心结论**：

| 配置 | mean LGBM test corr | std LGBM test corr | mean gap | best ensemble w | mean ensemble test corr | ensemble gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| very_small_tree | 0.0516 | 0.0010 | 0.0031 | 0.5 | 0.0602 | +0.0052 |
| strong_bagging_l2 | 0.0495 | **0.0006** | **0.0037** | 0.4 | **0.0604** | **+0.0054** |

- **strong_bagging_l2 seed 方差更低**（std=0.0006），ensemble gain 更稳，推荐为主配置。
- 两者 gap 均 <0.005，继续调树结构或正则化预期收益有限。
- **建议进入 Stage 3**。

**运行**：
```powershell
$env:MEOW_STAGE="stage2c"; $env:STAGE2C_MODE="seed_stability"; $env:MEOW_MODE="full-lite"; F:\anaconda3\envs\pytorch_env\python.exe meow.py
```

**相关文件**：
- 实验记录：`experiments/stage_2/exp005_stage2c_seed_stability.md`
- 输出（不进 Git）：`outputs/stage2c_seed_stability_compare.csv`、`outputs/stage2c_2_candidate_summary.csv`
- 实现：`src/stage2c_lgbm_stability.py`（`STAGE2C_MODE=seed_stability` 分支）

---

### 阶段二最终推荐（进入 Stage 3）

| 维度 | 推荐方案 |
| --- | --- |
| 主特征集 | `final_enhanced_no_cs_interactions`（63 维，排除 cs_rank/cs_z/\*_x_\*） |
| 主模型 | Ridge（稳定、可解释、test corr 最高） |
| 非线性辅助 | LightGBM strong_bagging_l2（seed 方差低，ensemble 增益稳定） |
| 最终提交候选 | Ridge + LGBM ensemble（LGBM 权重 ~0.4） |
| 备选对照 | very_small_tree 作为"略高单模型 test corr"的对照配置 |

---

### 阶段二的文档结构说明

整个阶段二产生的多种文档分布在以下目录，各自用途如下：

| 目录 | 内容 |
| --- | --- |
| `docs/versions/v2_stage2_full_summary.md` | **阶段总结果**：完整沉淀，包含所有结论、证据链、推荐方案与复现路径。团队同步与报告沉淀的首选入口。 |
| `experiments/stage_2/` | **实验记录**：每次运行的详细记录，含完整的数据表、参数配置、问题回答。按 `exp002`–`exp005` 命名。 |
| `temp_plan/` | **中间方案与总结**：规划草稿、实现笔记、阶段性小结。例如 `14_stage2b_...plan.md`、`15_stage2b_...notes.md`、`16_stage2b_summary.md`、`17_stage2c_...plan.md` 等。这些不是最终结论，但包含大量实现细节和思考过程。 |
| `src/stage2_*.py` | 各阶段的实现入口，按 `MEOW_STAGE` 路由。 |
| `outputs/` | CSV/JSON 输出（不进 Git）。 |

建议阅读顺序（快速了解阶段二全貌）：
1. `docs/versions/v2_stage2_full_summary.md`（总览）
2. `experiments/stage_2/exp002_feature_validation.md`（2A 诊断）
3. `experiments/stage_2/exp003_stage2b_feature_refinement.md`（2B 精炼）
4. `experiments/stage_2/exp004_stage2c_lgbm_stability.md`（2C-1 筛选）
5. `experiments/stage_2/exp005_stage2c_seed_stability.md`（2C-2 最终验证）

---

## 第三阶段：模型探索与扩展（Stage 3A）

### Stage 3A：MLP Tabular Model & Ensemble

**目的**：在保持 `final_enhanced_no_cs_interactions` 特征集不变的前提下，验证 MLP（表格神经网络）是否能作为单模型接近 Ridge，或在 ensemble 层面补充 Ridge + LightGBM。

**实验设计**：
- 3 种架构：`mlp_small`（128+64）、`mlp_medium`（256+128+64）、`mlp_residual`（残差块×2）
- 2 种 loss：MSE、Huber
- 3 个种子：11、22、33
- 训练参数：batch_size=4096、max_epochs=80、early stopping patience=8、AdamW
- 预处理：train-only median fill + StandardScaler
- 融合策略：两层融合（base+MLP 固定权重）+ 三模型权重扫描（Ridge/LGBM/MLP）

**关键结论**：

| 问题 | 结论 |
|------|------|
| MLP 单模型 vs Ridge | **接近**（test corr 0.05356 vs 0.05499） |
| MLP 单模型 vs LightGBM | **超过**（0.05356 vs 0.05013） |
| Huber vs MSE | **Huber 更稳** |
| 最优架构 | **mlp_medium** |
| 多 seed 平均 | **有提升**（0.05356 → 0.06107） |
| 两层融合（base+MLP） | 无提升（预测高度相关） |
| 三模型权重扫描（Ridge/LGBM/MLP） | **有提升**（最高 test corr **0.06337**，超过 base ensemble 0.06082） |

**最终定位**：暂不直接推荐 MLP 单模型作为主模型，但 MLP 可以作为三模型 ensemble（Ridge + LightGBM + MLP）的候选组件继续验证。

**运行**：
```powershell
$env:MEOW_STAGE="stage3_mlp"; $env:MEOW_MODE="full-lite"; F:\anaconda3\envs\pytorch_env\python.exe meow.py
```

**相关文件**：
- 实验记录：`experiments/stage_3/exp006_stage3a_mlp_baseline.md`
- 计划：`temp_plan/19_stage3a_mlp_plan.md`
- 输出（不进 Git）：`outputs/stage3a_mlp_model_compare.csv`、`outputs/stage3a_mlp_predictions.csv`、`outputs/stage3a_mlp_seed_ensemble_compare.csv`、`outputs/stage3a_three_model_ensemble_compare.csv`
- 实现：`src/stage3_mlp.py`

---

## 后续工作

项目当前已完成主要特征筛选与稳定模型基线构建。后续可从以下方向继续推进（详见 `follow.md`）：

1. **full-lowmem 验证**（第一优先级）—— 在更多日期上验证最终方案稳定性
2. **三模型融合稳定性验证**（第二优先级）—— 确认 MLP 在 Ridge+LGBM+MLP 中是否稳定有效
3. **最终报告整理**（第三优先级）—— 整理完整故事线
4. **LSTM/GRU 序列模型探索**（可选）—— 创新性探索

> 💡 **关于 cache 与 outputs**：`cache/`（特征表缓存）和 `outputs/`（实验输出）是机器产物，体积较大未上传 GitHub。如需已有缓存或输出文件，请直接联系项目负责人获取压缩包。

