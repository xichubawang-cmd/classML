# classML

模式识别与机器学习大作业。目标是构建分钟级股价收益预测 pipeline（目标变量 `fret12`）。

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
- 如需新增阶段二内容，请先保持阶段一结果可复现。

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

## 第二阶段：Feature Validation（Stage‑2A）

- 当前进展：已实现 Stage‑2A 分析脚本（`src/stage2_validation.py`），用于复用已生成的特征表并做模型诊断与敏感性分析。
- 主要工作：生成 prediction diagnostics、ensemble 权重扫描、LightGBM 参数扫描、Ridge 特征组消融、以及 LightGBM 特征重要性导出。
- 缓存机制：Stage‑2A 会把一次性生成的特征表写入 `cache/stage2a/<mode>/`（`train.pkl`/`valid.pkl`/`test.pkl`/`feature_cols.json`），后续分析与轻量的 IC/ICIR 检查可复用该缓存而不重算特征。
- 输出位置：所有 CSV 输出写入 `outputs/`（如 `prediction_diagnostics.csv`、`ensemble_weight_scan.csv`、`lgbm_param_scan.csv`、`feature_group_ablation.csv`、`feature_importance_lgbm_*.csv`），实验记录写入 `experiments/exp002_feature_validation.md`。
- 运行说明：推荐在包含 `lightgbm` 的环境（例如 `pytorch_env`）下运行，设置环境变量 `MEOW_STAGE=stage2a` 和合适的 `MEOW_MODE`（`quick|full-lite|full`）。

