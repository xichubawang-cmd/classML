# Stage 2A 实现说明

## 新增文件
- src/stage2_validation.py
- experiments/exp002_feature_validation.md
- temp_plan/11_stage2a_implementation_notes.md

## 修改文件
- meow.py（新增 MEOW_STAGE=stage2a 分流）

## 执行流程
1. 一次性构建 full-lite（或配置模式）train/valid/test 特征表。
2. 复用 X/y 和 feature_cols 执行所有子任务：
   - prediction diagnostics
   - ensemble weight scan
   - LightGBM parameter scan
   - Ridge feature group ablation
   - LightGBM feature importance
3. 输出写入 outputs/，实验记录写入 experiments/exp002。

## 如何保证“特征只生成一次、全流程复用”
- Stage2AValidator 在 _build_feature_splits 中只构建一次 splits。
- X_train/X_valid/X_test 与 feature_cols 在内存中复用。
- 子任务不会重复读取 H5 或重新跑特征工程。
- 可选磁盘缓存写入 cache/stage2a/<mode>，后续运行可直接复用。

## 任务状态
- Prediction diagnostics：已实现（outputs/prediction_diagnostics.csv）
- Ensemble weight scan：已实现（outputs/ensemble_weight_scan.csv）
- LightGBM parameter scan：已实现（outputs/lgbm_param_scan.csv）
- Ridge feature group ablation：已实现（outputs/feature_group_ablation.csv）
- LightGBM feature importance：已实现（outputs/feature_importance_lgbm_*.csv）
- exp002 记录：已实现（stage2a 自动写入）

## 失败与降级说明
- 若 LightGBM 导入或训练失败，代码会记录错误并继续其他任务。
- 失败的 LGBM 任务会写占位结果，并在 exp002 中记录失败原因。

## 当前结果（人工更新）
- 已运行：MEOW_STAGE=stage2a, MEOW_MODE=full-lite（pytorch_env）
- outputs 已生成（prediction_diagnostics / ensemble_weight_scan / lgbm_param_scan / feature_group_ablation / feature_importance）
- LightGBM 正常运行，参数扫描与重要性文件已产出
- ensemble 最优权重在 valid 上为 0.2（LGBM 0.2 / Ridge 0.8）
- feature_group_ablation 显示 all_without_rolling_ewm 在 valid 上最佳
- 已生成特征缓存：cache/stage2a/full-lite

## 下一步 2B 优先方向（初始判断）
- 依据 2A 结果决定是否增强深度盘口、VWAP/价格压力或 order flow 变体。
- 若 rolling/ewm 带来负效，应先减少窗口/筛选后再扩展。
