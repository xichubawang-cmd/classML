# Stage 2A Implementation Notes

## New Files
- src/stage2_validation.py
- experiments/exp002_feature_validation.md
- temp_plan/11_stage2a_implementation_notes.md

## Modified Files
- meow.py (added MEOW_STAGE switch for stage2a)

## Execution Flow
1. Build full-lite (or configured) train/valid/test features once.
2. Reuse X/y and feature_cols for all sub-tasks:
   - prediction diagnostics
   - ensemble weight scan
   - LightGBM parameter scan
   - Ridge feature group ablation
   - LightGBM feature importance
3. Write outputs to outputs/ and exp002 to experiments/.

## How We Ensure "Features Once, Reuse Everywhere"
- Stage2AValidator builds splits once in _build_feature_splits.
- X_train/X_valid/X_test and feature_cols are cached in memory and reused.
- No sub-task re-reads H5 or re-runs feature engineering.
- Optional disk cache is written to cache/stage2a/<mode> and reused on subsequent runs.

## Task Status
- Prediction diagnostics: implemented (writes outputs/prediction_diagnostics.csv)
- Ensemble weight scan: implemented (writes outputs/ensemble_weight_scan.csv)
- LightGBM parameter scan: implemented (writes outputs/lgbm_param_scan.csv)
- Ridge feature group ablation: implemented (writes outputs/feature_group_ablation.csv)
- LightGBM feature importance: implemented (writes outputs/feature_importance_lgbm_*.csv)
- exp002 record: implemented (auto-written by stage2a)

## Notes on Failures / Degraded Runs
- If LightGBM fails to import or fit, the code logs the error and continues other tasks.
- Failed LGBM tasks write placeholder rows/files and record the failure in exp002.

## Current Results (Manual Update)
- 已运行：MEOW_STAGE=stage2a, MEOW_MODE=full-lite（pytorch_env）
- outputs 已生成（prediction_diagnostics / ensemble_weight_scan / lgbm_param_scan / feature_group_ablation / feature_importance）
- LightGBM 正常运行，参数扫描与重要性文件已产出
- ensemble 最优权重在 valid 上为 0.2（LGBM 0.2 / Ridge 0.8）
- feature_group_ablation 显示 all_without_rolling_ewm 在 valid 上最佳
- 已生成特征缓存：cache/stage2a/full-lite

## Next 2B Priority (Initial View)
- Use 2A results to decide whether to enhance book depth, VWAP/price pressure, or order flow variants.
- If rolling/ewm hurts, reduce windows before adding new features.
