# Exp 003 - Stage 2B Feature Refinement (v1.5)

## Background
Stage 2B focuses on model-aware feature refinement based on Stage 2A diagnostics and IC/ICIR signals.

## Run Summary
- mode: full-lite
- stage2a_cache: C:\Users\34566\Desktop\MachineLearningWork\大作业\classML\cache\stage2a\full-lite
- stage2b_cache_used: False
- enhanced_version: stage2b_v1_5
- cache_limited_run: no

## Cache Status
- This run reused Stage2A cache as the input base, but the raw pass-through layer was sufficient for all planned Stage 2B enhancement groups.
- Base config comparison, order-flow enhancement, trade / VWAP enhancement, and deep-book enhancement were all evaluated in this run.


## Stage 2A Reference
- ridge_all_features_test_corr: 0.0425
- best_ensemble_test_corr: 0.0436
- price_vol_book_trade_orderflow_test_corr: 0.0547
- lgbm_small_valid_corr: 0.0556
- lgbm_small_test_corr: 0.0353

## Base Feature Config Comparison
- output: outputs/stage2b_feature_config_compare.csv
- best_base_config (valid): core_orderflow_plus_cross
- local test used only for stability reporting

| config_name | model | num_features | valid_corr | test_corr | valid_lgbm_gain_over_ridge | test_lgbm_gain_over_ridge | status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| core_orderflow | ridge | 41 | 0.0456905 | 0.0546305 |  |  | ok |
| core_orderflow | lgbm_small | 41 | 0.0568088 | 0.0488069 | 0.0111184 | -0.00582359 | ok |
| core_orderflow | ensemble_best_valid | 41 | 0.0586573 | 0.0548454 |  |  | ok |
| core_orderflow_plus_cross | ridge | 67 | 0.0597978 | 0.0488263 |  |  | ok |
| core_orderflow_plus_cross | lgbm_small | 67 | 0.063264 | 0.0399654 | 0.00346619 | -0.00886092 | ok |
| core_orderflow_plus_cross | ensemble_best_valid | 67 | 0.0676019 | 0.0484369 |  |  | ok |
| core_orderflow_lite_rolling | ridge | 97 | 0.058959 | 0.0470124 |  |  | ok |
| core_orderflow_lite_rolling | lgbm_small | 97 | 0.0548923 | 0.0407966 | -0.00406676 | -0.00621576 | ok |
| core_orderflow_lite_rolling | ensemble_best_valid | 97 | 0.063069 | 0.0486989 |  |  | ok |
| all_without_rolling_ewm | ridge | 67 | 0.0597978 | 0.0488264 |  |  | ok |
| all_without_rolling_ewm | lgbm_small | 67 | 0.0623075 | 0.0393574 | 0.00250969 | -0.00946897 | ok |
| all_without_rolling_ewm | ensemble_best_valid | 67 | 0.0670847 | 0.0481261 |  |  | ok |
| all_features | ridge | 195 | 0.0576797 | 0.0425215 |  |  | ok |
| all_features | lgbm_small | 195 | 0.0551723 | 0.0348039 | -0.00250735 | -0.00771765 | ok |
| all_features | ensemble_best_valid | 195 | 0.0620585 | 0.0425338 |  |  | ok |

## Best Base Config Analysis
- `core_orderflow_plus_cross` is a reasonable valid-selected best base because it gives the strongest validation ensemble corr in this run.
- `core_orderflow` remains stronger on local test than `core_orderflow_plus_cross`, so the generalization stability of the cross-section / interaction layer still needs watching.
- The current evidence supports keeping cross-section / interaction as a candidate branch, not as an unquestioned default.

## Orderflow Enhanced v1 / Extra
- orderflow_enhanced_v1: 6 features
- orderflow_enhanced_extra: 3 features

## Trade / VWAP Enhanced
- mode: full
- features: 8

## Deep Book Enhanced
- mode: full
- features: 11

## Enhancement Comparison
- output: outputs/stage2b_enhancement_compare.csv
- best_final_config (valid): core_orderflow_plus_cross+orderflow_enhanced_v1+trade_vwap_enhanced+deep_book_enhanced

| config_name | model | num_features | valid_corr | test_corr | best_ensemble_weight_lgbm | status |
| --- | --- | --- | --- | --- | --- | --- |
| core_orderflow_plus_cross | ridge | 67 | 0.0597978 | 0.0488263 | 0.5 | ok |
| core_orderflow_plus_cross | lgbm_small | 67 | 0.063264 | 0.0399654 | 0.5 | ok |
| core_orderflow_plus_cross | ensemble_best_valid | 67 | 0.0676019 | 0.0484369 | 0.5 | ok |
| core_orderflow_plus_cross+orderflow_enhanced_v1 | ridge | 73 | 0.0606079 | 0.0489387 | 0.5 | ok |
| core_orderflow_plus_cross+orderflow_enhanced_v1 | lgbm_small | 73 | 0.0631209 | 0.0396236 | 0.5 | ok |
| core_orderflow_plus_cross+orderflow_enhanced_v1 | ensemble_best_valid | 73 | 0.067997 | 0.0483677 | 0.5 | ok |
| core_orderflow_plus_cross+orderflow_enhanced_v1+orderflow_enhanced_extra | ridge | 76 | 0.0607331 | 0.0490755 | 0.5 | ok |
| core_orderflow_plus_cross+orderflow_enhanced_v1+orderflow_enhanced_extra | lgbm_small | 76 | 0.0625316 | 0.0408405 | 0.5 | ok |
| core_orderflow_plus_cross+orderflow_enhanced_v1+orderflow_enhanced_extra | ensemble_best_valid | 76 | 0.0677106 | 0.049109 | 0.5 | ok |
| core_orderflow_plus_cross+orderflow_enhanced_v1+trade_vwap_enhanced | ridge | 81 | 0.0610243 | 0.0490427 | 0.5 | ok |
| core_orderflow_plus_cross+orderflow_enhanced_v1+trade_vwap_enhanced | lgbm_small | 81 | 0.0620528 | 0.0425349 | 0.5 | ok |
| core_orderflow_plus_cross+orderflow_enhanced_v1+trade_vwap_enhanced | ensemble_best_valid | 81 | 0.0675172 | 0.0499323 | 0.5 | ok |
| core_orderflow_plus_cross+orderflow_enhanced_v1+trade_vwap_enhanced+deep_book_enhanced | ridge | 92 | 0.0621596 | 0.0508399 | 0.5 | ok |
| core_orderflow_plus_cross+orderflow_enhanced_v1+trade_vwap_enhanced+deep_book_enhanced | lgbm_small | 92 | 0.0618963 | 0.042341 | 0.5 | ok |
| core_orderflow_plus_cross+orderflow_enhanced_v1+trade_vwap_enhanced+deep_book_enhanced | ensemble_best_valid | 92 | 0.0682213 | 0.0510315 | 0.5 | ok |

## LightGBM-focused Notes
- best_lgbm_small_valid_corr: 0.06326395024809578
- best_lgbm_small_test_corr: 0.0399654286842605
- best_ensemble_valid_corr: 0.06822128577181065
- best_ensemble_test_corr: 0.05103150387963839

## LightGBM Interpretation
- Compact non-rolling feature sets improve LightGBM versus the Stage2A `all_features` baseline.
- LightGBM local test corr is still below Ridge in this run, so the tree model has not yet become the most reliable single model.
- `orderflow_enhanced_v1` gives a small lift to Ridge and ensemble, but does not clearly improve LightGBM by itself.

## Skipped Features / Missing Columns
- none

## Notes
- best_base_config selected by valid corr
- local test metrics reported only for stability checks
- skipped_features: none

## Next Step
- Keep the compact non-rolling core as the default Stage 2B base, continue watching cross-section / interaction generalization, and use the current candidate feature sets as the next Stage 3 input baseline.