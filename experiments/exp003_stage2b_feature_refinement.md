# Exp 003 - Stage 2B Feature Refinement (v1.5)

## Background
Stage 2B focuses on model-aware feature refinement based on Stage 2A diagnostics and IC/ICIR signals.

## Run Summary
- mode: full-lite
- stage2a_cache: G:\claude-code-workspace\MLall\classML\cache\stage2a\full-lite
- stage2b_cache_used: True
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
| core_orderflow | ridge | 41 | 0.0457002 | 0.0546122 |  |  | ok |
| core_orderflow | lgbm_small | 41 | 0.0568088 | 0.0488069 | 0.0111086 | -0.00580533 | ok |
| core_orderflow | ensemble_best_valid | 41 | 0.0586574 | 0.0548404 |  |  | ok |
| core_orderflow_plus_cross | ridge | 67 | 0.0597977 | 0.0488266 |  |  | ok |
| core_orderflow_plus_cross | lgbm_small | 67 | 0.0632639 | 0.0399654 | 0.00346623 | -0.00886118 | ok |
| core_orderflow_plus_cross | ensemble_best_valid | 67 | 0.0676018 | 0.0484371 |  |  | ok |
| core_orderflow_lite_rolling | ridge | 97 | 0.0589591 | 0.0470124 |  |  | ok |
| core_orderflow_lite_rolling | lgbm_small | 97 | 0.0548923 | 0.0407966 | -0.00406681 | -0.00621584 | ok |
| core_orderflow_lite_rolling | ensemble_best_valid | 97 | 0.063069 | 0.048699 |  |  | ok |
| all_without_rolling_ewm | ridge | 67 | 0.0597977 | 0.0488266 |  |  | ok |
| all_without_rolling_ewm | lgbm_small | 67 | 0.0623075 | 0.0393574 | 0.00250973 | -0.00946923 | ok |
| all_without_rolling_ewm | ensemble_best_valid | 67 | 0.0670846 | 0.0481263 |  |  | ok |
| all_features | ridge | 195 | 0.0576799 | 0.0425219 |  |  | ok |
| all_features | lgbm_small | 195 | 0.0556072 | 0.035274 | -0.00207272 | -0.00724798 | ok |
| all_features | ensemble_best_valid | 195 | 0.062263 | 0.042748 |  |  | ok |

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
| core_orderflow_plus_cross | ridge | 67 | 0.0597977 | 0.0488266 | 0.5 | ok |
| core_orderflow_plus_cross | lgbm_small | 67 | 0.0632639 | 0.0399654 | 0.5 | ok |
| core_orderflow_plus_cross | ensemble_best_valid | 67 | 0.0676018 | 0.0484371 | 0.5 | ok |
| core_orderflow_plus_cross+orderflow_enhanced_v1 | ridge | 73 | 0.060608 | 0.0489389 | 0.5 | ok |
| core_orderflow_plus_cross+orderflow_enhanced_v1 | lgbm_small | 73 | 0.0631209 | 0.0396236 | 0.5 | ok |
| core_orderflow_plus_cross+orderflow_enhanced_v1 | ensemble_best_valid | 73 | 0.067997 | 0.0483678 | 0.5 | ok |
| core_orderflow_plus_cross+orderflow_enhanced_v1+orderflow_enhanced_extra | ridge | 76 | 0.060608 | 0.0489392 | 0.5 | ok |
| core_orderflow_plus_cross+orderflow_enhanced_v1+orderflow_enhanced_extra | lgbm_small | 76 | 0.0630144 | 0.0414684 | 0.5 | ok |
| core_orderflow_plus_cross+orderflow_enhanced_v1+orderflow_enhanced_extra | ensemble_best_valid | 76 | 0.0679687 | 0.049371 | 0.5 | ok |
| core_orderflow_plus_cross+orderflow_enhanced_v1+trade_vwap_enhanced | ridge | 81 | 0.0609251 | 0.0488806 | 0.5 | ok |
| core_orderflow_plus_cross+orderflow_enhanced_v1+trade_vwap_enhanced | lgbm_small | 81 | 0.0625919 | 0.0416276 | 0.5 | ok |
| core_orderflow_plus_cross+orderflow_enhanced_v1+trade_vwap_enhanced | ensemble_best_valid | 81 | 0.067745 | 0.0493822 | 0.5 | ok |
| core_orderflow_plus_cross+orderflow_enhanced_v1+trade_vwap_enhanced+deep_book_enhanced | ridge | 92 | 0.0620683 | 0.0506732 | 0.5 | ok |
| core_orderflow_plus_cross+orderflow_enhanced_v1+trade_vwap_enhanced+deep_book_enhanced | lgbm_small | 92 | 0.0626569 | 0.0429117 | 0.5 | ok |
| core_orderflow_plus_cross+orderflow_enhanced_v1+trade_vwap_enhanced+deep_book_enhanced | ensemble_best_valid | 92 | 0.0686359 | 0.0512609 | 0.5 | ok |

## LightGBM-focused Notes
- best_lgbm_small_valid_corr: 0.06326394237717742
- best_lgbm_small_test_corr: 0.039965427626974255
- best_ensemble_valid_corr: 0.0686359390499651
- best_ensemble_test_corr: 0.05126086053833786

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