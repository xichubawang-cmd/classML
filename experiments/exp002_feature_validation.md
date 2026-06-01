# Exp 002 - Feature Validation & Model Diagnosis

## Run Summary
- run_mode: full-lite
- total_seconds: 818.1149625000544
- data_dir: C:\Users\34566\Desktop\MachineLearningWork\大作业\data\archive
- feature_count: 195

## Background
Stage 2A focuses on validating which feature groups help and diagnosing why LightGBM underperforms Ridge.

## Time Split
- Train: 20230601 ~ 20230630
- Valid: 20230703 ~ 20230714
- Local Test: 20230717 ~ 20230731

## Dates Used
- train_dates: [20230601, 20230602, 20230605, 20230606, 20230607] ... total=20
- valid_dates: [20230703, 20230704, 20230705, 20230706, 20230707] ... total=10
- test_dates: [20230717, 20230718, 20230719, 20230720, 20230721] ... total=11

## Prediction Diagnostics Summary
- output: outputs/prediction_diagnostics.csv
- best_valid_model: ensemble_best_valid
- best_valid_corr: 0.06071915990516254
- ridge_valid_corr: 0.05767966078145906
- ridge_test_corr: 0.0425215350693738
- baseline_lgbm_valid_corr: 0.04583130817857787
- baseline_lgbm_test_corr: 0.033280285501424894

## Ensemble Weight Scan
- output: outputs/ensemble_weight_scan.csv
- best_valid_w: 0.2
- best_valid_corr: 0.06071916005527144
- best_valid_test_corr: 0.044232244049695994
- fixed_valid_corr: 0.050641485933911434
- fixed_test_corr: 0.03736113607703454

## LightGBM Param Scan
- output: outputs/lgbm_param_scan.csv
- baseline_valid_corr: 0.04583130817857787

| param_group | split | pearson_corr | r2 | mse | status |
| --- | --- | --- | --- | --- | --- |
| baseline_lgbm | valid | 0.045831308 | -0.013333314 | 3.6112219e-05 | ok |
| baseline_lgbm | test | 0.033280286 | -0.019912797 | 2.6201724e-05 | ok |
| lgbm_regularized | valid | 0.052006007 | -0.0053262486 | 3.5826871e-05 | ok |
| lgbm_regularized | test | 0.034532856 | -0.012928057 | 2.6022285e-05 | ok |
| lgbm_small | valid | 0.055172309 | -0.00017891217 | 3.5643435e-05 | ok |
| lgbm_small | test | 0.034803889 | -0.0079869836 | 2.5895348e-05 | ok |

## Feature Group Ablation (Ridge)
- output: outputs/feature_group_ablation.csv
- best_group: all_without_rolling_ewm
- best_group_valid_corr: 0.05979776287249395

| group_name | num_features | valid_corr | test_corr | valid_mse | test_mse |
| --- | --- | --- | --- | --- | --- |
| price_vol | 16 | 0.023830785 | 0.029655754 | 3.5683351e-05 | 2.5816295e-05 |
| price_vol_book | 22 | 0.026545949 | 0.031854768 | 3.5678141e-05 | 2.5815158e-05 |
| price_vol_book_trade | 29 | 0.034981186 | 0.043446629 | 3.5661102e-05 | 2.5790563e-05 |
| price_vol_book_trade_orderflow | 40 | 0.045822386 | 0.05473145 | 3.5626215e-05 | 2.5762105e-05 |
| all_without_rolling_ewm | 67 | 0.059797763 | 0.048826352 | 3.5569273e-05 | 2.5818057e-05 |
| all_features | 195 | 0.057679661 | 0.042521535 | 3.5648266e-05 | 2.5964199e-05 |

## LightGBM Feature Importance
- outputs/feature_importance_lgbm_baseline_lgbm.csv
- outputs/feature_importance_lgbm_lgbm_regularized.csv
- outputs/feature_importance_lgbm_lgbm_small.csv

### baseline_lgbm
| feature | importance_gain | importance_split |
| --- | --- | --- |
| vol_60 | 2.1488785 | 776 |
| spread_roll24_std | 1.9070519 | 609 |
| ret_1_ewm24 | 1.6815752 | 538 |
| spread_roll24_mean | 1.5802567 | 487 |
| vol_24 | 1.5662011 | 486 |
| ret_1_roll24_mean | 1.5537158 | 466 |
| cs_z_depth_5 | 1.5204298 | 484 |
| imbalance_5_ewm24 | 1.3618013 | 455 |
| spread_roll12_std | 1.3586305 | 415 |
| depth_money_5_roll24_std | 1.2817519 | 407 |
| cxl_pressure_up_roll24_std | 1.2416346 | 400 |
| depth_5_roll24_std | 1.2254937 | 376 |
| add_qty_imb_roll24_std | 1.1720574 | 400 |
| depth_money_5_roll24_mean | 1.1532975 | 362 |
| cs_rank_ret_12 | 1.1357305 | 158 |
| trade_total_turnover_roll24_std | 1.0947158 | 345 |
| trade_qty_imb_roll24_std | 1.0769991 | 347 |
| cxl_pressure_up_roll24_mean | 1.0590114 | 364 |
| trade_total_qty_roll24_std | 1.0271137 | 324 |
| vol_12 | 1.0240747 | 334 |
| depth_5_roll24_mean | 0.99724586 | 310 |
| imbalance_5_roll24_std | 0.95189727 | 320 |
| spread_roll12_mean | 0.94692916 | 300 |
| ret_60 | 0.92137628 | 310 |
| upward_order_pressure_ewm24 | 0.89834322 | 316 |
| depth_money_5_roll12_std | 0.8921355 | 298 |
| cxl_pressure_up_roll12_std | 0.83766766 | 290 |
| log_trade_turnover_roll24_sum | 0.82756754 | 174 |
| trade_total_qty_roll24_mean | 0.81775705 | 241 |
| depth_5_roll12_std | 0.764524 | 248 |

### lgbm_regularized
| feature | importance_gain | importance_split |
| --- | --- | --- |
| vol_60 | 1.6188581 | 713 |
| cs_rank_ret_12 | 1.5808593 | 191 |
| ret_1_roll24_mean | 1.2993078 | 430 |
| cs_z_depth_5 | 1.266576 | 449 |
| vol_24 | 1.0506343 | 430 |
| spread_roll24_std | 1.0247942 | 424 |
| ret_1_ewm24 | 1.0071184 | 365 |
| log_trade_turnover_roll24_sum | 0.88105715 | 202 |
| trade_total_turnover_roll24_std | 0.84053554 | 324 |
| add_qty_imb_roll24_std | 0.83026017 | 368 |
| spread_roll24_mean | 0.82453958 | 329 |
| upward_order_pressure_ewm24 | 0.75456727 | 340 |
| ret_60 | 0.73529822 | 277 |
| depth_money_5_roll24_mean | 0.71970026 | 264 |
| depth_money_5_roll24_std | 0.69488855 | 265 |
| cxl_pressure_up_roll24_std | 0.69176862 | 312 |
| trade_total_qty_roll24_std | 0.68072983 | 234 |
| imbalance_5_ewm24 | 0.67902712 | 276 |
| add_count_imb | 0.67895248 | 282 |
| cs_z_ret_12 | 0.67154864 | 253 |
| spread_roll12_std | 0.66929076 | 279 |
| vol_12 | 0.65283398 | 292 |
| depth_5_roll24_std | 0.64472042 | 238 |
| depth_5_roll24_mean | 0.641624 | 269 |
| ret_1 | 0.63933366 | 270 |
| ret_1_roll12_mean | 0.59332349 | 202 |
| log_trade_turnover_roll24_std | 0.54184877 | 216 |
| upward_order_pressure_roll24_std | 0.53244174 | 217 |
| cs_rank_ret_24 | 0.51556585 | 139 |
| cxl_pressure_up_roll24_mean | 0.50522548 | 236 |

### lgbm_small
| feature | importance_gain | importance_split |
| --- | --- | --- |
| cs_rank_ret_12 | 1.5824314 | 115 |
| cs_z_depth_5 | 0.80913136 | 199 |
| ret_1_roll24_mean | 0.80309065 | 187 |
| log_trade_turnover_roll24_sum | 0.70208229 | 91 |
| vol_60 | 0.61927032 | 216 |
| ret_1_ewm24 | 0.58245271 | 149 |
| ret_1 | 0.57462355 | 178 |
| vol_24 | 0.50823748 | 141 |
| ret_60 | 0.48519393 | 143 |
| cs_z_ret_12 | 0.48226934 | 123 |
| add_count_imb | 0.47981892 | 153 |
| upward_order_pressure_ewm24 | 0.38826865 | 127 |
| spread_roll24_std | 0.35432107 | 108 |
| trade_total_qty_roll24_std | 0.33421741 | 79 |
| add_qty_imb_roll24_std | 0.32949877 | 124 |
| cxl_count_imb | 0.32846699 | 113 |
| cs_z_ret_24 | 0.31091752 | 69 |
| pressure_per_depth | 0.31065501 | 85 |
| imbalance_5_ewm24 | 0.29946393 | 88 |
| ret_12 | 0.29499304 | 78 |
| net_liquidity_imb | 0.29363975 | 65 |
| ret_1_roll12_mean | 0.29056342 | 69 |
| trade_total_turnover_roll24_std | 0.28622469 | 96 |
| log_trade_qty_roll24_sum | 0.26796405 | 32 |
| spread_roll24_mean | 0.26380077 | 76 |
| cs_rank_ret_24 | 0.2514764 | 56 |
| vol_12 | 0.24873086 | 78 |
| spread_roll12_std | 0.23557843 | 71 |
| trade_total_turnover_roll24_sum | 0.22940123 | 64 |
| ret_3 | 0.21936724 | 70 |

## Conclusion
- current_most_reliable_model: ensemble_best_valid
- most_effective_feature_group: all_without_rolling_ewm
- possible_lgbm_vs_ridge_gap: regularized/small LGBM improves over baseline but still trails Ridge and best ensemble
- stage2b_priority: start from all_without_rolling_ewm, then selectively reintroduce useful rolling/ewm or enhance book/trade/order-flow families based on ablation

## Failures / Warnings
- none

## Next Step: Stage 2B
Use 2A results to decide which feature family to enhance first.