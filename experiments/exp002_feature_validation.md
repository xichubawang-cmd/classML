# Exp 002 - 特征验证与模型诊断 (Feature Validation & Model Diagnosis)

## 运行摘要 (Run Summary)
- run_mode（运行模式）: full-lite
- total_seconds（总耗时秒）: 469.3946305999998
- data_dir（数据目录）: G:\claude-code-workspace\MLall\data
- feature_count（特征数量）: 195

## 背景 (Background)
Stage 2A（特征验证与模型诊断）主要验证不同特征组的贡献，并诊断 LightGBM 相对 Ridge 表现偏弱的原因。

## 时间切分 (Time Split)
- Train（训练）: 20230601 ~ 20230630
- Valid（验证）: 20230703 ~ 20230714
- Local Test（本地测试）: 20230717 ~ 20230731

## 日期明细 (Dates Used)
- train_dates（训练日期）: [20230601, 20230602, 20230605, 20230606, 20230607] ... total=20
- valid_dates（验证日期）: [20230703, 20230704, 20230705, 20230706, 20230707] ... total=10
- test_dates（测试日期）: [20230717, 20230718, 20230719, 20230720, 20230721] ... total=11

## 预测诊断摘要 (Prediction Diagnostics Summary)
- output（输出文件）: outputs/prediction_diagnostics.csv
- best_valid_model（valid 最优模型）: ensemble_best_valid
- best_valid_corr（valid 最优相关）: 0.06019791899783216
- ridge_valid_corr（Ridge valid 相关）: 0.057679936419952074
- ridge_test_corr（Ridge test 相关）: 0.04252193400551339
- baseline_lgbm_valid_corr（baseline LGBM valid 相关）: 0.04413748057544516
- baseline_lgbm_test_corr（baseline LGBM test 相关）: 0.030736594310065563

## 集成权重扫描 (Ensemble Weight Scan)
- output（输出文件）: outputs/ensemble_weight_scan.csv
- best_valid_w（valid 最优权重）: 0.2
- best_valid_corr（valid 最优相关）: 0.06019791899783216
- best_valid_test_corr（test 上的相关）: 0.04360909554983993
- fixed_valid_corr（固定权重 valid 相关）: 0.04906023804115155
- fixed_test_corr（固定权重 test 相关）: 0.03508840576184455

## LightGBM 参数扫描 (LightGBM Param Scan)
- output（输出文件）: outputs/lgbm_param_scan.csv
- baseline_valid_corr（baseline valid 相关）: 0.04413748057544516

| param_group | split | pearson_corr（相关） | r2 | mse | status（状态） |
| --- | --- | --- | --- | --- | --- |
| baseline_lgbm | valid | 0.044137481 | -0.014239201 | 3.6144502e-05 | ok |
| baseline_lgbm | test | 0.030736594 | -0.021216715 | 2.6235222e-05 | ok |
| lgbm_regularized | valid | 0.052080148 | -0.0053511427 | 3.5827758e-05 | ok |
| lgbm_regularized | test | 0.034085881 | -0.013174375 | 2.6028613e-05 | ok |
| lgbm_small | valid | 0.055607213 | -0.00011318273 | 3.5641092e-05 | ok |
| lgbm_small | test | 0.035273955 | -0.0078954634 | 2.5892997e-05 | ok |

## 特征组消融（Ridge）
- output（输出文件）: outputs/feature_group_ablation.csv
- best_group_by_valid（valid 最优组）: all_without_rolling_ewm
- best_group_valid_corr（valid 最优相关）: 0.05979772339098755
- best_group_by_test（test 最优组）: price_vol_book_trade_orderflow
- best_group_test_corr（test 最优相关）: 0.054699529

| group_name | num_features | valid_corr | test_corr | valid_mse | test_mse |
| --- | --- | --- | --- | --- | --- |
| price_vol | 16 | 0.02383004 | 0.029657109 | 3.5683348e-05 | 2.5816288e-05 |
| price_vol_book | 22 | 0.02650266 | 0.031490134 | 3.5678313e-05 | 2.5816198e-05 |
| price_vol_book_trade | 29 | 0.034987543 | 0.043433361 | 3.5661096e-05 | 2.5790651e-05 |
| price_vol_book_trade_orderflow | 40 | 0.04584717 | 0.054699529 | 3.562619e-05 | 2.5762426e-05 |
| all_without_rolling_ewm | 67 | 0.059797723 | 0.048826613 | 3.5569275e-05 | 2.5818057e-05 |
| all_features | 195 | 0.057679936 | 0.042521934 | 3.5648264e-05 | 2.5964197e-05 |

结论：
- all_without_rolling_ewm 在 valid 上表现最好，说明完整基础特征 + cross-section + interaction 仍有较强验证集信号。
- price_vol_book_trade_orderflow 在 local test 上表现最好，且只有 40 个特征，说明核心基础特征 + order flow 可能比 195 个全特征更稳。
- all_features 的 valid/test 均没有超过上述精简组，说明 rolling/ewm 并非越多越好，后续应优先收缩和筛选 rolling/ewm，而不是继续扩张。

## LightGBM 特征重要性 (Feature Importance)
- outputs/feature_importance_lgbm_baseline_lgbm.csv
- outputs/feature_importance_lgbm_lgbm_regularized.csv
- outputs/feature_importance_lgbm_lgbm_small.csv

### baseline_lgbm
| feature | importance_gain | importance_split |
| --- | --- | --- |
| vol_60 | 2.1659761 | 741 |
| spread_roll24_std | 1.8300737 | 600 |
| ret_1_ewm24 | 1.634917 | 526 |
| ret_1_roll24_mean | 1.6243963 | 474 |
| vol_24 | 1.5570335 | 491 |
| cs_z_depth_5 | 1.4920135 | 481 |
| spread_roll24_mean | 1.4492608 | 439 |
| imbalance_5_ewm24 | 1.3112161 | 442 |
| depth_5_roll24_std | 1.2708291 | 389 |
| depth_money_5_roll24_std | 1.2502293 | 385 |
| cxl_pressure_up_roll24_std | 1.2368357 | 398 |
| spread_roll12_std | 1.2065765 | 373 |
| cxl_pressure_up_roll24_mean | 1.1490852 | 383 |
| depth_money_5_roll24_mean | 1.1439331 | 339 |
| cs_rank_ret_12 | 1.1335073 | 154 |
| trade_total_turnover_roll24_std | 1.1118937 | 363 |
| depth_5_roll24_mean | 1.0996195 | 347 |
| add_qty_imb_roll24_std | 1.0865208 | 368 |
| trade_total_qty_roll24_std | 1.0827648 | 331 |
| vol_12 | 1.0606143 | 343 |
| spread_roll12_mean | 1.0465106 | 318 |
| trade_qty_imb_roll24_std | 1.0078455 | 333 |
| upward_order_pressure_ewm24 | 0.96598893 | 325 |
| ret_60 | 0.93743815 | 301 |
| cxl_pressure_up_roll12_std | 0.91230861 | 305 |
| imbalance_5_roll24_std | 0.90665395 | 294 |
| depth_money_5_roll12_std | 0.8991304 | 291 |
| ret_1_roll12_mean | 0.87706831 | 249 |
| log_trade_turnover_roll24_sum | 0.85920599 | 178 |
| trade_qty_imb_ewm24 | 0.8494388 | 282 |

### lgbm_regularized
| feature | importance_gain | importance_split |
| --- | --- | --- |
| vol_60 | 1.5682297 | 698 |
| cs_rank_ret_12 | 1.5596266 | 188 |
| cs_z_depth_5 | 1.3334781 | 472 |
| ret_1_roll24_mean | 1.2536542 | 407 |
| ret_1_ewm24 | 1.142038 | 412 |
| vol_24 | 1.0487912 | 426 |
| spread_roll24_std | 1.0101618 | 421 |
| log_trade_turnover_roll24_sum | 0.90412547 | 206 |
| spread_roll24_mean | 0.85813138 | 342 |
| add_qty_imb_roll24_std | 0.85303015 | 363 |
| trade_total_turnover_roll24_std | 0.83685405 | 334 |
| ret_60 | 0.80180162 | 288 |
| depth_money_5_roll24_std | 0.77719052 | 308 |
| imbalance_5_ewm24 | 0.75512617 | 315 |
| upward_order_pressure_ewm24 | 0.75064091 | 323 |
| depth_money_5_roll24_mean | 0.7407398 | 285 |
| spread_roll12_std | 0.71313272 | 291 |
| trade_total_qty_roll24_std | 0.69864931 | 237 |
| add_count_imb | 0.69050218 | 286 |
| depth_5_roll24_mean | 0.68324602 | 298 |
| cs_z_ret_12 | 0.67191573 | 259 |
| ret_1 | 0.67070382 | 279 |
| ret_1_roll12_mean | 0.64323354 | 214 |
| vol_12 | 0.60219733 | 285 |
| cxl_pressure_up_roll24_std | 0.60100643 | 266 |
| depth_5_roll24_std | 0.58910485 | 221 |
| log_trade_turnover_roll24_std | 0.53227317 | 230 |
| spread_roll12_mean | 0.50805469 | 205 |
| cs_rank_ret_24 | 0.50150496 | 141 |
| cxl_pressure_up_roll24_mean | 0.49729894 | 216 |

### lgbm_small
| feature | importance_gain | importance_split |
| --- | --- | --- |
| cs_rank_ret_12 | 1.5845599 | 115 |
| ret_1_roll24_mean | 0.83377849 | 189 |
| cs_z_depth_5 | 0.81030039 | 201 |
| log_trade_turnover_roll24_sum | 0.70640829 | 94 |
| vol_60 | 0.58423623 | 202 |
| ret_1_ewm24 | 0.57206015 | 145 |
| vol_24 | 0.53095789 | 151 |
| ret_1 | 0.52164829 | 161 |
| ret_60 | 0.48781252 | 148 |
| cs_z_ret_12 | 0.44821422 | 121 |
| add_count_imb | 0.44761702 | 138 |
| upward_order_pressure_ewm24 | 0.37331801 | 133 |
| trade_total_qty_roll24_std | 0.37039136 | 89 |
| trade_total_turnover_roll24_std | 0.33754943 | 121 |
| cxl_count_imb | 0.33113439 | 114 |
| spread_roll24_std | 0.33108854 | 104 |
| pressure_per_depth | 0.32225446 | 85 |
| ret_12 | 0.3155306 | 86 |
| add_qty_imb_roll24_std | 0.3104472 | 118 |
| cs_z_ret_24 | 0.29338 | 64 |
| net_liquidity_imb | 0.29334124 | 65 |
| imbalance_5_ewm24 | 0.29160846 | 88 |
| spread_roll24_mean | 0.28506664 | 78 |
| cs_rank_ret_24 | 0.2824459 | 60 |
| log_trade_qty_roll24_sum | 0.27973879 | 36 |
| ret_1_roll12_mean | 0.26435561 | 60 |
| spread_roll12_std | 0.2490804 | 71 |
| ret_3 | 0.24018764 | 78 |
| vol_12 | 0.23945473 | 77 |
| depth_money_5_roll24_mean | 0.23858344 | 72 |

## 结论 (Conclusion)
- current_most_reliable_model（当前最可靠模型）: ensemble_best_valid
- most_effective_feature_group_by_valid（valid 最有效特征组）: all_without_rolling_ewm
- most_effective_feature_group_by_test（test 最有效特征组）: price_vol_book_trade_orderflow
- possible_lgbm_vs_ridge_gap（LGBM 弱于 Ridge 可能原因）: regularized/small LGBM improves over baseline but still trails Ridge and best ensemble
- stage2b_priority（2B 优先方向）: start from all_without_rolling_ewm, then selectively reintroduce useful rolling/ewm or enhance book/trade/order-flow families based on ablation

## 失败 / 警告 (Failures / Warnings)
- none

## 下一步：阶段 2B (Next Step: Stage 2B)
Stage 2B 建议从两个候选特征集开始：
1. all_without_rolling_ewm（valid 最优的紧凑特征集）。
2. price_vol_book_trade_orderflow（test 最优的核心特征集）。

然后：
- 优先收缩 rolling/ewm，而不是盲目扩张；
- 优先增强 order-flow 与 trade 特征；
- LightGBM 维持 small/regularized 路线；
- 使用 valid 选择的 ensemble 权重，但始终报告 local test 指标。