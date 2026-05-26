# Exp 001 - Core Feature Pipeline

## Run Summary
- run_mode: full-lite
- total_seconds: 640.0860209999992
- peak_rss_mb: 2913.5
- data_dir: G:\claude-code-workspace\MLall\data

## Config
- ridge_alpha: 0.5
- ensemble: 0.8 * LGBM + 0.2 * Ridge
- rolling_windows: [6, 12, 24]
- ewm_spans: [12, 24]

## LGBM Params
```python
{'objective': 'regression', 'n_estimators': 500, 'learning_rate': 0.05, 'num_leaves': 63, 'max_depth': -1, 'min_child_samples': 120, 'subsample': 0.8, 'subsample_freq': 1, 'colsample_bytree': 0.8, 'reg_alpha': 0.1, 'reg_lambda': 0.2, 'random_state': 42, 'n_jobs': -1, 'verbosity': -1, 'device_type': 'cpu'}
```

## Time Split
- Train: 20230601 ~ 20230630
- Valid: 20230703 ~ 20230714
- Local Test: 20230717 ~ 20230731

## Dates Used
- train_dates: [20230601, 20230602, 20230605, 20230606, 20230607] ... total=20
- valid_dates: [20230703, 20230704, 20230705, 20230706, 20230707] ... total=10
- test_dates: [20230717, 20230718, 20230719, 20230720, 20230721] ... total=11

## Feature Count
- train feature columns: 195
- valid feature columns: 195
- test feature columns: 195

## Split Runtime / Memory
- train_feature_seconds: 219.81889850000152
- valid_feature_seconds: 116.57305400000041
- test_feature_seconds: 125.39358870000069
- train_rss_mb_after_features: 1113.8359375
- valid_rss_mb_after_features: 2260.71875
- test_rss_mb_after_features: 2913.5

## Valid Metrics
| model | Pearson Corr | R2 | MSE |
|---|---:|---:|---:|
| ridge | 0.065240 | 0.000984 | 0.000036 |
| lgbm | 0.051121 | -0.011743 | 0.000036 |
| ensemble | 0.056510 | -0.005969 | 0.000036 |

## Local Test Metrics
| model | Pearson Corr | R2 | MSE |
|---|---:|---:|---:|
| ridge | 0.043405 | -0.010183 | 0.000026 |
| lgbm | 0.034095 | -0.019564 | 0.000026 |
| ensemble | 0.038282 | -0.014029 | 0.000026 |

## Top LightGBM Feature Importance
- vol_60: 787.000000
- spread_roll24_std: 585.000000
- ret_1_ewm24: 549.000000
- vol_24: 502.000000
- spread_roll24_mean: 473.000000
- cs_z_depth_5: 459.000000
- ret_1_roll24_mean: 448.000000
- imbalance_5_ewm24: 436.000000
- cxl_pressure_up_roll24_std: 434.000000
- add_qty_imb_roll24_std: 419.000000
- depth_money_5_roll24_std: 393.000000
- trade_total_turnover_roll24_std: 387.000000
- spread_roll12_std: 382.000000
- depth_5_roll24_std: 375.000000
- trade_total_qty_roll24_std: 366.000000
- cxl_pressure_up_roll24_mean: 365.000000
- upward_order_pressure_ewm24: 352.000000
- depth_5_roll24_mean: 346.000000
- vol_12: 330.000000
- depth_money_5_roll12_std: 328.000000
- depth_money_5_roll24_mean: 314.000000
- spread_roll12_mean: 308.000000
- trade_qty_imb_roll24_std: 302.000000
- imbalance_5_roll24_std: 285.000000
- ret_60: 284.000000
- trade_qty_imb_ewm24: 279.000000
- cxl_pressure_up_roll12_std: 274.000000
- depth_5_roll12_std: 273.000000
- ret_1_roll12_mean: 252.000000
- vol_6: 247.000000

## Skipped Features / Missing Columns
- none

## Notes
- `python meow.py` remains the entry point.
- shift / rolling / ewm use groupby(["symbol", "date"]).
- cross-sectional features use groupby(["date", "interval"]).
- feature columns exclude `symbol`, `date`, `interval`, `fret12`.
- valid and local test are both evaluated with models trained on the train split only.
