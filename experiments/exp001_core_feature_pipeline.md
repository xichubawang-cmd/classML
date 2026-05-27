# Exp 001 - Core Feature Pipeline

## Run Summary
- run_mode: quick
- total_seconds: 115.76841339998646
- peak_rss_mb: 858.60546875
- data_dir: G:\claude-code-workspace\MLall\data

## Config
- ridge_alpha: 0.5
- ensemble: 0.8 * LGBM + 0.2 * Ridge
- rolling_windows: [6, 12, 24]
- ewm_spans: [12, 24]

## LGBM Params
```python
{'objective': 'regression', 'n_estimators': 250, 'learning_rate': 0.08, 'num_leaves': 31, 'max_depth': -1, 'min_child_samples': 80, 'subsample': 0.8, 'subsample_freq': 1, 'colsample_bytree': 0.8, 'reg_alpha': 0.05, 'reg_lambda': 0.05, 'random_state': 42, 'n_jobs': -1, 'verbosity': -1, 'device_type': 'cpu'}
```

## Time Split
- Train: 20230601 ~ 20230605
- Valid: 20230606 ~ 20230607
- Local Test: 20230608 ~ 20230609

## Dates Used
- train_dates: [20230601, 20230602, 20230605] ... total=3
- valid_dates: [20230606, 20230607] ... total=2
- test_dates: [20230608, 20230609] ... total=2

## Feature Count
- train feature columns: 195
- valid feature columns: 195
- test feature columns: 195

## Split Runtime / Memory
- train_feature_seconds: 33.64235080000071
- valid_feature_seconds: 31.566409500010195
- test_feature_seconds: 27.54740579999634
- train_rss_mb_after_features: 236.0625
- valid_rss_mb_after_features: 494.5546875
- test_rss_mb_after_features: 446.78515625

## Valid Metrics
| model | Pearson Corr | R2 | MSE |
|---|---:|---:|---:|
| ridge | 0.137815 | -0.002191 | 0.000039 |
| lgbm | 0.108576 | -0.030862 | 0.000040 |
| ensemble | 0.119093 | -0.017587 | 0.000040 |

## Local Test Metrics
| model | Pearson Corr | R2 | MSE |
|---|---:|---:|---:|
| ridge | 0.093348 | -0.004178 | 0.000045 |
| lgbm | 0.066187 | -0.039249 | 0.000047 |
| ensemble | 0.074025 | -0.025246 | 0.000046 |

## Top LightGBM Feature Importance
- spread_roll24_std: 189.000000
- vol_60: 179.000000
- ret_1_ewm24: 144.000000
- vol_24: 134.000000
- spread_roll12_std: 122.000000
- ret_1_roll24_mean: 107.000000
- cs_z_depth_5: 104.000000
- spread_roll24_mean: 102.000000
- ret_60: 99.000000
- imbalance_5_roll24_std: 94.000000
- depth_5_roll24_std: 93.000000
- imbalance_5_ewm24: 92.000000
- vol_12: 88.000000
- trade_total_turnover_roll24_mean: 86.000000
- depth_money_5_roll24_std: 85.000000
- depth_money_5_roll24_mean: 84.000000
- trade_total_turnover_roll24_std: 83.000000
- add_qty_imb_roll24_std: 82.000000
- depth_5_roll24_mean: 82.000000
- spread_roll12_mean: 80.000000
- cxl_pressure_up_roll24_mean: 79.000000
- upward_order_pressure_ewm24: 77.000000
- trade_total_turnover_roll24_sum: 76.000000
- cxl_pressure_up_roll24_std: 75.000000
- trade_total_qty_roll24_mean: 74.000000
- log_trade_turnover_roll24_mean: 74.000000
- depth_5_roll24_sum: 73.000000
- trade_qty_imb_ewm24: 72.000000
- cxl_pressure_up_roll12_std: 66.000000
- depth_5_roll12_mean: 66.000000

## Skipped Features / Missing Columns
- none

## Notes
- `python meow.py` remains the entry point.
- shift / rolling / ewm use groupby(["symbol", "date"]).
- cross-sectional features use groupby(["date", "interval"]).
- feature columns exclude `symbol`, `date`, `interval`, `fret12`.
- valid and local test are both evaluated with models trained on the train split only.