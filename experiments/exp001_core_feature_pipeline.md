# Exp 001 - Core Feature Pipeline

## Run Summary
- run_mode: quick
- total_seconds: 94.11548560019583
- peak_rss_mb: None
- data_dir: C:\Users\34566\Desktop\MachineLearningWork\大作业\data\archive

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
- train_feature_seconds: 36.33412630017847
- valid_feature_seconds: 24.160111100412905
- test_feature_seconds: 23.774117100052536
- train_rss_mb_after_features: None
- valid_rss_mb_after_features: None
- test_rss_mb_after_features: None

## Valid Metrics
| model | Pearson Corr | R2 | MSE |
|---|---:|---:|---:|
| ridge | 0.135715 | -0.002518 | 0.000039 |
| lgbm | 0.103528 | -0.033890 | 0.000040 |
| ensemble | 0.114057 | -0.020384 | 0.000040 |

## Local Test Metrics
| model | Pearson Corr | R2 | MSE |
|---|---:|---:|---:|
| ridge | 0.093779 | -0.003406 | 0.000045 |
| lgbm | 0.066721 | -0.040265 | 0.000047 |
| ensemble | 0.074431 | -0.025788 | 0.000046 |

## Top LightGBM Feature Importance
- vol_60: 195.000000
- spread_roll24_std: 191.000000
- ret_1_ewm24: 144.000000
- vol_24: 137.000000
- ret_1_roll24_mean: 116.000000
- spread_roll12_std: 116.000000
- cs_z_depth_5: 115.000000
- depth_5_roll24_std: 111.000000
- imbalance_5_ewm24: 110.000000
- spread_roll24_mean: 105.000000
- depth_money_5_roll24_std: 102.000000
- ret_60: 101.000000
- add_qty_imb_roll24_std: 98.000000
- vol_12: 97.000000
- imbalance_5_roll24_std: 88.000000
- cxl_pressure_up_roll24_mean: 85.000000
- cxl_pressure_up_roll24_std: 83.000000
- depth_5_roll24_mean: 80.000000
- depth_money_5_roll12_std: 79.000000
- trade_total_qty_roll24_std: 75.000000
- trade_total_turnover_roll24_mean: 74.000000
- trade_qty_imb_roll24_std: 73.000000
- depth_money_5_roll24_mean: 72.000000
- trade_total_turnover_roll24_std: 71.000000
- depth_5_roll24_sum: 71.000000
- depth_5_roll12_std: 70.000000
- cxl_pressure_up_roll12_std: 66.000000
- ret_1: 65.000000
- depth_5_roll12_mean: 65.000000
- spread_roll6_std: 63.000000

## Skipped Features / Missing Columns
- none

## Notes
- `python meow.py` remains the entry point.
- shift / rolling / ewm use groupby(["symbol", "date"]).
- cross-sectional features use groupby(["date", "interval"]).
- feature columns exclude `symbol`, `date`, `interval`, `fret12`.
- valid and local test are both evaluated with models trained on the train split only.