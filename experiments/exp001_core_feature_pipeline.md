# Exp 001 - Core Feature Pipeline

## Config
- mode: quick
- data_dir: G:\claude-code-workspace\MLall\data
- ridge_alpha: 0.5
- ensemble: 0.8 * LGBM + 0.2 * Ridge
- rolling_windows: [6, 12, 24]
- ewm_spans: [12, 24]

## Time Split
- Train: 2023-06-01 ~ 2023-11-15
- Valid: 2023-11-16 ~ 2023-11-30
- Local Test: 2023-12-01 ~ 2023-12-31

## Dates Used
- train_dates: [20230601, 20230602, 20230605] ... total=3
- valid_dates: [20230606, 20230607] ... total=2
- test_dates: [20230608, 20230609] ... total=2

## Feature Count
- train feature columns: 195
- valid feature columns: 195
- test feature columns: 195

## Valid Metrics
| model | Pearson Corr | R2 | MSE |
|---|---:|---:|---:|
| ridge | 0.137815 | -0.002191 | 0.000039 |
| lgbm | 0.103403 | -0.038569 | 0.000040 |
| ensemble | 0.114572 | -0.022908 | 0.000040 |

## Local Test Metrics
| model | Pearson Corr | R2 | MSE |
|---|---:|---:|---:|
| ridge | 0.093348 | -0.004178 | 0.000045 |
| lgbm | 0.060590 | -0.049600 | 0.000048 |
| ensemble | 0.068915 | -0.032318 | 0.000047 |

## Top LightGBM Feature Importance
- vol_60: 579.000000
- spread_roll24_std: 519.000000
- vol_24: 428.000000
- ret_1_ewm24: 355.000000
- spread_roll24_mean: 349.000000
- spread_roll12_std: 332.000000
- vol_12: 294.000000
- trade_total_turnover_roll24_std: 282.000000
- depth_5_roll24_std: 280.000000
- add_qty_imb_roll24_std: 279.000000
- ret_1_roll24_mean: 278.000000
- depth_money_5_roll24_std: 277.000000
- imbalance_5_ewm24: 264.000000
- imbalance_5_roll24_std: 261.000000
- ret_60: 259.000000
- cs_z_depth_5: 259.000000
- cxl_pressure_up_roll24_std: 250.000000
- cxl_pressure_up_roll24_mean: 242.000000
- trade_total_qty_roll24_std: 231.000000
- depth_money_5_roll24_mean: 231.000000
- depth_5_roll24_mean: 230.000000
- trade_total_qty_roll24_mean: 222.000000
- trade_qty_imb_roll24_std: 216.000000
- trade_total_turnover_roll24_mean: 215.000000
- upward_order_pressure_roll24_std: 213.000000
- trade_qty_imb_ewm24: 211.000000
- upward_order_pressure_ewm24: 206.000000
- vol_6: 205.000000
- spread_roll6_std: 189.000000
- spread_roll12_mean: 187.000000

## Skipped Features / Missing Columns
- none

## Notes
- `python meow.py` remains the entry point.
- shift / rolling / ewm use groupby(["symbol", "date"]).
- cross-sectional features use groupby(["date", "interval"]).
- feature columns exclude `symbol`, `date`, `interval`, `fret12`.
- valid and local test are both evaluated with models trained on the train split only.