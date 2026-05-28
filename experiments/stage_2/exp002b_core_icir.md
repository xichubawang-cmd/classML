# Exp 002B - 核心特征 IC/ICIR 检查

## 任务目的
在进入 Stage 2B 前做轻量 IC/ICIR 检查，验证核心方向是否稳定。本任务复用 Stage 2A 缓存，不训练模型，不新增特征。

## 数据来源
- cache_dir: G:\claude-code-workspace\MLall\classML\cache\stage2a\full-lite
- cache files: valid.pkl, test.pkl, feature_cols.json

## 计算范围
- order_flow
- trade
- rolling_ewm_repr

## 结果摘要
### valid
- order_flow top features:
- add_count_imb: mean_ic=0.020960, icir=1.887, num_days=10
- upward_order_pressure: mean_ic=0.018468, icir=3.760, num_days=10
- pressure_per_depth: mean_ic=0.018114, icir=3.585, num_days=10
- net_liquidity_imb: mean_ic=0.016993, icir=3.651, num_days=10
- cxl_qty_imb: mean_ic=0.014346, icir=1.265, num_days=10
- trade top features:
- log_trade_qty: mean_ic=0.014850, icir=0.437, num_days=10
- log_trade_turnover: mean_ic=0.011429, icir=0.359, num_days=10
- trade_total_qty: mean_ic=0.009579, icir=0.270, num_days=10
- trade_turnover_imb: mean_ic=0.009486, icir=0.986, num_days=10
- trade_qty_imb: mean_ic=0.009485, icir=0.986, num_days=10
- rolling_ewm_repr top features:
- spread_roll24_std: mean_ic=0.015547, icir=0.313, num_days=10
- vol_60: mean_ic=0.012820, icir=0.182, num_days=10
- spread_roll24_mean: mean_ic=0.011254, icir=0.326, num_days=10
- ret_1_roll24_mean: mean_ic=-0.010819, icir=-0.175, num_days=10
- vol_24: mean_ic=0.005112, icir=0.059, num_days=10
### test
- order_flow top features:
- add_count_imb: mean_ic=0.032380, icir=3.313, num_days=11
- pressure_per_depth: mean_ic=0.022552, icir=3.832, num_days=11
- upward_order_pressure: mean_ic=0.022437, icir=3.786, num_days=11
- net_liquidity_imb: mean_ic=0.020812, icir=4.618, num_days=11
- add_turnover_imb: mean_ic=0.014171, icir=1.791, num_days=11
- trade top features:
- log_trade_qty: mean_ic=0.022671, icir=0.710, num_days=11
- trade_total_qty: mean_ic=0.021117, icir=0.590, num_days=11
- log_trade_turnover: mean_ic=0.016784, icir=0.535, num_days=11
- trade_total_turnover: mean_ic=0.012962, icir=0.321, num_days=11
- trade_turnover_imb: mean_ic=0.008060, icir=1.012, num_days=11
- rolling_ewm_repr top features:
- ret_1_roll24_mean: mean_ic=-0.019452, icir=-0.412, num_days=11
- vol_60: mean_ic=0.013568, icir=0.273, num_days=11
- imbalance_5_ewm24: mean_ic=0.012268, icir=0.528, num_days=11
- spread_roll24_mean: mean_ic=0.010645, icir=0.331, num_days=11
- vol_24: mean_ic=0.010284, icir=0.181, num_days=11
### valid_test
- order_flow top features:
- add_count_imb: mean_ic=0.026942, icir=2.267, num_days=21
- upward_order_pressure: mean_ic=0.020547, icir=3.533, num_days=21
- pressure_per_depth: mean_ic=0.020438, icir=3.444, num_days=21
- net_liquidity_imb: mean_ic=0.018993, icir=3.830, num_days=21
- cxl_qty_imb: mean_ic=0.013976, icir=1.440, num_days=21
- trade top features:
- log_trade_qty: mean_ic=0.018947, icir=0.571, num_days=21
- trade_total_qty: mean_ic=0.015623, icir=0.432, num_days=21
- log_trade_turnover: mean_ic=0.014234, icir=0.449, num_days=21
- trade_turnover_imb: mean_ic=0.008739, icir=0.991, num_days=21
- trade_qty_imb: mean_ic=0.008737, icir=0.990, num_days=21
- rolling_ewm_repr top features:
- ret_1_roll24_mean: mean_ic=-0.015341, icir=-0.280, num_days=21
- vol_60: mean_ic=0.013212, icir=0.218, num_days=21
- spread_roll24_mean: mean_ic=0.010935, icir=0.328, num_days=21
- vol_24: mean_ic=0.007821, icir=0.108, num_days=21
- imbalance_5_ewm24: mean_ic=0.007409, icir=0.330, num_days=21

## 缺失特征
- none

## 结论与启发
- order_flow 特征在 valid/test 上均显示出相对稳定的正 IC（如 add_count_imb、upward_order_pressure、pressure_per_depth、net_liquidity_imb）。
- trade 特征整体有信号，但 IC 稳定性弱于 order_flow，建议作为辅助组保留并择优扩展。
- rolling/ewm representative 中出现负 IC 或波动较大项（如 ret_1_roll24_mean），提示滚动类应优先收缩与筛选。
- valid 与 test 的排序整体一致，但部分 rolling/ewm 项在 test 上更弱，应避免盲目扩张。

## 对 Stage 2B 的建议
- 优先从 order_flow 与 trade 方向做增强；
- rolling/ewm 先做收缩与筛选，再考虑扩展；
- 若引入新特征，优先以 IC/ICIR 做快速筛查。

## 运行说明
本任务依赖 Stage 2A 缓存，如缓存缺失请先运行：
MEOW_STAGE=stage2a, MEOW_MODE=full-lite