# Features-v1 与数据清洗方案（可落地版本）

## A. 数据处理主线
1. 按 `symbol/date/interval` 排序。
2. 保证主键唯一；重复记录保留最后值或按规则聚合。
3. 价格列非法值过滤（<=0）；数量列负值置 NaN。
4. 比值分母为 0 的项先置 NaN，再统一填补。
5. `inf/-inf -> NaN`，并在建模前统一处理。
6. 连续特征做截尾（winsorize），降低极端值影响。

## B. 建议特征分组（首版 42 个左右）

### 1) 价格动量/反转（6-8 个）
- `ret_1`, `ret_3`, `ret_6`, `ret_12`, `ret_24`
- `reversal_12_3 = ret_3 - ret_12`
- `ret_accel = (ret_1 - ret_3)`

### 2) 波动率与区间形态（6-8 个）
- `rv_6`, `rv_12`, `rv_24`（滚动收益波动）
- `hl_range = (high - low) / midpx`
- `oc_move = (lastpx - open) / open`
- `range_ema`

### 3) 盘口不平衡与深度（8-10 个）
- `ob_imb0`, `ob_imb4`, `ob_imb9`（保留 baseline）
- `ob_slope = ob_imb0 - ob_imb9`
- `depth_total_0_4 = bsize0_4 + asize0_4`
- `depth_ratio_0_4 = bsize0_4 / (asize0_4 + eps)`
- `depth_delta_1 = depth_total_0_4 - depth_total_0_4_lag1`

### 4) 主买主卖压力（6-8 个）
- `trade_imb_qty = (tradeBuyQty-tradeSellQty)/(tradeBuyQty+tradeSellQty+eps)`
- `trade_imb_turnover`（若有 turnover 列）
- `trade_buy_ratio_count`（若有 nTradeBuy/nTradeSell）
- `trade_imb_ema_3/6/12`

### 5) 流动性与价差（6-8 个）
- `spread = (ask0 - bid0) / midpx`
- `spread_ema`
- `illiquidity_proxy = abs(ret_1) / (turnover + eps)`
- `impact_proxy = ret_1 / (trade_qty + eps)`

### 6) 横截面特征（6-10 个）
- 对核心特征做同一 `date+interval` 的 `rank` / `zscore` / `demean`
- 仅对最有效 8-12 个基础特征做横截面扩展，避免维度爆炸

## C. 特征实现注意
- 所有 rolling/lag 只能用历史，严禁泄漏未来。
- 横截面标准化使用当下时点全股票信息（这是横截面建模常规做法）。
- 训练/验证切分必须按日期，不随机打散。

## D. 建模顺序
1. Ridge + features-v1（先看方向是否提升）。
2. LightGBM（主力非线性模型）。
3. XGBoost/MLP（补充对照）。

## E. 内存策略
- 不做全时间一次性 concat。
- 按日/按周分批读取，分批生成特征。
- 小范围先验收，再扩展窗口。
