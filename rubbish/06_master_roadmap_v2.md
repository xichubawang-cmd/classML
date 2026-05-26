# classML 项目总路线 V2（定版）

## 总体结论
本项目采用三阶段路线：
- 阶段一：Core Feature Pipeline（强 baseline 一步到位）
- 阶段二：Feature Validation & Enhancement（验证、筛选、增强）
- 阶段三：Innovation & Model Ensemble（创新与融合）

不再采用“先弱 baseline、再大改”的节奏。阶段一直接纳入核心微观结构体系，并产出可对比结果。

## 阶段一：Core Feature Pipeline

### 目标
- 保持入口兼容：`python meow.py`。
- 工程可运行：支持 quick/full 模式、时间切分、自动实验记录。
- 产出模型结果：Ridge、LightGBM、简单融合（0.8 LGBM + 0.2 Ridge）。
- 完成 features-v1（核心特征一次性到位）。

### 阶段一特征定版

#### A. 价格收益
- ret_1
- ret_3
- ret_6
- ret_12
- ret_24
- ret_60
- hl_range
- oc_return
- close_to_high
- close_to_low

#### B. 波动率
- vol_6
- vol_12
- vol_24
- vol_60
- ret_12_over_vol_12
- ret_24_over_vol_24

#### C. 盘口
- spread
- imbalance_1
- imbalance_5
- turnover_imbalance_5
- depth_5
- depth_money_5

#### D. 成交流
- trade_count_imb
- trade_qty_imb
- trade_turnover_imb
- trade_total_qty
- trade_total_turnover
- log_trade_qty
- log_trade_turnover

#### E. add/cxl 订单流
- add_count_imb
- add_qty_imb
- add_turnover_imb
- cxl_count_imb
- cxl_qty_imb
- cxl_turnover_imb
- cxl_pressure_up
- net_buy_liquidity
- net_sell_liquidity
- net_liquidity_imb
- upward_order_pressure

核心因子：upward_order_pressure

公式：
upward_order_pressure = (
    addBuyQty + cxlSellQty - addSellQty - cxlBuyQty
) / (
    addBuyQty + cxlSellQty + addSellQty + cxlBuyQty + 1e-9
)

解释：
- addBuyQty（新增买盘）利多。
- cxlSellQty（卖单撤单）利多。
- addSellQty（新增卖盘）利空。
- cxlBuyQty（买单撤单）利空。

#### F. rolling
对以下变量做 rolling 特征：
- ret_1
- spread
- imbalance_5
- turnover_imbalance_5
- trade_qty_imb
- trade_turnover_imb
- add_qty_imb
- cxl_pressure_up
- upward_order_pressure
- depth_5

窗口：3, 6, 12, 24, 60
统计：mean, std
额外 sum：trade_qty_imb, trade_turnover_imb, add_qty_imb, upward_order_pressure

#### G. 少量 ewm
变量：ret_1, imbalance_5, trade_qty_imb, upward_order_pressure
span：6, 12, 24
统计：ewm mean

#### H. 横截面
按 [date, interval] 对以下变量做 rank 和 zscore：
- ret_12
- ret_24
- imbalance_5
- spread
- turnover_imbalance_5
- depth_5
- trade_qty_imb
- trade_turnover_imb
- add_qty_imb
- upward_order_pressure

#### I. 交叉特征
- ret_12_x_imbalance_5
- ret_6_x_imbalance_5
- ret_12_x_spread
- ret_12_x_depth
- pressure_per_depth
- ret_12_x_trade_qty_imb
- ret_12_x_upward_order_pressure

### 阶段一实现要求
- 禁止使用 fret12 构造任意特征。
- 所有 shift/rolling/ewm 必须 groupby(symbol)。
- 横截面特征必须按 [date, interval] 计算。
- 所有比值分母统一加 1e-9。
- 字段不存在时跳过该特征，不报错中断。
- feature_cols 必须排除 symbol/date/interval/fret12 与非特征列。
- 自动输出 MSE、Pearson Corr、R2。
- 自动写入实验记录。

## 阶段二：Feature Validation & Enhancement

### 目标
从“特征已实现”升级为“知道哪些特征有效、稳定、值得保留”。

### 工作项
- 做 feature group ablation：
  - price only
  - price + book
  - price + book + trade
  - price + book + trade + order flow
  - all + rolling/ewm
  - all + cross-section
  - all + cross features
  - ensemble
- 做单因子 IC / ICIR。
- 做 LightGBM feature importance。
- 删除无效或不稳定特征。
- 在此阶段追加增强特征：
  - imbalance_10, imbalance_20
  - book_width_5, book_width_10, book_width_20
  - bid_slope_5, ask_slope_5
  - buy_vwap, sell_vwap
  - buy_price_pressure, sell_price_pressure

## 阶段三：Innovation & Model Ensemble

### 目标
冲创新分与最终提分。

### 工作项
- LLM-assisted factor mining
- 多 seed LightGBM ensemble
- MLP 小模型
- LSTM 小实验

## 不纳入阶段一的特征（边界说明）
以下先放阶段二，避免阶段一复杂度过高：
- imbalance_10, imbalance_20
- book_width_5, book_width_10, book_width_20
- bid_slope_5, ask_slope_5
- buy_vwap, sell_vwap
- buy_price_pressure, sell_price_pressure
- trade_buy_range, trade_sell_range
- 更复杂成交价格分布特征

原因：字段完整性要求更高、缺失处理更复杂、边际收益需验证。

## 协作与提交约束
- 不在 main 分支直接改代码。
- 只 add 当前任务相关文件，不使用无差别 add。
- 禁止提交数据与模型缓存（data、h5、csv、pkl、pt 等）。
- 先 push 功能分支，再通过 PR 合并到 main。
