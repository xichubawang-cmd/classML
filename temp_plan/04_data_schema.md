# 数据说明（面向人类与自动化解析）

本文档描述 `G:/claude-code-workspace/MLall/data` 下每日 HDF5 文件的数据结构与字段含义，目的是让组员与自动化工具都能快速理解原始数据。示例基于 `20230601.h5`。

## 文件组织
- 每个交易日一个 `.h5` 文件（例如 `20230601.h5`）。
- 文件中只有一个 HDF key：`/h5`，载入后为一个 pandas DataFrame。
- 每行记录表示某只股票在某分钟时间点的市场快照。

## 主索引与基本字段
- `symbol` (int64)：股票代码（数字化）。
- `interval` (int64)：日内时间戳（例如 93000000 表示 09:30:00），分辨率为分钟级或更细。

这两个字段共同标识一条记录（与 `date` 合用时可表示唯一的时间点）。

## 标签（目标）
- `fret12` (float64)：前瞻 12 分钟收益率（Forward return in 12mins），这是我们要预测的目标变量 y。
  - 计算方式：fret12 = (midpx.shift(-12) - midpx) / midpx（在数据生成阶段已完成）。

## 价格类字段（float64）
- `midpx`：中间价，通常等于 (bid0 + ask0) / 2。
- `lastpx`：该 interval 内最后成交价（可能为 NaN）。
- `open`：该 interval 内第一个成交价（可能为 NaN）。
- `high` / `low`：该 interval 内最高/最低成交价（可能为 NaN）。

示例：
- 记录：`midpx=35.145, lastpx=35.15, open=35.00, high=35.18, low=34.90`。

## 盘口价位（价格）
- `bid0`, `ask0`：买一 / 卖一 价格（最优价）。
- `bid4`, `ask4`：买五 / 卖五 价格（第5档价格）。
- `bid9`, `ask9`、`bid19`, `ask19`：更深档位价格（视数据提供深度）。

用途示例：`spread = (ask0 - bid0) / midpx` 表示相对价差。

## 盘口数量 / 深度（数量、金额）
- `bsize0`, `asize0`：买一 / 卖一 挂单量（手或股数，具体单位见数据说明）。
- `bsize0_4`, `asize0_4`：买一到买五的总挂单量（5 档总量）。
- `bsize5_9`, `asize5_9`、`bsize10_19`, `asize10_19`：更深档位总量。
- `btr0_4`, `atr0_4`：买/卖侧每档（数量 x 价格）的和，即买/卖侧的总金额（用于衡量实际挂单价值）。

示例特征：盘口不均衡 ob_imb0 = (asize0 - bsize0) / (asize0 + bsize0)

## 成交相关（主买 / 主卖）
- `nTradeBuy`, `nTradeSell`：当前 interval 的主买/主卖成交事件计数。
- `tradeBuyQty`, `tradeSellQty`：主买/主卖成交量（数量）。
- `tradeBuyTurnover`, `tradeSellTurnover`：主买/主卖成交额（金额）。
- `tradeBuyHigh` / `tradeBuyLow`, `tradeSellHigh` / `tradeSellLow`：该类成交的最高/最低成交价（若无成交可能为 NaN）。
- `buyVwad` / `sellVwad`：成交的一些 VWAP/延迟/加权时间特征（视数据定义）。

示例特征：trade_imb = (tradeBuyQty - tradeSellQty) / (tradeBuyQty + tradeSellQty)

## 新单 / 撤单（Order flow）
- `nAddBuy`, `addBuyQty`, `addBuyTurnover`, `addBuyHigh`, `addBuyLow`：新增买单相关统计。
- `nAddSell`, `addSellQty`, `addSellTurnover`, `addSellHigh`, `addSellLow`：新增卖单相关统计。
- `nCxlBuy`, `cxlBuyQty`, `cxlBuyTurnover`, ...：撤单相关。

这些字段可用于构造短期（秒级/分钟级）流动性与意愿性因子。

## 常见数据问题与处理建议
- 部分字段存在小比例 NaN（例如 `lastpx`, `open`, `high`, `low` 约 0.6% 缺失；撤单的 price 字段缺失率稍高）。
  - 建议：先用 `NaN` 标记，建模前用训练集统计或 0/中性值填充，或在树模型中保留缺失值。
- 分母为 0 的比值需保护（加 eps 或先标记 NaN）。
- 读取时避免一次性 concat 全量数据（内存），建议按日/按时间窗口逐日处理。

## 示例行（截取自 `20230601.h5`）
- `symbol=90000063, interval=93000000, fret12=0.010716, midpx=34.995, bid0=34.99, ask0=35.00, bsize0=300.0, asize0=9600.0, tradeBuyQty=0.0, tradeSellQty=0.0, ...`

## 如何在代码中安全提取特征（示例伪代码）
1. 读取单日文件：`df = pd.read_hdf('20230601.h5')`
2. 对 `symbol` 分组并按 `interval` 排序：
   - `df = df.sort_values(['symbol','interval'])`
3. 计算滞后/滚动特征：
   - `df['midpx_shift12'] = df.groupby('symbol')['midpx'].shift(12)`
   - `df['bret12'] = (df['midpx'] - df['midpx_shift12'])/df['midpx_shift12']`
4. 计算比值类特征时保护分母：
   - `df['ob_imb0'] = (df['asize0'] - df['bsize0'])/(df['asize0'] + df['bsize0'] + 1e-9)`
5. 横截面化（同一 interval 的标准化）：
   - `cs_mean = df.groupby('interval')['bret12'].transform('mean')`
   - `df['lagret12'] = df['bret12'] - cs_mean`

## 结论与下一步
- 数据字段丰富，能支持 30-60 个高质量微观结构特征（盘口、成交、流动性等）。
- 推荐先在小范围（几天）上实现 features-v1，检验内存与逻辑，再扩大到周/月级。

---
文档末尾如需机器可解析的 JSON/YAML 列表，我也可以导出一份字段元数据文件（例如 `temp_plan/data_schema.json`），便于自动化工具使用。