# 当前勘察记录与方案分叉

更新时间：2026-05-26

## 已确认的工程事实

- 主开发目录：`G:/claude-code-workspace/MLall/classML`
- 老师入口文件：`meow.py`
- 当前入口运行方式：在 `classML` 下执行 `python meow.py`
- 当前 baseline 模块：
  - `dl.py`：按日期读取 HDF5，并追加 `date`
  - `feat.py`：生成 6 个简单特征
  - `mdl.py`：Ridge 回归
  - `eval.py`：输出 Pearson correlation、R2、MSE
- `data/` 目录位于工程外层：`G:/claude-code-workspace/MLall/data`
- `classML/.gitignore` 已忽略 `data/`、`cache/`、`outputs/`、`models/`、常见模型和数组文件。
- `temp_plan/` 目前未被 git 跟踪，是临时方案记录区。

## HDF5 数据事实

示例文件：`20230601.h5`

- HDF key：`/h5`
- shape：`69347 x 62`
- 单日股票数：`309`
- 单日 interval 数：`226`
- interval 范围：`93000000` 到 `144500000`
- 多数股票一天有完整 `226` 行，少数股票行数不足。
- `fret12` 单日分布长尾明显：
  - mean：约 `0.000640`
  - std：约 `0.007240`
  - min/max：约 `-0.058534 / 0.090754`
  - 0.5% / 99.5%：约 `-0.020572 / 0.034721`

## 为什么 H5 打开是乱码

`.h5` 是 HDF5 二进制容器，不是文本文件。用记事本或普通编辑器打开会显示乱码是正常现象。正确读取方式是：

```python
import pandas as pd

df = pd.read_hdf("G:/claude-code-workspace/MLall/data/20230601.h5", key="h5")
```

也可以先查看 key：

```python
store = pd.HDFStore(path, mode="r")
print(store.keys())
store.close()
```

## 已确认字段

数据字段比课程摘要更丰富，除基础价格、盘口、主买主卖外，还包含：

- 深度盘口：`bid9/ask9`, `bid19/ask19`, `bsize5_9/asize5_9`, `bsize10_19/asize10_19`
- 主买主卖：`nTradeBuy/Sell`, `tradeBuy/SellQty`, `tradeBuy/SellTurnover`
- 新增委托：`nAddBuy/Sell`, `addBuy/SellQty`, `addBuy/SellTurnover`
- 撤单：`nCxlBuy/Sell`, `cxlBuy/SellQty`, `cxlBuy/SellTurnover`

这说明第一阶段可以做盘口、成交流、滚动、横截面特征；第二阶段可以把 add/cxl order flow 作为创新点。

## 当前 baseline 运行结果

运行命令：

```bash
python meow.py
```

当前 `meow.py` 使用：

- train：`20230601` 到 `20230605`
- eval：`20230606` 到 `20230607`

输出：

- Pearson correlation：`0.0005`
- R2：`-0.00569`
- MSE：日志格式保留两位小数，显示为 `0.00`，需要后续改成科学计数法或更多小数。

说明：现有 baseline 在这个极小验证段几乎没有有效信号，后续特征工程提升空间很大。

## 当前 baseline 的关键风险

`feat.py` 中有两个需要优先修复的时间序列问题：

1. `trade_imbema5 = df["trade_imb"].ewm(...)` 没有按 `symbol` 分组，可能把不同股票的序列串起来。
2. `bret12 = (midpx - midpx.shift(12)) / midpx.shift(12)` 没有按 `symbol` 分组，也可能跨股票错位。

这不一定是“未来泄露”，但属于序列构造错误，会污染特征。新版特征工程必须统一按 `symbol/date/interval` 排序，并在 `groupby("symbol")` 内做 shift、rolling、ewm。

## 依赖情况

- `pandas` / `tables` 可用，能读取 HDF5。
- `scikit-learn` 可用。
- `lightgbm` 当前不可用。

LightGBM 主模型有两个选择：

1. 安装 `lightgbm`，按课程建议实现主模型。
2. 在未安装时优雅降级到 sklearn 的 `HistGradientBoostingRegressor` 或只运行 Ridge，保证 `python meow.py` 不崩。

建议最终代码支持：如果 lightgbm 未安装，打印提示并跑 Ridge；如果已安装，自动跑 LGBM + ensemble。

## 第一阶段推荐落地方案

保持老师入口风格，不做复杂 CLI：

```text
classML/
  meow.py
  config.py
  src/
    data_loader.py
    features_basic.py
    features_micro.py
    features_rolling.py
    features_cross.py
    models.py
    validation.py
    utils.py
    features_llm_generated.py
  experiments/
    exp001_ridge_basic.md
    exp002_lgb_micro.md
```

执行策略：

1. 先保留 `meow.py` 入口，内部调用新 pipeline。
2. 数据按日期读取，先 concat 训练/验证所需区间；如内存吃紧，再改成按月或按日缓存特征。
3. 特征全部通过“存在列才计算”的 helper 防御，避免老师评测数据字段轻微变化导致崩溃。
4. 验证先用日期切分：
   - train：`20230601` 到 `20231115`
   - valid：`20231116` 到 `20231130`
   - local test：`20231201` 到 `20231229`
5. 第一版模型：
   - Ridge + StandardScaler
   - LightGBM 可用则运行 LGBMRegressor
   - 可选 ensemble：`0.8 * lgb + 0.2 * ridge`
6. 实验记录自动写入 `experiments/`。

## 方案分叉与后续创新点

### Fork A：稳健地基

- 修复 groupby shift/rolling。
- 实现价格、波动率、盘口、成交流、横截面 rank/zscore。
- Ridge + LGBM。
- 目标：稳定超过老师 6 特征 baseline。

### Fork B：order flow 创新

- 使用 add/cxl 字段构造新增委托压力、撤单压力。
- 示例：
  - `add_qty_imb = (addBuyQty - addSellQty) / (addBuyQty + addSellQty + eps)`
  - `cxl_qty_imb = (cxlSellQty - cxlBuyQty) / (cxlSellQty + cxlBuyQty + eps)`
  - `net_order_pressure = add_qty_imb + cxl_qty_imb`
- 报告逻辑：挂单新增与撤单比静态盘口更接近“意图变化”。

### Fork C：LLM-assisted factor mining

- 预留 `src/features_llm_generated.py`
- 让 LLM 生成候选公式，程序做列存在检查、禁止使用 `fret12`、只允许当前和历史特征。
- 自动评估单因子 IC / valid corr，筛选进入模型。
- 报告中作为“大模型创新性调用”。

### Fork D：验证体系增强

- 实现 expanding window：
  - 6-8 月训练，9 月验证
  - 6-9 月训练，10 月验证
  - 6-10 月训练，11 月验证
  - 6-11 月训练，12 月验证
- 输出每折 MSE、Corr、R2，避免只看单一切分。

## 暂时不建议第一阶段做的事

- 不上深度学习，先把特征和验证做扎实。
- 不做随机切分。
- 不把全量中间特征写成大文件提交。
- 不为了“模块化”大拆老师入口，避免 `python meow.py` 兼容性风险。
