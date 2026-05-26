# V1 Core Feature Pipeline

## 版本定位

V1 是阶段一的强 baseline 版本。

目标不是做一个极简可运行样例，而是：

- 保持 `python meow.py` 入口兼容
- 用 `src/` 管线完成数据读取、特征生成、训练、评估和实验记录
- 一次性把核心微观结构特征做完整
- 先拿到一个稳定、可复现、便于后续分析和增强的基线

当前阶段结论：

- 工程主线已经跑通
- quick 模式已经稳定
- full-lite 模式已经跑通
- 当前还没有直接完成 full 全量验证

## 当前代码结构

当前阶段一的核心文件如下：

- `meow.py`
  - 项目唯一入口，直接调用 `src.pipeline.main()`
- `src/config.py`
  - 管理 `quick`、`full-lite`、`full` 的时间切分、rolling/ewm 窗口和 LightGBM 参数
- `src/data.py`
  - 读取 `data/` 下每日 `.h5` 文件，并补上 `date`
- `src/features.py`
  - 生成 features-v1
- `src/models.py`
  - Ridge、LightGBM 和 ensemble 逻辑
- `src/evaluator.py`
  - MSE、Pearson Corr、R2 计算
- `src/pipeline.py`
  - 组织 train/valid/test 切分、训练、评估、实验记录输出
- `experiments/exp001_core_feature_pipeline.md`
  - 当前阶段一实验记录

## features-v1 范围

V1 已包含以下核心特征组：

- 价格收益：
  - `ret_1`, `ret_3`, `ret_6`, `ret_12`, `ret_24`, `ret_60`
  - `hl_range`, `oc_return`, `close_to_high`, `close_to_low`
- 波动率：
  - `vol_6`, `vol_12`, `vol_24`, `vol_60`
  - `ret_12_over_vol_12`, `ret_24_over_vol_24`
- 盘口：
  - `spread`, `imbalance_1`, `imbalance_5`, `turnover_imbalance_5`, `depth_5`, `depth_money_5`
- 成交流：
  - `trade_count_imb`, `trade_qty_imb`, `trade_turnover_imb`
  - `trade_total_qty`, `trade_total_turnover`
  - `log_trade_qty`, `log_trade_turnover`
- add/cxl 订单流：
  - `add_count_imb`, `add_qty_imb`, `add_turnover_imb`
  - `cxl_count_imb`, `cxl_qty_imb`, `cxl_turnover_imb`
  - `cxl_pressure_up`
  - `net_buy_liquidity`, `net_sell_liquidity`, `net_liquidity_imb`
  - `upward_order_pressure`
- rolling：
  - 方向/压力类 + 数量/金额/深度类的 `mean/std/sum`
- ewm：
  - `ret_1`, `imbalance_5`, `trade_qty_imb`, `upward_order_pressure`
- 横截面：
  - 按 `["date", "interval"]` 做 rank / zscore
- 少量交叉特征：
  - `ret_12_x_imbalance_5`
  - `ret_6_x_imbalance_5`
  - `ret_12_x_spread`
  - `ret_12_x_depth`
  - `pressure_per_depth`
  - `ret_12_x_trade_qty_imb`
  - `ret_12_x_upward_order_pressure`

当前 `full-lite` 跑出的特征数为：

- `195`

说明：

- 这已经是强 baseline 规模
- 当前 `skipped features = none`

## 已确认的实现规则

这些规则在 V1 中已经落实：

- 过去收益特征继续叫 `ret_*`
- 禁止使用 `fret12` 构造特征
- 所有 `shift`、`rolling`、`ewm` 默认按 `["symbol", "date"]` 分组
- 横截面特征按 `["date", "interval"]` 分组
- 若字段不存在，跳过该特征并记录日志，不中断主流程
- `feature_cols` 排除 `symbol`、`date`、`interval`、`fret12`

## 当前模型设计

阶段一目前包含三个模型：

### Ridge

- 用途：线性 baseline 与 sanity check
- 处理方式：
  - 训练集缺失值填充
  - `StandardScaler`
  - Ridge 回归

### LightGBM

- 用途：阶段一主非线性模型
- 当前采用 CPU 参数
- `quick`、`full-lite`、`full` 已拆分配置

### Ensemble

- 公式：

```python
pred = 0.8 * pred_lgbm + 0.2 * pred_ridge
```

用途：

- 结合 Ridge 的稳定性与 LightGBM 的非线性表达能力

## 当前已跑结果

### quick

quick 的作用主要是：

- 验证入口是否能跑
- 验证数据读取、特征生成、训练、实验记录输出是否正常

quick 已稳定跑通。

### full-lite

当前更有代表性的结果来自 `full-lite`：

- Train: `20230601` ~ `20230630`
- Valid: `20230703` ~ `20230714`
- Local Test: `20230717` ~ `20230731`

运行情况：

- 总耗时：约 `640s`
- 峰值 RSS：约 `2913.5MB`
- 特征数：`195`
- skipped features：`none`

指标结果：

| split | model | Corr | R2 | MSE |
|---|---|---:|---:|---:|
| valid | ridge | 0.065240 | 0.000984 | 0.000036 |
| valid | lgbm | 0.051121 | -0.011743 | 0.000036 |
| valid | ensemble | 0.056510 | -0.005969 | 0.000036 |
| test | ridge | 0.043405 | -0.010183 | 0.000026 |
| test | lgbm | 0.034095 | -0.019564 | 0.000026 |
| test | ensemble | 0.038282 | -0.014029 | 0.000026 |

## 当前结果怎么理解

### 1. 工程上已经成立

这版不是“空壳代码”：

- 入口兼容
- 特征有规模
- 指标能稳定输出
- 实验记录能自动写出

也就是说，第一阶段“能跑、能看、能复现”的目标已经实现。

### 2. 特征是有信号的

当前 `full-lite` 中：

- Ridge valid corr 约 `6.5%`
- Ridge test corr 约 `4.3%`

这说明：

- features-v1 并不是纯噪声
- 在线性模型下已经能挖出一部分可预测信号

从课程预期来看，这已经说明阶段一的特征工程方向是有效的。

### 3. LightGBM 目前还没有超过 Ridge

当前 `full-lite` 里：

- Ridge 比 LightGBM 更稳
- Ensemble 也没有明显超过 Ridge

这通常意味着：

- 当前 LightGBM 参数还不够匹配
- 特征里有一部分噪声、共线性或不稳定交互
- 树模型在当前阶段更容易学到不稳的局部关系

所以当前阶段不应该简单理解成“树模型不行”，而应该理解成：

- 线性信号已经存在
- 第二阶段需要做特征筛选和 LightGBM 调整

### 4. R2 仍然接近 0 或略负

这意味着：

- 当前模型还没有稳定压低误差
- 结果不能只看 Corr

不过在分钟级收益率预测里，这个现象并不罕见。

## 当前限制

当前仍然存在这些现实限制：

### 1. full 全量还没稳定完成

原因主要是：

- 当前机器可用内存偏紧
- 当前 pipeline 虽然是按天读数据、按天生成特征
- 但每个 split 最终仍然会拼成完整特征表再训练

所以：

- `full-lite` 已经证明中等规模可行
- `full` 仍然需要更充足内存或更省内存训练策略

### 2. Ridge 有共线性 warning

当前可以观察到：

- `LinAlgWarning`

这说明：

- 特征共线性较强
- 第二阶段做消融、筛特征、删不稳定变量是必要的

### 3. LightGBM 还没调到最佳

当前只是一个稳定 CPU 版，并不是最终最优参数。

## 第二阶段的直接入口

下一阶段最自然的工作不是继续堆新特征，而是：

1. 做 feature group ablation
2. 做单因子 IC / ICIR
3. 看 LightGBM feature importance
4. 删除明显无效或不稳定特征
5. 再尝试少量增强特征和参数优化

建议优先顺序：

1. 先做 feature group ablation
2. 再做 LightGBM 参数小范围扫描
3. 再决定是否引入第二阶段增强特征

## 当前阶段总结

第一阶段到目前为止可以下这个结论：

- 强 baseline 已经搭起来了
- features-v1 已经有有效信号
- Ridge 当前比 LightGBM 更稳
- 当前最需要的是第二阶段分析与筛选，而不是继续扩特征体量

因此，V1 可以作为进入阶段二的稳定起点。
