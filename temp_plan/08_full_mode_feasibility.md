# Full 模式可行性检查

更新时间：2026-05-26

## 当前结论

当前不建议在本机此刻直接运行 full 模式。

原因不是 pipeline 逻辑已经确认失败，而是运行环境内存压力明显偏高：

- 总内存：约 `15.64GB`
- 当前可用内存：约 `2.82GB`
- quick 模式在 features-v1 恢复完整后，峰值 RSS 已约 `913MB`
- quick 只包含 3 天训练、2 天验证、2 天测试
- full 需要读取并拼接 2023-06-01 到 2023-12-31 的大量交易日，预计内存需求会显著超过当前可用内存

## 已确认的 quick 状态

修复特征依赖链后，quick 模式已经重新跑通。

关键结果：

- 特征数：`195`
- skipped features：`none`
- 说明 features-v1 已恢复为强 baseline 规模，不再是 34 个特征的残缺版本

## 本轮发现的问题

Copilot 为了减少 DataFrame 碎片化，将新特征暂存到 `feature_map`，但后续派生特征仍然通过 `df.columns` 判断字段是否存在。

结果是：

- `ret_1` 等派生特征没有及时回写到 `df`
- `vol_*`、rolling、ewm、cross-section、interaction 等后续特征看不到前面生成的特征
- quick 实验记录一度只剩约 `34` 个特征

已修复：

- 增加 `_materialize_features`
- 在波动率、order pressure、rolling、ewm、cross-section、interaction 前同步派生特征
- quick 已恢复到 `195` 个特征

## full 模式下一步建议

优先顺序：

1. 释放内存后再跑 full。
2. 如果仍然内存不足，先跑一个 `full-lite` 或月份级验证，例如 6 月训练、7 月上旬验证、7 月下旬测试。
3. 如果课程最终机器内存更大，可以保留当前 full 逻辑不动。
4. 如果必须在 16GB 内存机器跑完整 full，需要改造成更省内存的训练流程。

可选工程优化：

- 减少 full 模式 rolling/ewm 窗口数量。
- full 模式只保留 rolling 窗口 `12, 24`。
- 暂时关闭 rolling sum，只保留 mean/std。
- LightGBM full 参数降低 `n_estimators`，先验证流程。
- 分批生成特征后落盘为被 `.gitignore` 覆盖的本地缓存，但不要提交缓存文件。

## 当前建议

当前阶段先不要把 full 未跑通理解为模型方案失败。

更准确的状态是：

- `quick` 已经验证 pipeline 逻辑可运行
- full 需要在内存更充足或更省内存的配置下压测
- 当前已决定先增加 `full-lite` 模式用于本机验证

## full-lite 实际运行结果

`full-lite` 已经在 CPU 模式跑通。

运行规模：

- Train: `2023-06-01` ~ `2023-06-30`，共 `20` 个交易日
- Valid: `2023-07-03` ~ `2023-07-14`，共 `10` 个交易日
- Local Test: `2023-07-17` ~ `2023-07-31`，共 `11` 个交易日

运行情况：

- 总耗时：约 `640` 秒
- 峰值 RSS：约 `2913.5MB`
- 特征数：`195`
- skipped features：`none`

指标：

- Valid Ridge Corr: `0.065240`
- Valid LGBM Corr: `0.051121`
- Valid Ensemble Corr: `0.056510`
- Local Test Ridge Corr: `0.043405`
- Local Test LGBM Corr: `0.034095`
- Local Test Ensemble Corr: `0.038282`

阶段性判断：

- 当前代码可以支撑中等规模验证。
- full-lite 的峰值内存不到 `3GB`，但 full 时间跨度约为 full-lite 的数倍，直接 full 仍有内存和耗时风险。
- 当前 full-lite 中 Ridge 比 LightGBM 更稳，说明 features-v1 在线性模型下已有一定信号，LGBM 参数或特征筛选还需要阶段二继续优化。

## full-lite 模式设计

目的：

- 比 quick 覆盖更多交易日
- 避免当前机器直接 full 的内存风险
- 尽快获得一个更可信的阶段一验证结果

日期切分：

- Train: `2023-06-01` ~ `2023-06-30`
- Valid: `2023-07-03` ~ `2023-07-14`
- Local Test: `2023-07-17` ~ `2023-07-31`

运行方式：

```powershell
$env:MEOW_MODE="full-lite"
F:\anaconda3\envs\pytorch_env\python.exe meow.py
```

说明：

- `full-lite` 仍然使用完整 features-v1
- 不删除核心特征组
- LightGBM 使用介于 quick 和 full 之间的 CPU 参数

## 关于“分批进数据”

当前 pipeline 已经按天读取并生成特征，但每个 split 最终仍会 concat 成一个训练/验证/测试特征表。

这意味着：

- 当前方案是“按天特征生成，split 级别训练”
- 不是严格的流式/增量训练

真正的低内存 full 方案需要后续单独设计，例如：

- 按日生成特征缓存到本地 `cache/`
- Ridge 改成两遍扫描或可增量模型
- LightGBM 改成基于缓存文件的训练，或按月训练多个模型再 ensemble

这类改动比 `full-lite` 大，建议放到下一轮工程优化，不和阶段一验证混在一起。
