# Stage 2 Core IC/ICIR Notes

## 文件改动
- 新增 src/stage2_core_icir.py
- 修改 meow.py（新增 MEOW_STAGE=stage2_icir 分流）
- 新增 experiments/exp002b_core_icir.md
- 新增 outputs/feature_icir_core.csv
- 新增 temp_plan/12_stage2_core_icir_notes.md

## 是否成功复用 cache
- 是，直接读取 cache/stage2a/full-lite/valid.pkl 与 test.pkl
- 未重新生成特征、未训练模型

## 缺失特征情况
- 本次无缺失（skipped_features: none）

## exp002b 核心结论
- order_flow 特征在 valid/test 上均表现出较稳定的正 IC（如 add_count_imb、upward_order_pressure、pressure_per_depth、net_liquidity_imb）。
- trade 特征整体有信号但稳定性弱于 order_flow，可作为辅助增强方向。
- rolling/ewm representative 中存在负 IC 或波动较大项（如 ret_1_roll24_mean），提示应先收缩与筛选。

## 对 2B 的建议
- 优先增强 order_flow 与 trade 方向；
- rolling/ewm 先收缩与筛选，再决定是否扩展；
- 新特征引入前，优先做 IC/ICIR 快速筛查。
