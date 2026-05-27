# 实验 003 - 第 2B 阶段 特征优化（v1.5）

## 背景
第 2B 阶段基于 Stage 2A 的诊断和 IC/ICIR 信号进行模型感知的特征精炼。

## 运行摘要
- 模式：full-lite
- Stage2A 缓存：G:\claude-code-workspace\MLall\classML\cache\stage2a\full-lite
- Stage2B 缓存已使用：否
- 增强版本：stage2b_v1_5

## Stage 2A 参考值
- Ridge all_features 测试相关（test_corr）：0.0425
- 最佳 ensemble 测试相关：0.0436
- price_vol_book_trade_orderflow 测试相关：0.0547
- lgbm_small 验证相关（valid_corr）：0.0556
- lgbm_small 测试相关（test_corr）：0.0353

## 基础特征配置比较
- 输出：outputs/stage2b_feature_config_compare.csv
- 按 valid 选择的最佳基础配置（best_base_config）：core_orderflow_plus_cross
- 本地 test 仅用于稳定性报告，不参与选择

（下表为精简展示）

| 配置名 | 模型 | 特征数 | valid_corr | test_corr | 状态 |
| --- | --- | ---: | ---: | ---: | --- |
| core_orderflow | ridge | 41 | 0.0457002 | 0.0546122 | ok |
| core_orderflow | lgbm_small | 41 | 0.0568088 | 0.0488069 | ok |
| core_orderflow_plus_cross | ridge | 67 | 0.0597977 | 0.0488266 | ok |
| core_orderflow_plus_cross | lgbm_small | 67 | 0.0632639 | 0.0399654 | ok |
| core_orderflow_plus_cross | ensemble_best_valid | 67 | 0.0676018 | 0.0484371 | ok |
| all_without_rolling_ewm | ensemble_best_valid | 67 | 0.0670846 | 0.0481263 | ok |
| all_features | ensemble_best_valid | 195 | 0.0622630 | 0.0427480 | ok |

（完整 CSV 请见 outputs/stage2b_feature_config_compare.csv）

## Orderflow 增强 v1 / 扩展
- orderflow_enhanced_v1：新增 4 个特征
- orderflow_enhanced_extra：新增 1 个特征（若字段存在）

## Trade / VWAP 增强
- 模式：跳过（skipped）——Stage2A 缓存中缺失必要字段
- 新增特征数：0

## Deep Book 增强
- 模式：跳过（skipped）——Stage2A 缓存中缺失必要字段
- 新增特征数：0

## 增强对比（概要）
- 输出：outputs/stage2b_enhancement_compare.csv
- 按 valid 选出的最终最佳（best_final_config）：core_orderflow_plus_cross+orderflow_enhanced_v1

| 配置名 | 模型 | 特征数 | valid_corr | test_corr | 状态 |
| --- | --- | ---: | ---: | ---: | --- |
| core_orderflow_plus_cross | ensemble_best_valid | 67 | 0.0676018 | 0.0484371 | ok |
| core_orderflow_plus_cross+orderflow_enhanced_v1 | ensemble_best_valid | 71 | 0.0678544 | 0.0484947 | ok |

（完整 CSV 请见 outputs/stage2b_enhancement_compare.csv）

## LightGBM 相关要点
- 最佳 lgbm_small（valid_corr）：0.0632639（对应 core_orderflow_plus_cross）
- 最佳 ensemble valid_corr：0.0678544
- LightGBM 在验证集上有提升，但在测试集上仍落后于 Ridge 或提升有限，需关注泛化与正则。

## 缺失字段与跳过项
以下增强特征因原始字段缺失而被跳过：

- upward_turnover_pressure：缺少 ['addBuyTurnover','addSellTurnover','cxlBuyTurnover','cxlSellTurnover']
- turnover_pressure_per_depth_money：依赖 upward_turnover_pressure
- add_turnover_pressure：缺少 ['addBuyTurnover','addSellTurnover']
- cxl_turnover_pressure_up：缺少 ['cxlBuyTurnover','cxlSellTurnover']
- trade_vwap_enhanced：缺少 ['midpx','tradeBuyQty','tradeBuyTurnover']
- bsize5_9 / asize5_9 / bsize10_19 / asize10_19：缺少逐档汇总或逐档字段
- deep_book_enhanced：缺少 ['asize0_4','asize5_9','bsize0_4','bsize5_9']

## 总结与下一步
- 本轮结果显示：以 `core_orderflow_plus_cross` 为基础，加入 `orderflow_enhanced_v1` 在 validation 上有小幅提升，最终 best_final 为 `core_orderflow_plus_cross+orderflow_enhanced_v1`。
- trade/VWAP 与 deep book 未运行，需补齐 Stage2A 缓存中的原始字段后重跑。
- 建议下一步：增强对 LightGBM 的正则与随机化策略（小模型 + feature_fraction / bagging）并进行小规模种子平均，以观察 test 泛化改善。


