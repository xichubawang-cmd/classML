# 阶段二总结（给人看的分析）

## 一、当前整体情况
当前不是“模型失败”，而是“方向变清楚了”。

阶段一完成了完整 pipeline：可从 h5 读取数据、生成 features-v1、训练 Ridge/LightGBM/ensemble，并且 full-lite 已稳定运行。阶段二 2A 做了诊断：full-lite 采用 20 个交易日训练、10 个交易日验证、11 个交易日本地测试，特征数 195。

目前最重要的现象有四个：
1. Ridge 暂时比 LightGBM 稳。
2. LightGBM 小模型/强正则后有改善，但还没超过 Ridge。
3. order flow 特征非常有价值。
4. rolling / ewm 不是越多越好，可能引入噪声。

这说明你们已经进入金融预测里很典型的阶段：
- 特征里有信号，但信号很弱、很噪；
- 简单模型先抓住稳定弱信号；
- 复杂模型容易被局部噪声带偏；
- 下一步要做特征精修，而不是盲目堆更多东西。

## 二、2A 主要结论

### 1. Ridge 是当前最可靠的单模型
2A 中 Ridge 的 valid corr 为 0.05768，test corr 为 0.04252；baseline LightGBM 的 valid corr 为 0.04414，test corr 为 0.03074。

这说明 features-v1 里存在稳定的线性弱信号。Ridge 很适合把一堆微弱因子加权起来。金融短周期预测噪声极大，复杂模型未必稳赢，尤其当前特征已包含收益、盘口不平衡、成交不平衡、订单流压力、横截面 rank 等逻辑，Ridge 只需分配权重。

当前模型策略：
- Ridge 是主力 baseline；
- LightGBM 作为非线性辅助；
- 不要强行把 LightGBM 当主模型。

### 2. LightGBM 需要小模型和强正则
参数扫描里 baseline 最差，lgbm_regularized 变好，lgbm_small 最好：valid corr 0.05561，test corr 0.03527，仍未超过 Ridge，但明显更稳。

说明 LightGBM 问题在于：
- 树太复杂；
- 195 个特征里噪声不少；
- 训练窗口有限；
- 易学到局部规律。

后续若继续用 LightGBM：
- num_leaves 小；
- min_child_samples 大；
- reg_alpha / reg_lambda 大；
- 减少 noisy rolling；
- 作为 Ridge 的补充，而非单独扛主力。

### 3. Ensemble 最优权重偏 Ridge
最优权重不是 0.8*LGBM+0.2*Ridge，而是 0.2*LGBM+0.8*Ridge。valid corr 0.06020，test corr 0.04361，略高于纯 Ridge。

结论：
- Ridge 负责稳定主方向；
- LightGBM 补一点非线性；
- 混合时 Ridge 应占主要权重。

可在报告里表述：当前最佳 ensemble 是 Ridge 主导的线性-非线性混合模型，说明稳定信号主要为线性弱因子，LightGBM 提供有限非线性增益。

### 4. order flow 是最值得继续做的方向
消融里 price_vol_book_trade_orderflow 只有 40 个特征，test corr 0.05470，高于全量 195 特征的 test corr 0.04252。

含义：
- 特征不是越多越好；
- 核心基础特征 + order flow 更稳。

IC/ICIR 也支持该结论：add_count_imb、upward_order_pressure、pressure_per_depth、net_liquidity_imb 在 valid/test 上均有稳定正 IC。order flow 不是“模型里看起来有用”，而是单独看也有稳定信号。

### 5. trade 有信号，但更适合作为辅助增强
消融里加入 trade 后 test corr 从 0.03149 升到 0.04343，提升明显。IC/ICIR 里 trade 类特征也有正 IC（log_trade_qty、trade_total_qty、log_trade_turnover 等），但稳定性弱于 order flow。

结论：
- trade 有用，但次于 order flow；
- 适合作为第二优先级增强。

### 6. rolling / ewm 需要收缩而不是扩张
消融结果：
- all_without_rolling_ewm valid corr 0.05980
- all_features valid corr 0.05768
- all_without_rolling_ewm test corr 0.04883
- all_features test corr 0.04252

全特征 195 个反而不如去掉 rolling/ewm 的 67 个特征。

LightGBM 重要性显示它偏好 rolling/ewm，但 IC/ICIR 中这些特征稳定性并不好，甚至 ret_1_roll24_mean 为负 IC。说明：
- LightGBM 喜欢用 rolling/ewm；
- 但这些特征不一定泛化稳定；
- rolling/ewm 现在要做减法，不要做加法。

## 三、阶段二一句话总结
阶段 2A 表明，features-v1 已有稳定信号，但主要是线性弱因子，因此 Ridge 暂时优于 LightGBM。LightGBM 在小模型与强正则下有所改善，但仍未超过 Ridge，说明非线性模型更易受 noisy rolling/ewm 与短训练窗口影响。消融与 IC/ICIR 均显示，order flow 是最稳定、最值得增强的方向；trade 有辅助价值；rolling/ewm 应优先收缩筛选。因此 Stage 2B 应围绕“order flow 增强 + trade 辅助增强 + rolling/ewm 收缩”展开。
