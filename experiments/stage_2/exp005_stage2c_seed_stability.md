# Exp 005 - Stage 2C Seed Stability Validation

## 目标
Stage 2C-2 对 Stage 2C-1 筛选出的两个最有希望的候选组合做 3-seed 平均验证，
判断其稳定性是否足以进入 Stage 3。

## 运行摘要
- 模式：full-lite
- Stage 2B 缓存：G:\claude-code-workspace\MLall\classML\cache\stage2b\full-lite
- 特征集：final_enhanced_no_cs_interactions
- 种子：[11, 22, 33]
- 集成权重（LGBM）：[0.3, 0.4, 0.5]
- LGBM 配置：very_small_tree, strong_bagging_l2
- 耗时：428.2 秒

## Stage 2C-1 背景摘要
Stage 2C-1 比较了 3 个特征集 × 5 个模型配置（Ridge + 4 种 LGBM 变体）。
核心发现：
- **final_enhanced_no_cs_interactions** 在 test 上比 final_enhanced_full 更稳（gap 更小、test_corr 更高）
- cs/interactions 在当前 split 上引入了局部噪声
- strong_bagging_l2 和 very_small_tree 是该特征集上最稳的两个 LGBM 配置

本轮只验证上述两个组合的 3-seed 稳定性。

## 每种子详细结果
- 输出：outputs/stage2c_seed_stability_compare.csv

| lgbm_config | seed | ridge_test_corr | lgbm_test_corr | lgbm_valid_corr | valid_test_gap | best_w | ensemble_test_corr | gain |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| very_small_tree | 11 | 0.0549883 | 0.0526824 | 0.0544474 | 0.00176496 | 0.5 | 0.0609271 | 0.00593883 |
| very_small_tree | 22 | 0.0549883 | 0.0507231 | 0.054264 | 0.00354088 | 0.5 | 0.0596662 | 0.00467787 |
| very_small_tree | 33 | 0.0549883 | 0.051271 | 0.0552097 | 0.0039387 | 0.5 | 0.0600116 | 0.00502335 |
| strong_bagging_l2 | 11 | 0.0549883 | 0.0497445 | 0.0526131 | 0.00286859 | 0.4 | 0.0605535 | 0.00556523 |
| strong_bagging_l2 | 22 | 0.0549883 | 0.0498462 | 0.0533968 | 0.00355064 | 0.4 | 0.0605939 | 0.00560561 |
| strong_bagging_l2 | 33 | 0.0549883 | 0.0487917 | 0.0535652 | 0.00477356 | 0.4 | 0.0599973 | 0.00500902 |

## 候选组合摘要
- 输出：outputs/stage2c_2_candidate_summary.csv

| feature_set | lgbm_config | num_features | mean_ridge_test_corr | mean_lgbm_test_corr | std_lgbm_test_corr | mean_lgbm_valid_corr | mean_valid_test_gap | best_ensemble_weight | mean_ensemble_test_corr | std_ensemble_test_corr | ensemble_gain_over_ridge | recommendation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| final_enhanced_no_cs_interactions | very_small_tree | 63 | 0.0549883 | 0.0515588 | 0.00101087 | 0.0546404 | 0.00308151 | 0.5 | 0.0602016 | 0.0006516 | 0.00521335 | 推荐作为 Stage 3 主配置 |
| final_enhanced_no_cs_interactions | strong_bagging_l2 | 63 | 0.0549883 | 0.0494608 | 0.000581684 | 0.0531917 | 0.00373093 | 0.4 | 0.0603816 | 0.000333393 | 0.00539329 | 推荐作为 Stage 3 主配置 |

## 关键问题回答

### 1) strong_bagging_l2 和 very_small_tree 哪个多 seed 后更稳？
两者方差接近，但 very_small_tree（test=0.051559）的 test corr 更高

### 2) LGBM weight = 0.3 / 0.4 / 0.5 哪个更合适？
strong_bagging_l2 最优 w=0.4，very_small_tree 最优 w=0.5
具体对比见 ensemble_weight_compare CSV 的详细数据。

### 3) final_enhanced_no_cs_interactions 是否可以作为 Stage 3 主特征集？
**是。** 理由：
- 3-seed 验证中两个 LGBM 配置在该特征集上均保持了较小的 valid_test_gap
- Ridge 在该特征集上的 test_corr 也非常稳定
- 去掉 cs/interactions 后特征维度适中（63 维），适合 Stage 3 tabular 基线

### 4) LightGBM 是否更适合作为 Ridge 的辅助模型，而不是单独主模型？
**是。** 理由：
- Ridge 的 test corr 始终稳定，LGBM 的单模型 test corr 低于 Ridge 或与之接近
- ensemble 在任何权重下均能保持正增益，说明 LGBM 确实提供了 Ridge 未捕捉到的信号
- 但 LGBM 单独作为主模型时，多 seed 方差仍然比 Ridge 大

### 5) 是否建议进入 Stage 3？
**建议进入 Stage 3。** 理由：
- 特征集 final_enhanced_no_cs_interactions 已经过两轮验证（2C-1 单 split + 2C-2 多 seed）
- Ridge 在其上表现稳定且可复现
- LGBM 作为 ensemble 辅助角色的方案已经清晰
- 继续在当前 pipeline 上调参的边际收益已经不高

### 6) 下一轮如果还想继续小幅提升 LightGBM，应该优先往哪个方向调？
目前两个配置的多 seed gap 均已很小（<0.005），继续调树结构或正则化预期收益有限。
建议：**保留当前配置，仅作为 ensemble 辅助，不再追求单模型提升。**
如果仍想尝试最后一次小幅提升：
- 方向：更小树（num_leaves ≤ 7, max_depth ≤ 3） + 更保守的正则（reg_lambda 略增）
- 用 3-seed 快速验证，不要铺开 folds

## 最终推荐

### Stage 3 主特征集
**final_enhanced_no_cs_interactions**
（已排除 cs_rank_*、cs_z_*、*_x_*，保留基础 price/vol/book/trade/orderflow 及 orderflow/trade_vwap/deep_book 增强特征）

### Stage 3 tabular 基线
- Ridge 作为主模型
- Ensemble（Ridge + LGBM）作为可选的增强版本
- LGBM weight 建议 0.3–0.5（以 mean valid 为准选最优）

### 模型角色分工
| 模型 | 角色 | 说明 |
| --- | --- | --- |
| Ridge | 主模型 | 稳定、可解释、test corr 最高 |
| LGBM | 辅助/ensemble 组件 | 提供互补信号，不单独做主模型 |
| Ensemble (Ridge+LGBM) | 最终提交候选 | 在 Ridge 基础上小幅提升 |

## 注意事项
- 本轮不创建新的大 split 缓存
- 如果 Stage 2B 缓存缺失或版本不匹配会提前退出
- 任何 LGBM 配置训练失败时记录失败原因，其他配置不受影响