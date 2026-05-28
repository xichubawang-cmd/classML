# Exp 004 - Stage 2C LightGBM 稳定性筛选

## 目标
Stage 2C-1 用当前 split 做 LightGBM 稳定化筛选，不追逐最高 validation correlation，而是看保守配置能否改善 local test 稳定性。

## 运行摘要
- 模式：full-lite
- Stage 2B 缓存：G:\claude-code-workspace\MLall\classML\cache\stage2b\full-lite
- Stage 2C 版本：stage2c_v1
- 耗时：653.8 秒

## 特征集大小
| feature_set | num_features |
| --- | --- |
| core_orderflow | 41 |
| final_enhanced_full | 93 |
| final_enhanced_no_cs_interactions | 63 |

## 使用的 LightGBM 参数配置

### lgbm_small
```json
{
  "objective": "regression",
  "n_estimators": 500,
  "learning_rate": 0.03,
  "num_leaves": 15,
  "max_depth": -1,
  "min_child_samples": 500,
  "subsample": 0.9,
  "subsample_freq": 1,
  "colsample_bytree": 0.7,
  "reg_alpha": 2.0,
  "reg_lambda": 20.0,
  "random_state": 42,
  "n_jobs": -1,
  "verbosity": -1,
  "device_type": "cpu"
}
```

### very_small_tree
```json
{
  "objective": "regression",
  "n_estimators": 2000,
  "learning_rate": 0.03,
  "num_leaves": 7,
  "max_depth": 3,
  "min_child_samples": 800,
  "subsample": 0.8,
  "subsample_freq": 1,
  "colsample_bytree": 0.8,
  "reg_alpha": 0.0,
  "reg_lambda": 10.0,
  "random_state": 42,
  "n_jobs": -1,
  "verbosity": -1,
  "device_type": "cpu"
}
```

### strong_bagging_l2
```json
{
  "objective": "regression",
  "n_estimators": 3000,
  "learning_rate": 0.02,
  "num_leaves": 15,
  "max_depth": 4,
  "min_child_samples": 800,
  "subsample": 0.65,
  "subsample_freq": 1,
  "colsample_bytree": 0.65,
  "reg_alpha": 0.0,
  "reg_lambda": 30.0,
  "random_state": 42,
  "n_jobs": -1,
  "verbosity": -1,
  "device_type": "cpu"
}
```

### huber_small
```json
{
  "objective": "huber",
  "alpha": 0.9,
  "n_estimators": 3000,
  "learning_rate": 0.02,
  "num_leaves": 7,
  "max_depth": 3,
  "min_child_samples": 700,
  "subsample": 0.75,
  "subsample_freq": 1,
  "colsample_bytree": 0.75,
  "reg_alpha": 0.0,
  "reg_lambda": 20.0,
  "random_state": 42,
  "n_jobs": -1,
  "verbosity": -1,
  "device_type": "cpu"
}
```

## 集成权重（Ensemble）
测试的 LGBM 权重：[0.0, 0.2, 0.3, 0.4, 0.5, 1.0]
公式：pred = w × pred_lgbm + (1 - w) × pred_ridge

## 稳定性对比
- 输出：outputs/stage2c_lgbm_stability_compare.csv

| feature_set | model_name | num_features | seed | valid_corr | test_corr | valid_test_gap | ridge_lgbm_gap | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| core_orderflow | ridge | 41 | 42 | 0.0457002 | 0.0546122 | -0.00891201 |  | ok |
| core_orderflow | lgbm_small | 41 | 42 | 0.0568088 | 0.0488069 | 0.00800195 | 0.00580533 | ok |
| core_orderflow | very_small_tree | 41 | 42 | 0.0571513 | 0.0478558 | 0.00929552 | 0.00675645 | ok |
| core_orderflow | strong_bagging_l2 | 41 | 42 | 0.0549376 | 0.0466679 | 0.00826971 | 0.00794436 | ok |
| core_orderflow | huber_small | 41 | 42 | 0.0570116 | 0.0483094 | 0.00870221 | 0.00630281 | ok |
| final_enhanced_full | ridge | 93 | 42 | 0.0620683 | 0.0506732 | 0.0113952 |  | ok |
| final_enhanced_full | lgbm_small | 93 | 42 | 0.0617443 | 0.0418806 | 0.0198638 | 0.00879261 | ok |
| final_enhanced_full | very_small_tree | 93 | 42 | 0.0611254 | 0.0453258 | 0.0157996 | 0.00534737 | ok |
| final_enhanced_full | strong_bagging_l2 | 93 | 42 | 0.0590739 | 0.0439089 | 0.015165 | 0.00676427 | ok |
| final_enhanced_full | huber_small | 93 | 42 | 0.0607674 | 0.0458293 | 0.0149381 | 0.00484384 | ok |
| final_enhanced_no_cs_interactions | ridge | 63 | 42 | 0.0482969 | 0.0549883 | -0.00669135 |  | ok |
| final_enhanced_no_cs_interactions | lgbm_small | 63 | 42 | 0.0556644 | 0.0504277 | 0.00523676 | 0.00456062 | ok |
| final_enhanced_no_cs_interactions | very_small_tree | 63 | 42 | 0.0550762 | 0.0514487 | 0.00362744 | 0.00353955 | ok |
| final_enhanced_no_cs_interactions | strong_bagging_l2 | 63 | 42 | 0.0529149 | 0.0501274 | 0.00278746 | 0.0048609 | ok |
| final_enhanced_no_cs_interactions | huber_small | 63 | 42 | 0.0545452 | 0.0510269 | 0.0035183 | 0.00396136 | ok |

## 集成权重对比
- 输出：outputs/stage2c_ensemble_weight_compare.csv

| feature_set | lgbm_config | lgbm_weight | num_features | valid_corr | test_corr | ensemble_gain_over_ridge | lgbm_weight_selected_by_valid | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| core_orderflow | lgbm_small | 0 | 41 | 0.0457002 | 0.0546122 | 0 | 0.5 | ok |
| core_orderflow | lgbm_small | 0.2 | 41 | 0.0524751 | 0.0575949 | 0.00298268 | 0.5 | ok |
| core_orderflow | lgbm_small | 0.3 | 41 | 0.055011 | 0.0582194 | 0.0036072 | 0.5 | ok |
| core_orderflow | lgbm_small | 0.4 | 41 | 0.0568675 | 0.0582035 | 0.00359129 | 0.5 | ok |
| core_orderflow | lgbm_small | 0.5 | 41 | 0.0580465 | 0.0575753 | 0.00296312 | 0.5 | ok |
| core_orderflow | lgbm_small | 1 | 41 | 0.0568088 | 0.0488069 | -0.00580533 | 0.5 | ok |
| core_orderflow | very_small_tree | 0 | 41 | 0.0457002 | 0.0546122 | 0 | 0.5 | ok |
| core_orderflow | very_small_tree | 0.2 | 41 | 0.0544042 | 0.0582506 | 0.00363837 | 0.5 | ok |
| core_orderflow | very_small_tree | 0.3 | 41 | 0.0572266 | 0.0587855 | 0.00417331 | 0.5 | ok |
| core_orderflow | very_small_tree | 0.4 | 41 | 0.0589948 | 0.0584812 | 0.00386893 | 0.5 | ok |
| core_orderflow | very_small_tree | 0.5 | 41 | 0.0598533 | 0.0574721 | 0.00285984 | 0.5 | ok |
| core_orderflow | very_small_tree | 1 | 41 | 0.0571513 | 0.0478558 | -0.00675645 | 0.5 | ok |
| core_orderflow | strong_bagging_l2 | 0 | 41 | 0.0457002 | 0.0546122 | 0 | 0.5 | ok |
| core_orderflow | strong_bagging_l2 | 0.2 | 41 | 0.0549427 | 0.0587521 | 0.00413983 | 0.5 | ok |
| core_orderflow | strong_bagging_l2 | 0.3 | 41 | 0.0575406 | 0.0591674 | 0.00455517 | 0.5 | ok |
| core_orderflow | strong_bagging_l2 | 0.4 | 41 | 0.0588745 | 0.058577 | 0.00396479 | 0.5 | ok |
| core_orderflow | strong_bagging_l2 | 0.5 | 41 | 0.0592227 | 0.0572154 | 0.00260319 | 0.5 | ok |
| core_orderflow | strong_bagging_l2 | 1 | 41 | 0.0549376 | 0.0466679 | -0.00794436 | 0.5 | ok |
| core_orderflow | huber_small | 0 | 41 | 0.0457002 | 0.0546122 | 0 | 0.5 | ok |
| core_orderflow | huber_small | 0.2 | 41 | 0.0543517 | 0.0583413 | 0.00372903 | 0.5 | ok |
| core_orderflow | huber_small | 0.3 | 41 | 0.0571563 | 0.0589348 | 0.00432257 | 0.5 | ok |
| core_orderflow | huber_small | 0.4 | 41 | 0.0589108 | 0.0586922 | 0.00408002 | 0.5 | ok |
| core_orderflow | huber_small | 0.5 | 41 | 0.0597582 | 0.057743 | 0.00313073 | 0.5 | ok |
| core_orderflow | huber_small | 1 | 41 | 0.0570116 | 0.0483094 | -0.00630281 | 0.5 | ok |
| final_enhanced_full | lgbm_small | 0 | 93 | 0.0620683 | 0.0506732 | 0 | 0.5 | ok |
| final_enhanced_full | lgbm_small | 0.2 | 93 | 0.0659264 | 0.051662 | 0.000988812 | 0.5 | ok |
| final_enhanced_full | lgbm_small | 0.3 | 93 | 0.0672182 | 0.0517332 | 0.00105999 | 0.5 | ok |
| final_enhanced_full | lgbm_small | 0.4 | 93 | 0.0679762 | 0.051449 | 0.00077581 | 0.5 | ok |
| final_enhanced_full | lgbm_small | 0.5 | 93 | 0.068159 | 0.0507712 | 9.80387e-05 | 0.5 | ok |
| final_enhanced_full | lgbm_small | 1 | 93 | 0.0617443 | 0.0418806 | -0.00879261 | 0.5 | ok |
| final_enhanced_full | very_small_tree | 0 | 93 | 0.0620683 | 0.0506732 | 0 | 0.4 | ok |
| final_enhanced_full | very_small_tree | 0.2 | 93 | 0.067145 | 0.0528993 | 0.00222612 | 0.4 | ok |
| final_enhanced_full | very_small_tree | 0.3 | 93 | 0.068488 | 0.0533698 | 0.00269664 | 0.4 | ok |
| final_enhanced_full | very_small_tree | 0.4 | 93 | 0.068997 | 0.0533546 | 0.00268144 | 0.4 | ok |
| final_enhanced_full | very_small_tree | 0.5 | 93 | 0.0687492 | 0.0528571 | 0.00218396 | 0.4 | ok |
| final_enhanced_full | very_small_tree | 1 | 93 | 0.0611254 | 0.0453258 | -0.00534737 | 0.4 | ok |
| final_enhanced_full | strong_bagging_l2 | 0 | 93 | 0.0620683 | 0.0506732 | 0 | 0.4 | ok |
| final_enhanced_full | strong_bagging_l2 | 0.2 | 93 | 0.0674854 | 0.0530872 | 0.002414 | 0.4 | ok |
| final_enhanced_full | strong_bagging_l2 | 0.3 | 93 | 0.0686221 | 0.0534711 | 0.0027979 | 0.4 | ok |
| final_enhanced_full | strong_bagging_l2 | 0.4 | 93 | 0.0687549 | 0.0532644 | 0.00259128 | 0.4 | ok |
| final_enhanced_full | strong_bagging_l2 | 0.5 | 93 | 0.0680572 | 0.0525059 | 0.00183276 | 0.4 | ok |
| final_enhanced_full | strong_bagging_l2 | 1 | 93 | 0.0590739 | 0.0439089 | -0.00676427 | 0.4 | ok |
| final_enhanced_full | huber_small | 0 | 93 | 0.0620683 | 0.0506732 | 0 | 0.4 | ok |
| final_enhanced_full | huber_small | 0.2 | 93 | 0.0670946 | 0.0530249 | 0.0023517 | 0.4 | ok |
| final_enhanced_full | huber_small | 0.3 | 93 | 0.06841 | 0.0535691 | 0.00289595 | 0.4 | ok |
| final_enhanced_full | huber_small | 0.4 | 93 | 0.0688871 | 0.0536283 | 0.00295512 | 0.4 | ok |
| final_enhanced_full | huber_small | 0.5 | 93 | 0.0686023 | 0.0532001 | 0.00252688 | 0.4 | ok |
| final_enhanced_full | huber_small | 1 | 93 | 0.0607674 | 0.0458293 | -0.00484384 | 0.4 | ok |
| final_enhanced_no_cs_interactions | lgbm_small | 0 | 63 | 0.0482969 | 0.0549883 | 0 | 0.5 | ok |
| final_enhanced_no_cs_interactions | lgbm_small | 0.2 | 63 | 0.0539283 | 0.0581222 | 0.00313387 | 0.5 | ok |
| final_enhanced_no_cs_interactions | lgbm_small | 0.3 | 63 | 0.0560516 | 0.058979 | 0.00399076 | 0.5 | ok |
| final_enhanced_no_cs_interactions | lgbm_small | 0.4 | 63 | 0.0575815 | 0.0592527 | 0.00426441 | 0.5 | ok |
| final_enhanced_no_cs_interactions | lgbm_small | 0.5 | 63 | 0.0584834 | 0.0589173 | 0.00392906 | 0.5 | ok |
| final_enhanced_no_cs_interactions | lgbm_small | 1 | 63 | 0.0556644 | 0.0504277 | -0.00456062 | 0.5 | ok |
| final_enhanced_no_cs_interactions | very_small_tree | 0 | 63 | 0.0482969 | 0.0549883 | 0 | 0.5 | ok |
| final_enhanced_no_cs_interactions | very_small_tree | 0.2 | 63 | 0.055617 | 0.0594263 | 0.00443797 | 0.5 | ok |
| final_enhanced_no_cs_interactions | very_small_tree | 0.3 | 63 | 0.0578784 | 0.0604622 | 0.00547395 | 0.5 | ok |
| final_enhanced_no_cs_interactions | very_small_tree | 0.4 | 63 | 0.0591595 | 0.0606594 | 0.00567107 | 0.5 | ok |
| final_enhanced_no_cs_interactions | very_small_tree | 0.5 | 63 | 0.0595812 | 0.0601014 | 0.00511316 | 0.5 | ok |
| final_enhanced_no_cs_interactions | very_small_tree | 1 | 63 | 0.0550762 | 0.0514487 | -0.00353955 | 0.5 | ok |
| final_enhanced_no_cs_interactions | strong_bagging_l2 | 0 | 63 | 0.0482969 | 0.0549883 | 0 | 0.4 | ok |
| final_enhanced_no_cs_interactions | strong_bagging_l2 | 0.2 | 63 | 0.0561058 | 0.0599796 | 0.00499134 | 0.4 | ok |
| final_enhanced_no_cs_interactions | strong_bagging_l2 | 0.3 | 63 | 0.0581323 | 0.0609143 | 0.00592606 | 0.4 | ok |
| final_enhanced_no_cs_interactions | strong_bagging_l2 | 0.4 | 63 | 0.0589745 | 0.0608227 | 0.00583446 | 0.4 | ok |
| final_enhanced_no_cs_interactions | strong_bagging_l2 | 0.5 | 63 | 0.0588856 | 0.0598866 | 0.00489831 | 0.4 | ok |
| final_enhanced_no_cs_interactions | strong_bagging_l2 | 1 | 63 | 0.0529149 | 0.0501274 | -0.0048609 | 0.4 | ok |
| final_enhanced_no_cs_interactions | huber_small | 0 | 63 | 0.0482969 | 0.0549883 | 0 | 0.5 | ok |
| final_enhanced_no_cs_interactions | huber_small | 0.2 | 63 | 0.0554454 | 0.0593139 | 0.00432562 | 0.5 | ok |
| final_enhanced_no_cs_interactions | huber_small | 0.3 | 63 | 0.0576367 | 0.0603019 | 0.00531365 | 0.5 | ok |
| final_enhanced_no_cs_interactions | huber_small | 0.4 | 63 | 0.058858 | 0.0604555 | 0.00546718 | 0.5 | ok |
| final_enhanced_no_cs_interactions | huber_small | 0.5 | 63 | 0.0592284 | 0.0598568 | 0.00486854 | 0.5 | ok |
| final_enhanced_no_cs_interactions | huber_small | 1 | 63 | 0.0545452 | 0.0510269 | -0.00396136 | 0.5 | ok |

## 特征集消融（Ablation）
- 输出：outputs/stage2c_feature_set_ablation.csv

| feature_set | model_or_ensemble | num_features | valid_corr | test_corr | valid_test_gap | status |
| --- | --- | --- | --- | --- | --- | --- |
| core_orderflow | ridge | 41 | 0.0457002 | 0.0546122 | -0.00891201 | ok |
| core_orderflow | lgbm_small | 41 | 0.0568088 | 0.0488069 | 0.00800195 | ok |
| core_orderflow | very_small_tree | 41 | 0.0571513 | 0.0478558 | 0.00929552 | ok |
| core_orderflow | strong_bagging_l2 | 41 | 0.0549376 | 0.0466679 | 0.00826971 | ok |
| core_orderflow | huber_small | 41 | 0.0570116 | 0.0483094 | 0.00870221 | ok |
| core_orderflow | ensemble_very_small_tree_w=0.5 | 41 | 0.0598533 | 0.0574721 | 0.00238126 | ok |
| final_enhanced_full | ridge | 93 | 0.0620683 | 0.0506732 | 0.0113952 | ok |
| final_enhanced_full | lgbm_small | 93 | 0.0617443 | 0.0418806 | 0.0198638 | ok |
| final_enhanced_full | very_small_tree | 93 | 0.0611254 | 0.0453258 | 0.0157996 | ok |
| final_enhanced_full | strong_bagging_l2 | 93 | 0.0590739 | 0.0439089 | 0.015165 | ok |
| final_enhanced_full | huber_small | 93 | 0.0607674 | 0.0458293 | 0.0149381 | ok |
| final_enhanced_full | ensemble_very_small_tree_w=0.4 | 93 | 0.068997 | 0.0533546 | 0.0156424 | ok |
| final_enhanced_no_cs_interactions | ridge | 63 | 0.0482969 | 0.0549883 | -0.00669135 | ok |
| final_enhanced_no_cs_interactions | lgbm_small | 63 | 0.0556644 | 0.0504277 | 0.00523676 | ok |
| final_enhanced_no_cs_interactions | very_small_tree | 63 | 0.0550762 | 0.0514487 | 0.00362744 | ok |
| final_enhanced_no_cs_interactions | strong_bagging_l2 | 63 | 0.0529149 | 0.0501274 | 0.00278746 | ok |
| final_enhanced_no_cs_interactions | huber_small | 63 | 0.0545452 | 0.0510269 | 0.0035183 | ok |
| final_enhanced_no_cs_interactions | ensemble_very_small_tree_w=0.5 | 63 | 0.0595812 | 0.0601014 | -0.000520225 | ok |

## 关键问题回答

### 1) core_orderflow vs final_enhanced_full：谁更稳？
- core_orderflow Ridge：test_corr=0.054612，gap=-0.008912（test 高于 valid）
- final_enhanced_full Ridge：test_corr=0.050673，gap=0.011395（valid 高于 test）
- 结论：**core_orderflow 更稳**——test_corr 更高，且 gap 为负（test 优于 valid），说明没出现过拟合。

### 2) 去掉 cs/interactions 是否改善 test？
- final_enhanced_full Ridge：test_corr=0.050673，gap=0.011395
- final_enhanced_no_cs_interactions Ridge：test_corr=0.054988，gap=-0.006691
- 结论：**去掉 cs/interactions 后 test_corr 提升、gap 转负**，说明当前 split 上 cross‑section 和 interaction 特征带来了局部噪声，去掉后更稳。

### 3) 哪个保守 LGBM 配置最稳（不是最高 valid）？
- core_orderflow 上最稳：lgbm_small（test_corr=0.048807，gap=0.008002）
- final_enhanced_full 上最稳：huber_small（test_corr=0.045829，gap=0.014938）
- final_enhanced_no_cs_interactions 上最稳：very_small_tree（test_corr=0.051449，gap=0.003627）
- 综合结论：**final_enhanced_no_cs_interactions + very_small_tree 的 gap 最小（0.0036）**，是最稳的组合；去掉 cs/interactions 后所有 LGBM 的 gap 都显著缩小。

### 4) 按 valid 选出的最佳集成权重——在 test 上是否真正优于 Ridge？
- 全局最佳：feature_set=final_enhanced_full，lgbm_config=very_small_tree，w=0.4，valid_corr=0.068997，test_corr=0.053355，gain=+0.002681
- Ridge test 基准线：0.050673；gain 为正，说明集成确实优于纯 Ridge。

### 5) Stage 2C-2 后续建议（未实现）
- 从 2C-1 中选 1-2 个 valid_test_gap 较小且 ensemble_gain_over_ridge 为正的组合：
  - 推荐一：final_enhanced_no_cs_interactions + strong_bagging_l2（gap=0.0028，ensemble gain 为正）
  - 推荐二：final_enhanced_no_cs_interactions + very_small_tree（gap=0.0036，test_corr 较高）
- 对这些配置做 3‑seed 平均（seed = 11, 22, 33），观察单 seed 波动与平均后 test 是否更稳。
- 如果成本允许，对最优组合做 expanding‑window folds 验证。

## 注意事项
- Stage 2C 不创建新的大 split 缓存。
- 如果 Stage 2B 缓存缺失或版本不匹配，Stage 2C 会提前退出，并提示先运行 MEOW_STAGE=stage2b。
- 任何一个 LGBM 配置训练失败时会记录失败原因，其他配置不受影响继续运行。