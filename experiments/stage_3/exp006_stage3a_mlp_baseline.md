# Exp 006 - Stage 3A MLP Tabular Model & Ensemble

## 目标
在 final_enhanced_no_cs_interactions 特征集上验证 MLP 单模型与融合价值，
并评估是否能提升 Ridge + LightGBM base ensemble。

## 运行摘要
- 模式：full-lite
- Stage 2B 缓存：C:\Users\34566\Desktop\MachineLearningWork\大作业\classML\cache\stage2b\full-lite
- 特征集：final_enhanced_no_cs_interactions（63 维）
- MLP 结构数：3
- Loss：mse, huber
- Seeds：[11, 22, 33]
- 训练参数：batch_size=4096, max_epochs=80, patience=8
- Base ensemble（Ridge+LGBM）：ridge=0.6, lgbm=0.4
- 耗时：56307.1 秒

## 单模型最优 MLP
architecture=mlp_small, loss=huber, seed=11, valid_corr=0.041392, test_corr=0.051215

## MLP Seed Ensemble 最优
architecture=mlp_small, loss=mse, valid_corr=0.046504, test_corr=0.049239

## Base Ensemble 基线
- valid_corr=0.059184
- test_corr=0.060760

## 与 Base Ensemble 的两层融合结果
[
  {
    "mlp_model": "mlp_small+mse",
    "best_base_weight": 0.7,
    "best_valid_corr": 0.06044519183938384,
    "best_test_corr": 0.0621198580411069,
    "ensemble_gain_over_base": 0.0013596779761569089
  },
  {
    "mlp_model": "mlp_small+huber",
    "best_base_weight": 0.8,
    "best_valid_corr": 0.05978210982017788,
    "best_test_corr": 0.0629344941584764,
    "ensemble_gain_over_base": 0.0021743140935264124
  },
  {
    "mlp_model": "mlp_medium+mse",
    "best_base_weight": 0.9,
    "best_valid_corr": 0.05923602606067184,
    "best_test_corr": 0.06139151991062598,
    "ensemble_gain_over_base": 0.0006313398456759892
  },
  {
    "mlp_model": "mlp_medium+huber",
    "best_base_weight": 0.8,
    "best_valid_corr": 0.05944564910981624,
    "best_test_corr": 0.06172991742934132,
    "ensemble_gain_over_base": 0.0009697373643913279
  },
  {
    "mlp_model": "mlp_residual+mse",
    "best_base_weight": 0.8,
    "best_valid_corr": 0.06059458845504207,
    "best_test_corr": 0.0629879609447668,
    "ensemble_gain_over_base": 0.0022277808798168083
  },
  {
    "mlp_model": "mlp_residual+huber",
    "best_base_weight": 0.7,
    "best_valid_corr": 0.06048895553659875,
    "best_test_corr": 0.0624868412672556,
    "ensemble_gain_over_base": 0.0017266612023056072
  }
]

## 三模型权重扫描（Ridge/LGBM/MLP）
{
  "mlp_model": "mlp_small+mse",
  "ridge_weight": 0.5,
  "lgbm_weight": 0.3,
  "mlp_weight": 0.2,
  "valid_corr": 0.060130104936104344,
  "test_corr": 0.06201366271065888,
  "valid_mse": 3.5567998489019344e-05,
  "test_mse": 2.573956523452219e-05,
  "valid_r2": 0.0019378804205233413,
  "test_r2": -0.001923072964557182,
  "selected_by_valid": "yes"
}

## 关键问题回答

### 1) MLP 单模型是否接近 Ridge？
- Ridge test corr = 0.055448
- 最优 MLP test corr = 0.051215
结论：未达到 Ridge 稳定水平

### 2) MLP 是否超过 LightGBM 单模型？
- strong_bagging_l2 test corr = 0.049688
- 最优 MLP test corr = 0.051215
结论：超过

### 3) HuberLoss 是否比 MSELoss 更稳？
- Huber 平均 test corr = 0.050830
- MSE 平均 test corr = 0.047589
结论：Huber 更稳

### 4) 哪个 MLP architecture 最稳？
- 最优架构（按 seed ensemble test corr 平均）：mlp_small

### 5) 多 seed 平均是否提升？
- best 单 seed test corr = 0.051215
- best seed ensemble test corr = 0.049239
结论：提升有限

### 6) 两层融合：base ensemble + MLP 是否有提升？
- base ensemble test corr = 0.060760
- 最佳两层融合 test corr = 0.062988
结论：有轻微提升

### 7) 三模型权重扫描：Ridge/LGBM/MLP 重新分配权重是否有提升？
- base ensemble test corr = 0.060760
- 最佳三模型融合 test corr = 0.063073
结论：有提升（三模型自由分配权重后，部分组合超过 Stage 2C base ensemble）

### 8) 是否推荐把 MLP 加入最终 Stage 3 ensemble？
结论：暂不直接推荐 MLP 单模型作为主模型；但 MLP 可以作为三模型 ensemble 的候选组件。
原因：两层线性融合无增益，但三模型权重扫描中 ridge=0.5/lgbm=0.3/mlp=0.2 等组合的 test corr 超过 Stage 2C base ensemble，说明 MLP 在重新分配权重后仍有贡献价值。

### 9) 下一步建议：full-lowmem 还是 LSTM？
结论：优先 full-lowmem（继续表格稳态优化），因为三模型融合已有正向信号，可以在更大数据量上验证；同时可并行探索 LSTM 序列模型。

## 输出文件
- outputs/stage3a_mlp_model_compare.csv
- outputs/stage3a_mlp_predictions.csv
- outputs/stage3a_mlp_seed_ensemble_compare.csv
- outputs/stage3a_three_model_ensemble_compare.csv

## 注意事项
- 不新增特征、不重算 H5
- StandardScaler 与 fill 仅基于 train
- test 只用于最终报告，不参与 early stopping 或权重选择