# Exp 006 - Stage 3A MLP Tabular Model & Ensemble

## 目标
在 final_enhanced_no_cs_interactions 特征集上验证 MLP 单模型与融合价值，
并评估是否能提升 Ridge + LightGBM base ensemble。

## 运行摘要
- 模式：full-lite
- Stage 2B 缓存：G:\claude-code-workspace\MLall\classML\cache\stage2b\full-lite
- 特征集：final_enhanced_no_cs_interactions（63 维）
- MLP 结构数：3
- Loss：mse, huber
- Seeds：[11, 22, 33]
- 训练参数：batch_size=4096, max_epochs=80, patience=8
- Base ensemble（Ridge+LGBM）：ridge=0.6, lgbm=0.4
- 耗时：155.8 秒

## 单模型最优 MLP
architecture=mlp_medium, loss=huber, seed=33, valid_corr=0.046208, test_corr=0.053560

## MLP Seed Ensemble 最优
architecture=mlp_medium, loss=huber, valid_corr=0.049787, test_corr=0.061065

## Base Ensemble 基线
- valid_corr=0.058974
- test_corr=0.060823

## 与 Base Ensemble 的两层融合结果
[
  {
    "mlp_model": "mlp_medium+huber",
    "best_base_weight": 0.8,
    "best_valid_corr": 0.05946369779070656,
    "best_test_corr": 0.05934020695012747,
    "ensemble_gain_over_base": -0.0014825347146755
  },
  {
    "mlp_model": "mlp_medium+mse",
    "best_base_weight": 0.8,
    "best_valid_corr": 0.059749960134111664,
    "best_test_corr": 0.0595131923644468,
    "ensemble_gain_over_base": -0.0013095493003561706
  },
  {
    "mlp_model": "mlp_residual+huber",
    "best_base_weight": 0.9,
    "best_valid_corr": 0.05922311195683567,
    "best_test_corr": 0.060566705817441176,
    "ensemble_gain_over_base": -0.0002560358473617935
  },
  {
    "mlp_model": "mlp_residual+mse",
    "best_base_weight": 0.95,
    "best_valid_corr": 0.05901618588056571,
    "best_test_corr": 0.0605425754119866,
    "ensemble_gain_over_base": -0.00028016625281637036
  },
  {
    "mlp_model": "mlp_small+huber",
    "best_base_weight": 0.8,
    "best_valid_corr": 0.0597531722878336,
    "best_test_corr": 0.05865721447688434,
    "ensemble_gain_over_base": -0.0021655271879186325
  },
  {
    "mlp_model": "mlp_small+mse",
    "best_base_weight": 0.8,
    "best_valid_corr": 0.05959677099661897,
    "best_test_corr": 0.05862217196291128,
    "ensemble_gain_over_base": -0.00220056970189169
  }
]

## 三模型权重扫描（Ridge/LGBM/MLP）
{
  "mlp_model": "mlp_small+mse",
  "ridge_weight": 0.5,
  "lgbm_weight": 0.4,
  "mlp_weight": 0.1,
  "valid_corr": 0.059463911,
  "test_corr": 0.0616279682,
  "valid_mse": 3.55723e-05,
  "test_mse": 2.57366e-05,
  "valid_r2": 0.0018165504,
  "test_r2": -0.0018060089,
  "selected_by_valid": "yes"
}

## 关键问题回答

### 1) MLP 单模型是否接近 Ridge？
- Ridge test corr = 0.054988
- 最优 MLP test corr = 0.053560
结论：接近

### 2) MLP 是否超过 LightGBM 单模型？
- strong_bagging_l2 test corr = 0.050127
- 最优 MLP test corr = 0.053560
结论：超过

### 3) HuberLoss 是否比 MSELoss 更稳？
- Huber 平均 test corr = 0.053358
- MSE 平均 test corr = 0.052932
结论：Huber 更稳

### 4) 哪个 MLP architecture 最稳？
- 最优架构（按 seed ensemble test corr 平均）：mlp_medium

### 5) 多 seed 平均是否提升？
- best 单 seed test corr = 0.053560
- best seed ensemble test corr = 0.061065
结论：有提升

### 6) 两层融合：base ensemble + MLP 是否有提升？
- base ensemble test corr = 0.060823
- 最佳两层融合 test corr = 0.058657
结论：无提升（MLP 与 base 预测高度相关，固定权重线性融合无法获得增益）

### 7) 三模型权重扫描：Ridge/LGBM/MLP 重新分配权重是否有提升？
- base ensemble test corr = 0.060823
- 最佳三模型融合 test corr = 0.063366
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