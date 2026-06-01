# Exp 016 - 融合结果 (从缓存)

## 各模型独立表现

| 模型 | Test Corr |
|---|---|
| CatBoost | 0.041684 |
| DCN_DCN-L2-D256 | 0.066626 |
| ElasticNet | nan |
| GatedMLP | 0.042434 |
| LGBM | 0.049688 |
| MLP_MLP-Shallow-Wide | 0.068457 |
| RandomForest | 0.037294 |
| Ridge | 0.055448 |

## 最优融合
- test=0.068630
- gain=+0.007870
- 权重: {'Ridge': np.float64(0.3), 'LGBM': np.float64(0.1), 'MLP_MLP-Shallow-Wide': np.float64(0.25000000000000006), 'DCN_DCN-L2-D256': np.float64(0.3499999999999999)}
- 耗时: 12.3s