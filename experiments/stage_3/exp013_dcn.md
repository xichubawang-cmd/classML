# Exp 013 - Deep & Cross Network (DCN)

## 模型介绍
DCN (Google 2017) 专为表格数据设计：
- **Cross Network**: 自动学习特征交互（替代人工设计的 ret×imbalance 等）
- **Deep Network**: 传统 MLP 非线性变换
- 本实现属于[你的名字]的独立贡献

## DCN 各配置对比
- DCN-L2: test=0.062923
- DCN-L4: test=0.013063
- DCN-L6: test=0.010809
- DCN-L4-Wide: test=0.005416

## 最优 DCN
- DCN-L2: test=0.062923

## 融合结果
| 模型 | Test Corr |
|---|---|
| Ridge | 0.055448 |
| LGBM | 0.049026 |
| Base (Ridge+LGBM) | 0.060396 |
| DCN (DCN-L2) | 0.062923 |
| **Ridge+LGBM+DCN (R=0.50+L=0.20+D=0.30)** | **0.064503** |
| **提升** | **+0.004108** |
| 耗时 | 4825s |