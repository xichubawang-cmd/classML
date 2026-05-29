# Stage 3A 计划：MLP 表格模型探索与融合（full-lite）

本文用于团队同步与复现：说明 Stage 3A 为什么做、做什么、怎么做、看哪些输出、如何判断是否纳入最终模型。Stage 3A 定位为“模型探索”，不替代 Stage 2 的主线结论。

## 0. 背景与目标

Stage 2 已收口：

- 主特征集：`final_enhanced_no_cs_interactions`（约 63 维）
- 最稳单模型：`Ridge`
- 辅助模型：`LightGBM strong_bagging_l2`（作为 Ridge 的稳定非线性补充）
- 最强候选：`Ridge + LightGBM` ensemble（LGBM 权重约 0.4 更稳）

Stage 3A 选择做 MLP 的理由：

- 不需要改特征工程，不需要序列建模，能直接复用现有 63 维稳定特征。
- 验证是否存在 Ridge/LGBM 没充分利用的非线性结构。
- 即使 MLP 单模型一般，也评估其是否对 Ridge+LGBM 有互补增益。
- 若无增益，也可作为报告中的合理探索（说明尝试过 NN 并基于验证结果取舍）。

Stage 3A 要输出的核心判断：

- MLP 单模型是否接近 Ridge？是否超过 LGBM 单模型？
- HuberLoss 是否比 MSELoss 更稳？
- seed 平均是否提升稳定性？
- MLP 是否能提升现有 `Ridge + LGBM` 融合？
- 是否推荐把 MLP 纳入最终 Stage 3 ensemble？

## 1. 强约束（必须遵守）

1. 不新增任何特征。
2. 不重算 H5。
3. 不做 LSTM/序列模型。
4. 不做 full/full-lowmem（只做 `MEOW_MODE=full-lite`）。
5. 不改 Stage 2 既有结果口径。
6. 必须读取 Stage 2B/2C 的 cache。
7. 只使用 `final_enhanced_no_cs_interactions` 特征集。
8. `feature_cols` 不能包含 `fret12`。
9. 缺失值填充只能用 train 统计量；valid/test 不得参与。
10. `StandardScaler` 只能 fit train；valid/test 仅 transform。
11. test 只用于最终报告，不能用于选择模型/权重。
12. `outputs/` 与 `cache/` 不进 Git。
13. 代码必须能在 `pytorch_env` 下运行；GPU 不可用时必须可 CPU 跑通。
14. 不破坏 `meow.py` 已有 `stage1 / stage2a / stage2b / stage2c` 入口。

## 2. 数据输入与特征列

数据来源：只读 cache，不重算特征。

- 优先读取：`cache/stage2b/full-lite/`（train/valid/test pkl + feature_cols + meta）
- 特征列：使用 Stage 2C 确认的 `final_enhanced_no_cs_interactions`（约 63 维）

数据处理流程（必须一致）：

1. 从 cache 读取 train/valid/test DataFrame（包含 meta + target + feature columns）。
2. target：`fret12`。
3. `inf -> NaN`。
4. 在 train 上计算每列 median 作为 fill value；若列 train 全 NaN，填 0。
5. valid/test 使用 train 的 fill value。
6. 在 train 上 fit `StandardScaler`，valid/test 仅 transform。
7. 转 torch tensor。
8. 保留 meta：`symbol`, `date`, `interval` 用于输出预测对齐。

## 3. 入口与文件结构

新增：

- `src/stage3_mlp.py`

修改：

- `meow.py` 增加 `MEOW_STAGE=stage3_mlp` 分流（默认行为不变）。

运行方式（PowerShell）：

```powershell
$env:MEOW_STAGE="stage3_mlp"
$env:MEOW_MODE="full-lite"
F:\anaconda3\envs\pytorch_env\python.exe meow.py
```

cache 缺失时：

- 明确提示先跑 `MEOW_STAGE=stage2b` / `MEOW_STAGE=stage2c`
- 不允许静默回退到重算 H5

## 4. MLP 实验矩阵

原则：不要只做 1 个 MLP；要有结构对比 + loss 对比 + seed 稳定性。

架构（3 个）：

1. `mlp_small`
   - hidden_layers: `[128, 64]`
   - dropout: `0.10`
   - activation: `SiLU`
   - batch_norm: `True`

2. `mlp_medium`
   - hidden_layers: `[256, 128, 64]`
   - dropout: `0.15`
   - activation: `SiLU`
   - batch_norm: `True`

3. `mlp_residual`
   - hidden_dim: `128`
   - residual_blocks: `2`
   - dropout: `0.10`
   - activation: `SiLU`
   - batch_norm: `True`
   - 如实现风险较高可降级为 `mlp_wide`：`[512, 128]`, dropout `0.20`

Loss（2 个）：

- `MSELoss`
- `HuberLoss`

Seeds（3 个）：

- `11`, `22`, `33`

总训练次数：

- `3 architectures × 2 losses × 3 seeds = 18 runs`

## 5. 训练设置（建议）

- optimizer: `AdamW`
- lr: `1e-3`
- weight_decay: `1e-4`
- batch_size: `4096` 或 `8192`（视内存/显存）
- max_epochs: `80`
- early_stopping_patience: `8`
- monitor: `valid_corr`（maximize）
- gradient_clip_norm: `1.0`

每 epoch 至少记录：

- train_loss
- valid_loss
- valid_corr
- valid_mse
- valid_r2

早停必须使用 valid，不得看 test。

## 6. 输出文件（必须生成）

1. 单模型对比：

- `outputs/stage3a_mlp_model_compare.csv`
  - architecture, loss, seed, best_epoch
  - valid_mse/corr/r2
  - test_mse/corr/r2
  - valid_test_gap
  - status, error_message

2. 逐样本预测（valid/test）：

- `outputs/stage3a_mlp_predictions.csv`
  - split, symbol, date, interval, y_true
  - architecture, loss, seed
  - pred_mlp

3. seed ensemble（同架构+loss 的 3 seed 平均）：

- `outputs/stage3a_mlp_seed_ensemble_compare.csv`
  - architecture, loss, num_seeds
  - valid_corr, test_corr, valid_test_gap

4. 三模型融合扫描（可选但推荐）：

- `outputs/stage3a_three_model_ensemble_compare.csv`
  - ridge_weight, lgbm_weight, mlp_weight（和为 1）
  - valid/test metrics
  - selected_by_valid

说明：`outputs/` 只用于本地分析，不进 Git。

## 7. 融合评估设计

基础融合（来自 Stage 2C 主线）：

- `base_ensemble = 0.6 * pred_ridge + 0.4 * pred_lgbm_strong_bagging_l2`

测试 MLP 是否能提升 base_ensemble（两层融合）：

- `final_pred = a * base_ensemble + (1 - a) * pred_mlp`
- `a ∈ {0.7, 0.8, 0.9, 0.95}`（即 MLP 权重 `{0.3, 0.2, 0.1, 0.05}`）

权重选择规则：

- 只能用 valid_corr 选最佳权重。
- test 只做最终报告，不参与选择。

## 8. 实验记录（必须中文）

新增：

- `experiments/stage_3/exp006_stage3a_mlp_baseline.md`

报告必须回答：

1. MLP 单模型是否接近 Ridge？
2. MLP 是否超过 LightGBM 单模型？
3. HuberLoss 是否比 MSELoss 更稳？
4. 哪个 architecture 最稳？
5. 多 seed 平均是否提升？
6. MLP 是否提升 Ridge+LGBM base ensemble？
7. 是否推荐把 MLP 加入最终 Stage 3 ensemble？
8. 若不推荐，原因是什么（相关性过高/互补性不足/不稳等）？
9. 下一步建议：继续表格（full-lowmem）还是转 LSTM？

参考线（来自 Stage 2C）：

- Ridge test corr ≈ 0.054988
- Ridge+LGBM（strong_bagging_l2）ensemble mean test corr ≈ 0.06038

## 9. 成功标准

Stage 3A 完成后应能给出清晰结论：

- MLP 单模型价值：是否接近 Ridge、是否超过 LGBM
- MLP 互补价值：是否能提升 Ridge+LGBM ensemble
- 是否推荐纳入最终 ensemble（推荐与否都可以，但必须有证据）

