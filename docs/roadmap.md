# classML 项目路线图

## 总目标
保持 `python meow.py` 作为唯一入口，在 `classML` 内实现一个可复现、可解释、可扩展的分钟级股价预测 pipeline，目标变量为 `fret12`。

## 阶段一：Core Feature Pipeline

### 目标
- 新增 `src/` 模块化管线。
- 支持 `quick/full` 模式。
- 支持按时间切分训练、验证和本地测试。
- 自动输出 MSE、Pearson Corr、R2。
- 自动生成实验记录 `experiments/exp001_core_feature_pipeline.md`。
- 实现 Ridge、LightGBM 和 `0.8 * LGBM + 0.2 * Ridge` ensemble。
- 一次性实现核心微观结构特征。

### 时间切分
- Train: 2023-06-01 ~ 2023-11-15
- Valid: 2023-11-16 ~ 2023-11-30
- Local Test: 2023-12-01 ~ 2023-12-31

### features-v1
- 价格收益
- 波动率
- 盘口
- 成交流
- add/cxl 订单流
- rolling
- ewm
- 横截面 rank/zscore
- 少量交叉特征

### quick/full
- quick：少量日期用于快速跑通和调试。
- full：完整时间范围，用于正式实验。

## 阶段二：Feature Validation & Enhancement

### 目标
把“特征做出来了”升级成“知道哪些特征真的有用”。

### 重点工作
- feature group ablation
- 单因子 IC / ICIR
- LightGBM feature importance
- 删除无效或不稳定特征
- 加少量更深盘口、VWAP、盘口斜率增强特征

## 阶段三：Innovation & Model Ensemble

### 目标
冲创新分并尝试最后提分。

### 方向
- LLM-assisted factor mining
- 多 seed LightGBM ensemble
- MLP 小模型
- LSTM 小实验

## 文档约定
- `docs/README_PROJECT.md`：项目总说明，pipeline 跑通后再补。
- `docs/versions/`：阶段版本说明，pipeline 跑通后再补。
- `experiments/exp001_core_feature_pipeline.md`：阶段一实验记录，pipeline 会自动生成。
