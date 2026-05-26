# Copilot 第一轮实现检查记录

更新时间：2026-05-26

## 当前阶段

当前处于：

- 阶段一 `Core Feature Pipeline`
- 状态为“Copilot 已产出可运行初稿，人工已做第一轮关键修订，下一步准备做 full 压测和工程收口”

当前分支：

- `feat/new-pipeline`

GitHub 管理范围：

- 只管理 `MLall/classML`

## 当前已完成内容

Copilot 已完成第一版主干实现：

- 保持 `python meow.py` 为入口
- 新增 `src/` 模块化管线
- 新增 `quick/full` 配置
- 实现 HDF5 数据读取
- 实现 features-v1 主体
- 实现 Ridge / LightGBM / ensemble
- 自动生成实验记录
- 新增最低要求文档 `docs/roadmap.md`

已存在的主要文件：

- `meow.py`
- `src/config.py`
- `src/data.py`
- `src/features.py`
- `src/models.py`
- `src/evaluator.py`
- `src/pipeline.py`
- `docs/roadmap.md`
- `experiments/exp001_core_feature_pipeline.md`

## quick 模式验证情况

已使用 `pytorch_env` 复跑 `python meow.py`。

结论：

- `quick` 模式可以跑通
- HDF5 读取正常
- 特征生成正常
- Ridge / LightGBM / ensemble 可以训练和输出指标
- 实验记录可以自动生成

说明：

- `quick` 只说明流程通了，不代表最终效果
- `full` 模式尚未完成压力测试

## 人工第一轮修订内容

### 1. Ridge 预处理修正

文件：

- `src/models.py`

修订内容：

- Ridge 改为“训练集缺失值填充 + `StandardScaler` + Ridge”

原因：

- 原始实现直接在原始特征上拟合 Ridge，不符合阶段一文档要求
- 金融特征量纲差异较大，线性 baseline 不做标准化不可靠

### 2. 价格形态特征公式对齐

文件：

- `src/features.py`

修订内容：

- `oc_return = (lastpx - open) / open`
- `close_to_high = (high - lastpx) / midpx`
- `close_to_low = (lastpx - low) / midpx`

原因：

- Copilot 初稿部分使用了 `midpx` 代替 `lastpx`
- 与既定方案不一致

### 3. rolling 第二类变量补齐

文件：

- `src/features.py`

修订内容：

为以下数量/金额/深度类变量补充 rolling `mean/std/sum`：

- `trade_total_qty`
- `trade_total_turnover`
- `log_trade_qty`
- `log_trade_turnover`
- `depth_5`
- `depth_money_5`

原因：

- 初稿 rolling 更偏向方向/压力类变量
- 与文档中“两类 rolling 变量”的设计不完全一致

### 4. 实验记录格式修正

文件：

- `src/pipeline.py`

修订内容：

- 修正自动生成 markdown 的多余缩进
- 让实验记录更适合队友阅读和后续报告整理

### 5. local test 评估口径修正

文件：

- `src/pipeline.py`

修订内容：

- 移除“先用 train 评 valid，再用 train + valid 重训后评 test”的默认逻辑
- 当前 valid / local test 都使用 train split 训练出的模型评估

原因：

- 第一阶段当前目标是做统一口径的本地验证
- 避免 local test 指标和 valid 指标不可比

## 当前仍然存在的重点事项

### 1. full 模式尚未验证

这是当前最重要的下一步。

需要确认：

- 是否能完整跑完
- 内存是否可接受
- 运行时长是否可接受
- 特征数量是否过大

### 2. LightGBM 参数仍偏 quick 版

当前更像“快速可跑参数”，未必适合作为 full 正式实验参数。

后续建议：

- quick 保持快跑参数
- full 使用更稳健参数

### 3. Ridge 仍可能有共线性警告

已观察到 `LinAlgWarning`。

这不阻止当前阶段继续推进，但说明：

- 特征共线性较强
- 后续阶段二做特征筛选和消融是有必要的

### 4. 目录清理待确认

当前有一个 `rubbish/` 目录，看起来不是正式交付目录。

后续要决定：

- 是否删除
- 是否迁移
- 是否完全不提交

## 下一步建议

下一步不要继续大改方案，而是让 Copilot 做“第二轮工程收口”：

1. 跑 `full`
2. 记录 full 模式耗时、内存、指标
3. 如果运行压力大，优先减少 rolling/ewm 窗口，不删除核心特征组
4. 区分 quick/full 的 LightGBM 参数
5. 检查 `rubbish/` 是否应排除在提交之外
6. 更新 `experiments/exp001_core_feature_pipeline.md`

## 当前结论

当前版本不是最终提交版，但已经不是空壳：

- 方向正确
- 入口兼容
- 核心 pipeline 已经搭起来
- quick 已跑通
- 关键偏差已做第一轮人工修正

现在最合适的工作流是：

- 让 Copilot 继续做 full 压测和工程收口
- 再由人工做第二轮 review 和最终验收
