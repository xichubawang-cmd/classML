# classML 临时方案总览（new-pipeline）

> 当前以 `temp_plan/06_master_roadmap_v2.md` 作为项目主路线定版文档。

## 目标
- 保持项目主入口为 `python meow.py` 可运行。
- 阶段一直接构建“强 baseline”：核心特征一次性到位 + Ridge/LGBM/Ensemble 结果产出。
- 阶段二聚焦特征验证与筛选，阶段三聚焦创新与模型增强。
- 每次实验同步写入 `experiments/exp_log.md`。

## 当前事实
- 当前开发分支：`feat/new-pipeline`（不在 main 直接开发）。
- 数据路径：`G:/claude-code-workspace/MLall/data`，按交易日存储 `.h5` 文件。
- 老师 baseline 已可跑通，小范围验证已完成。
- 全量拼接曾出现内存问题，需要分批训练/分段特征计算。

## 执行原则
- 不做无意义重构，不改入口风格。
- 只提交任务相关代码，不提交数据与模型缓存。
- 任何 commit/push 前先确认 `git branch` 与 `git status`。

## 阶段拆解（定版）
1. 阶段一：Core Feature Pipeline
2. 阶段二：Feature Validation & Enhancement
3. 阶段三：Innovation & Model Ensemble

详细特征清单、阶段边界和实现注意事项见：
- `temp_plan/06_master_roadmap_v2.md`

## 推荐本周节奏
- Day 1: 定稿特征清单 + 清洗规则 + 小样本跑通。
- Day 2: Ridge v1/v2 特征对照，筛掉无效特征。
- Day 3: LightGBM 首轮参数扫描，和 Ridge 比较。
- Day 4: 补报告图表（因子解释、指标变化、失败尝试）。
