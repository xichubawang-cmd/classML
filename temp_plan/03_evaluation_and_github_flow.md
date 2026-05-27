# 评判方式与 GitHub 协作流程（课程项目版）

## 1. 最终评判指标怎么搞
老师给的三项指标等权：
- MSE（越小越好）
- Pearson Correlation（越大越好）
- R2（越大越好）

常见理解：
- Pearson 更关注“方向与线性同动性”。
- MSE 更关注“数值误差绝对大小”。
- R2 看相对方差解释能力（可能出现负值）。

项目目标不是极高准确率，而是稳定提升相关性并控制误差。

## 2. 实验记录最低要求
每次实验写入 `experiments/exp_log.md`：
- 实验目标
- 日期范围（train/valid）
- 特征列表
- 模型与参数
- Pearson / R2 / MSE
- 结论与下一步

## 3. GitHub 协作流程（你当前一个人也照走）
1. 先确认分支与状态：
   - `git branch`
   - `git status`
2. 在功能分支开发（不要在 main 直接改）。
3. 只 add 当前任务文件（不要 `git add .`）。
4. 写清晰 commit message。
5. push 远程功能分支后提 PR 合并到 main。

## 4. 你当前分支建议
- 当前已在 `feat/new-pipeline`。
- 可继续在此分支推进“清洗 + 特征 + Ridge 对照”。
- 若要并行做 LightGBM，建议从当前分支再切 `feat/lightgbm-model`。

## 5. 运行与验收底线
- 最终入口不变：`python meow.py`。
- 每次改动后先跑小日期范围，确认无内存爆炸再扩展。
- 不提交数据文件和大缓存文件。
