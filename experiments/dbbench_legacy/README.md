# 早期 DBBench 联合训练对照

[paired.csv](paired.csv) 按题目和种子对齐两个 20 轮实验的末评。只保留题号、类别、seed 和三个状态的二值成绩。两个实验都更新 Solver 与 Engineer，Mentor 冻结后逐轮决策。

| 重复使用的开发集 | 初始 S0H0 | 4 份候选，ρ = 1 | 8 份候选，ρ = 0.5 |
|---|---:|---:|---:|
| `final`，16 题 | 0 | 3 | 3 |
| `new`，18 题 | 4 | 8 | 9 |

`S0H0` 为初始 Solver 与初始 Harness，`S20H20` 为各自训练结束时的 Solver 与保留的 Harness。两个实验分别来自 `dbbench-neutral-joint20-v1-resume3` 和 `dbbench-neutral-k8-half20-v1`。中断恢复沿用旧状态。候选数、基线系数、后续课程和程序历史都可能不同。本表不支持把分差单独归因给候选数或 ρ。

固定 Solver 的另一组对照见 [冻结与训练 Engineer 报告](../../research/frozen/REPORT.md)。这些数据库实验和 [Pi 终端实验](../pi_tb41/) 的程序、任务与预算不同。
