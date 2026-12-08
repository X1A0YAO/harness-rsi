# Harness-RSI

**[12 月 8 日实验日志](research/LOGS-20261208.md)** · 冻结对照与共享诊断已完成，联合训练已切换到 Mentor 自主选课。下文保留 12 月 7 日快照。

**研究快照 · 2026-12-07 · DBBench · Qwen3.5-4B**

在固定推理预算下，模型能否反复改进调用 Solver 的 Python 程序？用 RLOO 更新 Engineer，能否让它以更少的搜索和训练成本找到可迁移的修改？

[实验结果与证据](research/README.md) · [下一步计划](research/NEXT.md) · [20 轮明细](research/ROUNDS.md) · [冻结对照进度](research/frozen/MATCH.csv)

## 当前发现

20 轮中，Engineer 实际更新 9 次，Harness 继承 3 次。在同一批 18 道新题上，初始、第五轮和最终程序分别答对 **4、9、10 道**，Solver 调用分别为 **57、40、39 次**。

首次继承发生在首次更新之前。固定同一父程序重新提议时，初始和训练后 Engineer 都未找到更好的版本。已有证据支持程序可以递归修改，RLOO 能否稳定提高修改能力仍待验证。

## 如何核对

在仓库根目录运行 `python research/verify.py`。只需 Python 3.10+ 标准库，无需 GPU。脚本从发布的逐题结果复算主要统计，核对奖励、参数更新记录和源码继承链。正式测试集仍封存。

## 历史资料

本次发布以 `research/` 为当前研究入口。根目录的早期报告、模拟、调查笔记和论文复现均为历史资料。已从默认分支移除早期 S-CLOO、PPO 与信用分配试验的旧任务书和入口脚本。旧报告中引用这些文件时请在[归档分支](https://github.com/X1A0YAO/harness-rsi/tree/archive/pre-dbbench-20261207)查看完整目录。旧版发布清单仅对应其原始快照。
