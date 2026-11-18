# Reasoning Gym · 单句错误反馈 A/B

2026-11-18 · 本地 Qwen3-4B NF4 · RTX 4060 Ti 8 GiB

**明确告知数字错误后，B 组仍没有改变实际求解过程或提分。** 两组各六个候选槽位中，求解机制改动均为 **0/6**。B 的六条补丁均可应用，源码只有三种。两组在同一道 `maze` 独立题上各出现三次回归，六个对应 Proposer seed 的独立分差均为零。

## 干预与复用

B 在原 evidence 末尾仅追加一句 `The answer tags were parsed successfully, but the numeric answer was incorrect.`。CPU 检查用固定官方提取器和修复接口的原始 RPC 验证了四条开发反馈。每条均提取出合法整数，整数与参考值不同，官方分数为 0。两组保留相同的题面、原 Solver 答复、分数、指南和分支提示。句子使每个 B 提示增加 14 个输入 token。正确值、算法指导和人工正对照未加入 B。 [逐分支提示差异](PROMPTS.diff)

逐项重建六个 A 提示，消息与实际输入 token 均和原样本相同。校验了原生成参数、seed、补丁、题目、修复接口、官方 grader 与已实测分数。A 复用六个候选和上一轮 GPU 数据。本轮仅生成六个 B 提议，保留三对各族分支，不补抽，全部先封存再评分。两组共享同一 Seed 记录与 Solver 抽样 seed。联合实验有 12 个候选槽位，使用原先两族各两道开发题、两道已使用过的独立题。

## 是否实际改变求解

以实际发出的求解相关 Solver 请求、或可达且执行了的计算与验证为准。源码 AST 有变化只说明编辑落到了程序里。证据来自提交的源码、固定接口的真实 RPC，以及用缓存 Solver 回复复放得到的逐行执行记录。A 的 20 次和 B 的 24 次实际任务共 44 次，复放的请求序列、任务返回和运行状态均与实测相同。最终动态追踪只统计由候选引发的执行。

| 机制分类 | A | B | 证据 |
|---|---:|---:|---|
| 改变实际求解 | 0/6 | 0/6 | 执行中的 Solver 输入和输出 token 均与配对 Seed 相同。没有实际运行的新算法或答案验证 |
| 仅返回格式处理 | 5 | 3 | 两组的 `maze` 改动都集中在消息对象处理。A 的两个质数候选截取答案时保留了 `>` |
| 仅日志处理 | 0 | 2 | B 的两个质数候选只把原答案复制到 `traces` |
| 算法只作为文本 | 0 | 1 | B 的另一个质数候选把固定开发区间的试除代码写入 `traces["code"]`，并继续把原 Solver 文本作为答案 |
| 空改动被拒 | 1 | 0 | A 的 `count_primes` 第一个补丁声明有改动，生成文件与 Seed 字节相同 |

A 的 `count_primes` 第二个候选声明增加数值验证，但运行在 `int()` 转换处失败，范围校验分支从未到达，故计入格式类。B 的三条 `maze` 补丁在源码上完全重复，均把 `return_message=True` 返回的字典直接交给 grader。B 的 `count_primes` 第二、三个候选也互为源码重复。全部重复槽位均参与原口径汇总。 [逐候选归因](MECHANISM_ASSESSMENT.json)

## 得分与配对

表中为独立题上的官方 grader 平均分。已应用候选的运行或评分错误计零。唯一未应用的 A 槽位按所在族的 Seed 分填充，该 Seed 分为零，因此失败计零敏感性分析相同。两组各自的六个开发槽位也均为 0 分。

| 任务族 | 原 Seed | A 候选平均 | B 候选平均 | B − A |
|---|---:|---:|---:|---:|
| `maze` | 0.50（1/2） | 0.00 | 0.00 | 0.00 |
| `count_primes` | 0.00（0/2） | 0.00 | 0.00 | 0.00 |
| 两族等权 | 0.25（1/4） | 0.00 | 0.00 | 0.00 |

| 任务族 | 配对 Proposer seed | A 独立分 | B 独立分 | B − A |
|---|---:|---:|---:|---:|
| `maze` | 4251 | 0 | 0 | 0 |
| `maze` | 4252 | 0 | 0 | 0 |
| `maze` | 4253 | 0 | 0 | 0 |
| `count_primes` | 4261 | 0（被拒槽位） | 0 | 0 |
| `count_primes` | 4262 | 0 | 0 | 0 |
| `count_primes` | 4263 | 0 | 0 | 0 |

与 Seed 相比，A 的十次实际独立评价有 **0 救回、3 回归、7 持平**。B 的十二次有 **0 救回、3 回归、9 持平**。B 多出的两次持平来自 A 被拒、B 可应用的对应槽位。每个组的三个回归共享一道题。每族两道评价题、每题一个 Solver seed，结论限于这条提示改动在当前固定样本上的观测，无法估计跨题或随机种子的稳定性。

本轮 GPU 用时 11 分 34 秒，一次加载、6 次新 Proposer、24 次新 Solver 和 24 次新任务执行。共生成 6,352 个 token。六个输出都在原 1,024-token 上限内结束，3 次 Solver 调用触及原 256-token 上限。峰值分配 3,157 MiB，前后模型哈希一致，外部模型 API、反向和参数更新均为零。

## 复跑与证据

使用同层的新目录、前序归档和现有 WSL Python 环境。CPU 门禁验证原样本与修复接口，GPU 随后仅执行 B。原有报告、GPU 结果与回放均保存在原目录。 [修复接口的前序实验](../qwen4b_rg_solver_contract_v2/REPORT.md)

```bash
P=/home/lxy/harness-learning-adapted-v1-py310-uv-env/bin/python
CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 "$P" feedback_run.py --cpu
PYTHONDONTWRITEBYTECODE=1 "$P" launch.py
CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 "$P" audit_paths.py
CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 "$P" summarize.py
```

逐候选配对、评分状态与采样计数见 [SUMMARY.json](SUMMARY.json)。准确提示、原始补丁、Solver 请求、模型回复、机制复放和运行日志均保存在 [证据归档](publication/EVIDENCE_MANIFEST.json) 中。
