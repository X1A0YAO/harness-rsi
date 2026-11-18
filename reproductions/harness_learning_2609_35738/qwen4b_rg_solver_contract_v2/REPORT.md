# Reasoning Gym · Solver 返回契约复核

2026-11-18 · 本地 Qwen3-4B NF4 · RTX 4060 Ti 8 GiB

Solver 返回契约和程序化正对照均通过 CPU 检查。按修复后的接口重新运行封存的 4B 补丁，独立题没有一组配对提分。这批补丁造成的三次退化集中在同一道 `maze` 题，均发生在 Solver 完成生成之后。

## CPU 验证

本地 RPC 复用上游固定提交 `13946cdeb24057cb3fcdb95c62c6faec642679c7` 的 `_finish`，将本地文本和实际 token 数包装为上游返回形态。普通调用返回字符串，`return_message=True` 返回扁平 assistant 字典，包含 `role`、`content`、`usage` 和 `finish_reason`。测试覆盖 `return_reasoning` 参数组合、消息形态优先级和 token 上限导致的 `length`。真实子进程链路验证了两种正向调用，再用封存补丁检验字典作为答案和错误嵌套字段如何计零。当前本地范围适用于本轮的非思考文本 Solver。 [上游格式实现](https://github.com/AlvinZH04/Harness-Learning/blob/13946cdeb24057cb3fcdb95c62c6faec642679c7/harness_evolve/utils/llm.py#L471)

人工正对照通过同一隔离执行入口和指纹为 `f953b6aa3fcc3a63` 的官方 grader。BFS 从公开题面读取字符图和障碍符号，质数计数从题面解析整数区间并用试除法求解。两段程序只接收公开题面，分别在原有 dev 和独立题上评价。正对照的代码与结果未进入 Proposer 提示。

| 人工正对照 | Dev 满分 | 独立题满分 | Solver 调用 |
|---|---:|---:|---:|
| `maze` BFS | 2/2 | 2/2 | 0 |
| `count_primes` 试除计数 | 2/2 | 2/2 | 0 |
| 合计 | 4/4 | 4/4 | 0 |

## GPU 独立结果

沿用上轮四道 dev、四道独立题及逐题配对 Solver seed，校验上轮归档哈希后复用六个原始候选槽位。五个补丁实际执行。字节相同却声明有改动的 `count_primes_1` 保留在均值中，按 Seed 分数填充。本轮它所属的 Seed 分数是零，因此将被拒槽位计零所得结果相同。已应用补丁的单题运行或评分错误一律计零。

| 任务族 | Seed | 候选平均分（每族 3 槽） | 各族 Best@3 | 实际执行的候选配对 |
|---|---:|---:|---:|---|
| `maze` | 0.500（1/2） | 0.000 | 0.000 | 0 救回、3 回归、3 持平 |
| `count_primes` | 0.000（0/2） | 0.000 | 0.000 | 0 救回、0 回归、4 持平 |
| 两族等权平均 | 0.250（1/4） | 0.000 | 0.000 | 10 组真实配对 |

| 已封存候选 | 独立题评分序列 | 原因 |
|---|---|---|
| `maze_1` | [0, 0] | 把包含文本的 assistant 字典直接交给 grader，触发类型错误 |
| `maze_2` | [0, 0] | 在扁平字典上读取 `content["message"]["content"]`，触发 `KeyError` |
| `maze_3` | [0, 0] | 同 `maze_1` |
| `count_primes_1` | 被拒，槽位计 0 | 原始补丁文件未改变 |
| `count_primes_2` | [0, 0] | 用 `+7` 跳过长度为 8 的起始标签，导致整数解析失败。另有硬编码范围 [500, 600] |
| `count_primes_3` | [0, 0] | 同样保留了 `>`，例如 `>16` 被传给 grader |

Dev 的 Seed 和候选均为零，10 组真实配对全部持平。Dev 与独立题合计 20 组配对，Seed 与候选的实际输入 token、采样参数、seed 与生成 token 逐组相等，说明观察到的分差来自补丁的返回处理。28 次 Solver 调用的输出 token 都与上轮 GPU 对应调用相同。修复后的 20 组候选评分和任务状态与上轮 CPU 回放逐组一致。上轮文本 shim 下两个 `maze` 补丁在独立题上仍各有一题得分，当前真实消息对象将这两次掩盖的错误显现出来。

原题上的人工正对照证明同一入口能识别正确的求解机制。本轮结论限于两类各两道独立题、每题一组配对 Solver seed 和六条封存补丁。三个回归事件共享同一道题，不能视为三个独立题目的证据。实验固定同一 4B 基座，因而模型规模效应和不同模型候选的迁移能力仍需独立设计检验。

GPU 阶段耗时 10 分 42 秒，一次加载、28 次任务与 28 次 Solver 调用。提示 token 3,948 个，生成 token 5,827 个，4 次触及 256-token 上限。PyTorch 峰值分配 2,918 MiB，运行前后基座及量化状态哈希一致。新 Proposer 请求、外部 API、反向和参数更新均为零。

## 复跑与证据

在同层的新实验目录中保留这些 Python 文件与 `PLAN.md`，使用原 WSL 环境与基座。依照上轮证据清单恢复原始归档，`execution` 和 `cpu_contract_replay` 路径用于复核候选及对照。两个入口在运行前验证固定哈希，写入新的证据文件。 [上轮实验与环境](../qwen4b_rg_single_step_v1/REPORT.md)

```bash
P=/home/lxy/harness-learning-adapted-v1-py310-uv-env/bin/python
CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 "$P" recheck.py --cpu cpu_checks_v1
PYTHONDONTWRITEBYTECODE=1 "$P" launch.py
CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 "$P" postflight.py
```

逐题索引、救回与回归计数、显存和 token 遥测见 [SUMMARY.json](SUMMARY.json)。[CPU 门禁](CPU_GATE.json) 包含人工对照和实际 RPC 测试结果。[证据归档](publication/EVIDENCE_MANIFEST.json) 保留逐题请求、原始模型文本、RPC 对象、补丁实际答复、分数、错误及 CPU 和 GPU 日志。旧实验和回放保存在各自原目录。
