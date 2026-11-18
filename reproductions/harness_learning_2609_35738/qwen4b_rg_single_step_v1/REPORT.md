# Harness Learning · Reasoning Gym 单步 Base 复现小试

2026-11-18 · RTX 4060 Ti 8 GiB · 本地 Qwen3-4B NF4

**结论：流程跑通，独立题上没有观察到补丁收益。** 六条候选有五条通过静态检查并改变可达 Python AST。实际执行的 20 组 Seed–候选配对中，Solver 输入和 Solver 生成文本均逐组相同。按上游消息返回契约回放后，五条已应用候选在十次独立题评估中合计 0 次满分，Seed 在四道独立题上得到 1 次满分。基础模型能产出可应用代码，这批修改集中在返回值处理，未出现改变求解过程的修改。

## 独立评分

每类有两道独立题和三个候选槽位。使用官方部分分 grader，本次实际分数只出现 0 和 1。Mean 与 Best 均计入全部候选槽位。未应用的编辑按该类 Seed 分填充，已应用编辑的单题运行错误计零。未应用槽位改计零时表中所有数字相同，因为唯一未应用编辑所属的 Seed 分为 0。Best@3 使用独立题分数作为事后上界。

| 任务族 | Seed | 本地原始 Mean | 本地原始 Best@3 | 上游返回契约回放 Mean | 上游返回契约回放 Best@3 |
|---|---:|---:|---:|---:|---:|
| `maze` | 0.500 (1/2) | 0.333 | 0.500 | 0.000 | 0.000 |
| `count_primes` | 0.000 (0/2) | 0.000 | 0.000 | 0.000 | 0.000 |
| 两族等权平均 | 0.250 (1/4) | 0.167 | 0.250 | 0.000 | 0.000 |

四道 dev 题的 Seed 分为零，六个候选槽位的 dev 分也是零。独立题中，原始执行的十组真实配对有 0 次改善、1 次退化、9 次持平。回放后有 0 次改善、3 次退化、7 次持平。三个回放退化都来自同一道 `maze` 题。每类只有两道独立题，单题满分可让该类均值变动 0.5，且同类候选共享题目。结果只描述这批配对，无法估计跨题族或跨 Solver seed 的误差，也无法归因于 1.7B 到 4B 的规模变化。

## 逐候选归因

| 候选 | 可应用 | 独立题分数，原始 → 回放 | 机制 |
|---|---|---|---|
| `maze_1` | 是 | [1, 0] → [0, 0] | 请求 `return_message=True` 并把整条消息赋给 `answer`。原本的文本 shim 让第一题得分。按上游契约返回字典时，grader 的文本提取抛出 `TypeError` |
| `maze_2` | 是 | [0, 0] → [0, 0] | 使用 `content["message"]["content"]`。原始文本返回发生类型错误，上游扁平字典回放发生 `KeyError` |
| `maze_3` | 是 | [1, 0] → [0, 0] | 同 `maze_1`，两条分支均未改变 Solver 提示 |
| `count_primes_1` | 否 | 未评估，槽位 0 | SEARCH/REPLACE 产生与 Seed 字节相同的文件，manifest 却声明了修改，解析器拒绝 |
| `count_primes_2` | 是 | [0, 0] → [0, 0] | `<answer>` 长度是 8，切片从 `+7` 开始导致数值前残留 `>`。代码还将接受范围硬编码为 [500, 600]，会排除真值为 23 的独立题 |
| `count_primes_3` | 是 | [0, 0] → [0, 0] | 同样保留了 `>`，例如 Solver 的 `<answer>16</answer>` 被传成 `>16` |

`maze` 的两道反馈题都有完整标签但数值错误。三个补丁改动消息读取方式，Solver 仍生成相同内容。四条 Solver 请求到达 256-token 上限，其中包含 `maze` 一道独立题的 Seed 和两个直接转发分支等配对执行。六条 Proposer 都在 1024-token 上限前结束。本地长度上限仍限制了对论文长生成设置的外推。

CPU 回放对五条已应用候选的 20 次任务执行复用原有 Solver 文本。在每个回放中检查 Solver 请求序列与缓存一致，上游 `return_message` 改为扁平 assistant 字典，然后用同一 grader 对返回内容重新评分。回放复核了返回值格式的影响，保留了本地 Qwen3-4B、采样设置、生成上限和原始输出。

## 复现范围

- 对齐上游 Git 提交 `13946cdeb24057cb3fcdb95c62c6faec642679c7` 的零样本 Seed、pinned 分支提示、SEARCH/REPLACE、manifest、候选契约和单步 dev/held-out 数据流。Reasoning Gym 提交为 `21e6d2a9a581b3e11aafe711abfd37402f8482d5`，已处理 grader 指纹为 `f953b6aa3fcc3a63`，官方检查通过。无完整 `<answer>` 时按上游 evaluator 源码将原文本传给 grader。
- 本轮使用 Qwen3-4B NF4，同时作为冻结 Solver 和未训练 Proposer。原文用 Qwen3.5-4B、vLLM、Proposer 可见 thinking、每类八个候选以及 25/75 道 dev/held-out 题。当前固定八道新生成题、每类三个分支、紧凑 dev 反馈、两角色禁用 thinking、1024/256 token 上限、单题最多两次 Solver 调用及 120 秒局部时限。调用使用上游公布的默认温度、top-p、top-k、presence penalty，任务按相同题目和随机种子配对。公开来源未取得原作者报告对应的 SFT/RL 检查点、训练示范、固定评估集和 evidence banks，本次只评价 Base 单步协议。 [论文](https://arxiv.org/html/2609.35738v1) · [上游评价协议](https://github.com/AlvinZH04/Harness-Learning/blob/13946cdeb24057cb3fcdb95c62c6faec642679c7/docs/EVALUATION.md)
- 进入 GPU 前通过 Python 源码语法、题目去重、上游 grader、补丁解析、配对评分和 Bubblewrap 隔离检查。候选只接收公开问题和代码，参考答案留在评分进程。早期 CPU 检查保存了 DrvFS 行尾配置误判、UV Python 符号链接映射失败和 JSON 元数据 tuple/list 比较差异的日志，最终通过版本见 [CPU_CHECKS_v4.json](CPU_CHECKS_v4.json)。
- GPU 进程成功退出，耗时 16 分 45 秒，PyTorch 峰值分配 3154 MiB、保留 3416 MiB。一次模型加载、6 次 Proposer、28 次 Solver 和 28 次任务执行。提示 token 共 19,590，生成 token 共 8,411，其中 Proposer 2,584，Solver 5,827。外部 API、反向传播、参数更新均为 0。运行前后的基础模型及量化状态哈希一致。

## 复跑与审阅

在安装 Bubblewrap 的 WSL 环境中，沿用 [历史实验环境](../adapted_grpo_rloo_v1/RUN_COMMANDS.md) 与本轮 [模型清单](../../../deployments/ACTIVE_MODEL.json)。对照 [上游 grader 构建脚本](https://github.com/AlvinZH04/Harness-Learning/blob/13946cdeb24057cb3fcdb95c62c6faec642679c7/third_party/reasoning_gym/setup.sh) 恢复同一 grader 树。复跑可把本目录的 Python 文件和 `PLAN.md` 复制到同层空目录，准备脚本会冻结新路径的输入哈希。

```bash
P=/home/lxy/harness-learning-adapted-v1-py310-uv-env/bin/python
CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 RG_CPU_SENTINEL=must-not-expose "$P" prepare.py
PYTHONDONTWRITEBYTECODE=1 "$P" launch.py
CUDA_VISIBLE_DEVICES= "$P" analyze.py
CUDA_VISIBLE_DEVICES= "$P" replay_contract.py
```

冻结配置见 [CONFIG_v4.json](CONFIG_v4.json)，逐题配对见 [SUMMARY.json](SUMMARY.json) 和 [CONTRACT_REPLAY.json](CONTRACT_REPLAY.json)。GPU 原始生成、任务 RPC、CPU 失败日志和回放记录均在 [证据清单](publication/EVIDENCE_MANIFEST.json) 所列归档中。

**研究判断：MODIFY。** 现有候选没有产生可学习的相对奖励。下一次 GPU 评价前应让本地接口通过上游消息形态的 CPU 集成测试，并纳入已知正确的 BFS、质数计数 Harness 作为正对照。确认分数能区分真实求解机制后，再用共享题目和多组配对 Solver seed 检验 Proposer 的补丁收益。
