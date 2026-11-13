# Harness-RSI 第一轮实验报告

生成时间：2026-11-13T00:47:11.708277+08:00。建议：**MODIFY**。硬件与训练链路可行；SDPA 反向报告非确定性，固定种子不能保证位级复现；当前贪心指标未显示 S-CLOO 的同评估预算优势。建议审核后先修正这些限制，再考虑下一轮。

## 范围与环境

仅执行四个 `(x,y)` 状态的 synthetic contextual-bandit smoke test。没有付费 API、真实 coding Executor、SWE-bench 或第二轮实验。

实际硬件：NVIDIA GeForce RTX 4060 Ti，8188 MiB 显存（8GB 型号）；Windows 11 家庭版 10.0.26200，WSL2 Ubuntu。Windows KMD 621.14；WSL nvidia-smi 工具 620.70.03；驱动显示的 CUDA UMD 13.5 不是 PyTorch runtime。恢复任务时 WSL memory.free 查询为 5874 MiB；安装前 nvidia-smi 显示 2120/8188 MiB 已用（动态变化，快照见 setup.log）。未终止其他程序。

报告解释器：`3.10.22 (main, Oct  9 2026, 15:21:30) [Clang 22.1.3 ]`；平台：`Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.43`。

| 软件 | 实测版本 |
|---|---|
| torch | 2.9.1+cu128 |
| transformers | 4.57.1 |
| peft | 0.17.1 |
| accelerate | 1.11.0 |
| bitsandbytes | 0.48.2 |
| PyTorch CUDA runtime | 12.8 |
| CUDA / BF16 可用 | True / True |

完整依赖见 DEPENDENCIES.txt；硬件、CUDA 张量检查与安装日志见 attempt_20261112_a/setup.log 和 cuda_probe.log。WSL 启动前 Windows python 是应用商店别名，退出码 9009；本次使用已有 CPython 3.10.22 创建项目隔离虚拟环境，未修改系统 Python、WSL 或驱动。

## Gate 与代码审计

- 原始代码由用户提供于 `D:/Proj/harness_rsi_4060_smoke.py`；复制到任务目录，父目录原件未改动。
- 原始与扩展 pure-Python 数学检查均 PASS：四状态、三组 logits、24 个梯度坐标，覆盖 sparse propensity、完整返回梯度和有限差分。细节见 attempt_20261112_a/MATH_AUDIT.md。
- Gate A（含 tokenizer/CUDA）：PASS；Gate B（两个四步 GPU smoke）：PASS。
- 冻结模型：Qwen/Qwen3-1.7B；revision：`70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`；0/1 token IDs：`[15, 16]`。
- 训练设置保持 NF4 double quant、BF16、SDPA、rank=8/alpha=16/dropout=0、q_proj/v_proj、AdamW lr=1e-5、G=4、clip=1.0。未使用 vLLM/TRL，未切换 0.6B。
- 补充 revision 固定、日志逐步落盘、累计条件数、NaN/Inf 检查、耗时、CUDA allocator 峰值、初始 adapter 哈希和防覆盖；启用 deterministic warn-only 并禁用 TF32。奖励、提示词和更新公式未改。完整差异见 attempt_20261112_a/telemetry_changes.patch。

用户原始代码 SHA256：`6a6ea1cf03302d214f3ba560b3a3e8b1aad60a5a85d6ca8b70c7e9fd40738d4f`。
实际执行代码 SHA256：`0af043c0fb9c0bc0b4380b96702f502b68bd59bd41f819cb692da03d31f28f98`。

固定 revision 的成功模型下载/校验独立耗时 1100.66 秒，未计入训练进程或更新耗时；本次下载上限 1800 秒。首个 Xet 下载在 1200 秒触及超时，随后仅做一次 HTTP 恢复下载与分片 SHA256 校验，日志均保留。所有 GPU 运行均使用本地缓存和 offline 模式。

模型两个权重分片的 SHA256 与官方缓存 LFS 哈希一致，详见 attempt_20261112_b/verified_weights.json。

## 实测结果

奖励是贪心动作在八次重复、仅四个不同 ID 状态上的均值，不是 OOD。峰值是本进程 PyTorch allocator 的 allocated/reserved，不含桌面程序占用。训练耗时包含采样与反向；过程耗时另含模型加载、评估与保存。

| 方法/运行 | seed | 更新 | 初始→最终奖励 | 训练评估条件数 | 更新耗时 s | 过程耗时 s | 峰值 allocated/reserved MiB | 状态 |
|---|---:|---:|---|---:|---:|---:|---:|---|
| outcome_smoke | 42 | 4 | 0.0625 → 0.0000 | 16 | 6.31 | 155.35 | 2475.5/3562.0 | PASS |
| scloo_smoke | 42 | 4 | 0.0625 → 0.0000 | 32 | 4.88 | 126.32 | 2475.5/3562.0 | PASS |
| outcome_24 | 42 | 24 | 0.0625 → 0.0625 | 96 | 28.35 | 163.23 | 2475.5/3562.0 | PASS |
| scloo_24 | 42 | 24 | 0.0625 → 0.0625 | 192 | 28.04 | 171.58 | 2475.5/3562.0 | PASS |
| outcome_48_budget_matched | 42 | 48 | 0.0625 → 0.0625 | 192 | 56.77 | 208.33 | 2475.5/3562.0 | PASS |
| outcome_24 | 43 | 24 | 0.0625 → 0.0000 | 96 | 27.47 | 162.33 | 2475.5/3562.0 | PASS |
| scloo_24 | 43 | 24 | 0.0625 → 0.0000 | 192 | 30.75 | 187.23 | 2475.5/3562.0 | PASS |
| outcome_48_budget_matched | 43 | 48 | 0.0625 → 0.0000 | 192 | 63.89 | 314.39 | 2475.5/3562.0 | PASS |
| outcome_24 | 44 | 24 | 0.0625 → -0.1750 | 96 | 30.94 | 205.28 | 2475.5/3562.0 | PASS |
| scloo_24 | 44 | 24 | 0.0625 → 0.0625 | 192 | 33.88 | 220.29 | 2475.5/3562.0 | PASS |
| outcome_48_budget_matched | 44 | 48 | 0.0625 → 0.3000 | 192 | 60.17 | 220.51 | 2475.5/3562.0 | PASS |

成功运行 11 次，其中主实验 9 次；成功运行累计训练条件数 1488。监控评估不计入该条件数；这里的 evaluator condition 是本地 reward 函数调用，不是 API token 或美元成本。

## 受控比较与限制

相同步数：outcome-24 使用 96 次训练 reward 条件，S-CLOO-24 使用 192 次；不能称为同评估预算。相同 evaluator 条件数：S-CLOO-24 与 outcome-48 都为 192，但更新次数分别为 24/48，GPU 耗时也不同，不能称为完全 compute-matched。

三种子描述性汇总（样本标准差，不是显著性检验）：

| 实验臂 | 最终贪心奖励 mean ± SD | 平均更新耗时 s | 平均进程耗时 s |
|---|---:|---:|---:|
| outcome_24 | -0.0375 ± 0.1231 | 28.92 | 176.95 |
| scloo_24 | 0.0417 ± 0.0361 | 30.89 | 193.03 |
| outcome_48_budget_matched | 0.1208 ± 0.1583 | 60.28 | 247.75 |

按 seed 配对：S-CLOO-24 相比 outcome-24 在 seeds 42/43 打平、seed 44 更高，但使用两倍训练评估条件。同为 192 次条件时，S-CLOO-24 与 outcome-48 在 seeds 42/43 打平，seed 44 更低。本轮未提供 S-CLOO 同评估预算优势的证据；三个 seeds 不能支持统计等价或算法普遍优劣的结论。

- seed 42：outcome_24=0.0625, 零方差组 1/24; scloo_24=0.0625, 零方差组 2/24; outcome_48_budget_matched=0.0625, 零方差组 3/48。三臂初始 adapter SHA256 一致；独立任务 RNG 的前 24 个 state 序列一致。
- seed 43：outcome_24=0.0000, 零方差组 1/24; scloo_24=0.0000, 零方差组 1/24; outcome_48_budget_matched=0.0000, 零方差组 1/48。三臂初始 adapter SHA256 一致；独立任务 RNG 的前 24 个 state 序列一致。
- seed 44：outcome_24=-0.1750, 零方差组 3/24; scloo_24=0.0625, 零方差组 2/24; outcome_48_budget_matched=0.3000, 零方差组 5/48。三臂初始 adapter SHA256 一致；独立任务 RNG 的前 24 个 state 序列一致。

数学无偏性只针对独立动作下、梯度裁剪和 AdamW 之前的 S-CLOO score estimator；不能外推到自回归 bundle、PPO clipping 或真实 patch。Outcome 是 group-normalized REINFORCE，不是完整 GRPO/PPO。提示词直接给出目标规则，小动作空间、四个状态、少量 seeds 和离散贪心指标都限制解释；不做显著性或 S-CLOO 优越性结论。初始贪心奖励 0.0625，未达到奖励上限 0.95；零方差组如实保留，未看结果改奖励。

## 日志与复现

精确命令见 RUN_COMMANDS.md。CPU/初始准备日志位于 attempt_20261112_a/；当前运行日志与 run_manifest.json 位于 attempt_20261112_b/。每步 train_reward、state、bundle、component_weights、累计条件数和显存数据保存在以下各运行的 metrics.jsonl，summary.json/metadata.json 同目录。

- `runs/round1_20261112_b/seed42/outcome_smoke/`（adapter/ 权重仅保留本地）。
- `runs/round1_20261112_b/seed42/scloo_smoke/`（adapter/ 权重仅保留本地）。
- `runs/round1_20261112_b/seed42/outcome_24/`（adapter/ 权重仅保留本地）。
- `runs/round1_20261112_b/seed42/scloo_24/`（adapter/ 权重仅保留本地）。
- `runs/round1_20261112_b/seed42/outcome_48_budget_matched/`（adapter/ 权重仅保留本地）。
- `runs/round1_20261112_b/seed43/outcome_24/`（adapter/ 权重仅保留本地）。
- `runs/round1_20261112_b/seed43/scloo_24/`（adapter/ 权重仅保留本地）。
- `runs/round1_20261112_b/seed43/outcome_48_budget_matched/`（adapter/ 权重仅保留本地）。
- `runs/round1_20261112_b/seed44/outcome_24/`（adapter/ 权重仅保留本地）。
- `runs/round1_20261112_b/seed44/scloo_24/`（adapter/ 权重仅保留本地）。
- `runs/round1_20261112_b/seed44/outcome_48_budget_matched/`（adapter/ 权重仅保留本地）。

后验核验见 CHECKS.json：逐运行检查实际代码哈希、条件数、CUDA/4-bit 标志、初始 adapter 一致性与前 24 个 state 对齐，并在 CPU 上检查保存 adapter 的有限性及初始为零的 LoRA-B 矩阵是否更新。

| 运行 | seed | 有非零梯度的更新 | 非零 LoRA-B 矩阵/总数 |
|---|---:|---:|---:|
| outcome_smoke | 42 | 4 | 56/56 |
| scloo_smoke | 42 | 4 | 56/56 |
| outcome_24 | 42 | 23 | 56/56 |
| scloo_24 | 42 | 24 | 56/56 |
| outcome_48_budget_matched | 42 | 45 | 56/56 |
| outcome_24 | 43 | 23 | 56/56 |
| scloo_24 | 43 | 24 | 56/56 |
| outcome_48_budget_matched | 43 | 47 | 56/56 |
| outcome_24 | 44 | 21 | 56/56 |
| scloo_24 | 44 | 24 | 56/56 |
| outcome_48_budget_matched | 44 | 43 | 56/56 |

**复现限制：** memory-efficient SDPA backward 提示非确定性。代码使用 deterministic warn-only，未强制确定性 attention backend，也未追加重复运行来声称位级复现。checkpoint 的 no-input-grad 提醒和 offline PEFT config 提醒均保留；实际梯度及 LoRA-B 更新检查另列，不能把警告简单等同为完全没有训练。下一轮应在审核后先固定确定性 SDPA backend，并考虑增加四状态随机策略期望收益的监控，避免仅凭离散贪心分数判断学习。

失败、先前阻塞和 traceback 见 FAILURES.md。GitHub 同步包括任务书、实际代码、报告与文本原始日志；不上传模型缓存、虚拟环境、adapter 权重。远端提交核验信息写入本地 SYNC_RECEIPT.json；若同步失败，最终回复明确说明。第二轮与真实 API 实验须等待研究者审核。
