# Harness Learning：复现启动核查

日期：2026-11-17。状态：已获取官方源码并核对关键设置；未安装训练环境、未运行模型、未启动训练。

## 目标与范围

先复现 Harness Learning Enables Generalizable Test-Time Adaptation 的 Reasoning Gym 路线，再进行方法修改。多跳 QA 为独立实现，暂不混入。此前讨论的 GSM8K、Qwen3-1.7B、RLOO、每组 4 个候选、正确性 1 分加答案格式 0.5 分，均属于后续变体，不应标为论文原版。

## 固定来源

- 论文：https://arxiv.org/pdf/2609.35738 （当前返回 v1）
- 官方仓库：https://github.com/AlvinZH04/Harness-Learning
- 本地源码：`upstream/`
- 当前获取 commit：`13946cdeb24057cb3fcdb95c62c6faec642679c7`
- 源码获取后未修改；没有执行安装或训练脚本。

## 已核对的原版设置

| 项目 | Reasoning Gym 原版 |
|---|---|
| 初始 Harness | `harness_evolve/seeds/reasoning_gym_baseline.py`；一次模型调用，返回原始回答及 traces；要求 `<answer>` 标签 |
| Solver 与 Proposer | Qwen3.5-4B；Solver 冻结 |
| 修改形式 | SEARCH/REPLACE 加 CHANGE_MANIFEST，真实 Python 源码修改 |
| SFT | Qwen3.6-35B-A3B 教师；432 条筛选后的修改轨迹；LoRA r=32、alpha=32、BF16，非 QLoRA |
| RL | 从 SFT checkpoint 开始，verl GRPO；不是 RLOO |
| 候选 | 每上下文 8 个 |
| 单步训练池 | 640 个上下文，包含初始与较强父 Harness，不能概括为全部从初始 Harness 开始 |
| 每次更新 | 40 个上下文，320 个候选；各候选评分 25 题 |
| 训练 | 16 次更新；论文报告的 Single-step RL checkpoint 为第 10 次 |
| 参数 | 学习率 1e-6；采样温度 0.6；无 KL 惩罚、无熵奖励 |
| 生成预算 | Proposer 输入 12,288、输出 16,384 token；Solver 配置输出预算下限 32,768 |
| 单步奖励 | 任务平均 grader 分数，加代码解析、应用/加载和运行完成的有效性分数；成功运行时额外最多 0.30；不是答案格式加 0.5 |
| 评价 | 每任务族 25 dev、75 held-out；单步 8 候选，多步 5 轮；保留训练未见任务族 |

失败状态须依代码完整复现：reward README 列出 parse/static reject 为 0，patch/mismatch 为 0.03，load error 为 0.05，其余按运行比例和任务分数计算。不能用成功分支的简式替代所有错误路径。训练与评价的失败编辑处理也不能混为一谈。

## 资源与可获得性缺口

1. 官方 README 明确不包含模型 checkpoints、SFT 语料、执行输出、evidence banks、带证据的 RL pools 或训练日志；固定的 74 任务族 dev/held-out 数据标记为将发布。此次仅确认仓库声明，尚未穷尽核实作者是否已在其他平台发布。
2. SFT README 另说明部分 steering 文本及模型审查脚本未发布，因此重新生成语料也不能保证与原版完全一致。
3. 原版训练 launcher 默认 4 张 policy GPU；注释描述另设 8 个 solver replica。这是发布配方，不是理论最低硬件要求。
4. 现有单张 RTX 4060 8GB 不能直接照搬该配方。4-bit、换 1.7B、缩短上下文或减少任务量都需要列为偏差。
5. 单步 RL 完整配方需 640×8×25=128,000 次候选-题目执行，尚未计入 SFT 数据采集、反馈生成、基线及最终评价。每次执行可能包含多个 Solver 请求；不能把它等同于 128,000 次 API 调用。
6. 数据生成器可用于流程 smoke，但不能静默替代原版固定评价集后宣称复现论文数值。

## 推进顺序与验收

1. 核实数据及 checkpoint 是否另行发布，记录可访问来源、版本与哈希；缺失则明确记录，不能假设存在。
2. 在独立环境检查原版解析、补丁应用、奖励错误路径、数据隔离；先 CPU/mocked solver，再模型检查。模拟测试不能作为模型能力结果。
3. 原始模型和数据可用时，先重跑 Seed 和 Base Proposer 的小范围官方评价，核对请求、源码、执行 traces、评分。
4. 获得足够硬件、原版 checkpoint 或获批重新生成数据的预算后，再推进 SFT/Single-step RL 与独立评价。
5. 验证原版后逐项更换 GSM8K、1.7B、RLOO、4 候选和新奖励；每次只改有明确目的的设置。

最低验收产物：源码/模型/数据版本、完整配置、候选补丁、每题 trace、评分与失败原因、真实梯度/权重变化、成本、论文偏差表。没有训练结果时不得报告复现成功。

## 当前结论

GO：官方代码审计与复现准备。

暂不能执行或宣称完整原版结果复现：仍需解决公开产物缺口与计算资源。侧聊按既有分工只做准备和核验，尚未向主聊天发送新指令或启动实验。

关键核查路径：`upstream/README.md`、`scripts/sft/README.md`、`scripts/rl/README.md`、`scripts/rl/train_single_step_rl.sh`、`he_rl/reward/README.md`、`harness_evolve/seeds/reasoning_gym_baseline.py`。
