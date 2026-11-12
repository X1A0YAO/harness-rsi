# Agent Lightning: Train ANY AI Agents with Reinforcement Learning

## 准确引用
- 标题: Agent Lightning: Train ANY AI Agents with Reinforcement Learning
- 作者: Xufang Luo, Yuge Zhang, Zhiyuan He, Zilong Wang, Siyun Zhao, Dongsheng Li, Luna K. Qiu, Yuqing Yang（Microsoft Research）
- arXiv: [2508.03680](https://arxiv.org/abs/2508.03680) v1, 2025-08-05 提交，仅 v1
- 代码: [github.com/microsoft/agent-lightning](https://github.com/microsoft/agent-lightning)（注意：任务书中的大小写 AgentLightning 404，正确 repo 为小写 agent-lightning）
- 发表状态: arXiv preprint（截至 2026-11-11 未在 arXiv 页面标注会议录用；未确认是否有后续版本）

## 核心机制（已从论文 HTML 全文核实，arXiv:2508.03680v1）

### 1. MDP 化的统一数据接口（§3.1, §3.2）
- 把任意 agent 执行建模为 agent 执行快照的序列：`state_t(x,k) = {variable_i^{x,k,t}}`（公式 1），只跟踪被组件读/写的 **Semantic Variable**。
- 每次组件调用（LLM 或 tool）= `call_i = (meta_i, input_i, output_i)`（公式 3），输出属于下一状态（公式 4）。
- POMDP 形式化（§3.2.1）：S=执行状态空间，O=LLM 输入空间，A=单次 LLM 调用的整个 token 序列输出；单次调用整体视为一个 action（不是逐 token）。
- 关键点：不需要解析完整执行 DAG，只保留 (state, action, reward) transition 序列，从而对任意 agent 框架（LangChain / OpenAI Agents SDK / AutoGen / 手写）零代码改动接入。

### 2. LightningRL：层级式 RL + credit assignment 模块（§3.3）
- 层级结构：上层把 trajectory-level return 分摊（credit assignment）到每次 LLM 调用（response 级），下层与现有单轮 LLM RL 算法（PPO 变体、GRPO、EPO 等）完全兼容。
- 论文 §3.3.2 有 "More sophisticated credit assignment" 小节；论文实验里 reward 分摊到每个 transition 后用 PPO/GRPO 类更新。（具体公式编号待补：HTML 全文在 §3.2 被截断，公式编号未确认）

### 3. 系统设计（§3.4）
- Training-Agent Disaggregation：Lightning Server（训练 + OpenAI 兼容 API）+ Lightning Client（agent runtime + 轨迹采集，基于 OpenTelemetry 观测）。
- **AIR (Automatic Intermediate Rewarding)**（§3.4.2）：利用系统监控信号（如 tool call 返回状态）自动给中间 transition 赋 intermediate reward，缓解稀疏奖励。这是与我们 H1 最相关的机制之一：用运行时信号做密集 reward。
- Replay / EPO / in-context policy vs parameter policy 的细节在 README 与代码文档中（待补充，见下节）。

## 与 H1（组件级 credit assignment）的关系
- Agent Lightning 的 credit assignment 是 **temporal/structural**：把整条轨迹的 return 分摊到"每次 LLM 调用"这个粒度，服务于对 policy LLM 的参数更新。它不做"组件修改的因果贡献估计"（Δi = S(H') - S(H)），也没有反事实干预（把某组件换掉/禁用再对比）。
- 但它的统一数据接口（semantic variables + calls + DAG 观测）正是做 H1 所需的数据底座：组件级干预、局部替换、前后对比，都可以在这个接口上实现，无需理解每个框架的内部。
- AIR 说明"用系统信号给中间奖励"已被验证有效，支持我们把 harness 组件状态信号转化为 shaping reward 的设想。

## 与 H2（训练 Harness Improvement Policy）的关系
- Agent Lightning 训练的是 agent 内部的 policy LLM（在环执行的动作生成器），不是"生成 workflow/agent 设计/patch"的元级 Proposer。
- 其 in-context policy（如 APO/prompt 优化路径，repo examples/apo 目录）vs parameter policy（微调）的双模式是我们 H2 的直接先例：同一个数据接口既支持不动参数、只改 prompt 的优化，也支持参数更新。APO（Automatic Prompt Optimization）入口：repo examples/apo（论文 §3.1.3 脚注 2 提到支持 prompt tuning）。
- 待 README 核实：replay buffer 机制、EPO（Evolutionary Policy Optimization?）细节。

## README 核实结果（2026-11-11，raw.githubusercontent.com/microsoft/agent-lightning/main/README.md）

### 重大更新：repo 已于 2026-08 完全重构为 v1.0
- **新 tech report**: *Agent Lightning v1.0: Towards Harnessed Agentic RL*, He, Zhang, Zhou, Yang, Kang, Zhang, Qiu, Tsui, Xu, Luo, arXiv:[2608.17528](https://arxiv.org/abs/2608.17528)（2026-08）。2508.03680 是原始论文，v0.x 老版本代码在 `tree/v0.x` 分支。
- v1.0 架构（README "Architecture" 节）：**Trainer**（跑 verl + vLLM，构建训练样本、更新 policy）+ **API Gateway**（代理模型请求并采集训练数据）+ **Rollout Controller**（本地或 Kubernetes Job 跑 agent）。定位是 "~3,500 行的轻量 agentic RL 框架"，强调 "Train agents with **real harnesses**"、agent 零改动。
- v1.0 实测（README "Results"/"Key Features"）：Qwen3.5-9B coding agent 仅 6K 样本从 SWE-bench Verified 41.8%→56.4%；MoE 版本 Qwen3.5-35B-A3B 1.8K 样本 47.8%→61.6%（含 reward-hacking prevention 管线）。Search R1、LLM-in-Sandbox、Coding Agent 三域纯 RL 均有提升。
- 2026-11 新增 Score Centering 示例（math reasoning，GRPO + score centering presets）。

### 与 H1/H2 高度相关的新发现
1. **AGL-SKILL: Coding Harnesses as Agentic Optimizers**（2026-10 tech report，[skills/assets/agl-skill.pdf](https://github.com/microsoft/agent-lightning/blob/main/skills/assets/agl-skill.pdf)）："using coding harnesses to optimize other agents across five benchmarks"。这是"用一个 coding agent（harness）改进另一个 AI agent"的直接先例——与我们 H2 的 Harness Improvement Policy 最接近的公开工作之一。细节待读 PDF（未确认其是否训练 Proposer 参数，还是固定 LLM 迭代）。
2. **Agent Lightning Skill**（2026-08，repo skills/ 目录）："helps a coding agent improve another AI agent against a benchmark"。
3. **Flow-GRPO / AgentFlow**（Stanford，README Community Projects 节，[agentflow.stanford.edu](https://agentflow.stanford.edu/)）：模块化多 agent 框架（planner/executor/verifier/generator）+ Flow-GRPO 算法处理长程稀疏奖励任务——GRPO 用于多 agent workflow 训练的直接证据（与特别问题 3 相关）。

### 关于任务书问的 replay / EPO / in-context vs parameter policy
- **in-context vs parameter policy（已核实官方表述，v0.x README "Architecture" 节）**：v0.x 的架构是 LightningStore（收集 prompt/tool call/reward 成 structured spans）+ 可插拔 **Algorithm**："The algorithm reads spans, learns from them, and **posts updated resources such as refined prompt templates or new policy weights**"。即同一个数据接口下，算法产物既可以是"改 prompt 模板"（in-context policy，APO 路线，examples/apo），也可以是"新模型权重"（parameter policy，RL/SFT 路线）。README Core Features 明确列出："Embraces **Algorithms** like Reinforcement Learning, **Automatic Prompt Optimization**, Supervised Fine-tuning and more"。这一区分由 v0.x README 直接证实。
- v1.0（2608.17528 摘要）把范式命名为 **harnessed agentic RL**："the harness, rather than the training engine, owns the environment interaction loop, while the trainer observes only sequences of LLM request-response pairs"。挑战点：retokenization、sample merging、**advantage calculation**、loss normalization、backend scheduling（这些正是把 harness 内轨迹转为可训练样本时的 credit assignment 工程难点）。该范式已被 verl Uni-Agent、AReaAL 2.0、slime、Polar 采纳（摘要原文 "AReaL 2.0"）。
- **EPO 与 replay**：v0.x CLI 有 `--algorithm`（ppo/grpo/sft/epo）与 replay buffer 相关参数（如 `--algorithm.replay_buffer_size`）的表述出现在 v0.x 文档中，但本轮未能直接 fetch 到文档页面原文——**未确认**，仅标记为线索；论文 HTML 全文在 §3.2 处截断，§3.3 的算法列举未读到原文。已知 2025-12-17 官方博客 "Adopting the Trajectory Level Aggregation for Faster Training"（agent-lightning.github.io/posts/trajectory_level_aggregation/）说明轨迹级聚合可加速训练，与 credit assignment 粒度直接相关（标题已核实，内容未读：未确认细节）。

### 对特别问题 2 的初步答案（详见 RL_CREDIT_SUMMARY.md）
- Agent Lightning 训练的是 agent 在环内执行的 policy LLM，**不是**"生成 workflow/agent 设计"的元级 policy。但它对 H2 的直接启示是：(a) 统一数据接口让"prompt 资源更新"与"权重更新"可插拔切换；(b) AGL-SKILL / Agent Lightning Skill 走的是"coding agent 改进另一个 agent"的元优化路线（固定 LLM 还是可训练 Proposer：未确认，PDF 未读）。
