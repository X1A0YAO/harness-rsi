# Lead 精读笔记：Evo² 全文 (arXiv:2610.13025v1) —— H2 直接竞品的完整解剖

> 来源：https://arxiv.org/html/2610.13025v1 （§1-§3.3、§4.1-4.2 已逐段核实；§4.3 之后被截断，标注于下）

## 模型与角色配置（§4.1 Experimental Settings，原文核实）
- **Executor: Qwen3.8-27B（FP8, greedy decoding），冻结**
- **Evolver (Proposer+Reflector 共享参数): 同一个 Qwen3.8-27B**——baselines 用未训练基座，Evo² 用 EvoTIDE 训练后的同一模型
- 即：**executor 和 evolver 是同一个模型**（区别只在 evolver 版本被 EvoTIDE 训练过）。memory 任务另加 Qwen3-Embedding-0.6B 检索器。闭源实验：GPT-5-mini / Claude Haiku 4.5 同时当 executor 和 evolver，权重固定（不训练，纯 in-context 式 harness 进化）

## Harness 进化机制（§3.2，公式编号已核实）
- 双角色同参数：Proposer 两种模式——**Type A**（自主：给 parent harness + 性能记录 → edits e0）、**Type B**（受指令：给 harness + Reflector directive d → edits e1）；Reflector 输入（candidate 源码、相对 parent 的 diff、性能变化、成败轨迹）→ 三选一动作 (revise / crossover / keep)
- 公式(1)：e0∼πθ(·|PA,hp,zp); (m,d,j)∼πθ(·|R,hp,h0,z0,S); e1∼πθ(·|PB,h0,d)
- **Crossover searching**：策略库 S={sj}（从已评估 harness 提取"机制+效果+是否已在候选中"），Reflector 可选 donor strategy 让 Proposer 融合进当前分支——本质是跨分支策略迁移
- 搜索组织为 harness 变体树，节点存 harness+评估记录，边存 edits

## 训练管线 EvoTIDE（§3.3，全部核实）
- **数据恢复**：edit extraction（从推理文本中抽取编辑动作）、prefix continuation（截断到上一个成功 edit 再续写）——处理无效 rollout
- **Reward（公式 2，关键）**：r_P^exec = V̂(h′) − V̂(h)（Proposer：edit 前后任务分差）；r_R^exec = V̂(h1) − V̂(h0)（Reflector：干预前后差）；keep = 0。**malformed/不可应用/不可启动 = 负 reward；no-op/不可用 harness/无效 crossover = 惩罚；Type B 若 edit 触及 directive 所指文件给小 bonus/penalty；Reflector 的正增益只有在 trace 中有"新机制确实运行过"的证据时才记，否则记 0**
- **Parent 采样（公式 3）**：root 固定份额 ρ，其余按 w(h)=εp+|V̂(h)−1/2| 加权——**刻意保留高低分两端**（既要改进强 harness 也要学会修复弱 harness）
- **SFT 初始化**：成功 autonomous edits + directed edits + Reflector responses 的混合（按下游评估结果筛选）
- **Interleaved GRPO**：每轮冻结快照 θ̄r 提供对手方行为（训练 Proposer 时快照给 directive；训练 Reflector 时快照当 Proposer）；每个优化步用 1 个 Proposer group + 1 个 Reflector group，**group 内同 role 同 input，advantage A_i = r_i − (1/G)Σr_j**（组均值基线，token loss 用 L_max 归一化）
- **模式平衡**：Type A/B 交错；Reflector 一半输入带空策略集一半带 crossover 集；配对 SFT prompt 教会无 donor 时保持诊断

## 实验设置（§4.1-4.2 已核实）
- 三个 coding benchmarks: **Polyglot（held-out pass@1，3 次评估）、SWE-bench Verified（resolved rate）、LiveCodeBench（pass@1）**
- 主表（Table 1, Qwen3.8-27B executor）：Evo² Polyglot 82.1 vs GEA 62.6；SWE 48.3 vs HGM 41.0；LCB 58.0 vs (39.0-56.0)。baselines: SICA/DGM/HGM/GEA（全部未训练 evolver）
- 闭源：60-task SWE 子集；GPT-5-mini 24.4→48.3（abstract）；memory: LoCoMo held-out F1 + LongMemEval-S（GPT judge，500 实例）

## 对 H2 的新颖性判定（基于全文证据）

### Evo² 已经占位的东西（H2 不能再声称为新颖）
1. 训练 Proposer（含 directive-following 模式）= H2 核心 ✔ 已占
2. Reflector/Critic 角色训练（diagnose→revise/crossover/keep）✔ 已占
3. GRPO 用于 harness edit（group-relative advantage, bundle-level reward = 任务分差）✔ 已占
4. SFT warm start（成功 edit 蒸馏）✔ 已占
5. "learning to improve" 表述本身（"train the model to become a better evolver"）✔ 已占
6. 轨迹恢复工程（edit extraction/prefix continuation）✔ 已占
7. Executor 冻结设定 ✔ 已占（闭源线）

### Evo² 尚未做的东西（H2 剩余差异空间，全文证据支持）
1. **无组件级归因**：reward 全部是 V̂ 差分（harness 整体前分后分差）。Reflector 的"diagnose"是自由文本，没有结构化组件定位、没有反事实干预、没有 per-component Δ。Type B bonus（触及 directive 文件）是最接近组件信号的机制，但它是规则不是估计量。
2. **无归因→advantage 的转化**：GRPO advantage 是纯 outcome 组内基线。"traces 中有机制运行证据才记分"是执行验证启发式，非贡献估计。
3. **无 Proposer 学习能力 vs 搜索效果的分离评测**：论文评测的是 evolved harness 的 held-out 表现与 harness 迁移（§4.3），未报告"训练后的 evolver 在全新初始 harness/域上的样本效率曲线 vs 未训练 evolver"这类 learning-to-improve 协议（§4.6 In-Depth Analysis 内容被截断——**未确认**，需补读）。
4. **无组件交互分析**：无交互项、无 factorial 消融。
5. Executor=Evolver 同模型：没有研究 executor/evolver 能力解耦（HUINHB 恰好研究了这个维度但没训练）。

### 结论（写入 NOVELTY_ANALYSIS）
- **H2 原样提出已死**："训练专门的 harness improvement policy" 这个贡献主张被 Evo² (2026-10-09) 直接覆盖，且结果强劲。
- **H2 的复活路径 = H1×H2 联动**："credit-informed advantage"——用 H1 的组件级反事实归因构造比 outcome-diff 更细粒度的 reward/advantage（例如把 bundle 拆成 per-edit 归因 credit、把组件贡献的置信区间变成 reward shaping），并证明同样 GRPO 预算下优于 Evo² 式 outcome-only reward。这是 Evo² 明确没做的。
- 次级路径：evolver 泛化协议（在新 harness 家族/新域上评 evolver 样本效率），Evo² 未覆盖（待 §4.6 补读确认）。

## 未确认项
- §4.3-4.6 与附录被截断：transfer 表 2 完整数字、proprietary/memory 细节、§4.6 是否包含 evolver 能力分析——未确认（标注）。
- 代码仓库：abs 页无链接，未确认是否开源。
