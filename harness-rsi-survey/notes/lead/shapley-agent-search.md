# Lead 补充检索：Shapley×prompt/agent 命中结果（2026-11-11，arXiv API）

> 检索式：`all:"Shapley" AND all:"prompt"`（42 条，取前 15 逐条筛）。结论：**"Shapley 未被用于 agent/prompt 组件"的说法不成立**——有两篇直接命中 H1 的统计机器，必须收窄 H1 的 novelty 主张。

## ★ 命中 1：SkillSV (arXiv:2608.04562) — Shapley 估值 agent skill 内部单元
- "What Is a Skill Worth? Structure-Aware Shapley Valuation of Agent Skills"，Li, Liu, Zhao, et al.，v1 2026-08-05，cs.AI，仅 arXiv（发表状态未确认）
- 机制（摘要核实）：把一个 skill 编译为 units/dependencies/hierarchy，**只评估"合法反事实 skill"**；**paired deletion + length-neutral padding** 分离内容价值与上下文成本；**rollout-budgeted estimator** 处理噪声 agent 评估；4 个 agentic benchmark 上评估 faithfulness/actionability，用于指导安全剪枝与压缩
- **与 H1 的重叠（必须承认）**：paired deletion（≈配对反事实）、rollout 预算化估计、Shapley over agent 构件——这正是 C³A/S²IC 的统计机器！
- **与 H1 的区别（可守住的）**：(a) 对象是**单个 skill 工件内部的单元**（rules/examples/scripts），fixed agent + held-out 任务分布的**静态估值**；(b) 用途是剪枝/压缩，**不在改进回路内**——不向 proposer/搜索提供 credit，更不产生 advantage；(c) 不处理组件×组件交互的进化时序（无 bundle、无轮次）；(d) 无"归因→学习信号"转化
- 引用策略：作为 H1 统计协议的最近先例正面引用并对比；C³A 可直接继承其 paired deletion 思想（诚实标注）

## ★ 命中 2：CCI (arXiv:2605.05716) — 组件子集的全因子 + 精确 Shapley + 交互
- "More Is Not Always Better: Cross-Component Interference in LLM Agent Scaffolding"，Ming Liu，v1 2026-05-07，preprint under review
- 机制（摘要核实）：**2^5 全因子实验**（planning/tools/memory/self-reflection/retrieval 五组件子集），HotpotQA+GSM8K，Llama-3.1-8B/70B，96 条件×至多 10 seeds；All-In 系统性次优（单工具 agent 超 All-In 32%；3 组件子集超 79%）；主效应回归 R²=0.916；**精确 Shapley 值**；183/325 次可加性（submodularity）违反（56.3%）→ 贪心选择不可靠；三体协同（Tool×Reflection×Retrieval +0.175, 95%CI [+0.003,+0.351]）；跨模型家族复现
- **与 H1 的重叠（必须承认）**：harness/scaffolding 组件级 factorial + Shapley + 交互项 + CI——**这正是 S²IC 的分析设计**！且它已证明"组件交互显著、贪心不可靠"（可直接引用为 H1 动机）
- **与 H1 的区别（可守住的）**：(a) 它是**静态测量论文**（组件"有/无"的子集选择），不是对"修改（modification/edit）"的归因——组件值只有 {0,1}，无连续/结构化修改空间；(b) 不在进化/训练回路内（无 proposer、无 credit 传递）；(c) 单次离线实验，非迭代在线归因；(d) 无反事实修改评估（只有 include/exclude）
- 引用策略：必引；其"56% 可加性违反"是 H1 交互项必要性的现成证据；其五组件清单与 ModularRSI/我们的 n=5 划分互相印证

## 次级命中（记录备查）
- DG-Mem (2608.23268)：Shapley context attribution 分解检索规则集的正确性贡献→在线重加权检索（冻结 MLLM）。Shapley 用于在线 retrieval 权重的先例；对象是 memory 规则非 harness 修改。
- ENPOWER (2610.17980, NeurIPS 2026 扩展版)：集成投票的精确 Banzhaf/Shapley（含 prompt-based ensembling 应用）；组合工具，非 harness 归因。
- First-Order In-Context Shapley (2607.22766)：数据估值（对齐语料审计）；维度是数据非组件。
- 形容词 steering Shapley (2606.20572, TMLR)：prompt 内形容词的 Shapley steering 效应+非可加交互——prompt span 级归因先例。
- PRISM-Shapley (2601.09151)：LLM 概率估计的因子级 Shapley 重构（注意：又一个叫 PRISM 的无关工作，佐证命名混乱）。

## 对 NOVELTY_ANALYSIS 的修正（重要）
原表述"无人对 harness 组件修改做 Shapley/交互分解"**不成立**，修正为：
- 已被占位：Shapley/factorial 统计机器本身（SkillSV=skill 单元、CCI=组件子集、DG-Mem=检索规则）；
- **仍然空白**：(1) 对**修改/编辑（modification）**而非"单元/子集"的归因（修改是结构化的、由 improver 提议、作用于已进化多轮的 harness 上）；(2) 归因在**改进回路内**在线进行并反馈给 proposer/选择器；(3) **credit→advantage/reward 的转化与训练验证**（完全无人做）；(4) 归因质量的 directedness 式评测（He 2026 协议的组件版）。
- H1 的主张应从"首个组件级 Shapley 归因"收窄为"**首个面向改进回路的修改级反事实归因 + credit-informed 训练**"，并在 related work 直接对话 SkillSV/CCI/HDA(Ding 2610.22466)。
