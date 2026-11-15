# RL & Credit Assignment 调研总结（rl-credit 方向）

> 2026-11-15晚：新增原文表将CHILL-Harness修订为“离线配对效果/决策学习、测试冻结”，
> 并区分STACKFEED文字critic、CANTANTE对比信用、MultiPrompter PPO/GAE、HarnessX
> task-model GRPO与原版COMA。旧“归因/学习空白”不作当前新颖性依据。
> [核验与限制](../../overnight_exploration_20261115/RELATED_WORK_COMPARISON.md)。

> 2026-11-15更新：本文保留历史条目/勘误；“组件归因空白”或“训练修改器仅有
> 单prompt先例”的强结论不再适用。当前增加PRewrite/Retroformer/RetroAct/ScoreFlow
> 与CANTANTE/TRUCE/CEPO，并将SFT/偏好/RL设为条件分支，见
> [当前证据与调研](../../paper/route_update_20261115/RELATED_WORK_AND_BRANCHES.md)。

调研员：rl-credit-surveyor ｜ 截止：2026-11-11 ｜ 全部条目经 arXiv 页面/API 核实，勘误已标注

## 按相关度排序的文献清单

### 第一梯队（直接命中 H1/H2 场景）
| # | 工作 | arXiv | 与 H1/H2 的关系 |
|---|---|---|---|
| 1 | **Evo²: Evolving the Evolver through Weight-Harness Co-Evolution**（Xu et al., 2026-10） | [2610.13025](https://arxiv.org/abs/2610.13025) | **H2 最直接竞品**：训练 Proposer+Reflector 双角色（SFT+interleaved GRPO），harness 编辑+权重协同进化 |
| 2 | **CHILL-Harness: Counterfactual Harness Learning**（Fu et al., 2026-07） | [2607.25825](https://arxiv.org/abs/2607.25825) | **H1 机制上最接近**：causal intervention effect learning 估计 intervention-relative workflow advantage，反事实指导 harness 编排适配 |
| 3 | **HiveMind: Contribution-Guided Online Prompt Optimization**（Xia et al., AAAI 2026） | [2512.06432](https://arxiv.org/abs/2512.06432) | **Shapley→agent 贡献→闭环 prompt 优化**（CG-OPO+DAG-Shapley 省调用 80%）：Shapley 用于 agent 组件归因的最完整先例 |
| 4 | **SkillSV: Structure-Aware Shapley Valuation of Agent Skills**（Li et al., 2026-08） | [2608.04562](https://arxiv.org/abs/2608.04562) | skill 内部单元的**反事实 Shapley 估值**（paired deletion+rollout budget），与 H1 组件干预同构 |
| 5 | **Agent Lightning + v1.0**（Luo et al. 2025 / He et al. 2026） | [2508.03680](https://arxiv.org/abs/2508.03680) / [2608.17528](https://arxiv.org/abs/2608.17528) | 训练基础设施先例：MDP 化统一数据接口、harness 拥有交互环的 harnessed agentic RL、in-context(APO) vs parameter policy 可插拔 |

### 第二梯队（方法论基石）
| # | 工作 | arXiv | 关键点 |
|---|---|---|---|
| 6 | GRPO（DeepSeekMath §2.2.1，Shao et al.） | [2402.03300](https://arxiv.org/abs/2402.03300) | 组内反事实对比即 advantage；天然适配"每 state N 个 patch" |
| 7 | COMA（Foerster et al., AAMAS 2018） | [1705.08926](https://arxiv.org/abs/1705.08926) | 反事实 baseline 的原型（任务书编号 1707.04395 有误，已勘误） |
| 8 | EvoTIDE/SFT+GRPO（Evo² 的训练管线） | 同 #1 | edit extraction + prefix continuation 恢复轨迹；两角色 interleaved 训练 |
| 9 | HCA（Harutyunyan et al., NeurIPS 2019） | [1912.02503](https://arxiv.org/abs/1912.02503) | hindsight 重加权代替重跑反事实——H1 的省算力备选 |
| 10 | RUDDER（Arjona-Medina et al., 2018） | [1806.07857](https://arxiv.org/abs/1806.07857) | return-equivalent redistribution：把总分分到组件调用的理论依据 |

### 第三梯队（背景与边界）
PPO([1707.06347](https://arxiv.org/abs/1707.06347))、DPO([2305.18290](https://arxiv.org/abs/2305.18290))、CheckList([2005.04118](https://arxiv.org/abs/2005.04118))、RLPrompt([2205.12548](https://arxiv.org/abs/2205.12548)，任务书编号 2209.07558 有误)、SHAP(NeurIPS 2017 无 arXiv)、SHAQ(ICML 2019，任务书编号 1908.07722 有误，arXiv 版未确认)、TokenSHAP([2407.10114](https://arxiv.org/abs/2407.10114))、prompt 组件 Shapley 解释([2404.01332](https://arxiv.org/abs/2404.01332))、Prompt Valuation([2312.15395](https://arxiv.org/abs/2312.15395))、CHASE/Bad Genius([2609.18366](https://arxiv.org/abs/2609.18366))、VEvo-Harness([2610.39158](https://arxiv.org/abs/2610.39158))、RoboAware SCB([2610.11480](https://arxiv.org/abs/2610.11480))、Phantom Guardrails([2607.13083](https://arxiv.org/abs/2607.13083))、EvoUndo([2608.28363](https://arxiv.org/abs/2608.28363))、Flow-GRPO/AgentFlow(agentflow.stanford.edu)、AGL-SKILL(repo 技术报告，PDF 未读:未确认)

---

## 四个特别问题的回答

### 问题 1：是否已有工作把反事实干预/Shapley 用到 LLM agent harness、prompt 流水线或 workflow 组件的贡献估计上？

**有，但均未达到 H1 的完整形态。最接近的 3 篇：**

1. **HiveMind**（[arXiv:2512.06432](https://arxiv.org/abs/2512.06432)，AAAI 2026）——用 Shapley 量化 LLM 多 agent 系统中**每个 agent 的贡献**，识别低效 agent 后自动改其 prompt（Contribution-Guided Online Prompt Optimization）；DAG-Shapley 利用 workflow DAG 结构剪枝不可行联盟、复用中间输出，省 80% LLM 调用。
   **与 H1 差异**：归因粒度是"整个 agent 节点"，不是 agent 内部 harness 组件（prompt 段/工具接口/memory/规划/verification）；utility 是任务回报在 agent 间分配，不估计"组件修改的因果 Δ"；优化动作只有 prompt 重写，无参数化 Proposer。
2. **SkillSV**（[arXiv:2608.04562](https://arxiv.org/abs/2608.04562)）——对 agent skill（结构化长文档：rules/examples/scripts/heuristics）的**内部单元**做 Shapley 式反事实估值："only valid counterfactual skills are evaluated"，paired deletion + length-neutral padding 分离内容价值与 context 成本，rollout-budgeted 估计器处理噪声评估。
   **与 H1 差异**：对象是 skill 文档内部单元，非跨组件类型（prompt/工具/memory）的 harness 栈；用途是剪枝/压缩诊断，不接 RL advantage，不形成优化闭环。
3. **CHILL-Harness**（[arXiv:2607.25825](https://arxiv.org/abs/2607.25825)）——把 harness 编排适配形式化为因果学习：causal intervention effect learning 估计 **intervention-relative workflow advantage**，advantage-realizing orchestration 只执行期望优势足够的反事实 workflow 调整。
   **与 H1 差异**：在线运行时的 workflow 分支选择（何时触发反事实推理/选哪条路径），不是离线组件归因+patch 生成；"组件"是 workflow 步骤而非 harness 组件类型；无 Proposer 训练。

**旁证**：SHAP→prompt 组件解释（[2404.01332](https://arxiv.org/abs/2404.01332)：每个 prompt 组件对 LLM 决策的相对贡献）、TokenSHAP（token 级）、Prompt Valuation（[2312.15395](https://arxiv.org/abs/2312.15395)：ensemble 中整条 prompt 的 Shapley）、RoboAware SCB（[2610.11480](https://arxiv.org/abs/2610.11480)：state-locked 反事实分支→MCTS+Q-learning 蒸馏成 value——"反事实→value"同构于 Δi→advantage，但在具身 policy family 粒度）、VEvo-Harness（[2610.39158](https://arxiv.org/abs/2610.39158)：counterfactual dual-arm replay 作为 skill patch 准入）。**结论：反事实/Shapley 已被用于"agent 节点/skill 单元/workflow 步骤"粒度的贡献估计并部分闭环到优化，但"harness 组件级 Δi 估计→RL advantage→Proposer 训练"的完整链条无人做过。**

### 问题 2：Agent Lightning 的 in-context vs parameter policy 区分对 H2 的启示？它是否训练了"生成 workflow/agent 设计"的 policy？

**官方表述（v0.x README "Architecture" 节，已核实）**：数据接口统一，算法可插拔，"The algorithm reads spans, learns from them, and **posts updated resources such as refined prompt templates or new policy weights**"——即算法产物二分：**in-context 资源（改 prompt 模板，APO 路线，examples/apo）** vs **参数资源（新权重，RL/SFT 路线）**。论文（[2508.03680](https://arxiv.org/abs/2508.03680) §3.1.3）也明确支持 "optimizations beyond model finetuning, such as prompt tuning"。v1.0（[2608.17528](https://arxiv.org/abs/2608.17528)）把范式命名为 harnessed agentic RL（harness 拥有环境交互环，trainer 只见 LLM 请求-响应对），挑战含 advantage calculation、sample merging 等 credit assignment 工程问题。

**是否训练"生成 workflow/agent 设计"的 policy：否。** Agent Lightning（两版）训练的都是 **agent 在环内执行的 policy LLM**（动作/token 生成器），不是元级的"生成 harness/workflow 设计"的 Proposer。其 AGL-SKILL（2026-10 tech report）走"coding agent 改进另一个 agent"路线，但是否训练参数未确认（PDF 未读）。**对 H2 的启示**：(a) 同一数据底座上 in-context 与 parameter 两种 policy 更新可插拔切换，H2 的 Proposer 可先从 in-context（prompt 化的 patch 生成器）起步再升级参数化——两者共享轨迹数据接口；(b) v1.0 指出 harness-in-the-loop 训练的 advantage calculation 是核心难题，恰是 H1 要解决的输入。(c) Agent Lightning 的 skill 生态（AGL-SKILL/Agent Lightning Skill）证明元优化场景已被工程化，H2 应明确与它对比：Proposer 是否参数可更新。

### 问题 3：GRPO 式 group-relative advantage 用于"每个 state 生成 N 个 harness patch 再对比"是否已有人做？

**是——Evo²（[arXiv:2610.13025](https://arxiv.org/abs/2610.13025)，2026-10-09）是直接实现，是 H2 的头号竞品。** 摘要确认：harness 更新用双角色 pipeline（单一 policy 同为 **Proposer** 写 harness edits 与 **Reflector** 诊断效果指导修订）；权重更新方向上 harness 修改及其执行结果**同时指导 Proposer 和 Reflector 的训练**；EvoTIDE 管线用 edit extraction + prefix continuation 恢复可用轨迹，然后 **SFT + interleaved GRPO** 训练两个角色。基准：Polyglot 82.1%（最强基线 62.6%）、SWE-bench Verified 48.3%（41.0%），harness 跨任务迁移排第一；GPT-5-mini agent 24.4%→48.3%。
**与 H1/H2 的差异（我们的空间）**：Evo² 的 GRPO 信号是**整 patch 的任务分差**（bundle 级），不分解组件贡献——patch 内哪个组件编辑起了作用未知；无 H1 式局部反事实 Δi，无组件级 Shapley；Reflector 的"诊断"是 LLM 自由文本推理而非因果量化。**H1 的组件归因 + Δi→advantage 正是补上这一层的差异化。** 旁证：Flow-GRPO（AgentFlow，Stanford）把 GRPO 用于多 agent workflow 训练（planner/executor/verifier/generator 模块化框架），但那是训练 workflow 内 policy LLM 而非训练"生成 workflow patch"的 Proposer。
另：任务书问的"GRPO 用到 N 个 patch 对比"在 Evo² 里的形式是 GRPO 组成员=同一 harness 状态下的多个 edits（未读全文确认组构造细节，标记：**未确认**——基于摘要的 interleaved GRPO 描述）。

### 问题 4：RL 用于 prompt 优化（RLPrompt 等）与 H2 的区别？

**RLPrompt**（Deng et al., **arXiv:[2205.12548](https://arxiv.org/abs/2205.12548)**，EMNLP 2022；任务书编号 2209.07558 有误）用 RL 训练小型 policy network 生成离散 prompt。区别：
1. **动作空间**：RLPrompt=单条 prompt 字符串（一个组件）；H2=多组件 harness patch（prompt+工具接口+memory+context 管理+planning+error recovery+verification 的联合编辑）。
2. **环境/executor**：RLPrompt 的环境是"冻结 LM+下游任务"的单次调用；H2 的环境是"冻结 executor 在完整 agent harness 中的多轮 rollout"，信用经多层组件传播。
3. **归因需求**：RLPrompt 无组件交互问题（只有一个组件）；H2 的 bundle patch 必须回答"哪个组件编辑贡献了多少"——这正是 H1 存在的理由，RLPrompt 类方法无需也无法提供。
4. **reward 结构**：RLPrompt 需 reward stabilization（LM 环境的 reward 复杂随机）；H2 的 reward=harness 级任务得分差 ΔS，还需考虑 patch 间组件组合的非可加性。
同类工作谱系：APO/Agent Lightning examples/apo（in-context prompt 优化）、bandit prompt selection 类、PIAST（Shapley 选 few-shot）——均停留在单组件粒度。

---

## 勘误汇总（相对任务书）
| 任务书条目 | 正确信息 |
|---|---|
| COMA arXiv:1707.04395 | ❌ 错误（那是代数几何论文）；正确 **1705.08926** |
| Shapley Q-value arXiv:1908.07722 | ❌ 错误（那是天体物理论文）；SHAQ=ICML 2019 PMLR v97/wang19w，arXiv 版未确认 |
| RLPrompt arXiv:2209.07558 | ❌ 错误（那是控制论文）；正确 **2205.12548**（EMNLP 2022） |
| github.com/microsoft/AgentLightning | 404；正确 **microsoft/agent-lightning**（且已重构 v1.0） |

## 未确认清单
- SHAQ 的 arXiv 编号与完整作者列表（PMLR 页未 fetch 成功）
- AGL-SKILL PDF 内容（是否训练参数化 Proposer）
- Evo² GRPO 的组构造细节（组成员是否=同 state 多 patch）
- Agent Lightning v0.x 的 EPO 算法细节与 replay buffer 官方文档表述
- RUDDER 的 NeurIPS 2019 录用状态（页面未标注）；SHAP 无 arXiv（引 NeurIPS 2017 proceedings）
