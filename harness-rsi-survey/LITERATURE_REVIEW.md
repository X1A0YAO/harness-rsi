# LITERATURE_REVIEW.md — Harness RSI 系统文献综述

> 研究问题：Harness Recursive Self-Improvement（Harness RSI）——在 **Executor 模型权重冻结**的前提下，自动改进 Agent Harness（prompt、工具接口、memory、context 管理、planning、error recovery、verification 等组件）。
> 两个研究假设：**H1** 组件级 credit assignment（失败分析 + 局部反事实干预 + 组件修改的因果贡献估计，并转化为 RL advantage）；**H2** 用 RL 真正训练一个 Harness Improvement Policy（Proposer 梯度更新），区别于固定 LLM 反复生成 patch。
> 文献截止：2026-11-11（2026-11-12 增补 SciMARS/Harness² 追踪，见文末）。所有条目经一手核实（arXiv abs/HTML 全文、GitHub raw 文件、arXiv API）；无法核实的明确标注"未确认"。
> 本目录证据链：notes/lead/*.md（Lead 一手复核）、notes/core-papers/*.md、notes/rl-credit/*.md、notes/adjacent/*.md（团队成员分域笔记）。

---

## 使用说明（先读）

本综述按"离我们两个假设的距离"组织，而非按领域堆砌。每篇给出：准确引用（含 arXiv 版本与发表状态）、模型/角色/是否训练、修改对象、reward、归因机制、泛化评估、以及论文声称 vs 代码现实的差异。三个诚实性原则贯穿全文：

1. **不把"数据生成"说成"模型训练"**（如 HELIX 的 438 条 SFT 记录是数据，不是训练）。
2. **不把"候选排序/选择"说成 PPO/GRPO**（RRSI/SBCO/DGM 的 selection 是搜索，不是 policy gradient）。
3. **名字相同不等于机制相同**（RRSI 的 "Evidence-Aware Credit Assignment" 是历史簿记，不是因果归因——见 §1.1）。

---

## 第一部分：核心 Harness RSI 工作（逐篇精读）

### 1.1 RRSI（Google）— 冻结 proposer 的正则化进化搜索

**引用**：Xia, Han, Wang, et al. *RRSI: Regularized Recursive Self-Improvement of Agent Harnesses.* arXiv:2609.24972 (v1 2026-09-21; v3 2026-10-04, 当前版)。发表状态：仅 arXiv 预印本，未确认会议录用（README 更新日志只写 "paper is out"）。代码：[github.com/google-research/rrsi](https://github.com/google-research/rrsi)；项目页 regularized-rsi.com。

**模型与角色**（§4.1 Implementation Details，已核实）：
- Executor policy：**Claude Opus 4.8，全程冻结**（三个域共用；另有一组 Gemini 3.5 Flash executor 的替换实验：Terminal-Bench 64.6→78.7）。
- Proposer / Analyst（跨轮失败反馈撰写者）/ Leakage Critic：**全部是同一个冻结 Claude Opus 4.8**。
- Harvey LAB judge：Gemini 3.5 Flash（README "Method to code" 节）。
- **没有任何模型参数被更新。**

**修改对象**（§3.1）：编辑空间完全开放——"prompts, control flow, configuration, context management, tools, skills, memory, and subagents may all be modified, added, or removed"。每个 edit 携带 (component, hypothesis, diff) 三元组标签，由 `rrsi/components.py` 的信号校验 diff-to-component 归属。

**Reward**（§2 Eq.1-3）：S(H;D)=任务级 verifier 分数均值（Terminal-Bench/SWE-bench 单测通过率；Harvey LAB rubric 通过比例；Frontier-Eng Medal points），C(H;D)=policy token 成本。k trials/task。evolve set 与 OOD held-out 明确分离（8 benchmarks：TB2.1 evolve→SWE-bench OOD；Harvey LAB 120 evolve/40 ID held-out→JobBench/GDPval/APEX OOD；EngDesign evolve→Frontier-Eng OOD）。

**归因机制（对 H1 最关键）**：§3.2 的 "Evidence-Aware Credit Assignment" 实际实现（`rrsi/history.py`，已逐行读）：
- 编辑历史 L_t = {(t_i, l_i, h_i, d_i, ΔS_i, ΔC_i, a_i)}——每 edit 一条 JSONL 记录，记录组件、假设、diff、分数变化、接受与否。
- **关键限制：一个 bundle 的所有 edit 共享同一次测量**（"A candidate harness that bundles n edits receives one measurement (ΔS, ΔC, a) and every edit in the bundle carries it"）。无反事实干预、无单组件独立测量、无统计推断。
- 其逼近单组件归因的方式是**间接的**：L0 式退火编辑预算 b_t（Eq.4 余弦调度 b_max=4/3/4→b_min=1），后期 bundle≈1 使测量"更可归因"——用稀疏化换归因，代价是早期不可归因。
- Structural pruning（B_t，`history.py: prune_set/yield_g`）用 g_t(l)=max ΔS over prune window 决定删组件——观察性证据，非因果。

**消融与数字补充（core-papers-verifier 从全文核实，notes/core-papers/rrsi.md）**：workspace 域消融（§4.3 Table 2）——去掉任一正则化组都会"evolve 分更高、迁移更差"：无正则化 OOD-Avg 40.3（vs 完整 RRSI 43.6，H0 39.7）；去 proposal 正则 41.9；去 acceptance 正则 41.0。四个 baseline 的 OOD：Meta-Harness 40.6 档、HarnessX 持平 H0、AHE/TTHE 低于 H0（TTHE −1.7）。跨 backbone 迁移（Table 4）：Gemini 3.5 Flash 搜出的 harness 迁到未参与搜索的 Gemini 3.1 Flash Lite，TB 11.2→14.6。统计可靠性（附录 E.2）：task-level paired bootstrap 95% CI（TB +6.0 [+4.3,+9.3]）+ 一次独立重复搜索（OOD 43.6 vs 43.7）。附录 C 确认四个 baseline 的机制定位：Meta-Harness=对外层 harness 代码的 agentic 优化（即 HELIX 一系）；AHE=observability-driven 进化；TTHE=test-time harness 进化+agentic judge 选择；HarnessX=模块化类型化原语组合+trace-driven 适配（arXiv:2606.14249）。§5 还引用了 Ding et al. 2026 的 "delta attribution separates edits that install a reusable mechanism from those that merely fit the evolution tasks"——与组件归因直接相关的最新线索（全文未读，标注待查）。

**泛化评估（领域标杆）**：evolve split +5.1~+6.0；ID held-out +2.3；五个 OOD benchmark +1.8~+4.7（README 结果表全数字已核实）；比四个未正则化 baseline 的 OOD 平均高至多 12.5%，且省 30% policy tokens。附录 E.2 有 task-level paired bootstrap 和一次独立重复搜索。

**论文 vs 代码**：一致性高。代码树（已核实）完整实现 loop/propose/critic/selection/history/analyst/digester/calibrate + 三域 adapter；**无任何训练代码**（无 trainer/optimizer/checkpoint）。候选在 git worktree 中评估，incumbent 是 evolve/<domain> 分支上的 commit。论文没有承诺训练——它就是搜索方法，论文与代码口径一致。

**对 H1/H2 的含义**：RRSI 证明了冻结 proposer 的正则化搜索已是强 baseline（8 benchmark OOD 全面正增益），且其 "credit assignment" 命名占据术语空间但机制是簿记——**H1 必须以因果化差异定位并与 RRSI 的 bundle-measurement 直接对比；H2 的"训练 proposer"在 RRSI 中完全空缺**。

---

### 1.2 Evo² — H2 的直接实现（2026-10-09，最新最强竞品）

**引用**：Xu, Zhang, Zhou, Lambert, Chen, Li, Hard, Mathews. *Evo²: Evolving the Evolver through Weight-Harness Co-Evolution.* arXiv:2610.13025 (v1, 2026-10-09)。仅 arXiv，未确认发表。代码：abs 页未给链接，未确认。

**模型与角色**（§4.1，已核实全文）：
- Executor：**Qwen3.8-27B（FP8, greedy），冻结**；闭源线用 GPT-5-mini / Claude Haiku 4.5 当 executor（同样冻结）。
- **Evolver = 同一个 Qwen3.8-27B，但被 EvoTIDE 训练**：单 policy 双角色（Proposer Type A 自主编辑 / Type B 按 directive 编辑；Reflector 三选一：revise/crossover/keep），共享参数 θ，SFT warm start + interleaved GRPO。
- 这是目前唯一对"harness improvement policy 本身"做梯度训练的公开工作。

**修改对象**：harness 源码的 file edits（多文件编辑序列）；搜索组织为 harness 变体树 + crossover searching（策略库 S={sj}，Reflector 可选 donor strategy 让 Proposer 跨分支融合）。

**Reward**（§3.3.2 公式 2，已核实）：r_P^exec = V̂(h′)−V̂(h)（Proposer：edit 前后任务分差）；r_R^exec = V̂(h1)−V̂(h0)（Reflector：干预前后差）；keep=0；malformed/no-op/无效 crossover 负惩罚；Type B 触及 directive 所指文件有小 bonus；**Reflector 正增益仅在 trace 中有"新机制确实运行过"的证据时记入**（执行验证启发式）。GRPO advantage = 组内 reward 减均值（A_i = r_i − (1/G)Σr_j，token loss 用 L_max 归一化）。Parent 采样按 w(h)=εp+|V̂(h)−1/2| 加权保留高低分两端。

**结果**（Table 1）：Polyglot 82.1 vs 最强 baseline GEA 62.6；SWE-bench Verified 48.3 vs HGM 41.0；LiveCodeBench 58.0。Baselines（SICA/DGM/HGM/GEA，全部未训练 evolver）。闭源 GPT-5-mini 24.4→48.3（60-task SWE 子集）。memory 域（LoCoMo/LongMemEval）也验证。

**Evo² 没做的（H1/H2 剩余空间，全文证据）**：
1. reward 全部是 harness 整体前分后差——**无组件级归因、无反事实、无交互项**；"diagnose" 是自由文本。
2. **无归因→advantage 转化**：GRPO advantage 是纯 outcome 组内基线。
3. 评测的是 evolved harness 的 held-out 表现与迁移（§4.3）；**未报告 evolver 自身的 learning-to-improve 协议**（在新初始 harness/域上，训练后 evolver 的样本效率曲线 vs 未训练 evolver）——§4.6 被截断，标注"未确认"。
4. Executor=Evolver 同一模型，未研究能力解耦。

**判定**：**H2 按原始表述（"训练专门的 harness improvement policy"）已被 Evo² 覆盖且结果强劲。**H2 存活必须换轴：要么做 credit-informed advantage（H1×H2 联动），要么做 evolver 泛化协议（Evo² 未做，待 §4.6 补证）。

---

### 1.3 SBCO — H1 的最近框架竞品（结构化但非因果）

**引用**：Kulkarni, Paul, Kumar, Tzou, Chappidi (Samsung Research America). *SBCO: Self-Supervised, Verifier-Grounded Harness Optimization For Planning Agents.* arXiv:2608.10157 (v1, 2026-08-10)。仅 arXiv，未确认。

**模型与角色**（§4，已核实全文）：Executor = GPT-5.4-mini（冻结）；critic/strategist = GPT-5.4-medium（冻结）。**fixed meta-agent，无训练**。所有优化是文本空间 TextGrad 式 propose→grade→critique→revise。

**机制**：harness 分解为 (P prompt, T 冻结工具, V 学习的 verifier bank, Π 执行 policy)；近似块坐标上升：交替(a)固定 P,Π 学每约束 verifier（signature block→implementation block，F1 gating：τP=0.80/τR=0.55）(b)固定 V 优化 P,Π。外层 Alg.1 按序遍历块；内层 Alg.2 = tactical refinement（T=5）+ strategic pivot（≤2 次，critic 看全部历史策略）+ keep-best ratchet；下游可 escalate 重开上游 verifier。

**结果**：DeepPlanning（Travel+Shopping）上以 4-5.5× 少的预算匹配/超过定制 HGM-C（Travel 84 vs 83；Shopping +3 match/+9 case acc）；86% 增益来自 F1≥0.80 的 verifier；train-val gap 小；policy 可跨 backbone 迁移。

**SBCO 没做的（H1 空间）**：
1. 块 = 3-4 个粗粒度功能块（prompt/verifiers/policy），**不是组件级分解**（memory、context 管理、error recovery 不在其 planning 域 harness 里）；块贡献从未被估计——坐标上升只做贪心改进，不回答"每块贡献多少"。
2. **无反事实/因果推断/显著性/交互项**；escalate 是启发式。
3. 泛化协议弱：train+val 合并报告（作者自己给了辩解与 gap 数据）；无独立 held-out benchmark；域限于"约束可程序化验证"的 planning。

**判定**：SBCO 占据"结构化（非 monolithic）harness 优化 + 学习信号接地"的位置。H1 若只做"拆块分别优化"= 重复造轮子；**H1 存活的定义 = 实验性因果归因（反事实干预 + 统计估计 + 交互项 + credit→advantage）**。

---

### 1.4 ModularRSI — 模块化 harness 进化（H1 另一近邻，2026-09）

**引用**：Wu, Ren, Li, et al. *ModularRSI: Modular and Generalizable Recursive Harness Self-Improvement.* arXiv:2609.14857 (v1 2026-09-14; v2 2026-10-09)。仅 arXiv，未确认。

**机制**（abs 页核实，全文未读——标注）：对比同任务成功/失败轨迹 + 跨任务聚合证据识别 recurring deficiencies；**harness 分解为 5 个功能模块（Agent Loop / Tool Use / Observation Management / Context Management / Task Completion Detection），每模块在受限范围内独立进化**，再 integration stage 合并解冲突；2000 个 benchmark-disjoint 进化任务；TB2.0 + SWE-bench Verified 上 in-domain/cross-domain 提升，跨基础模型迁移。

**对 H1 的含义**：模块化分解 + 对比失败分析 + benchmark-disjoint 泛化已被占位。**剩余差异：其归因是对比启发式（LLM 读成对轨迹），不是实验因果归因；模块间交互只在 integration 被动解冲突，无交互项估计；无 credit 信号外传（proposer 冻结）。** H1 实验的模块划分建议直接对齐其 5 模块 + RRSI 组件集，便于可比。

---

### 1.5 He 2026 — H1 的动机实证（measurement paper，带全部代码+prereg）

**引用**：He, Rong. *Does Failure Feedback Direct Agent Self-Modification?* arXiv:2610.14662 (v1, 2026-10-10, 28页)。仅 arXiv (cs.SE)，未确认。ancillary files 含全部代码、数据、逐数字复算脚本、预注册文件（factorial 实验代码 code/v2/factorial.py）。

**核心发现**（abstract 逐句核实）：
- 定义 directedness：比较"修复随机选定目标失败"vs"修复父代其他失败"。**145 个 DGM 公开日志的合格修改中未检测到目标特定优势**——DGM 式失败反馈实际不定向。
- 受控实验：Qwen3-4B 目标反馈比匹配同类别反馈高 20pt（预注册分析）；Phi-4-mini +7pt 不显著。
- **目标修复不必然带来 held-out 改进**；held-out 增益集中在"可识别可修复失败机制"（planted errors、自然 tool-interface failures）；edit localization 与 regression screening 收益因场景而异；8 步修订循环与 GEPA 最终 held-out 准确率相近。
- 建议：分开报告 target repair / transfer to related failures / held-out net change。

**对我们的价值**：(1) H1 最强动机证据（现状归因无效）；(2) directedness 指标与 prereg/factorial 协议可直接复用；(3) 风险预警（归因准 ≠ 端到端收益）；(4) 它本身没提出归因方法——留下方法空白。

---

### 1.6 其余核心工作（要点）

**HELIX**（arXiv:2608.13951, v1 2026-08-14, Fan & Huang, HKUDS；仅 arXiv）：model-harness co-evolution substrate；typed ports/atoms/recipes/product shells/runtime policies 分解，干预显式可审计（provenance）；"sibling trajectories"（同任务不同 harness candidate 的轨迹）= 天然反事实对照数据，但用途是**造训练数据**（200-slot slice → 438 条 SFT/critic/filter/preference 记录——数据生成，**未声称完成训练**）；仅 one evolution round on code repair，65-candidate portfolio，+4.0% over "Pi"（Pi 具体指代未确认）。**与我们 H1 的差异：干预可审计 ≠ 贡献估计；它不量化组件贡献。** 代码 github.com/HKUDS/HELIX。**注意：RRSI 附录 C 将其引用为 baseline "Meta-Harness"（Lee et al., 2026b）**——即 RRSI 的比较对象里就有它，且其 workspace-OOD 表现（Table 1: JobBench 37.1/GDPval 49.1/APEX 35.7）可作参照。

**Co-Harness**（arXiv:2607.22688, v1 2026-07-17, Chen, Xiao, et al.；仅 arXiv）：post-training 阶段 harness 优化与模型微调交替；**HarnessCritic（LLM）分析失败轨迹→识别 harness 级失败模式→提出"经验证的局部更新"**——LLM 启发式归因，无控制实验；模型侧在好轨迹上 SFT（distill scaffolding into weights）。200+ 小时 autonomous case study。与 H2 方向不同（它训 Executor 不训 Proposer）；与我们 Executor 冻结设定冲突，作"harness+weights 共进化"路线代表。

**Co-Evolving Harnesses and Models**（arXiv:2609.09134, v1 2026-09-08, Yu, Bi, et al.；仅 arXiv）：7 个 enterprise 任务上先弱模型 evolve harness 再轻量微调；**关键发现：evolved harness 下用专家完整轨迹 imitation 全面回退（-4~-30pt），unevolved harness 下同一过程有效**——"model-harness fit"被破坏（弱模型学到专家 planning 却执行不了，且不再匹配围绕其原生风格演化的 harness）。解法：on-policy expert-correction（MLE agent 定位失败 turn，专家只重写该 turn）。**对 H1 的价值：组件-组件/组件-模型交互非单调性的实证证据（动机引用）；其 localization 是时间维（turn）而非结构维（组件）。**

**Evo-Harness**（arXiv:2608.15071, v1 2026-08-15/v2 08-30, Wei, Shi, et al., A-EVO-Lab；**EMNLP 2026 Main**）：online harness learning 形式化（冻结 agent 在连续任务流更新结构化 harness）；context-to-harness skill compilation（单次噪声执行→可复用 skill harness）；5 benchmarks。**其摘要自己批评 prior works "rarely validate ... or isolate the underlying drivers of improvement"——H1 空白的直接文献证据。** 对象限于 skill/memory 类组件；冻结；无归因。

**Harness Updating Is Not Harness Benefit**（arXiv:2605.30621, v1 2026-05-28/v2 2026-11-04, Lin, Wu, et al., 同 A-EVO-Lab；**EMNLP 2026 main**）：分解 harness-updating capability（产出有用更新）vs harness-benefit capability（从更新获益）。发现：updating 与 base capability 无关（flat；Qwen3.5-9B 的更新增益≈Claude Opus~4.6）；benefit 非单调（弱少/中多/强降）。**对 H2 双重意义：威胁（审稿人可引它说"evolver 能力不重要"）+ 机会（它只研究冻结 LLM 的 base capability，没研究"被训练的 proposer vs 冻结 proposer"——恰是 H2 的实验；且 flat 结论暗示 capacity 路线到顶，需要 learning/归因路线）。** 其两能力分解协议可复用于 proposer 评测。

**AEL**（arXiv:2604.21725, v2 2026-08-25, Xu, Han, et al.；**EMNLP 2026 Findings**）：双时间尺度 harness 进化——快：Thompson Sampling bandit 逐 episode 选 memory-retrieval policy；慢：LLM reflection 按 diagnose-before-prescribe 注入新检索 policy 作为 arm。组合 Sharpe +27%、工单路由 +18%/+51%；机制研究显示增益因果。**单组件（memory-retrieval）+ arm 池选择；是 H2 黑盒 bandit 方案的最近先例。**

**Beyond Prompts**（arXiv:2609.05736, v2 2026-09-09, Zhao, Ruan, et al.；**EMNLP 2026**）：resource-bounded harness selection 协议（mean/worst-condition held-out lift、repeatability、**RelLift95(B)**）；搜索面限定 prompt + tool-boundary middleware（guarded intercepts）；其 **PRISM** 优化器 = 失败聚类→路由修复到 prompt/middleware/联合面（Pareto 搜索内）。BFCL +14.2 / tau2-Retail +14.9 / tau2-Telecom +10.1pt；消融把 margin 主要归因于 failure-surface routing。**任务清单中的"PRISM"即此（非独立论文；cs.CL 另有 8 个同名无关工作，已逐一排查）。** 其 routing = H1 的工程化弱版本（启发式聚类，无反事实/估计/推断）；**RelLift95(B) 协议应被我们采纳**；必引 baseline。

**RHO**（arXiv:2606.16458, v1 2026-06-15, Elmaaroufi, Svegliato, ..., Zaharia；仅 arXiv）：robotics 域 harness 优化——coding agent 训练时搜索可解释 neurosymbolic 多文件 policy 仓库（Repositories-as-Policies）；LIBERO-PRO 45.0%（π0.5 12.83%）；RAI O3DE 上优化部署 agent 的 prompts+tools+控制代码 harness，23.5%→44.3%，wall-clock −20%。证明 harness 优化范式跨域扩散；搜索式，无归因/训练。

**SciMARS**（arXiv:2611.12552, v1 2026-11-09, Wu & Liu, Northwestern；仅 arXiv；笔记 notes/lead/scimars-notes.md）：多智能体科学发现域的 **task-local 模块化 harness 适应**。H=(P 角色程序, C 协调契约[, M 记忆策略])；每组件一个独立冻结编辑器（互不可见提案、validator 强制 scope）+ 逐候选单次 probe（隔离快照）+ composer（只能选已 probe 过的选项）+ 当轮 selector + 结构化 lesson 反思。结果：ASB 8/18→12/18（GPT-6-Astra）、ScienceAgentBench 11/38→14/38、AppWorld 5/20→11/20。**关键定位**：(a) 自称建立在 Harness2（Xu et al. 2026，propose-probe-compose，编号未确认）原则上；(b) optimizer 明确不自改（"recursion over the execution harness; the meta-level optimizer does not rewrite itself"）；(c) **task-local——修改不跨任务累积**，每评测任务重置；(d) probe 是单次执行的启发式比较（论文自认"stochastic executions do not establish a causal effect"），无配对差分估计量/CI/序贯停止/credit 分解/训练信号。**对我们的意义**：与 ModularRSI/SBCO/HarnessX 一起证明"组件分解+probe"正在成为社区工程共识，但统计推断与训练信号两块仍无人做——不改变 H1'/H2 的空白判定（四要素乘积仍为 0）。§4.3/§5/附录未读（HTML 截断，标注）。

**Harness²**（arXiv:2610.14224, v1 2026-10-09, Xu, Chen, CuiZhu, ..., Pfister，**Google Cloud AI Research，RRSI 同组**；代码 github.com/google-research/harness2；笔记 notes/lead/harness2-notes.md 含全文精读）：**开放世界双层递归 harness 进化**——这是 2026-11-12 追踪 SciMARS 引用链后新增的第一梯队竞品。机制：执行 harness K=8 组件（**采纳 AHE 的 file-level 分解并 +middleware plugin**：prompt/guardrails/memory/skills/tool guidance/scripts/subagents/middleware）；任务级递归 = contrastive **Propose-Probe-Compose**（每候选**单次**执行的对照观察，作者三重自认可靠性局限：随机性/共享偏差/只 inform 不 verify）；**harnessing 级递归**：任务后反思改进记录 → harness improvement library（可执行 harness + EXPERIENCE.md + 索引）引导未来任务，下一任务仍从 H0 出发（跨任务只传 library）。Executor：Gemini 3.5 Flash / GLM-5 冻结（OpenCode/Codex 载体）；editor：Claude Opus 4.8 冻结；**无训练**。结果：WB +11.5 / JobBench +4.5 / LAB +11.8pt（单步），parallel recursion k=5 再 +3.9~6.7；**library 跨 benchmark 迁移（JobBench→WB）与预算-库质量正相关（Fig.7）**。**对我们的意义**：(1) 占位了 E4 的上下文累积弱版本（"improve both the current harness and how future harnesses are improved"问题句几乎与我们相同）；(2) 其 probe 是"C³A 适用但被单次对照限制"的完美案例——统计化升级是直接可做的对比实验；(3) E4 剩余空间收窄为"受控评测协议 + 上下文 vs 权重两条累积通道的对比"（见 NOVELTY_ANALYSIS §2.7）。§3.2 主表/§4/附录未读（截断，标注）；其 bib 还暴露了 open-world harness RSI 子家族（Harness Scaling 等，编号未取，TODO 补查）。

**mini-SWE-agent**（github.com/SWE-agent/mini-swe-agent，v2；Princeton/Stanford，SWE-bench 原班人马）：**工具/基线，不是 RSI 工作**。~100 行 agent 类；仅 bash 无 tool-calling；完全线性 history（trajectory==messages，README 自述 "Great for debugging & fine-tuning"）；subprocess.run 独立执行；YAML config 管理 system/instance/action template、step limit 等；>74% SWE-bench Verified；README 明确研究定位："You are doing FT or RL and don't want to overfit to a specific agent scaffold"。**无独立论文（引用指向 SWE-agent arXiv:2405.15793, NeurIPS 2024）——标注：工具论文未确认。** 对我们的价值：组件边界清晰（prompt 模板/动作接口模式/上下文截断/沙箱/预算 config）+ 线性轨迹易做失败分析 + subprocess.run 语义利于反事实实验复现。

**DGM**（arXiv:2505.22954, v1 2025-05-29/v3 2026-03-12, Zhang, Hu, Lu, Lange, Clune；代码 github.com/jennyzzt/dgm；会议未确认）：开放式进化，agent 档案库 + foundation model 生成变体，SWE-bench 20.0→50.0、Polyglot 14.2→30.7。自指性要求任务能力=自改能力（coding 域成立）；验证是整体 benchmark 评分。He 2026 已实证其失败反馈不定向。

**RRSI 四 baseline 与两个补充先例（core-papers-verifier 核实，notes/core-papers/rrsi-baselines.md，摘要级+RRSI 附录 C 交叉对照）**：
- **AHE**（arXiv:2604.25850, v1 04-28/v4 05-18, 复旦 NLP，Lin et al.）：Agentic Harness Engineering——组件文件级 observability + 分层下钻证据库；TB2 69.7→77.0（超 Codex-CLI），token −12%；**decision observability：每 edit 附自我声明预测、下轮按任务结果验证（falsifiable contract）——预测-验证式组件归因，比 RRSI 簿记更接近归因但仍为观察性**；组件类消融定位增益于 tools/middleware/memory 而非 system prompt；跨 3 模型家族 +5.1~+10.1pp。全文未逐节读（标注）。
- **TTHE**（arXiv:2607.08124, v3 2026-11-04, HKBU/CUHK-SZ）：Test-Time Harness Evolution——**无标签 test batch 上进化 harness 种群**，明确"without weight updates, access to final-answer labels, or a separately trained adaptation model"；reward 是 execution-derived proxy（自认 proxy reliability 是核心挑战）；6 个执行型 benchmark。在 RRSI 的 workspace 域是 OOD 最差 baseline（低于 H0）。
- **HarnessX**（arXiv:2606.14249, v3 07-23, 腾讯等）：typed primitives + substitution algebra + AEGIS 进化引擎；5 benchmark 平均 +14.5%；摘要声称"trajectories 变成 harness updates 和 model training signal"——**是否真实训练未确认（需全文）**；第三方 LiteEvo (2609.33146) 批评其"每基准 1~1.75 亿 meta-agent tokens、在进化任务上报告增益"（竞争性陈述，引用需谨慎）。
- **HDA / Ding et al.**（arXiv:2610.22466, 2026-10-15）：Harness-Delta Attribution——11 executor × 3 框架，把 search-set 增益三分解：**overfitting 平均 54%、test-time scaling 14%**，14/21 设置中二者合计>50%；结论"validation-based 信号不足以防过拟合"。事后评估协议、非过程内归因——是 H1 动机的量化证据，也划清了 H1 的边界（我们要做的是过程内、修改级）。
- **SkillSV**（arXiv:2608.04562, 2026-08-05）：agent skill 内部单元的 structure-aware Shapley 估值（paired deletion + length-neutral padding + rollout-budgeted estimator），用于剪枝/压缩——**H1 统计机器的最近先例（静态、回路外）**。
- **HiveMind**（arXiv:2512.06432, AAAI 2026）：Contribution-Guided Online Prompt Optimization——Shapley 量化多 agent 系统中每个 agent 节点贡献，识别低效 agent 后自动重写其 prompt；DAG-Shapley 利用 workflow 结构省 80% 调用。**"Shapley→闭环优化"在 agent 节点粒度被占位**；但粒度是整 agent、动作只有 prompt 重写、无组件级 Δ、无参数化 proposer（rl-credit 团队核实）。
- **CHILL-Harness**（arXiv:2607.25825）：Counterfactual Harness Learning——causal intervention effect learning 估计 intervention-relative workflow advantage，运行时只执行期望优势足够的反事实编排调整。"反事实 advantage→编排"在**运行时分支选择**粒度被占位；非离线 patch 优化、无 proposer 训练（rl-credit 团队核实）。
- **CCI**（arXiv:2605.05716, 2026-05-07, preprint under review）：2^5 组件全因子 + 精确 Shapley + 交互项；All-In 次优（单工具 +32%、3 组件 +79%）；**56.3% 可加性违反 → 贪心组件选择不可靠**——H1 交互项必要性的现成证据（静态、子集选择、回路外）。

---

## 第二部分：RL 算法与 Credit Assignment（方法论基础）

详细笔记见 notes/rl-credit/*.md。要点：

**Agent Lightning**（arXiv:2508.03680, v1 2025-08-05, Luo et al., Microsoft；代码 github.com/microsoft/agent-lightning——注意任务书大小写 AgentLightning 404，正确为小写；会议未确认）：把任意 agent 执行 MDP 化（semantic variables + calls，公式 1-4；单次 LLM 调用=一个 action），LightningRL 层级式：上层 trajectory-return 分摊到每次调用，下层兼容 PPO/GRPO 类算法；**AIR（自动中间奖励）用系统监控信号（如 tool call 状态）给中间 transition 赋 reward**——与我们"组件状态信号→shaping reward"设想同族；**训练对象是 agent 内 policy LLM，不是元级 Proposer**；其统一数据接口是做 H1 干预/对比实验的现成底座；in-context policy（APO 路径）vs parameter policy 双模式是 H2 的重要参照。

**PPO**（arXiv:1707.06347, v2 2017；技术报告未投稿会议）：token-level on-policy；对 patch 生成的利：端到端训 proposer；弊：需训 critic（非标准 state 空间难学），且 token-level credit 与 patch-level 因果贡献脱节——**正是 H1 补位处（Δi→token advantage 广播）**。

**GRPO**（Shao et al., DeepSeekMath, arXiv:2402.03300 v3, §2.2.1 公式 3-5；R1 arXiv:2501.12948 放大应用——R1 本轮未重抓，标注）：组内归一化 advantage，无 critic。**对"每 state 生成 N 个 harness patch 组内对比"天然适配（Evo² 已用）；组内对比=粗粒度反事实（整 patch 互为对照），组件级仍需 H1。**

**DPO**（arXiv:2305.18290, v3; NeurIPS 2023——arXiv 页未标注，标注"未在 arXiv 页确认"）：同 state 两 patch 的 eval 差构成偏好对，离线低成本；只吃二值偏好丢幅度；作为 H2 的 baseline 变体。

**Counterfactual/多智能体 credit**（COMA arXiv:1707.04395 等；Shapley Q-value、SHAP、CheckList arXiv:2005.04118、RUDDER arXiv:1806.07857、HCA arXiv:1912.02503——详见 notes/rl-credit/credit-assignment.md，若该文件缺具体条目则以"待补"标注）：temporal/multi-agent credit 与我们 structural（组件维）credit 是不同维度；COMA 的反事实基线（去掉 agent i 的 marginalized Q）思想可迁移为"去掉组件 i 的 marginalized S"。

---

## 第三部分：相邻领域 30 项总表

见 [RELATED_WORK_MATRIX.md](RELATED_WORK_MATRIX.md) 与 notes/adjacent/ADJACENT_SUMMARY.md。关键勘误（任务书编号错误，已逐一证伪并找到正确编号）：PromptBreeder→2309.16797（原 2312.02123 是光学论文）；RLPrompt→2205.12548（原为控制论文）；DSPy→2310.03714；EoH→2401.02051；FunSearch→无 arXiv（Nature 625:468, 2024）；Alita→2505.20286。

---

## 第四部分：综合判断——真实的研究空白

三条件乘积检验（多组件对象 × 训练的 Proposer × 组件归因信号）在全部已核实工作中满足数为 **0**：

| 条件 | 满足的最近工作 | 缺口 |
|---|---|---|
| 多组件 harness 对象 | RRSI、ModularRSI、SBCO、DGM、SICA | — |
| 训练的 Proposer | Evo²（唯一，SFT+GRPO） | RLPrompt（仅 prompt 串）、FlowReasoner（query 级一次性 workflow）不满足多组件 |
| 组件归因信号 | 无人（RRSI 簿记/SBCO 贪心分块/ModularRSI 对比启发式/He 2026 只诊断不方法） | DyLAN Agent Importance Score（COLM 2024）最接近但一次性、非反事实 |

**空白 1（H1'，经 2026-11-11 补检修正后的精确定义）**：组件归因的**统计机器**已被部分占位——SkillSV (2608.04562) 对 skill 工件内部单元做 Shapley 估值（paired deletion + rollout-budgeted estimator）；CCI (2605.05716) 对 5 组件做 2^5 全因子+精确 Shapley+交互项（证明 56.3% 可加性违反、贪心不可靠）；HDA/Ding (2610.22466) 把进化增益事后三分解（overfitting 54%/算力 14%/残差）；AHE (2604.25850) 的 decision observability 让每 edit 附预测、下轮验证（falsifiable contract）；HiveMind (2512.06432, AAAI 2026) 已把 Shapley→agent 节点贡献→闭环 prompt 重写打通；CHILL-Harness (2607.25825) 把反事实 advantage 用于运行时编排选择。**仍然空白的是四要素乘积**：(a) 归因对象是 harness 内部组件的**修改/编辑**（非 agent 节点/workflow 分支/静态单元/子集）(b) 在**离线改进回路内**在线、预算受控、序贯（非运行时编排、非一次性离线）(c) credit→advantage/reward-shaping 转化 + **proposer 梯度训练**验证（无人做）(d) directedness 式在线归因质量评测（He 2026 协议的修改版）。

**空白 2（H2 重定义后）**："用组件归因信号改进 proposer 训练（credit-informed advantage）并评测 proposer 自身学习能力"不存在。Evo² 是 outcome-only reward 的 GRPO；HUINHB 提供了能力分解协议但没训练；Agent Lightning 训练的是 policy LLM 不是 Proposer。

**已被覆盖、不应再做的**：单纯"训练 proposer"（Evo²）；单纯"拆模块进化"（ModularRSI）；单纯"结构化交替优化"（SBCO）；单纯"正则化搜索"（RRSI）；单纯"失败聚类路由"（Beyond Prompts/PRISM）；单纯"bandit 选策略"（AEL）；单纯"组件 Shapley/factorial 静态测量"（SkillSV/CCI）；单纯"预测-验证式 edit 合同"（AHE）；单纯"事后增益分解"（HDA）；单纯"Shapley→agent 贡献→闭环 prompt 重写"（HiveMind）；单纯"反事实 advantage 做运行时编排"（CHILL-Harness）。
