# Lead 复核笔记：RRSI (arXiv:2609.24972)

> 2026-11-15晚：保留历史待核实记录，宽泛“没有任何工作训练proposer/归因空白”
> 不再作为当前结论。HarnessX明确训练task model，CHILL明确离线效果/决策学习，
> MultiPrompter训练prompt生成策略；与修改型Proposer完整同设定的区别和不确定性
> 见[原文核验](../../overnight_exploration_20261115/RELATED_WORK_COMPARISON.md)。

## 基本信息（已核实）
- 标题: RRSI: Regularized Recursive Self-Improvement of Agent Harnesses
- 作者: Peng Xia, Rujun Han, Zifeng Wang, Yanfei Chen, Yufan Zhuang, Yoonho Lee, Chengsong Huang, Han Yu, Zhongying CuiZhu, Yifei Ming, Huaxiu Yao, Burak Gokturk, Tomas Pfister, Chen-Yu Lee (Google Cloud AI Research 等)
- 版本: v1 2026-09-21, v2 2026-09-23, v3 2026-10-04。当前 v3。
- 发表状态: arXiv 预印本；未确认任何会议录用（README 仅说 paper is out）。引用格式为 @article arXiv preprint。
- 链接: https://arxiv.org/abs/2609.24972 ; HTML: https://arxiv.org/html/2609.24972v3 ; 代码: https://github.com/google-research/rrsi ; 项目页: https://regularized-rsi.com/

## 模型与角色（已核实，§4.1 Implementation Details + README）
- Executor policy: 冻结 Claude Opus 4.8（三个域全部；另报告一组 Gemini 3.5 Flash policy 结果：TB 64.6→78.7, SWE-bench 76.8→79.0）
- Proposer: Claude Opus 4.8（冻结，无参数更新）
- Analyst（跨轮失败反馈）: Claude Opus 4.8
- Leakage critic: Claude Opus 4.8
- Harvey LAB judge: Gemini 3.5 Flash（README）
- 结论：**无任何模型参数更新**。整个方法是 test-time search + selection 循环。

## Harness 修改对象（已核实 §3.1: "prompts, control flow, configuration, context management, tools, skills, memory, and subagents may all be modified, added, or removed"）
- 编辑空间完全开放；每个 edit 有 (component, hypothesis, diff) 三元组标签（README "Method to code" 表 + rrsi/propose.py）
- 代码证据: rrsi/history.py 中 L_t = {(t_i, l_i, h_i, d_i, ΔS_i, ΔC_i, a_i)}，每个 edit 一条 JSONL 记录；bundle 内所有 edit 共享同一次测量 (ΔS, ΔC, accepted)，**只有 bundle 被整体测量，无单 edit 独立归因**；"as b_t anneals to 1 the record becomes evidence about a single component"

## Reward（已核实 §2 Eq.1-3 + 附录 B）
- S(H;D) = 任务级 verifier 分数均值（Terminal-Bench/SWE-bench 单测通过率；Harvey LAB rubric criteria 比例；Frontier-Eng Medal points）；C(H;D) = policy token 成本
- k trials/task；evolve set 与 OOD held-out 明确分离（TB2.1 evolve → SWE-bench OOD；Harvey LAB 120 evolve/40 ID heldout → JobBench/GDPval/APEX OOD；EngDesign evolve → Frontier-Eng OOD）

## Credit Assignment 机制（关键！对 H1 的新颖性判断）
§3.2 "Evidence-Aware Credit Assignment" 的实际含义：
- 每个 candidate 记录 (component, hypothesis, diff, ΔS, ΔC, accepted)，供后续轮 proposer 条件化
- **这不是因果归因**：bundle 内多个 edit 共享同一测量；无反事实干预；无组件间交互估计；无 Shapley；"credit" 只是历史簿记（bookkeeping），作者自己也说 "successful mechanisms retain explicit credit"
- 结构性技巧: b_t annealed budget 从 b_max 退火到 b_min（Eq.4 余弦调度），后期 bundle≈1 使测量"更可归因"——这是**用稀疏化间接逼近单组件归因**，正是 H1 可以正面对比的弱点
- Structural pruning (B_t) 基于 g_t(l) = max ΔS over prune window（history.py yield_g），仍是观察性证据

## 主要数字（已核实 README 结果表 + §4.2）
- Coding: TB2.1 evolve 74.2→80.2 (+6.0); SWE-bench Verified OOD 82.0→83.8 (+1.8)
- Workspace: Harvey LAB evolve 89.4→90.5 (+1.1); ID heldout 86.9→89.2 (+2.3); JobBench 36.0→40.7 (+4.7); GDPval 48.8→52.3 (+3.5); APEX 34.2→37.9 (+3.7)
- Eng: EngDesign evolve 50.0→54.9 (+4.9); Frontier-Eng OOD 17.7→22.0 (+4.3)
- 比 unregularized baselines 平均高出至多 12.5%（OOD），policy token 少 30%
- Baselines: Meta-Harness (Lee et al. 2026b), AHE (Lin et al. 2026a), TTHE (Nie et al. 2026), HarnessX (Chen et al. 2026)——这些是 Related Work 里要追的引用（bib.bib3, bib4, bib5, bib7）

## 代码仓库真实内容（已核实 git tree）
- 完整实现了 evolution loop: rrsi/loop.py (33KB), propose.py (21KB), critic.py, selection.py, history.py, analyst.py, digester.py, calibrate.py, schedule.py, components.py, evaluate.py, gitops.py + 三域 adapter (domains/coding|workspace|eng)
- 无任何 training/finetuning 代码（无 trainer、无 optimizer、无 checkpoint）
- 候选在 git worktree 中评估；incumbent 始终是 evolve/<domain> 分支上的一个 commit
- Noise band δ 每域固定 (0.017/0.004/0.020) 或由 calibrate.py bootstrap 估计
- 组件集 K: prompt, control_flow, config, context_management, tools, skills, memory, subagents（components.py; 其中 K_str = client_tool, skill, memory, subagent 用于 novelty）

## 与 H1/H2 的对照
- H1 (组件级 credit assignment): RRSI 有 "Evidence-Aware Credit Assignment" 之名，但实质是历史簿记 + bundle 稀疏化间接归因。**没有**反事实单组件干预、没有交互项估计、没有把 credit 转成 RL advantage。H1 的因果化版本（配对任务级估计、交互感知 Shapley、CEM/置信序列决策阈值）仍是空白——但必须在论文里直接对比 RRSI 的命名。
- H2 (训练 Proposer): RRSI 的 proposer 是冻结 Claude Opus 4.8。**没有任何工作在此链条上训练 proposer**（待 teammates 补充验证 AHE/TTHE/HarnessX/Meta-Harness 是否训练——这是 H2 新颖性的关键）。
- 研究缺口确认: (a) 组件级因果归因 vs bundle 簿记; (b) proposer 学习 vs 冻结 proposer; (c) proposer 泛化能力评测协议本身。

## 未确认项
- RRSI 是否投稿/录用会议：未确认（arXiv v3, 2026-10-04）。
- v1→v3 具体差异：未逐版对比（v2/v3 间隔短，v3 加了附录 E.2 重复实验与 bootstrap 显著性）。
