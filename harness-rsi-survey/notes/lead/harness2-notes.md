# Lead 精读笔记：Harness² (arXiv:2610.14224v1) — E4 空间的部分占位与剩余判定

> ⚠️ 本文件是初版笔记（基于摘要+§1-2）。全文 §1–§3.1 精读与最终判定见下方"全文精读"节；两节结论一致，全文节补充了机制细节与修正后的论文定位。

> 来源：https://arxiv.org/html/2610.14224v1（§1–§3.2 已逐节核实；§3.2 表格/§4 分析/附录被截断，标注）。代码 github.com/google-research/harness2（未读）。
> 日期：2026-11-12。作者：Ruiyao Xu（Northwestern/Google）, Yanfei Chen, CuiZhu, Dalvi Mishra, Ming, Yu, Han, Lee, Pfister（Google Cloud AI Research，RRSI 同组）。

## 模型与角色（§3.1 已核实）
- Executor：**Gemini 3.5 Flash 与 GLM-5（冻结）**，在 OpenCode 与 Codex 两个现成 harness 下（4 个配置）
- Harness editor（改进器）：**Claude Opus 4.8（冻结，OpenCode 下运行）**
- Agentic selector（k>1 时匿名比较 deliverable）：同冻结模型
- **无任何模型训练**。与 RRSI 同：冻结双模型（executor + editor）结构。

## Harness 结构（§2.1）
- H=(c1..cK)，**K=8 组件**：system prompt / guardrails / memory / skills / tool guidance / scripts / subagents / middleware plugin——**采纳 AHE 的 file-level 分解并扩展 1 个组件**。每组件=运行时挂载的一个文件。
- 开放世界任务流 q1..qN，**无 GT/标签/验证反馈**；每任务从公共初始 harness H0 出发（任务内可有限重跑）。

## 双层递归机制（§2.2–2.3，全部核实）

### Task-level recursion：contrastive Propose–Probe–Compose（公式 1）
- **Propose**：先取参考执行 e0；再提**两个候选**——invariant candidate（跨域 agent 缺陷：planning/tool use/context/delegation）+ domain-specific candidate（当前域知识/流程/约束）；可从 library 复用/改编组件
- **Probe**：每候选在**同任务、匹配的模型与环境配置**下执行一次，与参考对比得 behavioral contrast——**每候选单次执行**，作者自认"execution stochasticity and shared model biases limit the reliability of the evidence"，contrast 只 inform 后续 composition，不验证正确性
- **Compose**：读参考+候选+diff+全部任务内执行证据，选择性合并/修订/采纳/保持；每个决定 tied to 具体观察而非假定分数增益
- Parallel recursion（k 候选+k 组合会话，RSA 聚合原则）与 Sequential recursion（k 链式步）扩展此步
- Final selection：k>1 时匿名 deliverable 比较（标注 ⭐=adoption 而非 verified optimality）

### Harnessing-level recursion（公式 4）：R_{t+1} = Update(R_t, H*_t, D_t)
- 任务后反思完整改进记录 D_t（参考执行/候选/probe/组合决策/选择结果），**提取 lessons：哪个修改解决了观察到的缺陷、什么条件下、什么后果**
- **harness improvement library**：每条 = 可执行 harness + EXPERIENCE.md（适用情境/lessons/支持证据）+ 索引
- **"Lessons are retained only when supported by execution contrasts; selecting an output alone does not establish transferability"**——lesson 的保留门槛是执行对照
- 下一任务**仍从 H0 出发**（不继承执行 harness！），但改进由更新后的 R_{t+1} 引导（组件被选择性复用/改编进 Propose）
- 模型权重、阶段指令、决策规则固定，**只有 library 进化**

## 关键实验声明（§1/§3.1 已核实；数字表未读）
- 单步提升：WorkBuddy-Bench +11.5 / JobBench +4.5 / LAB Partial +11.8pt
- +Parallel recursion (k=5)：再 +3.9/+4.2/+6.7
- **E4 相关的两个发现（§1 文字 + Figure 7 引用）**："Libraries accumulated with a larger recursion budget support stronger subsequent harness edits even without additional probing"（更大探索预算积累的 library 支持更强的后续编辑——改进能力的跨任务收益）；"a library transferred from JobBench improves performance on WorkBuddy-Bench"（**跨 benchmark 迁移**）

## 对我们 H1'/H2/E4 的最终判定

### Harness² 已占位的（更新 NOVELTY_ANALYSIS 的依据）
1. **"改进过程本身作为学习来源"的问题表述**（"Can RSI improve both the current harness and how future harnesses are improved?"）——这正是 E4 的问题句！
2. **跨任务经验库**（harness+EXPERIENCE.md+索引）及其跨 benchmark 迁移证据——**E4 的"改进能力累积"弱版本已被占位**（library 上下文式累积，非权重）。
3. propose-probe-compose 范式命名 + 单任务无 verifier 的 contrastive probe 工程化。
4. 8 组件 file-level 分解（AHE 扩展版）——组件面进一步标准化的信号。

### 仍然没人做的（我们的空间收窄但不消失）
1. **统计归因完全缺席**：probe=每候选单次执行的对照观察（作者自认可靠性受限）；无配对差分估计量、无 CI/序贯停止、无 ε 等价、无多次重复。**C³A 的统计机器仍空白**。而且 Harness² 的 probe 正是"C³A 适用但被单次对照限制"的完美案例——我们的方法可以直接对标它说：同样的 probe 预算，EB-CS 给出带保证的接受/拒绝判据。
2. **无 credit→训练信号**：library 是上下文/prompt 资产；无梯度更新（H2 空间不涉及）。
3. **无 learning-to-improve 的受控评测**：Figure 7 是 library 大小 vs 后续编辑强度的相关观察（预算越大库越好→后续越强），**没有对照协议**（训练后 evolver vs 冻结 evolver 的同预算样本效率曲线、HUINHB 能力分解）。E4 的严格版（受控协议）仍可做，但必须引用并对比其 Figure 7 观察。
4. task-local 执行 harness + 跨任务只传 library：与我们"累积改进能力"的设定同构——**E4 的差异化必须落在"受控评测协议 + credit-informed 训练"而不是"有没有跨任务经验"**。

### 修正后的论文定位（RECOMMENDATION 更新）
- H1'（统计归因）核心不变，且**新增最直接的可比对象**：Harness² 的 contrastive probe 是单次对照的 SOTA 工程实现，C³A = 把它的 probe 统计化（同预算多任务配对 + EB-CS 判据）——实验设计上可直接复现其 pipeline 换统计层。
- E4（evolver 泛化）从"无人做"降级为"无人做受控版"：对比臂=Harness² 式 library 累积（上下文）vs CI-GRPO（权重），评测=同预算 learning-to-improve 曲线。
- λ=0 臂（Evo² 复刻）保持；新增 Harness² 式 library 臂作为第三对照（上下文经验 vs credit-informed 权重）。

### 未确认项
- §3.2 主表数字、§4 分析细节（Figure 7 完整内容）、附录 D.2 library 组织、E.2 复用实验——HTML 截断未读；
- 代码仓库未读；
- bib7 "Meta-Harness (Lee et al., 2026b)" = RRSI 组的 offline 搜索线（即我们已知体系）；bib15 "Harness Scaling (Wang et al., 2026a)"、bib17/bib18（Lee/Nie 2026 open-world 线）编号未取——**open-world harness RSI 是一个我们此前未覆盖的子家族**，投稿前需补一轮检索（标注 TODO）。

---

## 【全文精读节】§1–§3.1 逐项核实（2026-11-12 补充）

上方初版笔记的判定全部被全文证实，此处记录精读新增的关键细节：

1. **probe 的确切形态（§2.2.1 Probe）**："Each candidate harness is executed on the same task under matched model and environment configurations. Comparing its trajectory and deliverable with those of the reference execution yields a behavioral contrast"——**每候选恰好一次执行、与参考对比**。作者对证据局限的三重自认：随机性、共享模型偏差、contrast 只 inform 不 verify。这为 C³A 提供了最直接的"统计化升级"对标：同样的 probe 预算用于（分层任务的多次配对 + EB-CS 判据）而非单次对照阅读。
2. **lesson 的证据门槛（§2.3）**："Lessons are retained only when supported by execution contrasts; selecting an output alone does not establish transferability"——上下文层的证据门槛规则，与我们 CI 门槛的统计版形成清晰对照。
3. **library 结构（§2.3）**：每条 = 可执行 harness + EXPERIENCE.md（适用情境/lessons/支持证据）+ 索引；下一任务从 H0 重新出发、library 只引导 Propose/Probe/Compose 三阶段。**跨任务传递的载体是纯上下文资产**。
4. **与 AHE 的组件面关系（§2.1）**：直接采纳 AHE 的 file-level 分解并 +1 组件（middleware plugin）至 K=8——AHE→Harness² 的组件面传承链条明确。
5. **同组双线分工确认**：RRSI（offline 正则化搜索，benchmark 驱动）vs Harness²（online 双层递归，无 verifier 开放世界）——Google 在 offline/online 两端同时占位。

### 对交付物的更新（已执行）
- RELATED_WORK_MATRIX 第一梯队加入 Harness² 行（首位）；
- SciMARS 行补充"自称建立在 Harness² propose-probe-compose 原则上"；
- NOVELTY_ANALYSIS/RECOMMENDATION 的更新见对应文件的修正段。
