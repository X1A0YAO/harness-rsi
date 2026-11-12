# NOVELTY_ANALYSIS.md — H1/H2 创新性分析（以 ACL 审稿标准）

> 结论先行：**H2 按原始表述已被 Evo² (2026-10-09) 覆盖，不可再作为主贡献主张；H1 的"统计机器"（Shapley/因子实验）也已被 SkillSV/CCI 部分占位——H1 存活的精确定义是"面向改进回路的修改级在线归因 + credit→训练信号转化"，且这个乘积仍是空白。** 推荐的重组方案：以 H1'（见 §1.6 修正）为核心、H1×H2 联动（credit-informed advantage）为主贡献，H2 降级为验证载体。以下逐条论证。

---

## 1. H1：Harness-level Credit Assignment（组件级信用分配）

### 1.1 是否已有人提出相同或高度相似的方法？

**没有完全相同的，但四个近邻占据了 H1 的不同侧面，且其中两篇使用了容易混淆的术语：**

| 近邻 | 它做了什么 | 它没做什么 |
|---|---|---|
| RRSI (2609.24972) | §3.2 小节标题就叫 "Evidence-Aware Credit Assignment"：记录每个 edit 的 (component, hypothesis, ΔS, ΔC, accepted) 供后续轮条件化；用 b_t 退火（bundle 4→1）间接逼近可归因 | 反事实干预、单 edit 独立测量、统计推断、交互项、credit 外传给学习器。**bundle 内所有 edit 共享一次测量**（`rrsi/history.py` 原文注释自认） |
| SBCO (2608.10157) | "结构化（非 monolithic）harness 优化"：把 harness 拆成 (P, T, V, Π) 块做近似块坐标上升；verifier 用 F1 gating (τP=0.80) | 块贡献估计（只做贪心改进不做归因）、反事实、置信区间、组件交互；块粒度极粗且固定（planning 域 3-4 块） |
| ModularRSI (2609.14857) | 5 功能模块分解 + 每模块受限进化 + 对比成败轨迹识别 recurring deficiencies + benchmark-disjoint | 实验因果归因（对比启发式是 LLM 读轨迹）、交互项、贡献量化、credit 信号外传 |
| Beyond Prompts/PRISM (2609.05736) | 失败聚类→把修复路由到 prompt/middleware/联合编辑面；消融把 margin 归因于 routing | 路由是启发式聚类；无反事实实验、无贡献估计、无统计推断 |

**结论**：H1 的三要素（局部反事实干预 + 因果贡献统计估计 + credit 转化为学习信号）乘积在全部已核实工作中为 0。最接近的碎片是 RRSI 的簿记（要素 0/3）、SBCO 的分块（0/3）、ModularRSI 的对比分析（0/3——它分析的是轨迹行为差异而非修改贡献）、DyLAN 的 Agent Importance Score（1/3 弱化——一次性、非反事实、非迭代）。

### 1.2 最接近的三篇工作及实质区别

1. **RRSI**——区别在"测量"：RRSI 对 bundle 的整体 ΔS 做历史记录，我们 proposal 的核心是**把测量变成实验**：对每个候选组件修改做配对反事实评估（同任务集、同 trial 数、控制随机性），输出带置信区间的 Δ̂_i，并在 bundle 上用 Shapley/ factorial 分解交互。RRSI 自己承认早期 bundle 不可归因——我们的方法不依赖退火就能归因。
2. **SBCO**——区别在"目的"：坐标上升的目的是改进（贪心），归因的目的是**知道谁贡献了改进**（推断）。前者只要 keep-best，后者需要对照、方差控制与显著性。此外 SBCO 块粒度固定 3-4 块、域限 planning；我们是 n 组件 + 交互项。
3. **ModularRSI**——区别在"证据类型"：它的失败定位是观察性对比（成功轨迹 vs 失败轨迹），我们的是干预性实验（改组件→重跑→比较）。观察性证据会把"相关组件"误当"因果组件"——He 2026 的 directedness 研究恰好实证了观察性反馈的失效（DGM 145 个修改零定向性）。

### 1.3 我们的创新是否只是已有技术的组合？

**ACL 审稿人视角的自我反驳（预演）：**

- **反驳 1（最危险）**："这不就是 A/B 测试 + Shapley 吗？组件归因 = 经典消融实验，软件工程里 component ablation 几十年了。" 
  **回应**：单点正确，但错过三个研究问题：(a) harness 评估是**昂贵、高方差、自适应过拟合**的（RRSI 附录 E.2 的噪声带 δ 与 bootstrap 就是为对抗这个），反事实估计必须在有限预算下做统计推断（置信序列、序贯检验），这是 naive 消融做不到的；(b) 组件修改是**组合空间**（bundle 交互），需要的是 Shapley/ factorial 的采样近似而非全消融；(c) credit 的下游消费者是学习器（advantage），归因误差如何影响学习是未研究的问题。**我们必须在论文里显式回答"为什么 naive leave-one-out 消融不够"**——这是审稿人第一问。
- **反驳 2**："RRSI 已经叫 credit assignment 了。" 
  **回应**：引用其代码原文（bundle 共享测量）说明其机制是簿记，我们的 Δ̂_i 是独立测量+推断；给 RRSI 的 b_t 退火做一个"归因质量"对照实验（用 He 2026 的 directedness 指标量化两者差异）。
- **反驳 3**："反事实跑一次 agent 评估很贵，你比 RRSI 多多少预算？值不值？" 
  **回应**：必须报告归因开销/收益比（每组件反事实只需在小 evolve 子集+少 trial 上跑，Δ̂_i 用于指导 proposer 后减少无效 bundle 的全量评估——净预算可能反而更低）。这是实验设计的硬性要求。
- **反驳 4**："Co-Evolving (2609.09134) 已证明组件交互（model-harness fit）非单调，你交互项估计的增量在哪？" 
  **回应**：他们发现的是"组件×模型"交互的经验现象；我们估计的是"组件×组件"交互的结构化量，并把它用于 bundle 的信用分解。可引用其作为交互非平凡的证据。

### 1.4 哪个技术环节最可能成为真正的 Novelty？

**Ranked**：
1. **把组件级因果估计转化为可学习的 advantage/reward shaping**（credit-informed training）——没有任何工作做这一步（Evo² 是 outcome-diff，Agent Lightning 是 temporal 分摊）。
2. **有限预算下的序贯反事实归因协议**（置信序列 + 自适应分配 trial 到不确定度高的组件）——把 best-arm identification / bandit 实验设计引入 harness 优化。
3. ~~交互项的廉价估计~~（**降级为工具而非贡献**：CCI 2605.05716 已做 2^k 全因子+精确 Shapley+交互项；我们仅将其实例化为 bundle 信用分解的内部工具）。
4. 归因质量的评测协议本身（directedness for components）可成为次贡献。

### 1.5 哪些想法应该直接放弃？

- ❌ "把 harness 拆模块分别进化"（ModularRSI 已做，5 模块+受限范围+整合）。
- ❌ "结构化交替优化 harness 块"（SBCO 已做）。
- ❌ "失败聚类路由到组件面"（PRISM 已做）。
- ❌ "bundle 稀疏化提升可归因性"（RRSI 已做）。
- ❌ "首个把 Shapley/factorial 用于 agent 组件归因"——**已被占位，不可再主张**（见 §1.6 修正）。
- ❌ Difference-in-Differences 作为方法论卖点：DiD 需要处理组/控制组随时间平行趋势的假设，harness 评估的非平稳性（evolve set 自适应复用）恰好破坏它；只在"同一任务集前后测"的配对意义上使用配对检验/置信序列，不要叫 DiD。
- ⚠️ Shapley 作为完整方法（而非工具）：全 Shapley 在 n 组件×k 修改候选下指数爆炸，审稿人会问可行性；只做采样近似并报告误差。

### 1.6 【重要修正】统计机器的先例盘点（2026-11-11 补充检索后）

补检 `Shapley × prompt/agent` 命中两篇直接相关（证据：notes/lead/shapley-agent-search.md）：

- **SkillSV (arXiv:2608.04562)**：对 agent skill 工件内部单元做 structure-aware Shapley 估值——paired deletion + length-neutral padding + rollout-budgeted estimator（正是 C³A/S²IC 的统计机器）。
- **CCI (arXiv:2605.05716)**：2^5 全因子组件子集实验 + 精确 Shapley + 交互项（三体协同 +0.175 [95%CI +0.003,+0.351]）+ 56.3% 可加性违反——正是 S²IC 的分析设计，且其结论（组件交互显著、贪心选择不可靠）可直接引用为 H1 动机。
- 另有 DG-Mem（Shapley 归因检索规则并在线重加权）、HDA/Ding et al. (arXiv:2610.22466，RRSI §5 所引)——**事后**把 evolve 增益三分解为过拟合(54%)/test-time 算力(14%)/残差。
- AHE (arXiv:2604.25850，RRSI baseline)：edit 附带自我声明预测、下一轮按任务结果验证（falsifiable contract）+ 组件类消融（"增益来自 tools/middleware/memory 而非 system prompt"）——**预测-验证式组件归因**，比 RRSI 簿记更接近归因，但仍是观察性验证。

**H1 收窄后的正确定位（H1'）**——已核实的先例谱系（含 rl-credit 团队补查的 HiveMind/CHILL-Harness）：
- **HiveMind (arXiv:2512.06432, AAAI 2026)**：Shapley 量化多 agent 系统中**每个 agent 节点**的贡献 → 闭环重写该 agent 的 prompt（DAG-Shapley 省 80% 调用）——**"Shapley→闭环优化"在 agent 节点粒度已被占位**；但粒度是整 agent、动作只有 prompt 重写、无组件级 Δ、无参数化 proposer。
- **CHILL-Harness (arXiv:2607.25825)**：causal intervention effect learning 估计 intervention-relative workflow advantage，运行时只执行期望优势足够的反事实编排调整——"反事实 advantage→编排"在**运行时 workflow 分支选择**粒度被占位；非离线 patch 优化、无 proposer 训练。
- **SkillSV (2608.04562)**：skill 工件内部单元 Shapley 估值（paired deletion + rollout-budgeted estimator）——静态、回路外。
- **CCI (2605.05716)**：2^5 全因子+精确 Shapley+交互项+56.3% 可加性违反——静态子集选择、回路外。
- **HDA/Ding (2610.22466)**：事后增益三分解（overfitting 54%/算力 14%/残差）——事后协议。
- **AHE (2604.25850)**：edit 附预测、下轮验证（falsifiable contract）+组件类消融——观察性验证。
- 旁证：RoboAware SCB（2610.11480，state-locked 反事实→value 蒸馏，具身 policy family 粒度）、VEvo-Harness（2610.39158，counterfactual dual-arm replay 作为 skill patch 准入）、Prompt 组件 Shapley 解释（2404.01332）、TokenSHAP（2407.10114）。

**以下四要素乘积仍是空白（H1' 的精确定义）**：
1. 归因对象是**harness 内部组件的修改/编辑**（proposer 生成的结构化 patch，作用于已进化 t 轮的 harness），而非 agent 节点（HiveMind）、workflow 运行时分支（CHILL）、skill 单元（SkillSV）或组件有无子集（CCI）；
2. 归因在**离线改进回路内在线进行**（每轮、预算受控、序贯），而非运行时编排（CHILL）、静态估值（SkillSV）或事后分解（HDA）；
3. **credit→advantage/reward-shaping 的转化 + proposer 梯度训练验证**（完全无人做；Evo² 是 outcome-only；HiveMind 的闭环动作是 prompt 重写非训练）；
4. 归因质量的 **directedness 式在线评测**（He 2026 协议的组件/修改版）。

对应地，C³A 的 paired deletion 机制必须在论文里注明继承自 SkillSV（诚实引用），我们的增量是"在线、修改级、回路内、带 credit 转化"；S²IC 的 factorial 设计注明与 CCI 对话，我们的增量是"用于 bundle 信用分解与训练信号，而非静态子集选择"；与 HiveMind 的对比锚点是"粒度（agent 节点 vs harness 组件）× 动作（prompt 重写 vs 参数化 proposer 训练）"；与 CHILL-Harness 的对比锚点是"离线 patch 优化 vs 运行时编排"。

---

## 2. H2：RL-based Harness Improvement Policy

### 2.1 是否已有人提出相同或高度相似的方法？

**是——Evo² (arXiv:2610.13025, 2026-10-09) 直接实现了 H2 的原始表述**：
- "训练一个专门负责改进 Harness 的 Proposer"：Evo² 用共享参数的 Proposer（Type A 自主 / Type B 按指令）+ Reflector，通过 EvoTIDE（SFT warm start + interleaved GRPO）**梯度训练**。
- 我们设想的 State/Action/Reward 形式化与 Evo² 几乎同构：state=(H_t, 评估记录, 执行反馈)，action=GeneratePatch，reward=V̂(H′)−V̂(H)（其公式 2）。
- 结果强劲：Polyglot 82.1 vs 最强 baseline 62.6；SWE-V 48.3 vs 41.0。

**结论：H2 作为独立主贡献已不成立。任何 ACL 审稿人检索一周内就能发现 Evo² 并以此拒稿（"contribution already established"）。**

### 2.2 H2 剩余的差异空间（基于全文精读证据）

1. **Credit-informed advantage（与 H1 联动）**：Evo² 的 GRPO advantage 是纯 outcome 组内基线（A_i = r_i − mean）。把 H1 的 Δ̂_i（组件级反事实贡献）注入 advantage——例如 bundle 内 per-edit credit 分配、或以归因置信度加权 reward——**完全空白**。这同时回应 HUINHB 的"updating 能力 flat"发现（capacity 路线到顶→信号质量路线）。
2. **Evolver 学习能力协议**：Evo² 评测的是 evolved harness 的表现/迁移，没有评测"训练后的 evolver 作为 evolver 的泛化"（新初始 harness/新域上的样本效率曲线、与未训练 evolver 的同预算对比）。HUINHB 给了能力分解协议但没训练。这是可占的评测贡献（learning-to-improve benchmark）。
3. **Executor≠Evolver 解耦**：Evo² 用同一个 Qwen3.8-27B 兼任。开源小 proposer（如 Qwen 7B 级）+ 强 executor 的配比研究空白（也直接回应任务书第 5 节）。
4. 黑盒/闭源路线（固定 API proposer + bandit）：AEL 在单组件上做了；多组件黑盒 = H2-a 方案，学术新颖性弱但实用。

### 2.3 最接近的三篇工作及实质区别（H2 重定义后）

1. **Evo²**：区别=我们用归因信号改进其训练（同为 GRPO 底座，advantage 构造不同）+ 我们评测 evolver 能力本身。我们的实验可以直接把 Evo² 式 outcome-only reward 作为 ablation 臂。
2. **FlowReasoner (2504.15257)**：RLOO 训 query 级一次性 workflow 生成。区别=对象生命周期（workflow 用后即弃 vs harness 持久累积修改）与信号（无归因）。
3. **HUINHB (2605.30621)**：能力分解协议。区别=它比较冻结模型档位、我们比较训练前后的同一 proposer；它没训练。

### 2.4 审稿人反驳（H2 部分）

- **反驳 1（致命，若不重构）**："Evo² 已经训练了 proposer。" —— 见上，唯一出路是联动 H1。
- **反驳 2**："HUINHB 说 updating 能力与模型能力 flat，训练 proposer 的边际收益存疑。" —— 回应：flat 是"换更大冻结模型"的结论；训练改变的不是 capacity 而是利用信号的效率，且我们恰好提供更好的信号（H1）。实验设计须包含"训练+归因信号"vs"训练+outcome 信号"vs"更大冻结模型"三臂。
- **反驳 3**："你的 GRPO 每 state 需要 N 个 patch × 每 patch 完整 agent eval，预算爆炸。" —— 回应：与 Evo² 同预算对比（这是硬约束）；归因反事实在小子集上跑，全量 eval 只给通过归因筛选的 patch。
- **反驳 4**："Best-of-N + 上下文反馈可能就够了。"（任务书自己也提了）—— 回应：必须有同预算 BoN baseline；若 BoN 打平则 H2 主张坍塌——这是诚实预设的 kill 实验。

### 2.5 放弃清单（H2）

- ❌ "训练 proposer"本身作为贡献（Evo²）。
- ❌ 完整 token-level PPO 训 proposer（工程重、且 Evo² 的 GRPO 已够用；PPO critic 在 harness 状态空间难学——Agent Lightning 笔记同结论）。
- ❌ DPO 作为主方法（丢幅度信息；只作 baseline 臂）。
- ⚠️ 独立 Critic 训练（Evo² 的 Reflector 已双角色训练；独立 Critic 只在"归因估计器"意义上保留——即 H1 的组件 Δ̂_i 估计器，而非又一个 LLM 角色）。

---

## 2.7 【2026-11-12 增补】Harness² (2610.14224) 对 E4 的部分占位

SciMARS (2611.12552) 的引用链暴露了 Harness²（Google/RRSI 同组，v1 2026-10-09），精读后必须更新判定：

**已占位**：
- "改进过程本身作为学习来源"的问题表述（"Can RSI improve both the current harness and how future harnesses are improved?"——与 E4 的问题句几乎相同）；
- 跨任务经验库（harness + EXPERIENCE.md + 索引）及其跨 benchmark 迁移证据（JobBench→WorkBench）与"预算→库质量→后续编辑强度"正相关观察（Fig.7）——**E4 的上下文累积弱版本已被占**；
- propose-probe-compose 范式命名 + 无 verifier 场景的单任务 contrastive probe 工程化（被 SciMARS 引用为原则）。

**仍然空白（E4 剩余空间的收窄定义）**：
1. **受控评测协议**：Harness² 的 Fig.7 是相关性观察，没有"训练/累积后的改进器 vs 冻结改进器"的同预算对照、没有 learning-to-improve 曲线、没有 HUINHB 式能力分解；
2. **权重路线 vs 上下文路线的对比**：library 是纯上下文资产；CI-GRPO 的 proposer 权重更新与 library 累积是可对照的两条累积通道（E3 新增 Harness² 式 library 臂）；
3. **probe 的统计化**：其 probe=每候选单次执行对照（作者三重自认证据局限）——C³A 的分层配对+EB-CS 判据是其直接升级，且实验上可直接复现其 pipeline 换统计层。

**结论**：H1'（统计归因×credit 转化）的空白判定不变；E4 从"无人做"降级为"无人做受控版"，防御话术改为"we provide the first controlled comparison between context-based accumulation (Harness²-style library) and weight-based accumulation (credit-informed GRPO)"。

---

## 3. H1×H2 是否应该结合？——应该，且是唯一存活的论文形态

**结合点的精确表述**：H1 产出组件级贡献估计 Δ̂_i（带不确定性）；H2 的 GRPO 训练中，把 outcome reward r = V̂(H′)−V̂(H) 替换/增强为 credit-informed 版本：
- **形式 1（bundle 分解）**：bundle B 内 edit e_j 的 reward = Δ̂_{comp(e_j)}（该组件的反事实贡献），替代"所有 edit 平分 outcome"。
- **形式 2（shaping）**：r' = r + λ·Σ_j w_j·Δ̂_j，w_j 由归因置信度加权（potential-based 思路，引用 Ng et al. 1999 潜在奖励 shaping；注意非潜在形式有 bias 风险——需 ablation λ）。
- **形式 3（课程/筛选）**：用 Δ̂ 的置信区间决定哪些 patch 进入 GRPO group（提高组内信号质量，等效于减少噪声 baseline 的方差）。

**为什么这是空白**：Evo² 用 trace 证据门槛（启发式）最接近形式 2 的精神但无归因估计；Agent Lightning 的 AIR 是系统信号不是组件贡献；RRSI 不训练。检索"counterfactual credit + agent harness"、"Shapley + prompt/agent 组件归因"均未命中（notes/rl-credit/credit-assignment.md 检索记录）。

**最大风险**：He 2026 警示"target repair ⇏ held-out improvement"——归因信号更准不必然端到端更好。论文必须包含"归因质量 vs 端到端增益"的相关性分析，若不相关要诚实报告并分析（可能原因：组件修复本身不迁移）。

---

## 4. 最终定位建议（一句话版本）

> **主贡献**（四要素乘积口径，见 §1.6）：harness 组件粒度的**修改级**归因（proposer patch 为对象），在**离线改进回路内**在线进行（预算受控、序贯、带不确定性量化），并将 credit **转化为参数化 proposer 的训练信号**（credit-informed GRPO）——该四要素乘积经系统检索确认无人占位；在 RRSI 协议 + RelLift95 + He 三分协议的并集上评测，以 Evo²/RRSI/SBCO/ModularRSI 为 baseline。（不再使用"首个把组件修改因果贡献做统计估计"的宽口径表述——SkillSV/CCI/HiveMind 已分别占据统计机器/静态因子分解/agent 节点闭环。）
> **次贡献**：evolver learning-to-improve 评测协议（回应 HUINHB）。
> **明确不做**：再提"训练 proposer"作为首创；再提"模块化进化"作为首创。
