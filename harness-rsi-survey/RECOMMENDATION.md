# RECOMMENDATION.md — 最终推荐与研究主线

> 依据：LITERATURE_REVIEW.md（19+ 篇一手核实）、RELATED_WORK_MATRIX.md、NOVELTY_ANALYSIS.md（含 2026-11-11 Shapley 补检修正）、ALGORITHM_DESIGN.md、EXPERIMENT_PLAN.md。文献截止 2026-11-11。

---

## 1. 推荐的研究主线（唯一推荐的论文形态）

**《Credit Where Credit Is Due: Counterfactual Component Attribution for Learning Harness Improvement Policies》**（工作题目）

一句话：把 harness 组件修改的因果贡献做成**回路内的在线统计估计**（C³A：配对反事实+置信序列；S²IC：Shapley/交互分解），并把该 credit 信号注入 proposer 训练（CI-GRPO：credit-informed advantage），证明**同样的 GRPO 预算下，归因信号优于 Evo² 式 outcome-only reward**。

两个贡献支柱：
1. **H1'（方法贡献）**：修改级、回路内、预算受控的反事实归因协议 + directedness 式归因质量评测（He 2026 协议的组件/修改版）。
2. **H1×H2（训练贡献）**：credit-informed advantage——Evo² 已训练 proposer，但它与所有前作一样只吃 harness 整体分差；我们把 advantage 构造换成组件 credit（含不确定性加权），这是唯一未被占位的训练轴。

次贡献：evolver learning-to-improve 评测协议（未见 harness/域上的 proposer 样本效率；回应 HUINHB 的 updating/benefit 分解）。

## 2. 最值得做的 1–2 个创新点（按 ROI 排序）

1. **C³A + 归因质量实验（E1/E2）**——风险最低、证据链最短：不依赖训练成功，measurement+方法双贡献即可成文；directedness 指标有 He 2026 先例可循，gold 标准可用离线全预算测得。
2. **CI-GRPO λ-ablation（E3）**——上限最高的主张（"credit 信号让 learning-to-improve 更快"），但也是最大风险点（λ=0 打平即否证）；用同样的基础设施跑，与 1 共享代码。

**防御性对比锚点（写 Related Work 时逐一对话，不可漏）**：Evo²（advantage 构造差异）、RRSI（簿记 vs 实验）、SBCO（贪心 vs 归因）、AHE（观察性预测验证 vs 干预性测量）、ModularRSI（对比启发式 vs 反事实）、SkillSV（静态 skill 单元 vs 回路内修改）、CCI（子集选择 vs bundle 信用分解）、HiveMind（agent 节点粒度+prompt 重写 vs 组件粒度+参数化 proposer）、CHILL-Harness（运行时编排 vs 离线 patch 优化）、HDA（事后 vs 过程内）、HUINHB（冻结能力比较 vs 训练前后比较）、**Harness²（2610.14224：单次 contrastive probe vs 统计化 EB-CS 判据；上下文 library 累积 vs 权重累积——E3 新增 library 臂做受控对比；其 Fig.7 是相关性观察 vs 我们的 learning-to-improve 受控曲线）**、SciMARS（2611.12552：多智能体域 task-local 适应、同样单次 probe 无统计——证明组件分解+probe 是社区共识而统计层仍空白）。

## 3. 最小可行实验（MVP，2–3 周、单卡+API ~$500 内）

1. 基础设施（1 周）：mini-SWE-agent v2 组件化封装（5 组件 YAML/config 面）+ (component, hypothesis, diff) 提案器 + docker 快照复现 + attribution_ledger。
2. E1 缩微版（1 周）：单 executor（DeepSeek-V3）、evolve 集 60 题（SWE-bench Lite 分层）、3 种归因机制（RRSI 簿记 vs C³A vs gold LOO）× 30 个单组件修改；指标 top-1 命中/CI 覆盖/directedness。
3. E2 缩微版（1 周）：B0/B2/B2+C³A 门控 三臂 × 8 轮进化 × 2 seeds，ID held-out + 小 OOD；看 regression rate 与 RelLift95。
- **MVP 成功判据**：C³A 归因准确率显著超 RRSI 簿记（配对 bootstrap p<0.05）且门控臂 regression rate 下降。达成才投入 CI-GRPO。

## 4. 预计实现难度 / 计算预算 / 主要风险

| 项 | 估计 |
|---|---|
| 工程难度 | 中（RRSI 的 Domain-adapter 模式开源可抄；mini-SWE-agent 组件面窄是优点）；快照复现与 seed 配对是主要工程风险点 |
| E1/E2 预算 | ~15k–25k executor runs ≈ $2k–5k API + 少量本地 |
| E3（GRPO）预算 | 已按 BUDGET_AND_SURFACE.md T3.1 压缩对齐：脚本任务载体 + 探针集（|D|=30 轮换）+ G=4/N_state=2 + 异步 off-policy（staleness≤2）→ 每臂 ≤2e4 runs，四臂合计 ≈1.5e4 runs、$20–50 [估算]；8B LoRA 训练 <$200。原"每臂≤4e4"与方案四自算 2e5–3e5 的矛盾已在 T3.1 解决 |
| 主要风险 | ①λ=0 打平（→转 measurement paper，E1/E2 已自洽）；②CI 过宽（→sign-only credit 缩窗）；③Evo²/RRSI 团队出 v2 抢占（投稿前复查 arXiv；我们的差异点在"回路内+credit 转化"，短期难被覆盖）；④He 2026 式风险：归因准≠端到端好（必须报告相关性分析，负相关也诚实写） |

## 5. 模型与工程配置推荐（任务书第 5 节的答案）

- **Executor**：DeepSeek-V3（API，温度 0~0.2）为主 + Qwen3.8-27B（FP8 本地，与 Evo² 同款可比臂）。冻结。
- **Proposer（训练臂）**：Qwen3-Coder-8B + LoRA（满足"小到能多轮 GRPO"）；14B 做尺度消融；**Executor≠Proposer 解耦**（Evo² 是同模型，这是我们的可控变量之一）。
- **Critic/Analyst**：不需要独立的第三角色——Evo² 已示范双角色共享参数；我们的"第三只眼"是**统计归因器（C³A）**而非又一个 LLM。黑盒臂（CCB-HO）用 GPT-5-mini 冻结 proposer。
- **API→SFT→GRPO 路线**：可行且推荐——先用冻结 API proposer + CCB-HO 跑出成功 bundle 流（阶段 0 的 SFT 语料，EvoTIDE 的 edit extraction 思路），再对小模型 SFT warm start + CI-GRPO。**严格区分**：黑盒排序是 bandit 不是 policy gradient；只有 LoRA 梯度更新那一段叫 GRPO。
- 架构模板：RRSI 的 git-worktree 候选管理 + Domain adapter + critic 筛查直接采用（Apache-2.0）；归因层与训练层自建。

## 6. 如果 H1 或 H2 不成立——替代方向

- **H1' 不成立**（C³A 不优于簿记/CI 过宽）：转**诊断论文**——"harness 归因的 directedness 基准"（He 2026 路线的修改版：系统比较 RRSI 簿记/AHE 预测-验证/ModularRSI 对比/CCI factorial 在同一协议下的归因质量），仍是 ACL 可发的 measurement 贡献。
- **H2 联动不成立**（λ=0 打平或 BoN 打平）：结论本身有价值——"credit 信号不改善 proposer 训练"是对 Evo²/HUINHB 线的重要负结果；论文重心移到 E1/E2+E4（evolver 泛化协议）。
- **全线受挫**：退守 **evolver 评测基准论文**（learning-to-improve benchmark：未见 harness/域协议 + updating/benefit 分解 + directedness），成为该子领域的评测标准——参考 CheckList/HDA 的引用轨迹。

---

## 7. 最终判断（任务书的三个问题，直接回答）

### 如果目标是 ACL，我们应该做什么？
做 **H1'×H2 联动**：C³A（回路内修改级反事实归因）+ CI-GRPO（credit-informed advantage 训练 proposer）+ directedness/RelLift95/RRSI 三分协议的并集评测，以 Evo²（λ=0 复刻臂）、RRSI、SBCO 思想复刻、AHE 思想复刻为 baseline。不做"训练 proposer"的首创主张，不做"模块化/结构化/Shapley 归因/闭环归因优化"的首创主张（分别被 Evo²/ModularRSI/SBCO/SkillSV/CCI/HiveMind/CHILL-Harness 占位）。

### 为什么现有工作还没有解决这个问题？
不是没人靠近，而是每家各缺一块且恰好互补成空白：
- **RRSI** 占了正则化搜索与"credit assignment"之名，但其 credit 是 bundle 簿记（代码自证：bundle 内所有 edit 共享一次测量），且 proposer 冻结——credit 无处可去。
- **Evo²** 训练了 proposer（GRPO），但 reward 是 harness 整体前后分差——它需要更好的训练信号却没有制造；其 Reflector 的"diagnose"是自由文本。
- **He 2026** 用 directedness 实证了"失败反馈不定向"（DGM 145 修改零定向增益），且小模型上相关反馈能提 20pt——说明信号有救——但它只诊断不开方。
- **SkillSV/CCI/HDA** 有 Shapley/factorial/三分解的统计机器，但全部是静态、事后、回路外的；**HiveMind**（arXiv:2512.06432, AAAI 2026）已把 Shapley→agent 节点贡献→闭环 prompt 重写打通，但粒度是整个 agent、动作只有 prompt 重写、无参数化 proposer；**CHILL-Harness**（arXiv:2607.25825）把反事实 advantage 用于运行时编排选择，而非离线 patch 优化。
- **HUINHB** 证明 updating 能力与模型档位 flat——暗示"换更强 proposer"路线到顶，改进要来自**信号质量**——恰是 H1' 的位置。
- 这些拼图的交集（**harness 组件粒度 × 离线改进回路 × 带不确定性 × 喂给参数化训练器**）截至 2026-11-11 无人占位——这是能清晰陈述、有强动机证据（He+HUINHB+HDA+CCI 四篇互证）的空白。

### 最小需要完成哪些实验才能证明创新成立？
四个，缺一不可：
1. **E1（归因质量）**：同一 bundle 流上，C³A vs RRSI 簿记 vs gold LOO 的 top-1 命中率/CI 覆盖/directedness——证明"归因更准"（否则一切免谈）。
2. **E2（归因→搜索增益）**：同预算三臂（无归因/簿记/C³A 门控）的 ID+OOD 与 regression rate——证明"更准的归因换来说得过去的端到端收益"。
3. **E3（credit-informed 训练，核心主张）**：同 proposer 同预算，CI-GRPO(λ>0) vs Evo² 复刻(λ=0) vs BoN——证明"credit 信号加速 learning-to-improve"；λ=0 打平即主贡献不成立（kill test 预注册）。
4. **E4（evolver 泛化）**：训练后 proposer 在未见 harness 家族/任务域上的样本效率 vs 冻结同款 + updating/benefit 分解——证明"学到的是改进能力而非任务拟合"，同时回应 HUINHB。
统计规范：≥3 seeds、task-level paired bootstrap 95% CI、benchmark-disjoint 任务源、泄漏筛查、全部 diff/台账/复算脚本随论文公开。这套协议本身就是 RRSI+BeyondPrompts+He+HUINLB 四家标准的并集，任何一环缺失都会被 ACL 审稿人以对应论文点名。

### 一句话结论
**这是一个"时间窗口真实存在但正在快速关闭"的题目：空白由四篇 2026 年工作互相印证又互相留白构成，Evo² 离我们只剩一个 advantage 构造的距离；正确的做法是立刻做 MVP（E1/E2 缩微版）验证归因增益，再压上 CI-GRPO——而不是先做系统或先写综述。**
