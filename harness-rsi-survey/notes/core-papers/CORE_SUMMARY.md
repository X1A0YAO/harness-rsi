# CORE_SUMMARY：核心 Harness RSI 工作总览（按研究问题相关度排序）

> 编制：core-papers-verifier（2026-11-11）。研究问题 = **H1 组件级 credit assignment（因果归因）+ H2 训练 harness improvement policy（学习型 Proposer）**。
> 排序依据：对 H1/H2 的直接占位程度 > 归因/训练机制相关度 > 评测协议价值 > 背景/域扩展价值。
> 详细证据见本目录各 md 及 notes/lead/ 下对应笔记（文件名在每条末尾标注）。所有链接均已一手核实（arXiv abs/API/GitHub）。

---

## Tier 0 — 直接定义 H1/H2 竞争格局的工作

### 1. Evo²（arXiv:2610.13025）— H2 的直接占位者【最高优先级】
EvoTIDE 管线用 SFT warm-start + interleaved GRPO **真实训练了 Proposer+Reflector 双角色**（同一 Qwen3.8-27B，executor 冻结同款模型），reward = edit 前后任务分差 V̂(h′)−V̂(h)（outcome-diff），malformed/no-op 负惩罚；Polyglot 82.1%（vs GEA 62.6）、SWE-bench Verified 48.3%、LCB 58.0%。**H2 原样提出已死**：训练 harness improvement policy 的贡献主张被其直接覆盖。剩余空间：reward 全是 harness 整体分差，**无组件级归因、无归因→advantage 转化、无组件交互分析、无 evolver 学习能力与搜索效果的分离评测**——H2 复活路径 = H1×H2 联动（credit-informed advantage）。证据：notes/lead/evo2-fulltext-notes.md（§3.3/§4.1 逐段核实）。

### 2. SBCO（arXiv:2608.10157）— H1 的最近竞品
把 harness 分解为 P(prompt)/V(可学习 verifier bank)/Π(policy 代码) 三块做块坐标上升（GPT-5.4-mini executor + GPT-5.4-medium meta-agent，全冻结，TextGrad 式文本闭环），verifier 有 reliability gating（F1 floor 0.80），预算比 HGM 省 4-5.5×。已占位"结构化 harness 优化"框架；**未做**：块贡献从未被估计（无反事实、无置信区间、无交互项）、块粒度粗（3 块）、train+val 合并报告无真正 held-out 协议。H1 存活定义 = 实验性因果归因（逐组件反事实 + 统计估计 + 交互项 + credit 可传递给学习型 proposer）。证据：notes/lead/sbco-fulltext-notes.md（§3-§5.1 核实）。

### 3. RRSI（arXiv:2609.24972）— 命名"credit assignment"但实质是簿记
冻结 Claude Opus 4.8 全角色，开放编辑空间 + 退火 edit budget（b_max 4→b_min 1）+ 泄漏 critic + 噪声地板 + 成本规则 + 结构剪枝；8 benchmark 全 held-out 提升（OOD 平均 39.7→43.6），token 比 unregularized 少 30%，是唯一 OOD 超 H0 一分以上的方法。其 "Evidence-Aware Credit Assignment" 实为 bundle 级历史簿记（同 bundle 的 edit 共享一次测量），靠退火到单 edit 间接逼近归因——**组件级因果归因空白仍在，但命名必须正面处理**；其 evolve/ID-heldout/OOD 三分协议 + bootstrap CI + 独立重复是评测协议模板。证据：core-papers/rrsi.md（abs+HTML v3 全文+git tree 一手核实）。

### 4. He 2026 "Does Failure Feedback Direct Agent Self-Modification?"（arXiv:2610.14662）— H1 最强动机证据
实证诊断文：分析 145 个 DGM 公开日志，**未检测到失败反馈的目标特定修复优势**（DGM 的 feedback 不定向）；受控实验中 Qwen3-4B 有 20pt 定向增益但 target repair 不必然带来 held-out 改进。直接支撑"整体 reward + 自由文本反馈的归因无效"这一 H1 动机；其 directedness 指标、preregistration、factorial 设计可复用于我们的归因消融。风险预警：即使归因准确也不保证端到端收益，实验必须含 held-out 分离指标。证据：notes/lead/he2026-directedness-notes.md。

---

## Tier 1 — 归因/分解机制与评测协议的直接相关工作

### 5. AHE（arXiv:2604.25850）— 预测-验证式组件归因的最近先例
三支柱 observability：组件文件级表示（action space 显式可回滚）、分层 drill-down 证据库、**decision observability（每个 edit 附自我声明预测，下轮按任务结果验证 = falsifiable contract）**。组件类消融把增益定位到 tools/middleware/长期记忆而非 system prompt（"structure transfers, prose doesn't"）；TB2 69.7→77.0，冻结迁移 SWE-bench +12% token 减少，跨 3 模型家族 +5.1~10.1pp。比 RRSI 簿记更接近归因，但仍是观察性预测验证，非反事实干预。证据：core-papers/rrsi-baselines.md §1（arXiv API 摘要核实）。

### 6. HDA / Ding et al. 2026（arXiv:2610.22466）— 增益三分解协议
Harness-Delta Attribution 把 evolution 增益分解为 artifact-driven overfitting（平均 **54%**）+ test-time scaling（**14%**）+ residual 上界；11 模型 × 3 框架中 21 个显著设置里二者合计 >50% 的有 14 个。是**事后评估协议**而非进化内 credit assignment——与 H1（过程内因果归因）互补不重叠，但量化了"evolve-to-transfer gap"，是 RRSI 动机的直接实证。证据：core-papers/rrsi-baselines.md §4。

### 7. HUINHB（arXiv:2605.30621，EMNLP 2026 Main）— Proposer 能力分解，H2 必须正面回应
概念分解：harness-updating capability（产出有用更新）vs harness-benefit capability（从更新中获益）；发现 updating 与基础能力**无关**（Qwen3.5-9B 更新增益 ≈ Claude Opus 4.6），benefit 非单调（中档模型获益最大）。**威胁**：质疑"训练更强 evolver"的价值；**机会**：它只研究了冻结模型的 base capability，未研究"被训练的 vs 冻结的 Proposer"（正是 H2 的实验）；其两能力分解协议可直接复用。证据：notes/lead/named-works-search.md §5。

### 8. Beyond Prompts（arXiv:2609.05736，EMNLP 2026）— 必引评测协议 + PRISM 所在
贡献评测协议：mean held-out lift、worst-condition lift、repeatability、**RelLift95(B)**（预算 B 下保守增益估计）；优化器 **PRISM** 聚类失败并路由修复到 prompt / tool-boundary middleware / 联合编辑面（τ²-Bench +10~15pt；消融把 margin 归因于 failure-surface routing）。**澄清：PRISM 非独立论文，是本文优化器实例**。failure-surface routing = H1 的工程化弱版本（启发式聚类+规则，无反事实/统计推断）；其协议大概率成为审稿标准。证据：notes/lead/named-works-search.md §7。

---

## Tier 2 — 共进化/结构化路线（相关但方向有差异）

### 9. Co-Evolving Harnesses and Models（arXiv:2609.09134）— model-harness fit 证据
弱模型（Qwen3-Coder、Gemma 4）先 evolve harness 再专家轨迹模仿，7 个 enterprise 任务**全部回退**（-4~-30）——破坏 model-harness fit；解法 on-policy expert correction（专家只重写失败 turn）。为 H1 的组件交互非单调性提供动机证据；其 localization 是轨迹级（temporal）而非组件级（structural）。不训练 proposer。证据：notes/lead/co-evolving-notes.md。

### 10. HELIX（arXiv:2608.13951）— 干预可审计的 co-evolution substrate
typed ports/atoms/recipes 分解 + provenance 保留，"preserving intervention identity and effect" 意识与 H1 近亲，但目的是可审计数据生成而非组件贡献统计估计；模型更新是从 verified sibling trajectories 造 SFT/critic/preference **记录**（数据生成，未声称完成训练），仅 one evolution round（65 候选，code repair 域）。sibling trajectories = 同任务不同 harness 下的轨迹，本质是反事实对照数据但未被用于因果推断。证据：notes/lead/helix-notes.md。

### 11. Co-Harness（arXiv:2607.22688）— harness→weights 蒸馏路线
HarnessCritic（LLM）分析失败轨迹→定位 harness 失败模式→提出经验证的局部更新；模型侧在改进后 harness 的高质量轨迹上 SFT（蒸馏 scaffolding 进权重）。归因是 LLM 启发式（无控制变量/统计推断）；训练对象是 Executor 而非 improvement policy——与 H2 方向不同，作为 "harness+weights 共进化" 路线代表引用。证据：notes/lead/co-harness-notes.md。

### 12. AEL（arXiv:2604.21725，EMNLP 2026 Findings）— bandit 化单组件进化
双时间尺度：Thompson Sampling bandit 逐 episode 选 memory-retrieval policy + 慢尺度 LLM reflection（diagnose-before-prescribe）注入新 arm；组合基准 Sharpe +27%。**限定 memory-retrieval 单组件**，bandit 是在既定 policy 池中选择而非组件归因——与 H2-a（bandit 方案）最近的可比先例。证据：notes/lead/named-works-search.md §6。

---

## Tier 3 — 进化范式代表与域扩展（背景/对照价值）

### 13. DGM（arXiv:2505.22954）— 开放式进化路线代表
迭代修改自身代码 + Darwinian archive 探索（SWE-bench 20→50%，Polyglot 14.2→30.7%），无权重更新、foundation model 冻结生成变体。验证是整体 benchmark 评分——被 He 2026 实证其失败反馈不定向，是 H1 动机的反面靶子；改进能力不可跨域迁移（archive 绑定域）。证据：notes/lead/dgm-notes.md。

### 14. TTHE（arXiv:2607.08124）— 无标签 test-time 进化
test batch 上以可执行 harness 为适应状态，proposers 从执行轨迹提修改、judge 用 execution-derived proxy 选择；**明确无权重更新/无标签/无训练 adaptation model**。六个执行型 benchmark；RRSI Table 1 中其 workspace OOD 最差（低于 H0）——test-time 无监督进化的风险样本。证据：core-papers/rrsi-baselines.md §2。

### 15. HarnessX（arXiv:2606.14249）— 组合式原语 foundry
类型化原语 + substitution algebra + AEGIS trace-driven 进化引擎，声称 "operational mirror between symbolic adaptation and RL"、把轨迹同时变成 harness 更新与 model training signal（**是否真训练未确认**）；5 benchmark 平均 +14.5%。被 LiteEvo（2609.33146）批评为每 benchmark 1-1.75 亿 meta-token、从手工 harness 起步。证据：core-papers/rrsi-baselines.md §3。

### 16. Evo-Harness（arXiv:2608.15071，EMNLP 2026 Main）— skill compilation 方向
（细节由 lead 核实）技能编译方向的 harness 进化，EMNLP 2026 Main 录用。与 HUINHB 同组（A-EVO-Lab），代码同 repo。证据：notes/lead/named-works-search.md 命名澄清表。

### 17. ModularRSI（arXiv:2609.14857）— 模块化 harness 进化
模块化 harness 进化框架（lead 核实存在；本复核员未单独精读——细节以 lead 笔记与原文为准）。证据：notes/lead/named-works-search.md。

### 18. RHO（arXiv:2606.16458）— 域扩展（robotics）
Coding agent 当 roboticist：训练时搜索可解释 neurosymbolic 多文件 policy 仓库（Repositories-as-Policies）；LIBERO-PRO 45.0%（OpenVLA 0%）、部署 agent harness held-out 23.5→44.3%。证明 harness 优化范式跨域扩散；搜索式、无组件归因、无 proposer 训练。证据：notes/lead/named-works-search.md §4。

---

## Tier 4 — 基础设施（非 RSI 工作，但为实验载体）

### 19. mini-SWE-agent（github.com/SWE-agent/mini-swe-agent）— H_H 被改进 harness 的理想载体
约 100 行 agent（bash 单工具、线性 history、subprocess 执行、YAML config 组件化参数），>74% SWE-bench Verified；**无独立论文**（README 引用指向 SWE-agent 论文 arXiv:2405.15793 NeurIPS 2024——未确认有单独发表），社区已用作 FT/RL 标准轻量 harness。其 config 面（system/instance/action template、step limit、动作模式 text/toolcall、环境沙箱）= 天然组件划分，线性轨迹使反事实干预可复现。证据：notes/lead/mini-swe-agent-notes.md。

---

## 横向结论（对 H1/H2 的三条主线判断）

1. **H2 单独提出已不可行**（Evo² 占位训练 Proposer+GRPO），复活路径是与 H1 联动：用组件级因果归因构造比 outcome-diff 更细的 reward/advantage，在同预算 GRPO 下对比 Evo² 式 outcome-only reward。
2. **H1 的"实验性因果归因"定义仍空白**：RRSI（簿记）、AHE（预测验证）、Beyond Prompts/PRISM（失败路由）、SBCO（坐标上升）、Evo²（outcome-diff）、DGM（整体评分）——无一做到逐组件反事实 + 统计估计 + 交互项；HDA 是事后分解、He 2026 是诊断度量，都从侧面验证了该空白的真实性。
3. **评测协议已被社区收紧**：RRSI 三分协议 + bootstrap CI、Beyond Prompts 的 RelLift95、He 2026 的 directedness 三分离、HUINHB 的 updating/benefit 分解——本项目实验设计必须同时满足这四类标准。
