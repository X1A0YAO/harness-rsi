# Lead 复核笔记（续）：RHO / HUINHB / AEL / Beyond Prompts —— 全部已核实

## 4. RHO —— ✅ 已找到（机器人域的 harness 优化）
- **arXiv:2606.16458** (v1, 2026-06-15): "RHO: Your Coding Agent is Secretly a Roboticist"
- 作者: Karim Elmaaroufi, Justin Svegliato, Sarunas Kalade, Graham Schelle, Sanjit A. Seshia, Matei Zaharia（Berkeley 系）
- 发表状态: 仅 arXiv（46页，项目页 rho-robotics.github.io），未确认会议
- 核心内容（摘要逐句核实）:
  - Robotics Harness Optimization: 训练时让 tool-enabled coding agent 提议并搜索**可解释的 neurosymbolic 多文件 policy 仓库（Repositories-as-Policies）**，而非单 prompt/函数/文件
  - 搜索信号: 环境奖励与执行的反思反馈（非遥操作演示）
  - 结果: LIBERO-PRO 45.0%（OpenVLA 0.0%, π0.5 12.83%, 最强多轮 agentic 系统的 2.5 倍）；Robosuite 70.0% SOTA；RAI O3DE 上优化部署 agent 的多文件 harness（prompts+tools+控制代码）held-out 23.5%→44.3%，wall-clock -20%，tool calls -27%
- 与 H1/H2 关系: **非 LLM-agent 域（robotics）的 harness 优化**——把 harness 概念推广到 policy repository。搜索式（reflective feedback），无组件归因、无 proposer 训练。引用价值：证明"harness 优化"范式跨域扩散；同时是"harness beyond prompt"命名空间的占用者。距离：部分重叠（方法论同族）。
- 链接: https://arxiv.org/abs/2606.16458

## 5. Harness Updating Is Not Harness Benefit —— ✅ 已找到（EMNLP 2026 main！对 H2 是重要证据）
- **arXiv:2605.30621** (v2, 2026-11-04 更新; v1 2026-05-28): "Harness Updating Is Not Harness Benefit: Disentangling Evolution Capabilities in Self-Evolving LLM Agents"
- 作者: Minhua Lin, Juncheng Wu, Zijun Wang, Zhan Shi, Yisi Sang, Bing He, Zewen Liu, Tianxin Wei, Zongyu Wu, Zhiwei Zhang, Dakuo Wang, Xiang Zhang, Benoit Dumoulin, Cihang Xie, Yuyin Zhou, Suhang Wang, Hanqing Lu（与 Evo-Harness 同组 A-EVO-Lab，代码同 repo release/harness-evolution）
- 发表状态: **EMNLP 2026 main（arXiv comment 明确标注）**
- 核心内容（摘要逐句核实）——对我们极其重要:
  - 概念分解: (i) **harness-updating capability**（从执行证据产出有用的持久 harness 更新）vs (ii) **harness-benefit capability**（任务求解时从更新后 harness 获益）——**这正是我们任务书里"如何区分训练任务上的 Harness 改进和 Proposer 自身能力的提高"的已发表版本！**
  - 发现 1: harness-updating 与基础能力**无关**（flat）: 不同能力档位模型产生的 harness 更新增益惊人地相似，Qwen3.5-9B 的更新增益与 Claude Opus~4.6 相当
  - 发现 2: harness-benefit 非单调: 弱模型获益少、中档获益最多、强模型反而少于中档
  - 弱档失败模式: 无法激活相关 harness 构件，或激活但不能忠实遵循
  - 建议: 能力预算投给 task-solving agent 而非 evolver；训练应针对 harness 调用与长程指令遵循
- **对 H2 的双重意义**:
  1. **威胁**: 它质疑"训练更强的 evolver/Proposer"的价值——审稿人可直接引用此文反驳 H2（"evolver 能力不重要"）
  2. **机会**: 其结论限于"冻结 LLM 的 base capability 不预测 updating 能力"——**它没有研究"被训练的 Proposer vs 冻结 Proposer"**（这正是 H2 要做的实验）；且其"flat"结论若成立，恰说明需要非 capacity 路线（学习/归因信号）来提升 updating 质量。我们的实验设计必须正面回应此文（引用 + 反驳实验设计：训练是否打破 flat 现象）
  3. 它提出的两能力分解协议可直接复用于我们的 Proposer 评测
- 链接: https://arxiv.org/abs/2605.30621

## 6. AEL —— ✅ 已找到（EMNLP 2026 Findings，bandit 化 harness 进化）
- **arXiv:2604.21725** (v2, 2026-08-25): "AEL: Evolving Agent Harness in Open-Ended Environments"
- 作者: Wujiang Xu, Jiaojiao Han, Minghao Guo, Kai Mei, Xi Zhu, Han Zhang, Dimitris N. Metaxas
- 发表状态: **EMNLP 2026 Findings**
- 核心内容: Agent Evolving Learning，双时间尺度: 快时间尺度 = **Thompson Sampling bandit 逐 episode 选择 memory-retrieval policy**；慢时间尺度 = LLM reflection 遵循 diagnose-before-prescribe（先解释性能为何退化，再注入针对性新检索 policy 作为 bandit arm）
- 结果: 组合基准 Sharpe +27%（方差最低）；客服工单路由准确率 +18%/+51%；机制研究显示增益是因果的（regime 变化需要不同检索行为时 reflection 才有帮助）
- 代码: github.com/WujiangXu/AEL
- 与 H1/H2 关系: **限定 memory-retrieval 单组件**；bandit 是选择机制（在既定 policy 池中选），不做反事实组件归因；LLM reflection 驱动新 arm 生成（启发式 diagnose）。与我们 H2 的 bandit 方案（H2-a）直接可比——AEL 的 arm 池是检索策略而非 harness 组件 patch，且无 proposer 训练。距离：部分重叠（H2-a 最近先例）。
- 链接: https://arxiv.org/abs/2604.21725

## 7. Beyond Prompts —— ✅ 已找到（EMNLP 2026，评测协议 + PRISM 优化器同名巧合！）
- **arXiv:2609.05736** (v2, 2026-09-09): "Beyond Prompts: Measuring and Optimizing LLM Tool-Agent Harnesses"
- 作者: Cen Mia Zhao, Haibo Ruan, Wenjie Chen, Pei-fen Tu, Usman Abbasi, Joel Hesch
- 发表状态: **EMNLP 2026（comment 明确标注）**
- 核心内容（摘要逐句核实）:
  - 设定: resource-bounded harness selection，固定模型多轮 tool agent；**搜索面限定 prompt + tool-boundary middleware（guarded intercepts，非任意执行逻辑重写）**
  - **评测协议贡献**: mean held-out lift, worst-condition lift, repeatability, logged cost, **RelLift95(B)**（预算 B 下所选 harness held-out 增益的保守估计）——optimizer-agnostic
  - 优化器实例: prompt-only 与 prompt+middleware，其中 **PRISM**: 聚类失败并**把修复路由到 prompt / tool-boundary middleware / 联合编辑面**，在 Pareto 搜索内
  - 结果: BFCL multi-round +14.2pt, tau2-Retail +14.9pt, tau2-Telecom +10.1pt；组件消融把 margin 主要归因于 **failure-surface routing 和 edit-pattern 约束**
  - 结论: 有的搜索能偶尔找到大增益但选出脆弱更新，应与平均 held-out lift 一起报告所选 harness 的可靠性
- **关键发现: 任务清单里的 "PRISM" 原来在这篇里！** 它不是独立论文，而是该文的优化器实例（failure-clustering + repair routing）。这澄清了命名混乱。
- 与 H1/H2 关系: **failure-surface routing = H1 的工程化弱版本**（把失败聚类后路由到组件面去修），但 routing 是启发式聚类+规则，无反事实干预、无贡献估计、无统计推断；无训练。**其 RelLift95(B) 评测协议必须采纳**（审稿人大概率会用它的标准要求我们）；它是 H1 必引 baseline。
- 链接: https://arxiv.org/abs/2609.05736

## 命名澄清汇总（写入 LITERATURE_REVIEW）
| 任务清单名字 | 真实身份 | 状态 |
|---|---|---|
| RHO | arXiv:2606.16458, robotics harness 优化 | ✅ 核实 |
| Evo-Harness | arXiv:2608.15071, EMNLP 2026 Main, skill compilation | ✅ 核实 |
| Beyond Prompts | arXiv:2609.05736, EMNLP 2026, 评测协议+优化器 | ✅ 核实 |
| Harness Updating Is Not Harness Benefit | arXiv:2605.30621, EMNLP 2026 main, 能力分解实证 | ✅ 核实 |
| AEL | arXiv:2604.21725, EMNLP 2026 Findings, bandit harness 进化 | ✅ 核实 |
| PRISM | **非独立论文**——是 Beyond Prompts (2609.05736) 内的优化器；cs.CL 里另有 8 个同名无关论文 | ✅ 澄清 |
| ModularRSI | arXiv:2609.14857, 模块化 harness 进化 | ✅ 核实 |
