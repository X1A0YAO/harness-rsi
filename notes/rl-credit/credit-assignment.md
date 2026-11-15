# 因果归因与 Credit Assignment 方法谱系（对照 H1：harness 组件级反事实归因）

> 2026-11-15晚原文修订：下文保留历史检索记录，其“没有一篇/空白”不能继续作为结论。
> [CHILL-Harness A.4/C.4](https://arxiv.org/html/2607.25825v1)明确离线同checkpoint配对
> 执行训练效果及决策模块，测试冻结；不能仅归类在线编排。CANTANTE已有组内组件
> 对比归因，STACKFEED是COMA-inspired文字critic，MultiPrompter使用PPO/GAE而非
> COMA动作边缘化。方法/训练对象/成本与未核实项见
> [六篇原文对照](../../overnight_exploration_20261115/RELATED_WORK_COMPARISON.md)。

> 状态标注：✅=本轮已 fetch arXiv 页面核实；📖=公知经典文献，本轮 fetch 失败/未完成，待核实；❓=未确认。

## 1. COMA — Counterfactual Multi-Agent Policy Gradients ✅
- **引用**: Jakob Foerster, Gregory Farquhar, Triantafyllos Afouras, Nantas Nardelli, Shimon Whiteson. *Counterfactual Multi-Agent Policy Gradients.* arXiv:[1705.08926](https://arxiv.org/abs/1705.08926)（v1 2017-05-24，v3 2024-12-11），cs.AI/cs.MA。AAMAS 2018 发表（会议状态：公知，arXiv 页未标注）。
- **注意**: 任务书给的编号 1707.04395 是错的——那是一篇代数几何论文（Stratified bundles, Xiaotao Sun）。正确编号 1705.08926。
- **核心机制**: 中央 critic 估 Q + 去中心化 actor；**反事实 baseline**：把单个 agent 的动作边际化（marginalise out）、其他 agent 动作固定，得到该 agent 的差分优势 A_i(s,a) = Q(s,a) - Σ_{a'} π_i(a'|τ_i) Q(s, a_{-i}, a')。critic 用 per-agent 独立输出头表示，使反事实 baseline 一次前向即可算出。
- **与 H1 的关系**: COMA 是"组件级反事实"在 MARL 里的原型——把"agent i"换成"harness 组件 i"（prompt 段、memory、verifier…），把"marginalise out action"换成"局部重采样/禁用/替换组件"，就是我们 H1 的 Δi 估计的 RL 版前身。区别：COMA 在线学习时用 critic 近似反事实（不需要真的重跑），H1 的 Δi = S(H') - S(H) 是真实干预重评；COMA 的反事实只对"动作"边缘化，H1 对"组件配置"干预。

## 2. Shapley Q-value (SHAQ) 📖
- **引用**: Wang, Zhou, Zhang(?), *Shapley Q-value: A Local Reward Approach to Cooperative Multi-agent Reinforcement Learning*, ICML 2019（PMLR）。**任务书给的 1908.07722 是错的**——那是天体物理论文（XMM-Newton 观测 T CrB，Zhekov & Tomov 2019, MNRAS）。SHAQ 是否有 arXiv 版本轮未确认（arXiv API export.arxiv.org 本轮两次 fetch 失败：TypeError）；PMLR 页面 http://proceedings.mlr.press/v97/wang19w.html 待核。作者顺序与全名：未确认（凭记忆为 Jianhong Wang 等，需核实）。
- **核心机制（凭公知，待核实原文）**: 用 Shapley 值分解团队 reward 为各 agent 的 local reward：每个 agent 学一个 Shapley Q-value（对该 agent 在联盟中边际贡献的 Shapley 平均），在联合动作空间的子空间（马纳集/agent-intersection）上做 argmax，实现分散执行。
- **与 H1 的关系**: 直接把合作博弈的"公平贡献分配"公式带进 RL credit assignment。H1 的组件 Δi 若要处理"组件间交互贡献"（非可加），Shapley over components 是理论上正确的推广；SHAQ 证明了"Shapley 值 + Q 学习"在收敛性上可行（其雅可比收缩论证）。成本：2^n 子集采样，对 harness 组件数 n 小（<10）时可承受。

## 3. SHAP 📖
- **引用**: Lundberg & Lee, *A Unified Approach to Interpreting Model Predictions*, NeurIPS 2017。无 arXiv 版本（经典事实），官网 https://shap.readthedocs.io / https://github.com/shap/shap。
- **核心机制**: 统一 LIME/DeepLIFT/LRP/Shapley：特征归因 = Shapley 值的模型输出再分配，TreeSHAP 等精确多项式算法把 2^n 降为指数可算。interventional vs observational SHAP 的区分对应"do 干预 vs 条件期望"两种 baseline。
- **与 H1 的关系**: SHAP 是"特征→预测"的归因；H1 是"组件配置→任务得分"的归因。方法论同构：H1 的 Δi 就是以 baseline harness H 为"空联盟"、组件修改集为"玩家"的 Shapley/边际效应。工程上 H1 用真实 eval 而非模型代理，噪声更大，需重复实验或方差缩减。

## 4. CheckList — 行为测试作为归因手段 ✅（已核实，2026-11-11）
- **引用**: Marco Tulio Ribeiro, Tongshuang Wu, Carlos Guestrin, Sameer Singh. *Beyond Accuracy: Behavioral Testing of NLP models with CheckList.* arXiv:[2005.04118](https://arxiv.org/abs/2005.04118) v1（2020-05-08），cs.CL。**Journal reference（arXiv 页确认）：ACL 2020**（Association for Computational Linguistics）。
- **核心机制（摘要已核实）**: 受软件工程行为测试启发：linguistic capabilities × test types 的矩阵辅助测试构思（MFT/INV/DIR 三类测试），工具快速生成大量多样测试用例；用户研究中商业团队在"已被充分测试"的模型上找到新的可行动 bug；有 CheckList 的从业者测试数×2、bug 数×3。
- **与 H1 的关系**: CheckList 证明"组件级失败定位"在 NLP 的标准做法是**行为测试而非因果干预**——它是诊断性的（找 where it fails），不估计修改的因果贡献 Δi。H1 的"失败轨迹分析定位问题组件"本质是把 CheckList 思想从模型能力搬到 harness 组件，再加反事实量化这一步。MFT 的"单变量最小测试"与 H1 的单组件干预（ceteris paribus）在认识论上同源。

## 5. RUDDER ✅（已核实，2026-11-11）
- **引用**: Jose A. Arjona-Medina, Michael Gillhofer, Michael Widrich, Thomas Unterthiner, Johannes Brandstetter, Sepp Hochreiter. *RUDDER: Return Decomposition for Delayed Rewards.* arXiv:[1806.07857](https://arxiv.org/abs/1806.07857)（v1 2018-06-20，v3 2019-09-10），cs.LG。注意作者列表与网传版本不同（无 Subramanian/Schmid；arXiv 页面为准）。发表状态：arXiv 页 Comments 仅注明页数，NeurIPS 2019 录用为公知但页面未标注（未在页面确认）。
- **核心机制（摘要已核实）**: 两个新概念：(i) **reward redistribution**——构造 return-equivalent decision process（保最优策略不变），理想情况下使期望未来奖励为零，Q 值估计退化为即时奖励的均值；(ii) **return decomposition via contribution analysis**——把 RL 任务转成回归任务（LSTM 序列回归+差分贡献）。实验：人工延迟奖励任务上显著快于 MC，指数快于 MCTS/TD(λ)/reward shaping；Atari 上叠加 PPO 提升延迟奖励游戏得分。
- **与 H1 的关系**: H1 是**组件维度** credit，RUDDER 是**时间维度** credit，正交可叠加。RUDDER 的 return-equivalent 变换思想可迁移：把 S(H) 的总分重新分配到"各组件调用"上而不改变最优 patch 排序——这是 H1 中"把轨迹得分转化为组件 advantage"的理论依据之一。

## 6. HCA — Hindsight Credit Assignment ✅（已核实，2026-11-11）
- **引用**: Anna Harutyunyan, Will Dabney, Thomas Mesnard, Mohammad Azar, Bilal Piot, Nicolas Heess, Hado van Hasselt, Greg Wayne, Satinder Singh, Doina Precup, Remi Munos. *Hindsight Credit Assignment.* arXiv:[1912.02503](https://arxiv.org/abs/1912.02503) v1（2019-12-05），cs.LG。**Comments 字段确认：NeurIPS 2019**。
- **核心机制（摘要已核实）**: 事后视角显式分配 credit：基于"过去的决策有多大可能导致了观察到的结局"来给过去决策分配 credit——用 hindsight 而非 foresight；证明价值函数可经此改写，产生一族新算法（τ(λ) 等），在示例任务上解决 credit assignment 挑战。
- **与 H1 的关系**: HCA 用"重加权已有轨迹"代替"重跑反事实"，样本效率高。对 H1 的启示：harness 的 Δi 估计不必每次都完整重评 H'，可以从已有 patch 库中找"仅组件 i 不同"的配对做 hindsight 对比（近似 do-calculus 的 observational 替身），代价是引入混杂偏差（patch 间其他差异）。这是 H1 实现上值得记录的 trade-off。

## 空白检索记录（Lead 已代查完成，2026-11-11，结果见 notes/lead/shapley-agent-search.md）
- (a) all:"Shapley" AND all:"prompt"（42 条命中）：**有直接相关命中**——SkillSV (arXiv:2608.04562, Shapley 估值 agent skill 内部单元，paired deletion + rollout-budgeted estimator)、CCI (arXiv:2605.05716, 2^5 全因子+精确 Shapley+交互项，证明组件交互显著/贪心不可靠)、DG-Mem (2608.23268, Shapley context attribution 重加权检索)、形容词 steering (2606.20572, TMLR)、PRISM-Shapley (2601.09151)。**"Shapley 未用于 agent/prompt 组件"的空白主张不成立，H1 主张已收窄（见 NOVELTY_ANALYSIS 修正）。**
- (b) all:"counterfactual" AND all:"harness" AND all:"agent"（21 条命中，本轮已完成检索，前 10 条已读）：
  1. **CHILL-Harness: Counterfactual Harness Learning for Efficient Reasoning in Long-Horizon Agents** — Jiarun Fu, Lizhong Ding, Sida Chen, Honglei Xin, Chunhui Zhang, Pengqi Li, Qiuning Wei, Ye Yuan, Guoren Wang. arXiv:[2607.25825](https://arxiv.org/abs/2607.25825)（cs.MA，2026-07-28）。摘要确认：把 harness 自适应编排形式化为**因果学习问题**——"causal intervention effect learning" 从置信加权执行证据估计 **intervention-relative workflow advantage**；"advantage-realizing causal orchestration" 只执行期望优势足够大的反事实 workflow 调整；含 success-preserving 目标 + advantage-margin authorization 约束。信息检索/软件工程/终端交互长程任务上保成功率同时大幅降 token/时间。→ **与 H1 机制最接近的单篇**（反事实干预→优势估计→workflow 适配），但它是**运行时编排层**的在线选择，不是离线"定位失败组件→生成 patch→训练 Proposer"闭环；归因对象是 workflow 步骤。
  2. **Bad Genius: Counterfactual-Guided Harness Evolution Beyond Task-Specific Shortcuts (CHASE)** — Guojun Zhu et al. arXiv:[2609.18366](https://arxiv.org/abs/2609.18366)（cs.AI，2026-09）。摘要确认：研究自动 harness 优化（**"a Proposer that edits prompts, memory, retrieval, tools, and control code around a fixed foundation model"**——注意这正是我们 H1/H2 的场景描述）的 benchmark 过拟合；CHASE 把 harness 进化形式化为有效反事实基准上的约束生成，Challenger 搜索 gain destruction 大的协议变换。→ 反事实用于**评测防作弊**而非组件归因；但直接证明"harness Proposer + 冻结 foundation model"是活跃研究场景。
  3. **VEvo-Harness: Causally-Guarded Self-Evolving Harness for Agentic Image Generation** — Yuan Wang et al. arXiv:[2610.39158](https://arxiv.org/abs/2610.39158)（cs.CV，2026-10）。摘要确认："first causally-guarded continual self-evolving harness system"（视觉域）；visual traceback 把稀疏判断密集化为 root-cause attribution（层级 verification tree）；**counterfactual dual-arm replay 只放行因果有效的 skill patch**。→ 反事实 replay 作为 harness 自进化**准入门槛**，与 H1 局部反事实验证同思想；域限定视觉生成。
  4. **RoboAware: Learning to Coordinate Embodied Skills from Counterfactual Outcomes** — Bohan Zhou et al. arXiv:[2610.11480](https://arxiv.org/abs/2610.11480)（cs.RO，2026-10）。摘要确认：**State-Locked Counterfactual Branching (SCB)** 恢复同一训练状态、对每个候选 policy family 生成并执行分支；Execution-Aware Learning 用 MCTS+Q-learning 把反事实结果蒸馏成 family-conditioned values。→ "state-locked 反事实→蒸馏成 value"与 H1 的 Δi→advantage 转化**同构**；对象是具身技能 policy family 选择。
  5. 其他相关：Phantom Guardrails（[2607.13083](https://arxiv.org/abs/2607.13083)：自动 harness 优化的 Proposer 会**幻觉出不存在的失败**并加装守门规则，15/60 vs 0/60——H1"失败轨迹分析定位组件"的重要风险证据：定位到的可能是伪失败）；EvoUndo（[2608.28363](https://arxiv.org/abs/2608.28363)：自进化 mutation 的可恢复性验证，197 个能力提升 mutation 无法安全回滚）；AgentBoundary（[2609.33658](https://arxiv.org/abs/2609.33658)：四路反事实评测 tool-agent 安全）；Replay Is a Family of Assertions（[2611.06924](https://arxiv.org/abs/2611.06924)：event-sourced agent runtime 确定性 replay 契约）。
  - **结论 (b)**：反事实思想已进入 harness 研究（CHILL-Harness 干预效应估计、VEvo-Harness 反事实准入、CHASE 反事实基准、RoboAware state-locked 分支），但**没有一篇做"组件级 Δi = S(H')-S(H) 估计→转 RL advantage→训练参数化 Harness Improvement Policy"的完整组合**。空白点：现有工作归因粒度是 agent/skill 单元（HiveMind/SkillSV）或 workflow 步骤（CHILL-Harness），或反事实仅用于运行时选择/评测防作弊。

## 汇总判断（对 H1）
| 方法 | 归因维度 | 需要真实干预重评? | 直接用于 harness 组件的先例 |
|---|---|---|---|
| COMA | agent×动作 | 否（critic 近似） | 未见 |
| SHAQ/Shapley | agent（联盟边际） | 否（Q 近似） | HiveMind（agent 粒度，AAAI26）；SkillSV（skill 单元粒度） |
| SHAP | 输入特征 | 否（模型代理） | TokenSHAP/prompt 组件解释（2404.01332），非闭环优化 |
| CheckList | 能力维度（行为） | 探针测试，非干预 | 模型级广泛使用；harness 级未见 |
| RUDDER | 时间步 | 否（分解器） | 不适用（维度不同） |
| HCA | 时间步×动作 | 否（hindsight 重权） | 不适用（维度不同） |
| CHILL-Harness | workflow 干预（运行时） | 是（干预效应估计） | 最接近 H1 机制，但为在线编排非离线 patch 优化 |
| RoboAware SCB | policy family（state-locked 反事实） | 是（同状态重放分支） | 反事实→value 蒸馏同构于 Δi→advantage |

## 补充：Evo² 与 RLPrompt 的编号勘误（本轮核实）
- **Evo²: Evolving the Evolver through Weight-Harness Co-Evolution** — Chejian Xu, Shujian Zhang, Wenxuan Zhou, John Lambert, Beck Chen, Bo Li, Andrew Hard, Rajiv Mathews. arXiv:[2610.13025](https://arxiv.org/abs/2610.13025) v1（2026-10-09），cs.CL。摘要确认：harness 更新用统一双角色 pipeline——**单一 policy 同时充当 Proposer（写 harness edits）与 Reflector（诊断效果、指导修订）**；权重更新方向上，**harness 修改及其执行结果同时指导 Proposer 和 Reflector 的训练**；EvoTIDE 训练管线（edit extraction + prefix continuation 恢复可用轨迹）+ **SFT 与 interleaved GRPO 结合**训练两角色。三个 coding 基准：Polyglot 82.1%（最强基线 62.6%）、SWE-bench Verified 48.3%（基线 41.0%）；harness 可跨任务迁移；双角色框架可扩展到闭源模型（GPT-5-mini agent 24.4%→48.3%）。→ **H2 的直接竞品**（详见 RL_CREDIT_SUMMARY.md 问题 3）。
- **RLPrompt: Optimizing Discrete Text Prompts with Reinforcement Learning** — Mingkai Deng, Jianyu Wang, Cheng-Ping Hsieh, Yihan Wang, Han Guo, Tianmin Shu, Meng Song, Eric P. Xing, Zhiting Hu. arXiv:[2205.12548](https://arxiv.org/abs/2205.12548) v3（v1 2022-05-25），cs.CL，**arXiv comment 确认 EMNLP 2022**，代码 github.com/mingkaid/rl-prompt。摘要确认：参数高效的 policy network 生成离散 prompt，reward 来自下游 LM 环境，含 reward stabilization；适用于 BERT/GPT 类模型的分类与生成任务；发现的 prompt 常为无语法"乱码"且可跨 LM 迁移。→ 与 H2 的区别：**RLPrompt 的动作空间是单条 prompt 字符串（一个组件）**，reward 是单组件任务的下游表现；H2 的动作空间是**多组件 harness patch（prompt+工具接口+memory+context 管理+planning+verification 的联合编辑）**，且需要 H1 式组件归因来分解 bundle 内贡献。任务书给的 2209.07558 编号有误（实为 H-infinity 控制论文）。
