# ADJACENT_SUMMARY：相邻领域调研总表（按与 H1/H2 距离排序）

> 2026-11-15更正：下文为历史调研，关于“梯度多组件Proposer不存在”“完全空白”
> 的断言不再作为当前新颖性依据。PRewrite、Retroformer、CANTANTE、TRUCE等直接
> 相关先例已补入[当前路线与核对边界](../../paper/route_update_20261115/RELATED_WORK_AND_BRANCHES.md)。
> 保留旧原文，不能把未检索到当不存在；不宣称训练或信用机制本身首创。

> 调研员：adjacent-fields-surveyor ｜ 日期：2026-11-11 ｜ 文献截止 2026-11-11
> 研究问题：Harness RSI——不改 Executor 权重，优化 Agent Harness（prompt/工具接口/memory/context/planning/error-recovery/verification）。
> H1 = 组件级 credit assignment（失败分析+局部反事实干预+因果贡献估计）；H2 = RL 训练 Harness Improvement Policy（Proposer 梯度更新）。
> 评级：**直接竞争** > 部分重叠 > 仅方法论借鉴 > 无关。
> 详细条目见：[prompt-opt.md](prompt-opt.md)（领域1）、[arch-search.md](arch-search.md)（领域2）、[self-improvement.md](self-improvement.md)（领域3+4）、[adjacent-misc.md](adjacent-misc.md)（领域5-10）。

## 一、距离排序总表

| # | Work | 领域 | 优化对象 | 优化者被训练？ | 组件归因 | 与H1/H2距离 |
|---|---|---|---|---|---|---|
| 1 | **SBCO** (arXiv:2608.10157, 2026-08, preprint 未确认) | 交叉 | **多组件 harness**（verifier bank + harness policy） | **是**（块坐标上升显式更新） | **部分**（块分解=结构化分块归因） | **直接竞争级（H1+H2 双重叠）** |
| 2 | **DGM** Darwin Gödel Machine (arXiv:2505.22954, 2025-05) | 3 | 多组件（自身全部代码） | 否（进化+冻结 LLM） | 弱（失败反馈条件化，无因果估计） | **直接竞争级（H1 概念重叠）** |
| 3 | **He 2026** Does Failure Feedback Direct... (arXiv:2610.14662, 2026-10) | 3/分析 | N/A（实证分析 DGM） | N/A | **直接研究归因有效性**（发现 DGM 失败反馈无定向性） | **直接相关（H1 的动机证据）** |
| 4 | **FlowReasoner** (arXiv:2504.15257, 2025-04) | 6 | 多组件（query 级 workflow） | **是**（蒸馏+RLOO 训练 meta-agent） | 无 | 部分重叠（**H2 最近先例**） |
| 5 | **SICA** (arXiv:2504.15228, 2025-04) | 3 | **全 harness 代码** | 否（LLM 自改） | 无 | 部分重叠（对象重合度最高之一） |
| 6 | **DyLAN** (arXiv:2310.02170, COLM 2024 ✓) | 6 | agent 团队+结构 | 否 | **有**（Agent Importance Score） | 部分重叠（**H1 最近先例**） |
| 7 | **AgentSquare** (arXiv:2410.06153) | 2 | 四模块（Planning/Reasoning/Tool/Memory） | 否（进化） | 弱（模块级搜索） | 部分重叠（对象分解同构） |
| 8 | **GPTSwarm** (arXiv:2402.16823, ICML 2024 ✓) | 2 | 节点+边 | 部分（边梯度） | 部分（节点/边双通道） | 部分重叠 |
| 9 | **MaAS** (arXiv:2502.04180) | 2 | 架构分布 | 部分（supernet 参数） | 无 | 部分重叠 |
| 10 | **RLPrompt** (arXiv:2205.12548, EMNLP 2022 ✓) | 1 | prompt token | **是**（soft Q-learning） | 无 | 部分重叠（H2 单组件先例） |
| 11 | **DSPy** (arXiv:2310.03714) | 1/5 | pipeline 模块参数 | 部分（组件可微调） | 无 | 部分重叠 |
| 12 | ADAS (arXiv:2408.08435) | 2 | 多组件（代码 agent） | 否（冻结 meta-agent） | 无 | 部分重叠 |
| 13 | AFlow (arXiv:2410.10762) | 2/6 | workflow 代码图 | 否（MCTS） | 无 | 部分重叠 |
| 14 | EvoAgent (arXiv:2406.14228, NAACL 2025 ✓) | 10 | 多 agent 系统 | 否（进化） | 无 | 部分重叠 |
| 15 | EvoMAS (arXiv:2602.06511, ICML 2026 ✓) | 10 | 完整 MAS | 否 | 无 | 部分重叠 |
| 16 | PromptBreeder (arXiv:2309.16797) | 1 | task+mutation prompt | 否（进化） | 无 | 部分重叠（自指概念撞车） |
| 17 | ExpeL (arXiv:2308.10144, AAAI-24 ✓) | 3 | memory insights | 否 | 弱（成功/失败对比） | 部分重叠（H1 概念近亲） |
| 18 | Reflexion (arXiv:2303.11366) | 3 | episodic memory | 否 | 无 | 部分重叠（失败分析源头） |
| 19 | CRAFT (arXiv:2309.17428, ICLR 2024 ✓) | 7 | tool library | 否 | 无 | 部分重叠 |
| 20 | Alita (arXiv:2505.20286) | 7 | MCP 工具库自进化 | 否 | 无 | 部分重叠 |
| 21 | Huxley-GM (arXiv:2510.21614) / Mendel-GM (arXiv:2608.07645) / Hyperagents (arXiv:2603.19461) / Live-SWE-agent (arXiv:2511.13646) | 3 | harness 代码 | 否 | 弱/无 | 部分重叠 |
| 22 | OPRO (arXiv:2309.03409, ICLR 2024 ✓) | 1 | 指令 prompt | 否 | 无 | 仅方法论借鉴（H2 对照标杆） |
| 23 | ProTeGi (arXiv:2305.03495, EMNLP 2023 ✓) | 1 | 指令 prompt | 否（文本梯度隐喻） | 无 | 仅方法论借鉴（反事实批评思想） |
| 24 | APE (arXiv:2211.01910) / EvoPrompt (arXiv:2309.08532, ICLR 2024 ✓) | 1 | prompt | 否 | 无 | 仅方法论借鉴 |
| 25 | Voyager (arXiv:2305.16291) / Self-Refine (arXiv:2303.17651) | 3 | 技能库/输出 | 否 | 无 | 仅方法论借鉴 |
| 26 | ToolRL (arXiv:2504.13958) / ToolFormer (arXiv:2302.04761) | 7 | 工具策略（**改模型权重**） | 是（但训 Executor） | 无 | 仅方法论借鉴（问题设定正交） |
| 27 | MemGPT (arXiv:2310.08560) / A-MEM (arXiv:2502.12110, NeurIPS 2025 ✓) | 8 | memory 机制设计 | N/A/否 | 无 | 仅方法论借鉴 |
| 28 | Compute-optimal inference (arXiv:2408.00724) | 9 | 推理预算 | N/A | 无 | 仅方法论借鉴 |
| 29 | FunSearch (Nature 2024 ✓, 无 arXiv) / AlphaEvolve (编号未确认) / EoH (arXiv:2401.02051) / LLaMEA (arXiv:2405.20132, IEEE TEVC ✓) | 5/10 | 任务程序/元启发式 | 否（进化） | 无 | 仅方法论借鉴 |
| 30 | Gödel Machine (Schmidhuber, cs.LO/0309048; ML 2006 版) | 4 | 全部代码（理论） | N/A | 证明式（理论） | 仅方法论借鉴（概念定位用） |

（✓ = 发表状态已经 arXiv 页面 Comments 确认；未标注者见各分文件）

## 二、关键结论

### 空白确认（可写进论文 novelty claim）

1. **"失败分析→局部反事实干预→组件因果贡献估计"的完整闭环不存在**。最接近的三个碎片：DyLAN 的 Agent Importance Score（一次性选择用，非迭代、非反事实）；DGM 的失败反馈条件化（He 2026 实证显示其不具定向性）；GPTSwarm 的节点/边双通道（结构先验，非因果）。**无一同时满足 H1 三要素。**
2. **"梯度训练的、面向多组件 harness 修改的 Proposer"不存在**。被训练的优化者只有四种形态，均不重合：RLPrompt（仅 prompt token 串）、FlowReasoner（query 级一次性 workflow，执行后即弃）、MaAS/GPTSwarm（架构分布/连接参数，非修改提议者）、SBCO（块坐标上升训练执行 policy，非 Proposer 模型）。ToolRL/ToolFormer 虽是 RL 但训练对象是 Executor 权重，问题设定正交。
3. **两个维度的乘积空白**：多组件对象 × 训练的 Proposer × 组件归因信号，三者同时满足的工作为 **0**。SBCO 最接近（满足前两者的弱化版），但其块坐标上升不训练 Proposer、归因仅两块分解、限定 planning 域。

### 审稿人最可能对标的 5 篇（防御优先级）

1. **SBCO**（arXiv:2608.10157）——标题即 "Harness Optimization"，H1+H2 双重叠，2026-08 最新。必须精读全文并逐点比较。
2. **DGM**（arXiv:2505.22954）——"多组件自改 + 失败反馈"的旗舰工作，审稿人必问"与 DGM 差在哪"。
3. **FlowReasoner**（arXiv:2504.15257）——RL 训练的 meta-agent 生成 workflow，H2 最近先例。
4. **DyLAN**（arXiv:2310.02170）——Agent Importance Score 是组件归因的最接近已发表物，H1 相关工作绕不开。
5. **ADAS**（arXiv:2408.08435）——"自动设计 agent 系统"的概念定义者，审稿人默认的领域锚点（冻结 meta-agent 编码搜索范式代表）。

（次级防御：AgentSquare 的四模块分解、SICA 的 harness 自改、MaAS 的 supernet 训练、He 2026 可反引为 H1 动机。）

### 编号勘误汇总（任务清单 → 正确编号）

| 任务给的编号 | 实际是 | 正确编号 |
|---|---|---|
| PromptBreeder 2312.02123 | 光学晶体论文 | **2309.16797** |
| RLPrompt 2209.07558 | H∞控制论文 | **2205.12548** |
| DSPy 2401.02420 | 计算复杂性论文 | **2310.03714** |
| EoH 2501.10145 | 网络科学论文 | **2401.02051** |
| FunSearch 2401.12459 | RL reward 论文 | **无 arXiv；Nature 625:468 (2024)** |
| Alita 2505.20244 | 材料力学论文 | **2505.20286** |

### 未确认事项清单（诚实披露）

- ADAS/AFlow/MaAS/AgentSquare 的 ICLR/ICML 接收：社区信息，arXiv 页面未标注（各分文件已注"未确认"）。
- FunSearch 作者列表：Nature 页面被登录重定向，未逐字核对。
- AlphaEvolve arXiv:2506.13131：未逐页打开核对，存在性存疑。
- Gödel Machine arXiv 页面：未逐页打开（建议引 Machine Learning 2006 期刊版）。
- SBCO、FlowReasoner、SICA、Alita、DGM、He 2026 的正式发表状态：均为 preprint（截至 2026-11-11）。
