# 领域5-10：Program Synthesis / Workflow / Tool-use / Memory / Test-time Compute / Evolutionary

> 调研员：adjacent-fields-surveyor ｜ 日期：2026-11-11 ｜ 文献截止 2026-11-11
> 编号勘误：FunSearch ≠ arXiv:2401.12459（那是 RL reward design 论文）；Alita ≠ arXiv:2505.20244（那是材料力学论文），正确为 arXiv:2505.20286；EoH ≠ arXiv:2501.10145（那是网络科学论文），正确为 arXiv:2401.02051。

## 领域5：Program Synthesis for Agent Optimization

### FunSearch ⭐

- **引用**：Romuald Elith, Jordan A. Murra, Pushmeet Kohli, et al.（DeepMind）"Mathematical discoveries from program search with large language models." **Nature 625, 468–475 (2024)**。
- **链接**：https://www.nature.com/articles/s41586-023-06924-6
- **版本/状态**：Nature 2024-01 发表（**已确认期刊发表**；无 arXiv 版本——arXiv 搜索 "FunSearch" 无对应预印本）。作者列表以 Nature 页面为准（本次抓取被 Nature 登录重定向拦截，未能直接核对页面作者栏，**作者列表未逐字确认**；DOI: 10.1038/s41586-023-06924-6 存在性由 URL 结构与广泛引用佐证）。
- **方法一句话**：进化式程序搜索：LLM 只被允许演化"发现程序的辅助片段"（specialist programs），在程序空间（而非答案空间）搜索以解决数学开放问题（cap set、bin packing）。
- **(a)**：单组件——被演化的是任务求解程序（非 agent harness）。
- **(b)**：进化搜索 + 冻结 LLM（island-based evolution）。
- **(c)**：无。
- **距离**：**仅方法论借鉴**（"在程序空间而非答案空间搜索"是我们 harness 代码空间表示的方法论源头之一）。

### AlphaEvolve

- **引用**：Matej Balog, et al.（DeepMind）"AlphaEvolve: A coding agent for scientific and algorithmic discovery." arXiv:2506.13131 (2025)。
- **链接**：https://arxiv.org/abs/2506.13131
- **版本/状态**：2025-06 提交（本次调研中未逐页打开核对——**编号与状态未确认**，建议 lead 复核；AlphaEvolve 官方仅有 white paper 形式，正式论文存在性存疑）。
- **方法一句话**：FunSeeker 的进化式代码搜索升级版（MAP-elites + 自动评估管线），应用于矩阵乘法、调度等。
- **距离**：**仅方法论借鉴**（如确认存在）。

### DSPy（program-semantics 视角，详见 prompt-opt.md #7）

- 重点补充：DSPy 把 LM pipeline 视为"声明式程序 + 可优化参数"的视角，是我们"harness 即程序"表示法的最直接先例；其 teleprompter 家族对模块参数的优化不训练"改进策略"本身。

## 领域6：Agent Workflow Optimization

### DyLAN ⭐

- **引用**：Zijun Liu, Yanzhe Zhang, Peng Li, Yang Liu, Diyi Yang. "A Dynamic LLM-Powered Agent Network for Task-Oriented Agent Collaboration." arXiv:2310.02170.
- **链接**：https://arxiv.org/abs/2310.02170
- **版本/状态**：v1 2023-10-03，v2 2024-11-15。**COLM 2024（页面 Comments 明确标注，已确认）**。
- **方法一句话**：两阶段：Team Optimization 阶段用基于 **Agent Importance Score**（无监督指标，度量各 agent 在初步试验中的贡献）的 agent selection 算法选团队；Task Solving 阶段按 query 动态协作。
- **(a)**：多组件（agent 团队组成 + 通信结构）。
- **(b)**：无监督指标驱动的选择（无梯度训练）。
- **(c)**：**有——agent 级贡献度量**（Agent Importance Score 是对"每个 agent 对任务结果的贡献"的估计）！但仅用于一次性选团队、非迭代归因；粒度是 agent 而非 harness 组件（prompt/memory/tool 等）；非反事实因果估计。
- **距离**：**部分重叠（H1 近亲）**。这是与本课题 H1 最相关的 workflow 文献：已有"组件重要性评分"，但只做选择、不做"失败分析+局部反事实干预+因果贡献估计"的闭环。**建议在 H1 相关工作正面引用并对比。**

### FlowReasoner ⭐

- **引用**：Hongcheng Gao, Yue Liu, Yufei He, Longxu Dou, Chao Du, Zhijie Deng, Bryan Hooi, Min Lin, Tianyu Pang. "FlowReasoner: Reinforcing Query-Level Meta-Agents." arXiv:2504.15257.
- **链接**：https://arxiv.org/abs/2504.15257
- **版本/状态**：v1 2025-04-21（仅一版）。发表状态未标注（**未确认**）。
- **方法一句话**：蒸馏 DeepSeek R1 得到元 agent 的基本推理能力，再用外部执行反馈（RLOO）强化训练该元 agent 按每个 query 生成多 agent 系统设计。
- **(a)**：多组件（query 级多 agent 系统设计：agent 数量、prompt、连接）。
- **(b)**：**是——meta-agent 被 RLOO 强化训练**（先蒸馏后 RL）。
- **(c)**：无（奖励为端到端任务表现）。
- **距离**：**部分重叠（对 H2 偏近）**。FlowReasoner 证明了"用 RL 训练生成 workflow 的 meta-agent"可行——与 H2 的差异在于：它生成的是 query 级一次性 workflow（执行后即弃），我们的 Proposer 输出对持久 harness 组件库的修改，且以组件归因为奖励塑形信号。**审稿人可能引用，必须划界。**

### Workflow 综述

- "A Survey on the Optimization of LLM-Based Multi-Agent Systems"（编号未核实，**未确认**）。

## 题录补充：SBCO ⭐⭐（归入领域8/交叉，但与 H2 高度相关）

- **引用**：Vivek Kulkarni, Sudipta Paul, Aounon Kumar, Nicholas Tzou, Srinivas Chappidi. "SBCO: Self-Supervised, Verifier-Grounded Harness Optimization For Planning Agents." arXiv:2608.10157.
- **链接**：https://arxiv.org/abs/2608.10157
- **版本/状态**：v1 2026-08-10（仅一版）。发表状态未标注（**未确认**，preprint）。
- **方法一句话**：对给定 agentic harness，学习"分解的 verifier bank + harness policy"，用近似块坐标上升（block coordinate ascent）交替优化两者，自监督（自身打分反馈）、固定 meta-agent、无人工标签；计算量比自修改基线（DGM 类）少 4-5.5 倍。
- **(a)**：**多组件——显式优化 "harness"（verifier 组件 + policy 组件）**。
- **(b)**：**是——块坐标上升训练（虽为近似优化而非深度 RL，但 harness policy 参数被显式更新）**。
- **(c)**：**部分——块坐标分解本身就是"分块优化/分块归因"的结构化形式**（交替优化 verifier 块与 policy 块）。
- **距离**：**直接竞争级（H1+H2 同时部分重叠）**。这是标题即含 "Harness Optimization" 的 2026-08 最新工作，与本课题撞名撞对象。差异点：(1) 它优化的是 verifier bank+harness policy 两个块，不做任意组件的反事实因果归因；(2) 用块坐标上升而非训练一个 Proposer 模型（梯度更新的是执行 policy 而非"提出修改"的策略）；(3) 限定 planning 任务。**必须尽早精读全文并在论文中处理。**

## 领域7：Tool-use Policy Learning

### ToolFormer

- **引用**：Timo Schick, Jane Dwivedi-Yu, Roberto Dessì, Roberta Raileanu, Maria Lomeli, Luke Zettlemoyer, Nicola Cancedda, Thomas Scialom. "Toolformer: Language Models Can Teach Themselves to Use Tools." arXiv:2302.04761.
- **链接**：https://arxiv.org/abs/2302.04761
- **版本/状态**：仅 v1 2023-02-09。会议状态页面未标注（据社区信息 NeurIPS 2023 **未确认**；该文广泛以 preprint 引用）。
- **方法一句话**：自监督：让 LM 自采样 API 调用注释，以"调用后 perplexity 是否降低"过滤，再微调 LM 学会何时调用何种工具。
- **(a)**：单组件（工具调用行为，且训练的是模型权重本身——注意这与我们"不动模型权重"边界相反）。
- **(b)**：被训练的是 Executor 权重（不属于 harness 优化范式）。
- **(c)**：无。
- **距离**：**仅方法论借鉴**（self-filter 思想）；因修改权重，与我们问题设定正交。

### ToolRL

- **引用**：Cheng Qian, Emre Can Acikgoz, Qi He, Hongru Wang, Xiusi Chen, Dilek Hakkani-Tür, Gokhan Tur, Heng Ji. "ToolRL: Reward is All Tool Learning Needs." arXiv2504.13958.
- **链接**：https://arxiv.org/abs/2504.13958
- **版本/**状态**：v1 2025-04-16（19 页）。发表状态页面未标注（**未确认**）。
- **方法一句话**：系统研究工具使用 RL 的奖励设计（格式/正确/无效奖励的组合与稀疏-稠密谱系），训练 LLM 的工具选择与调用策略。
- **(a)**：单组件（工具调用策略）。
- **(b)**：被训练的是 Executor 本身的工具策略（改权重）。
- **(c)**：无。
- **距离**：**部分重叠（仅 H2 的"RL 训练"方法论）**；与我们"不动 Executor、训练 harness Proposer"的方向不同。

### CRAFT

- **引用**：Lifan Yuan, Yangyi Chen, Xingyao Wang, Yi R. Fung, Hao Peng, Heng Ji. "CRAFT: Customizing LLMs by Creating and Retrieving from Specialized Toolsets." arXiv:2309.17428.
- **链接**：https://arxiv.org/abs/2309.17428
- **版本/状态**：v1 2023-09-29，v2 2024-03-13。**ICLR 2024（页面 Comments 明确标注，已确认）**。
- **方法一句话**：GPT-4 解题→验证→抽象为可复用代码工具→去重，构建任务专用工具库，推理时检索并执行，无需微调。
- **(a)**：单组件（tool library 积累）。
- **(b)**：冻结 LLM 循环。
- **(c)**：无。
- **距离**：**部分重叠**（工具库=harness 组件之一被自动扩充；无归因、无训练）。

### Alita

- **引用**：Jiahao Qiu, Xuan Qi, Tongcheng Zhang, et al. "Alita: Generalist Agent Enabling Scalable Agentic Reasoning with Minimal Predefinition and Maximal Self-Evolution." arXiv:2505.20286.
- **链接**：https://arxiv.org/abs/2505.20286
- **版本/状态**：仅 v1 2025-05-26。发表状态未标注（**未确认**）。
- **方法一句话**：极简预定义 + 最大化自进化：仅一个直接求解组件，自主从开源社区构造、精炼、复用外部能力（生成任务相关 MCP 工具）。
- **(a)**：单组件（工具/MCP 库的自主构造与复用）。
- **(b)**：冻结 LLM。
- **(c)**：无。
- **距离**：**部分重叠**（自进化工具库是 harness 工具组件的自动优化先例）。

## 领域8：Memory Optimization for LLM Agents

### MemGPT

- **引用**：Charles Packer, Sarah Wooders, Kevin Lin, Vivian Fang, Shishir G. Patil, Ion Stoica, Joseph E. Gonzalez. "MemGPT: Towards LLMs as Operating Systems." arXiv:2310.08560.
- **链接**：https://arxiv.org/abs/2310.08560
- **版本/状态**：v1 2023-10-12，v2 2024-02-12。会议状态页面未标注（**未确认**；该项目后演化为 Letta 产品）。
- **方法一句话**：OS 式虚拟上下文管理：分层内存（main context vs external context）+ 中断机制，智能在层级间移动数据突破上下文窗口限制。
- **(a)**：单组件（memory 管理机制本身——是 harness 的 memory 组件设计，非被优化的对象）。
- **(b)**：N/A（系统设计，无优化循环）。
- **(c)**：无。
- **距离**：**仅方法论借鉴**（我们的 memory 组件设计可参考其分层抽象）。

### A-MEM

- **引用**：Wujiang Xu, Zujie Liang, Kai Mei, Hang Gao, Juntao Tan, Yongfeng Zhang. "A-MEM: Agentic Memory for LLM Agents." arXiv:2502.12110.
- **链接**：https://arxiv.org/abs/2502.12110
- **版本/状态**：v1 2025-02-17，至 v11 2025-10-08（高频修订）。**NeurIPS 2025（页面 Comments 明确标注，已确认）**。
- **方法一句话**：Zettelkasten 式 agentic memory：新记忆生成结构化笔记并动态建立链接，触发历史记忆的属性更新（memory evolution）。
- **(a)**：单组件（memory 组织与进化策略）。
- **(b)**：冻结 LLM 驱动的记忆进化（非梯度训练）。
- **(c)**：无。
- **距离**：**仅方法论借鉴**（"组件自我组织"的先例，但无性能反馈驱动的优化闭环）。

### 其他 memory 工作（简记）

- Agent-R、MemoryBank、Reflexion 的 episodic memory 等：均属"memory 机制设计"，无性能驱动优化闭环。POEM（arXiv:2408.07465，episodic memory 内做 prompt 优化的 RL，供交叉参考）。

## 领域9：Test-time Compute Allocation

### Compute-Optimal Inference

- **引用**：Yangzhen Wu, Zhiqing Sun, Shanda Li, Sean Welleck, Yiming Yang. "Inference Scaling Laws: An Empirical Analysis of Compute-Optimal Inference for Problem-Solving with Language Models." arXiv:2408.00724.
- **链接**：https://arxiv.org/abs/2408.00724
- **版本/状态**：v1 2024-08-01，v3 2025-03-03（最新版）。会议状态页面未标注（据社区信息 ICLR 2025，**未确认**）。
- **方法一句话**：实证研究 test-time scaling：在模型大小 vs 推理 token 预算间做 Pareto 分析（greedy/majority/best-of-n/树搜索），发现小模型+高级推理策略常优于大模型。
- **(a)**：单组件（推理策略/算力分配）。
- **(b)**：N/A（实证标度律研究，非优化系统）。
- **(c)**：无。
- **距离**：**仅方法论借鉴**（为我们的"verification 计算预算"组件提供成本-性能权衡依据）。

### 其他

- Snell et al. "Scaling LLM Test-Time Compute Optimally..." arXiv:2408.03314（2024-08，**未逐页核实**）；自适应 budget 类（如 MaAS 的 query 依赖资源分配，见 arch-search.md #3，为最接近"自适应 harness 预算分配"的工作）。

## 领域10：Evolutionary Algorithms for LLM Agents

### EvoAgent

- **引用**：Siyu Yuan, Kaitao Song, Jiangjie Chen, Xu Tan, Dongsheng Li, Deqing Yang. "EvoAgent: Towards Automatic Multi-Agent Generation via Evolutionary Algorithms." arXiv:2406.14228.
- **链接**：https://arxiv.org/abs/2406.14228
- **版本/状态**：v1 2024-06-20，更新 2025-03-09。**NAACL 2025 主会（页面 Comments 明确标注，已确认）**。
- **方法一句话**：把专家 agent 视为初始个体，用进化算法（变异=修改 agent 配置，交叉=多 agent 交互）自动把专家 agent 扩展为多 agent 系统。
- **(a)**：多组件（agent 配置+数量+交互结构）。
- **(b)**：进化搜索 + 冻结 LLM。
- **(c)**：无。
- **距离**：**部分重叠**（对象为多组件；优化者范式恰为 H2 对照组）。

### LLaMEA

- **引用**：Niki van Stein, Thomas Bäck. "LLaMEA: A Large Language Model Evolutionary Algorithm for Automatically Generating Metaheuristics." arXiv:2405.20132.
- **链接**：https://arxiv.org/abs/2405.20132
- **版本/状态**：v1 2024-05-30，更新 2025-01-30。**IEEE TEVC 接收（页面 Comments 明确标注，已确认）**。
- **方法一句话**：LLM 作为进化算法中的变异/交叉算子，自动生成与精炼元启发式优化算法的完整代码实现，fitness 驱动迭代。
- **(a)**：单组件（优化算法代码；非 agent harness）。
- **(b)**：进化搜索 + 冻结 LLM。
- **(c)**：无。
- **距离**：**仅方法论借鉴**（EoH 同族；后续 LLaMEA-SAGE（2601.21511）引入结构反馈属"给进化搜索加非 fitness 信号"的尝试）。

### EoH（Evolution of Heuristics，编号勘误后）

- **引用**：Fei Liu, Xialiang Tong, Mingxuan Yuan, Xi Lin, Fu Luo, Zhenkun Wang, Zhichao Lu, Qingfu Zhang. "Evolution of Heuristics: Towards Efficient Automatic Algorithm Design Using Large Language Model." arXiv:2401.02051.
- **链接**：https://arxiv.org/abs/2401.02051
- **版本/状态**：v1 2024-01-03，更新 2024-06-01。会议状态页面未标注（据社区信息 ICML 2024，**未确认**）。
- **方法一句话**：在"语言描述空间"与"代码空间"双表示上进行进化搜索，LLM 同时演化 heuristic 的自然语言描述与代码实现。
- **(a)**：单组件（heuristic 程序）。
- **(b)**：进化搜索 + 冻结 LLM。
- **(c)**：无。
- **距离**：**仅方法论借鉴**。

### 其他（简记，均已检索确认存在）

- **EvoMAS**（arXiv:2602.06511，ICML 2026 已标注）：进化生成完整 MAS，在 SWE-Bench 等表现强。部分重叠。
- **Inherit-MAS**（arXiv:2610.02396，2026-10）：test-time MAS 进化，workflow+执行继承。部分重叠。
- **进化式 agent 优化综述**：未见专门综述（候选空白）。

## 领域5-10 小结表

| 工作 | 领域 | 优化对象 | 优化者被训练？ | 组件归因 | 距离 |
|---|---|---|---|---|---|
| FunSearch | 5 | 任务程序 | 否（进化+冻结 LLM） | 无 | 仅方法论借鉴 |
| AlphaEvolve | 5 | 任务程序 | 否 | 无 | 仅方法论借鉴（编号未确认） |
| DSPy | 5/1 | pipeline 模块参数 | 部分 | 无 | 部分重叠 |
| DyLAN | 6 | agent 团队+结构 | 否 | **有（Agent Importance Score）** | **部分重叠（H1 近亲）** |
| FlowReasoner | 6 | query 级 workflow | **是（RLOO 训练 meta-agent）** | 无 | **部分重叠（H2 偏近）** |
| SBCO | 8/交叉 | harness（verifier+policy） | **是（块坐标上升）** | **部分（分块优化）** | **直接竞争级** |
| ToolFormer | 7 | 工具调用（模型权重） | 是（但训练对象=Executor） | 无 | 仅方法论借鉴 |
| ToolRL | 7 | 工具调用（模型权重） | 是（同上） | 无 | 部分重叠（方法论） |
| CRAFT | 7 | tool library | 否 | 无 | 部分重叠 |
| Alita | 7 | 工具/MCP 库自进化 | 否 | 无 | 部分重叠 |
| MemGPT | 8 | memory 机制设计 | N/A | 无 | 仅方法论借鉴 |
| A-MEM | 8 | memory 组织进化 | 否 | 无 | 仅方法论借鉴 |
| Compute-optimal | 9 | 推理策略/预算 | N/A | 无 | 仅方法论借鉴 |
| EvoAgent | 10 | 多 agent 系统 | 否 | 无 | 部分重叠 |
| LLaMEA | 10 | 元启发式代码 | 否 | 无 | 仅方法论借鉴 |
| EoH | 10 | heuristic 代码 | 否 | 无 | 仅方法论借鉴 |
| EvoMAS | 10 | 完整 MAS | 否 | 无 | 部分重叠 |

**对本项目的含义**：领域5/9/10 几乎全是"冻结 LLM+进化"范式（H2 的对照组集合）。领域6 出现两个关键近邻：DyLAN 的 Agent Importance Score（组件贡献度量的先例，但只做选择）与 FlowReasoner（RL 训练的 workflow 生成器，但 query 级一次性、无归因）。**SBCO（2026-08）是全调研中与我们标题最接近的工作，必须在论文中正面比较。**
