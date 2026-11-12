# 领域2：Agent Architecture Search / Agentic System 自动设计

> 调研员：adjacent-fields-surveyor ｜ 日期：2026-11-11 ｜ 文献截止 2026-11-11
> 判别三问：(a) 优化对象单组件还是多组件 harness？(b) 优化者是冻结 LLM 循环/进化搜索还是被梯度训练的 policy？(c) 有无组件级归因/credit assignment？
> 与 H1（组件级 credit assignment）/ H2（RL 训练 Harness Improvement Policy）的距离评级：直接竞争 / 部分重叠 / 仅方法论借鉴 / 无关。

## 1. ADAS / Meta Agent Search

- **引用**：Shengran Hu, Cong Lu, Jeff Clune. "Automated Design of Agentic Systems." arXiv:2408.08435.
- **链接**：https://arxiv.org/abs/2408.08435
- **版本/状态**：v1 2024-08-15，v2 2025-03-02（最新版）。页面 Comments 仅注项目网站；会议接收状态未在页面标注（据社区信息为 ICLR 2025，**未确认**）。
- **方法一句话**：定义 ADAS 研究方向，由一个冻结的 "meta agent" LLM 在不断增长的发现档案上迭代地用代码编写出新的 agent 实现（Meta Agent Search）。
- **(a) 优化对象**：多组件——agent 以代码定义，理论上覆盖 prompt、工具使用、workflow 及其组合（摘要原文："novel prompts, tool use, workflows, and combinations thereof"）。
- **(b) 优化者**：冻结 LLM 循环（meta agent 无梯度更新，只有上下文累积的 archive）。
- **(c) 组件归因**：无。按整系统在评测集上的适应度选择，无失败分析、无组件级反事实。
- **距离评级**：**部分重叠**（多组件优化对象与我们一致；但优化者是"固定 LLM 反复改代码"，恰是 H2 明确要区分的对照范式；无任何组件归因，H1 空白成立）。

## 2. AFlow

- **引用**：Jiayi Zhang, Jinyu Xiang, Zhaoyang Yu, Fengwei Teng, Xionghui Chen, Jiaqi Chen, Mingchen Zhuge, Xin Cheng, Sirui Hong, Jinlin Wang, Bingnan Zheng, Bang Liu, Yuyu Luo, Chenglin Wu. "AFlow: Automating Agentic Workflow Generation." arXiv:2410.10762.
- **链接**：https://arxiv.org/abs/2410.10762
- **版本/状态**：v1 2024-10-14，v4 2025-04-15（最新版）。页面未标注会议（据社区信息为 ICLR 2025，**未确认**）。
- **方法一句话**：把 workflow 优化形式化为"代码表示的 workflow 空间上的搜索问题"，用 MCTS 对 LLM 调用节点组成的代码 workflow 做迭代修改，辅以树结构经验与执行反馈。
- **(a) 优化对象**：workflow（多节点结构 + 每个节点的 prompt/代码），偏 workflow 这个单一组件但内含多 LLM 调用节点。
- **(b) 优化者**：MCTS + 冻结 LLM 提议（无梯度训练任何 proposer）。
- **(c) 组件归因**：无。搜索信号是 workflow 整体在验证集的表现，无组件贡献估计。
- **距离评级**：**部分重叠**。与 H2 的对照价值高（搜索式 vs 训练式 proposer）；与 H1 无重叠（无归因）。

## 3. MaAS (Agentic Supernet)

- **引用**：Guibin Zhang, Luyang Niu, Junfeng Fang, Kun Wang, Lei Bai, Xiang Wang. "Multi-agent Architecture Search via Agentic Supernet." arXiv:2502.04180.
- **链接**：https://arxiv.org/abs/2502.04180
- **版本/状态**：v1 2025-02-06，v2 2025-06-09（最新版）。页面未标注会议（据社区信息为 ICML 2025，**未确认**）。
- **方法一句话**：不再搜单一静态系统，而是优化一个"agentic supernet"——架构的概率连续分布，按 query 难度/领域采样 query 依赖的多 agent 系统，实现推理资源的自适应分配。
- **(a) 优化对象**：多组件（整个 multi-agent 架构分布：agent 数、LLM 调用、工具调用）。
- **(b) 优化者**：supernet 的架构分布参数被显式优化（结合采样式梯度估计；各 LLM 节点冻结）。这是"被训练的架构分布"而非纯 LLM 循环——与 H2 的"训练一个 policy"在形式上最接近的一支（尽管它训练的是分布参数，不是生成 harness 修改的 Proposer 模型）。
- **(c) 组件归因**：无组件级失败归因；资源分配按 query 级而非组件级贡献。
- **距离评级**：**部分重叠（偏近）**。对 H2 有直接参照意义：审稿人可能问"你的 Harness Improvement Policy 与 MaAS 的 supernet 训练差在哪"——差异点：我们训练的是"提出对 harness 的修改"的 Proposer 且带组件归因信号。

## 4. GPTSwarm

- **引用**：Mingchen Zhuge, Wenyi Wang, Louis Kirsch, Francesco Faccio, Dmitrii Khizbullin, Jürgen Schmidhuber. "Language Agents as Optimizable Graphs." arXiv:2402.16823. ICML 2024（页面 Comments 明确标注 "In Forty-first International Conference on Machine Learning (2024)"，**已确认**）。
- **链接**：https://arxiv.org/abs/2402.16823
- **版本/状态**：v1 2024-02-26，v3 2024-08-22（最新版）。
- **方法一句话**：把 LLM agent 统一表示为计算图（节点=操作/LLM 调用，边=信息流），graph optimizer 同时做节点级 prompt 优化（node optimization）与改变图连接的编排优化（edge optimization）。
- **(a) 优化对象**：多组件（节点内容 + 图拓扑/编排），且明确分为两类优化目标。
- **(b) 优化者**：混合——edge 优化使用梯度类方法（REINFORCE 风格，对连接参数更新），node 优化为 prompt 优化循环；LLM 本身冻结。
- **(c) 组件归因**：部分。它区分了"节点优化"和"边优化"两个组件粒度的干预通道，但无失败→组件的因果归因（credit assignment）机制，优化信号仍是端到端 reward。
- **距离评级**：**部分重叠（偏近）**。对 H2 最相关的先例之一：证明了对 harness 的离散结构参数做梯度优化可行；但它训练的是图连接权重而非"提出修改"的 Proposer，且无 H1 式归因。

## 5. AgentSquare (MoLAS)

- **引用**：Yu Shang, Yu Li, Keyu Zhao, Likai Ma, Jiahe Liu, Fengli Xu, Yong Li. "AgentSquare: Automatic LLM Agent Search in Modular Design Space." arXiv:2410.06153.
- **链接**：https://arxiv.org/abs/2410.06153
- **版本/状态**：v1 2024-10-08，v2 2024-11-18，v3 2025-02-27（最新版）。页面 Comments 仅注 "25 pages"；会议状态未标注（据社区信息为 ICLR 2025，**未确认**）。
- **方法一句话**：提出模块化 agent 搜索问题 MoLAS，把 agent 设计空间分解为 Planning / Reasoning / Tool Use / Memory 四个统一 IO 接口的模块，用模块进化 + 重组搜索更优 agent，并用 in-context 代理的性能预测器跳过无望设计。
- **(a) 优化对象**：多组件，且组件划分与我们 harness 组件清单（planning、tool、memory）高度同构——**这是与"多组件 harness"概念最贴合的工作**。
- **(b) 优化者**：进化搜索 + 冻结 LLM（模块变异/重组由 LLM 完成，无梯度）。
- **(c) 组件归因**：弱。有模块粒度的组合搜索与"可解释设计洞察"，但归因是事后分析性的，非每次失败的因果贡献估计。
- **距离评级**：**部分重叠（偏近）**。H1 的最直接对话对象：它有"组件分解"但没有"失败分析 + 局部反事实干预 + 因果贡献估计"——这可以作为我们论文中 H1 增量的正面表述。

## 小结（领域2）

| 工作 | 优化对象 | 优化者被训练？ | 组件归因 | 距离 |
|---|---|---|---|---|
| ADAS | 多组件（代码化 agent 全栈） | 否（冻结 meta-agent 循环） | 无 | 部分重叠 |
| AFlow | workflow（代码图） | 否（MCTS+冻结 LLM） | 无 | 部分重叠 |
| MaAS | 多 agent 架构分布 | 部分（supernet 分布参数被优化） | 无 | 部分重叠（偏近） |
| GPTSwarm | 节点+边（图全栈） | 部分（edge 用梯度；node 用 prompt 循环） | 部分（节点/边两通道，无因果归因） | 部分重叠（偏近） |
| AgentSquare | 四模块（Planning/Reasoning/Tool/Memory） | 否（进化+冻结 LLM） | 弱（模块级搜索，无失败归因） | 部分重叠（偏近） |

**对本项目的含义**：该领域全部工作都做到了"多组件优化对象"，但 (b) 几乎全部是冻结 LLM 循环/进化/MCTS（仅 MaAS 的 supernet 参数与 GPTSwarm 的边参数有梯度更新，且训练对象都不是"提出 harness 修改的 Proposer"）；(c) 无一具备"失败分析 + 组件级反事实 + 因果贡献估计"。**H1（组件归因）在该领域是可确认的空白；H2 需要仔细与 MaAS/GPTSwarm 的"局部参数训练"划清边界。**

*(编写于核实后即时写入；后续如发现更正将追加修订记录。)*
