# 领域1：Automated Prompt Optimization（自动提示优化）

> 2026-11-15更正：下文“乘积空白”“H1完全空白”等为历史主张，已撤回作为当前
> 新颖性依据。补读训练改写器/反思器与组件信用直接先例，详见
> [本次调研和条件路线](../../paper/route_update_20261115/RELATED_WORK_AND_BRANCHES.md)。

> 调研员：adjacent-fields-surveyor ｜ 日期：2026-11-11 ｜ 文献截止 2026-11-11
> 判别三问：(a) 优化对象单组件还是多组件？(b) 优化者是冻结 LLM 循环/进化搜索还是被梯度训练的 policy？(c) 有无组件级归因？

## 0. 编号勘误（重要）

任务清单中有三个错误编号，已逐一用 arXiv 页面证伪并找到正确编号：
- PromptBreeder：**不是** arXiv:2312.02123（该编号是光学论文 "In-situ tuning of optomechanical crystals"），正确为 **arXiv:2309.16797**。
- RLPrompt：**不是** arXiv:2209.07558（该编号是控制论论文 "Fixed-Order H-Infinity Controller Design"），正确为 **arXiv:2205.12548**。
- DSPy：**不是** arXiv:2401.02420（该编号是计算复杂性论文），正确为 **arXiv:2310.03714**。

## 1. APE (Automatic Prompt Engineer)

- **引用**：Yongchao Zhou, Andrei Ioan Muresanu, Ziwen Han, Keiran Paster, Silviu Pitis, Harris Chan, Jimmy Ba. "Large Language Models Are Human-Level Prompt Engineers." arXiv:2211.01910.
- **链接**：https://arxiv.org/abs/2211.01910
- **版本/状态**：v1 2022-11-03，v2 2023-03-10（最新版）。会议状态页面未标注（据社区信息为 ICLR 2023，**未确认**）。
- **方法一句话**：把指令当作"程序"，由 LLM 提出指令候选池，按评分函数搜索选择最优指令（受经典程序合成启发）。
- **(a)**：单组件——仅零样本指令 prompt。
- **(b)**：冻结 LLM 提出 + 搜索选择（无梯度）。
- **(c)**：无。
- **距离**：**仅方法论借鉴**（候选生成-评估循环是我们 Proposer 的最弱基线形态）。

## 2. OPRO (Optimization by PROmpting)

- **引用**：Chengrun Yang, Xuezhi Wang, Yifeng Lu, Hanxiao Liu, Quoc V. Le, Denny Zhou, Xinyun Chen. "Large Language Models as Optimizers." arXiv:2309.03409.
- **链接**：https://arxiv.org/abs/2309.03409
- **版本/状态**：v1 2023-09-07，v3 2024-04-15（最新版）。**ICLR 2024（页面 Comments 明确标注，已确认）**。
- **方法一句话**：把优化问题写成自然语言，LLM 在"历史解+得分"上下文中迭代生成新解并评估（-meta-prompt 作为优化器），主应用是 prompt 优化。
- **(a)**：单组件——任务指令 prompt。
- **(b)**：冻结 LLM 循环（正是 H2 所区别的"固定 LLM 反复改 prompt"范式）。
- **(c)**：无。
- **距离**：**仅方法论借鉴**，但在论文中必须引用——它是 H2 对照表述（"不是 OPRO 式冻结 LLM 循环"）的标杆。

## 3. ProTeGi / APO

- **引用**：Reid Pryzant, Dan Iter, Jerry Li, Yin Tat Lee, Chenguang Zhu, Michael Zeng. "Automatic Prompt Optimization with 'Gradient Descent' and Beam Search." arXiv:2305.03495.
- **链接**：https://arxiv.org/abs/2305.03495
- **版本/状态**：v1 2023-05-04，v2 2023-10-19（最新版）。**EMNLP 2023（页面 Comments 明确标注，已确认）**。
- **方法一句话**：用 minibatch 数据生成自然语言"梯度"（对当前 prompt 的批评），再沿语义反方向编辑传播回 prompt，配 beam search + bandit 选择。
- **(a)**：单组件——指令 prompt。
- **(b)**：冻结 LLM（"文本梯度"是隐喻，非真实梯度）。
- **(c)**：无（其"梯度"是对 prompt 整体的批评，不区分组件）。
- **距离**：**仅方法论借鉴**（其"反事实式批评→编辑"与我们 H1 的局部反事实干预有概念亲缘，但粒度是整条 prompt）。

## 4. PromptBreeder

- **引用**：Chrisantha Fernando, Dylan Banarse, Henryk Michalewski, Simon Osindero, Tim Rocktäschel. "Promptbreeder: Self-Referential Self-Improvement Via Prompt Evolution." arXiv:2309.16797.
- **链接**：https://arxiv.org/abs/2309.16797
- **版本/状态**：仅 v1 2023-09-28。会议状态页面未标注（据社区信息曾投稿未中/工作shop，**未确认**）。
- **方法一句话**：进化一个 task-prompt 种群，且变异操作本身由 "mutation-prompt" 控制、mutation-prompt 也一同进化——自指式自我改进。
- **(a)**：单组件（task prompt + mutation prompt 两层，均在 prompt 空间）。
- **(b)**：冻结 LLM + 进化搜索。
- **(c)**：无。
- **距离**：**部分重叠（概念层面）**。标题即 "Self-Referential Self-Improvement"，与 RSI 主题词直接撞车，论文相关工作必须处理；但它只改 prompt、优化者冻结、无归因，与 H1/H2 实质距离大。

## 5. EvoPrompt

- **引用**：Qingyan Guo, Rui Wang, Junliang Guo, Bei Li, Kaitao Song, Xu Tan, Guoqing Liu, Jiang Bian, Yujiu Yang. "EvoPrompt: Connecting LLMs with Evolutionary Algorithms Yields Powerful Prompt Optimizers." arXiv:2309.08532.
- **链接**：https://arxiv.org/abs/2309.08532
- **版本/状态**：v1 2023-09-15，v2 2024-02-27，v3 2025-05-01（最新版）。**ICLR 2024（页面 Comments 明确标注，已确认）**。
- **方法一句话**：把 EA（GA/DE）的交叉变异算子交给 LLM 执行，在 prompt 种群上无梯度地迭代进化。
- **(a)**：单组件——prompt。
- **(b)**：冻结 LLM + 进化算法。
- **(c)**：无。
- **距离**：**仅方法论借鉴**。

## 6. RLPrompt

- **引用**：Mingkai Deng, Jianyu Wang, Cheng-Ping Hsieh, Yihan Wang, Han Guo, Tianmin Shu, Meng Song, Eric P. Xing, Zhiting Hu. "RLPrompt: Optimizing Discrete Text Prompts with Reinforcement Learning." arXiv:2205.12548.
- **链接**：https://arxiv.org/abs/2205.12548
- **版本/状态**：v1 2022-05-25（页面显示 v1 submitted 25 May 2022；后续版本 2022-10-22 更新）。**EMNLP 2022 Camera Ready（页面 Comments 明确标注，已确认）**。
- **方法一句话**：用 soft Q-learning 训练一个小型 policy 模型在离散 token 空间生成 prompt，奖励来自冻结任务 LLM 的下游表现。
- **(a)**：单组件——prompt（离散 token 序列）。
- **(b)**：**是——policy 模型被 RL 梯度训练**。这是该领域罕见的"被训练的优化者"。
- **(c)**：无。
- **距离**：**部分重叠（对 H2）**。RLPrompt 证明了"训练一个生成 harness 组件修改的 policy"可行，但其优化对象仅是 prompt token 串；H2 的 Proposer 面向多组件 harness 修改。审稿人可能拿它质疑 H2 新颖性，需明确"单组件 prompt vs 多组件 harness 修改空间"的差异。

## 7. DSPy

- **引用**：Omar Khattab, Arnav Singhvi, Paridhi Maheshwari, Zhiyuan Zhang, Keshav Santhanam, Sri Vardhamanan, Saiful Haq, Ashutosh Sharma, Thomas T. Joshi, Hanna Moazam, Heather Miller, Matei Zaharia, Christopher Potts. "DSPy: Compiling Declarative Language Model Calls into Self-Improving Pipelines." arXiv:2310.03714.
- **链接**：https://arxiv.org/abs/2310.03714
- **版本/状态**：v1 2023-10-05（仅一版）。会议状态页面未标注（后续以框架形式持续演进，官网 dspy.ai；**未确认**正式会议发表）。
- **方法一句话**：把 LM pipeline 抽象为声明式模块组成的文本变换图，编译器通过收集 demonstrations、优化 few-shot 示例与指令来"编译"pipeline 以最大化指标。
- **(a)**：多组件——pipeline 中各模块的 prompt/demonstrations（结构固定，参数被优化）。
- **(b)**：混合——优化器循环由冻结 LLM 执行 bootstrap；不训练 Proposer（部分 teleprompter 变体可微调小 LM，即对组件权重有梯度，但训练对象是执行模块而非改进策略）。
- **(c)**：无（模块级参数有各自的优化痕迹，但无失败→组件因果归因）。
- **距离**：**部分重叠**。DSPy 的"声明式程序 + 编译优化"是我们 harness 表示法的最近先例；区别在于其编译目标是模块参数而非"生成修改的 policy"，且无 H1 式归因。

## 小结（领域1）

| 工作 | 优化对象 | 优化者被训练？ | 组件归因 | 距离 |
|---|---|---|---|---|
| APE | 单组件（指令） | 否 | 无 | 仅方法论借鉴 |
| OPRO | 单组件（指令） | 否 | 无 | 仅方法论借鉴 |
| ProTeGi | 单组件（指令） | 否（"文本梯度"是隐喻） | 无 | 仅方法论借鉴 |
| PromptBreeder | 单组件（task+mutation prompt） | 否 | 无 | 部分重叠（概念：自指改进） |
| EvoPrompt | 单组件（prompt） | 否 | 无 | 仅方法论借鉴 |
| RLPrompt | 单组件（prompt token） | **是（soft Q-learning）** | 无 | 部分重叠（H2 的单组件先例） |
| DSPy | 多组件（pipeline 模块参数） | 部分（可微调组件 LM，不训练改进者） | 无 | 部分重叠 |

**对本项目的含义**：APO 领域绝大多数工作 (a) 限单组件、(b) 冻结 LLM/进化、(c) 无归因。两个例外必须在论文中处理：**RLPrompt（被训练的优化者，但对象仅 prompt）** 与 **DSPy（多组件对象，但无训练的改进策略与归因）**。H2 的表述应强调"多组件 harness 修改空间 + 训练的 Proposer"的乘积空白；H1 在该领域完全空白。
