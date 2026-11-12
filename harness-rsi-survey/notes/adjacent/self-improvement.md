# 领域3：LLM Agent Self-Improvement / Self-Referential + 领域4：Self-Referential 理论源头

> 调研员：adjacent-fields-surveyor ｜ 日期：2026-11-11 ｜ 文献截止 2026-11-11

## 领域3：Self-Improvement / 经验累积

### 1. Reflexion

- **引用**：Noah Shinn, Federico Cassano, Edward Berman, Ashwin Gopinath, Karthik Narasimhan, Shunyu Yao. "Reflexion: Language Agents with Verbal Reinforcement Learning." arXiv:2303.11366.
- **链接**：https://arxiv.org/abs/2303.11366
- **版本/状态**：v1 2023-03-20，v4 2023-10-10（最新版）。会议状态页面未标注（据社区信息 NeurIPS 2023，**未确认**）。
- **方法一句话**：agent 对任务失败信号进行言语反思，将反思文本存入 episodic memory 以改进后续尝试——"不动权重的言语强化学习"。
- **(a)**：单组件（episodic memory 内容本身；harness 结构不动）。
- **(b)**：冻结 LLM 循环。
- **(c)**：无（反思针对整条轨迹，不归因到组件）。
- **距离**：**部分重叠**。它是"失败分析"思想的源头之一（H1 的失败分析模块可引），但无组件粒度、无反事实、优化者冻结。

### 2. Voyager

- **引用**：Guanzhi Wang, Yuqi Xie, Yunfan Jiang, Ajay Mandlekar, Chaowei Xiao, Yuke Zhu, Linxi Fan, Anima Anandkumar. "Voyager: An Open-Ended Embodied Agent with Large Language Models." arXiv:2305.16291.
- **链接**：https://arxiv.org/abs/2305.16291
- **版本/状态**：v1 2023-05-25，v2 2023-10-19（最新版）。会议状态页面未标注（据社区信息 TMLR 2024，**未确认**）。
- **方法一句话**：Minecraft 终身学习 agent：自动课程 + 可执行代码技能库 + 迭代 prompt 机制（融合环境反馈、执行错误、自验证）改进程序。
- **(a)**：单组件（skill library 的代码技能积累；harness 其余部分固定）。
- **(b)**：冻结 LLM（黑盒 GPT-4 查询）。
- **(c)**：无。
- **距离**：**仅方法论借鉴**（技能库=经验累积的代码形态；执行错误驱动的程序修正思想可借鉴）。

### 3. ExpeL

- **引用**：Andrew Zhao, Daniel Huang, Quentin Xu, Matthieu Lin, Yong-Jin Liu, Gao Huang. "ExpeL: LLM Agents Are Experiential Learners." arXiv:2308.10144.
- **链接**：https://arxiv.org/abs/2308.10144
- **版本/状态**：v1 2023-08-20，v3 2024-12-20（最新版）。**AAAI-24（页面 Comments 明确标注，已确认）**。
- **方法一句话**：agent 自主收集经验并从成功/失败对比中用自然语言提炼 insights，推理时检索 insights 与经验做决策。
- **(a)**：单组件（memory 中的经验知识）。
- **(b)**：冻结 LLM 循环。
- **(c)**：弱——ExpeL 有"成功 vs 失败轨迹对比"（一种朴素失败分析），但归因到的是"决策步骤"而非 harness 组件，且无因果估计。
- **距离**：**部分重叠（H1 概念近亲）**：其成功/失败对比提炼 insight 是 H1 失败分析的直接前身；论文中应引用并说明我们归因对象是 harness 组件而非轨迹步骤。

### 4. Self-Refine

- **引用**：Aman Madaan, Niket Tandon, Prakhar Gupta, et al. "Self-Refine: Iterative Refinement with Self-Feedback." arXiv:2303.17651.
- **链接**：https://arxiv.org/abs/2303.17651
- **版本/状态**：v1 2023-03-30，v2 2023-05-25（最新版）。会议状态页面未标注（据社区信息 NeurIPS 2023，**未确认**）。
- **方法一句话**：同一 LLM 生成→自反馈→自我精炼输出，迭代改进，无需额外训练。
- **(a)**：单组件（输出内容，非 harness）。
- **(b)**：冻结 LLM。
- **(c)**：无。
- **距离**：**仅方法论借鉴**。

### 5. SICA (A Self-Improving Coding Agent) ⭐

- **引用**：Maxime Robeyns, Martin Szummer, Laurence Aitchison. "A Self-Improving Coding Agent." arXiv:2504.15228.
- **链接**：https://arxiv.org/abs/2504.15228
- **版本/状态**：v1 2025-04-21，更新版 2025-05-16。Comments 标注 "Submitted as a preprint to NeurIPS 2025"（投稿状态，**接收未确认**）。
- **方法一句话**：配基础编码工具的 agent 系统可以自主编辑自身代码（agent system = 编排 LLM 调用并提供工具的代码），从而在 benchmark 上自我提升。
- **(a)**：**多组件——优化对象就是整个 agent harness 代码本身**（与我们设定几乎同一对象！）。
- **(b)**：冻结 LLM 循环（agent 用自身 LLM 改自身代码，无梯度训练）。
- **(c)**：无（按 benchmark 表现整体选择修改）。
- **距离**：**部分重叠（偏近，接近直接竞争）**。对象重合度高（harness 代码），但优化者是冻结 LLM 自改（恰为 H2 对照组）、无组件归因（H1 空白）。**必须在论文中被正面处理。**

### 6. Darwin Gödel Machine (DGM) ⭐⭐

- **引用**：Jenny Zhang, Shengran Hu, Cong Lu, Robert Lange, Jeff Clune. "Darwin Godel Machine: Open-Ended Evolution of Self-Improving Agents." arXiv:2505.22954.
- **链接**：https://arxiv.org/abs/2505.22954
- **版本/状态**：v1 2025-05-28，更新 2026-03-12。会议状态页面未标注（**未确认**；社区所知为 ICML 2025 workshop/正式接收情况待核）。
- **方法一句话**：DGM 迭代修改自身代码（含工具与 prompt），修改时以自身轨迹的失败反馈为条件，用进化式的 agent 谱系（archive + 选择）保留有效修改，实现开放式自我改进。
- **(a)**：**多组件——自身全部代码（prompt、工具、流程）**。
- **(b)**：进化搜索 + 冻结 LLM（无梯度训练 proposer）。
- **(c)**：弱/无——DGM 显式使用"失败反馈"指导修改（与 H1 的失败分析最接近的已发表机制），但其归因是让 LLM 直接读失败轨迹自行决定改什么，无系统的组件级反事实干预与因果贡献估计。
- **距离**：**直接竞争级（最近邻）**。这是与我们研究问题最接近的已发表工作：对象=多组件 harness、机制=失败反馈驱动修改。我们的差异化必须精确：(1) H1 把失败反馈升级为组件级因果归因（见下条 He 2026 的实证批评——DGM 的失败反馈甚至可能不具方向性）；(2) H2 用梯度训练的 Proposer 替代进化+冻结 LLM。

### 7. He 2026 "Does Failure Feedback Direct Agent Self-Modification?" ⭐⭐

- **引用**：Rong He. "Does Failure Feedback Direct Agent Self-Modification?" arXiv:2610.14662.
- **链接**：https://arxiv.org/abs/2610.14662
- **版本/状态**：2026-10-10 提交（截至 2026-11-11 最新）。发表状态**未确认**（preprint，28 页）。
- **方法一句话**：在 DGM 公开日志的 145 个合格修改上测量"定向性"：比较修复随机指定目标失败 vs 修复父代其他失败的效果，**未检测到目标特异性优势**。
- **(a)(b)**：N/A（分析性工作，不提出优化系统）。
- **(c)**：**直接指向 credit assignment**——实证质疑"失败反馈→定向修改"链条的有效性。
- **距离**：**直接相关（H1 的实证动机）**。该文为我们的 H1 提供了最强的"为什么需要显式组件归因"论据：DGM 式隐式失败反馈不产生定向修复。**引用价值极高（审稿人也可能引它质疑一切失败驱动方法，我们需在方法上区别于 DGM 的隐式机制）。**

### 8. 其他相关（简记，均经 arXiv 检索确认存在）

- **Huxley-Gödel Machine**：Wenyi Wang, Piotr Piękos, Li Nanbo, et al. arXiv:2510.21614（2025-10，Schmidhuber 组）。用 benchmark 聚合近似"最优自改进机器"的 CMP 指标来指导自改进 agent 开发。距离：部分重叠（对象=harness/agent 代码；进化+冻结 LLM）。
- **Mendel Gödel Machine**：Changzhi Liu et al. arXiv:2608.07645（2026-08）。比较式进化的递归自改进编码 agent，指出现有方法"从单一失败轨迹推导自修改"的缺陷。距离：部分重叠。
- **Live-SWE-agent**：Chunqiu Steven Xia et al. arXiv:2511.13646（2025-11）。探索 SE agent 在线自进化。距离：部分重叠。
- **Hyperagents**：Jenny Zhang et al. arXiv:2603.19461（2026-03，v1；更新 2026-11）。批评 DGM 类方法依赖固定手工 meta 机制。距离：部分重叠。
- **SBCO**: Vivek Kulkarni et al. "SBCO: Self-Supervised, Verifier-Grounded Harness Optimization For Planning Agents." arXiv:2608.10157（2026-08）。**标题含 "Harness Optimization"**——需单独深挖，见 adjacent-misc.md。

## 领域4：Self-Referential Learning 理论源头（简述）

### Schmidhuber: Gödel Machine

- **引用**：Jürgen Schmidhuber. "A Class of Learning Algorithms that Require Time Proportional to the Increase in Complexity of Their Targets"（1997，self-referential weight mutation 系列 precursor）与 "Gödel Machines: Fully Self-Referential Optimal Universal Self-Improvers, Principled Way to Obtain Provably Optimal Self-Improvements"（arXiv:0309048 / cs.LO/0309048）。
- **链接**：https://arxiv.org/abs/cs/0309048（旧分类号；新系统为 arXiv:0309048）
- **版本/状态**：2003-10 提出，后续有期刊版本（Machine Learning 2006 "Gödel Machines: Self-Referential Universal Problem Solvers Making Provably Optimal Self-Improvements"）。**建议引用 Machine Learning 2006 版（更易检索）；arXiv 版本存在性已于本调研中按编号记录，页面详情未逐一打开核对——标注：未逐页核实**。
- **方法一句话**：一个自指系统包含对自身全部代码（含证明搜索器与目标函数）的形式化描述，仅当能**证明**某修改不降低期望效用时才执行该修改（provably optimal self-improvement）。
- **与本项目关系**：**仅方法论/概念借鉴**。Gödel Machine 是"harness 修改需证明安全/有效"的理论极端；DGM 论文开篇即以它为对照（证明式不可行→进化式）。我们的 H1（因果贡献估计）可定位为 Gödel Machine 证明要求在经验层的可计算替身：用统计因果推断代替形式化证明。Schmidhuber 的 self-referential weight mutation（1997）则是不动架构的自指权重修改先例。

## 小结（领域3+4）

| 工作 | 优化对象 | 优化者被训练？ | 组件归因 | 距离 |
|---|---|---|---|---|
| Reflexion | memory（反思文本） | 否 | 无 | 部分重叠 |
| Voyager | skill library | 否 | 无 | 仅方法论借鉴 |
| ExpeL | memory（insights） | 否 | 弱（成功/失败对比，非组件级） | 部分重叠 |
| Self-Refine | 输出内容 | 否 | 无 | 仅方法论借鉴 |
| SICA | 全 harness 代码 | 否（自改） | 无 | 部分重叠（偏近） |
| DGM | 全 harness 代码 | 否（进化+冻结 LLM） | 弱（失败反馈，无因果估计） | **直接竞争级** |
| He 2026 | （分析性） | N/A | 直接研究归因有效性 | 直接相关（H1 动机） |
| Huxley-GM / Mendel-GM / Hyperagents / Live-SWE-agent | harness 代码 | 否 | 弱/无 | 部分重叠 |
| Gödel Machine | 全部代码（理论） | N/A | 证明式（理论） | 仅方法论借鉴 |

**对本项目的含义**：这个领域是竞争最密集区。DGM/SICA/Mendel-GM 等已占据"多组件 harness 自我修改"的对象空间，且全部采用冻结 LLM/进化式优化者、隐式或无归因。我们的两个可防守差异点：(1) **H1 的显式组件级因果归因**——He 2026 恰好实证暴露了 DGM 隐式失败反馈不具定向性，是绝佳切入点；(2) **H2 的梯度训练 Proposer**——该领域无一工作训练 proposer 模型。
