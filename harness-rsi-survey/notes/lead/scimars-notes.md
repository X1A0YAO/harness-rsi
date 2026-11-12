# Lead 调研笔记：SciMARS (arXiv:2611.12552) — 与我们项目的关系分析

> 调研日期：2026-11-12。一手来源：arXiv abs 页 + HTML 全文（§1–§4.2 已逐节核实；§4.3 之后被截断，标注）。项目页：github.com/WeiminWu2000/SciMARS（未读代码）。

## 基本信息（已核实）
- 标题：SciMARS: Multi-Agent Recursive Self-Improvement for Closed-Loop Scientific Discovery
- 作者：Weimin Wu, Han Liu（Northwestern University, Center for Foundation Models and Generative AI / Statistics）
- 版本：v1，2026-11-09 提交（文献截止 2026-11-11 前 2 天，非常新）。发表状态：仅 arXiv，未确认会议。
- 域：多智能体科学发现（closed-loop scientific discovery），非 coding/terminal。

## 方法核心（全文逐节核实）

### Harness 表示（§3.2）
- H_t = (P_t, C_t)：P_t = 各角色（analyzer/planner/coder/verifier/router/debugger/finalizer 共 7 个逻辑角色）的 procedure 集合；C_t = 协调组件（routing flags + 8 个接口的 handoff contracts）。
- SciMARS+Memory 扩展为 H_t = (P_t, C_t, M_t)，M_t = 每角色的 (记录职责 w, 检索规则 q, 订阅 s)——**memory policy 是显式可编辑组件**。
- 共享 memory 是**证据图**（6 namespace：context/work/decisions/status/procedures/log；类型化边：support/contradiction/derivation/dependency；provenance 强制）——借自 Mycelium 的 active context graph。

### 适应循环（§3.4–3.7，与我们的对照重点）
1. 执行当前 harness 得参考证据 o_t^0；
2. **每个组件一个独立编辑器**（role editor / coordination editor / memory editor），从同一参考证据出发、互不可见对方提案、各自只能改自己 scope（validator 强制 schema/所有权/字段/版本/证据引用）；
3. **逐候选 probe**（隔离工作区/环境快照、匹配的公开输入与限额）；
4. **Composer** 组合后继（协调/记忆只能从"已被 probe 过的选项"里选，不能发明第三个）；
5. **执行复用**（同轮完整 harness 匹配 + 程序完整性检查 → 复用 probe 结果，receipt 防止 reflection 把复用当新证据）；
6. **Selector** 当轮选择（reference/各候选/successor 最多 4-5 选项，公开信号，官方 evaluator 只在最终提交后调用）；
7. **Reflector** 产出结构化 lesson（cue/procedure/引用事件/局限）。
- 每轮成本：SciMARS 3-4 次 team 执行，+Memory 4-5 次（不含编辑器/reflection 调用）。

### 关键设计声明（对我们最重要的）
- **task-local**："Accepted edits govern later rounds of the same task; they do not become a shared learned harness for later evaluation tasks"——**修改不跨任务累积**，每个评测任务重置适应状态。
- **递归只作用于执行 harness**："This is recursion over the execution harness; the meta-level optimizer does not rewrite itself"（§1）——optimizer 的 prompt/validator/selection/工具**在可编辑面之外**（§3.2 明示）。
- **审稿人级诚实**："stochastic executions do not establish a causal effect from one trial"（§3.4 关于 probe 的警示）、"A fallback is not evidence that its candidate is best"（§3.6）。

### 实验（§4 已核实部分）
- 模型：GLM-5.3 变体 + GPT-6-Astra discovery cohort（执行团队与编辑器可同模型）。
- 结果：ASB（18 attempts）GPT-6-Astra 8/18→12/18（base→SciMARS+Memory）；GLM-5.3 1/18→2/18。ScienceAgentBench 38 题：11/38→14/38。AppWorld 20 题：5/20→11/20。
- Baselines：base team / +固定 memory / +MASS 集成式 workflow 搜索（Lee et al. 2026, MASS=RHI 组件）。
- **引用线索**：bib13 "Harness2 (Xu et al., 2026) uses a task-level propose–probe–compose loop and a cross-task experience mechanism"——SciMARS 自称建立在 Harness2 的 propose-probe-compose 原则上。**Harness2 是又一篇需核实的相关工作（编号未在已读部分给出，未确认）**；bib11 MASS (Lee et al. 2026) = workflow 搜索+微调。

## 与我们 H1'/H2 的对照判定

### 相似点（必须防御的部分）
1. **组件分解编辑**：role/coordination/memory 三编辑器 scope 隔离、validator 强制——与 ModularRSI 的模块化同族，且加了"每组件独立提案+逐候选 probe"；
2. **probe = 小规模反事实执行**：每候选在隔离环境跑一次对照——形式上接近 C³A 的配对反事实（同任务、匹配输入），**这是与我们 H1 表面最像的部分**；
3. **执行复用 + receipt**：与 RRSI 的 worktree 评估同目的（防重复评估污染反思）；
4. 其 "stochastic executions do not establish a causal effect from one trial" 是对自身 probe 局限的清醒声明。

### 实质差异（H1'/H2 仍然成立）
1. **无统计归因**：probe 是**每候选单次执行的启发式比较**（selector 读证据挑最好），没有配对差分估计量、没有置信区间/置信序列、没有 ε 等价边界、没有序贯停止——论文自己承认单次随机执行不构成因果效应，但也没有去做多次重复的统计推断。**C³A 的"统计机器"（EB-CS/覆盖保证/MDE）完全缺席。**
2. **无跨修改 credit 分解**：composer 组合后继时靠"只能选已 probe 过的选项"的规则规避交互问题，而非估计交互（我们 S²IC 的空间）。
3. **无 credit→训练信号**：optimizer 明确不可自改、无任何模型训练（H2 空间不涉及）；lesson 是给编辑器的上下文提示，非梯度信号。
4. **task-local 且不累积**：与我们的"跨任务学习改进策略"设定正交——它每个任务从零适应，我们研究的是改进能力的累积与迁移（E4）。
5. **无泛化协议**：修改不跨任务，因此没有 evolve/held-out/OOD 分离的问题（也没有这个收益）。

### 定位（一句话）
SciMARS = 多智能体科学发现域的 **task-local 模块化 harness 适应**（propose-probe-compose 家族，冻结 optimizer，无统计归因，无训练，无跨任务累积）。距我们的 H1'（统计因果归因 + credit 外传）与 H2（训练 proposer + 学习能力评测）各有实质距离：**它强化了"组件分解+probe"是社区正在收敛的工程共识（ModularRSI/SBCO/HarnessX/SciMARS 四处独立出现），但统计推断与训练信号两块仍然没人做**——与我们 2026-11-11 的空白判定一致，不改变结论。

### 行动项
1. RELATED_WORK_MATRIX 第二梯队加一行（多智能体域代表 + probe-无统计 的对照）；
2. LITERATURE_REVIEW 核心工作节加条目（标注 §4.3 后未读）；
3. 追查两条引用线索（未确认，仅记录）：Harness2 (Xu et al. 2026, bib13) 与 MASS (Lee et al. 2026, bib11) 的准确编号——若 Harness2 有 cross-task experience mechanism 则与我们 E4 相关性更高，需要单独核实；
4. 不需要修改 NOVELTY_ANALYSIS 的空白判定（四要素乘积仍未被占）。

### 未确认项
- §4.3 主结果表、§5 limitations、附录 A 案例与 B prompts 未读（HTML 截断）；
- SciMARS 代码仓库内容未读；
- Harness2/MASS 的 arXiv 编号未从 bib 拿到（截断处）。
