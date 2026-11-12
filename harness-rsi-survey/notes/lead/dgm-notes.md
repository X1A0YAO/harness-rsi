# Lead 复核笔记：Darwin Gödel Machine (arXiv:2505.22954)

## 基本信息（已核实 abs 页）
- 标题: Darwin Godel Machine: Open-Ended Evolution of Self-Improving Agents
- 作者: Jenny Zhang, Shengran Hu, Cong Lu, Robert Lange, Jeff Clune（Sakana AI / UBC / Vector 系）
- 版本: v1 2025-05-29, v2 2025-09-26, v3 2026-03-12（当前 v3）
- 发表状态: arXiv（v3）；会议录用未在 abs 页标注——未确认
- 代码: https://github.com/jennyzzt/dgm
- 链接: https://arxiv.org/abs/2505.22954

## 方法核心（摘自 abstract 原文）
- DGM 迭代修改**自己的代码**（同时改进"修改自己代码库的能力"），每个修改用 coding benchmark 经验性验证
- Darwinian 开放式探索: 维护 agent 档案库（archive），从中采样一个 agent，用 foundation model 生成新的"有趣的"变体，形成不断增长的 agent 树
- 自动改进了 coding 能力（如更好的 code editing tools、长上下文管理、peer-review 机制）: SWE-bench 20.0%→50.0%，Polyglot 14.2%→30.7%
- 无自我权重更新——改进对象是 agent 代码/harness（"modifies its own code"）；foundation model 冻结用于生成变体

## 与 H1/H2 对照
- H1: DGM 的验证是整体 benchmark 评分（empirically validates each change）——单修改也用整体信号。adjacent-fields-surveyor 发现 He 2026 (arXiv:2610.14662) 实证表明 DGM 的失败反馈不具定向修复性（non-directed repair）——**这是 H1 动机的最佳反引证据**：开放式进化在无归因信号下改进缓慢/盲目
- H2: DGM 的"改进能力提升"来自档案库+开放探索（搜索侧），不是训练 proposer 权重；进化出的"改进能力"不可迁移到新任务域（archive 绑定域）
- 定位: Harness RSI 的"开放式进化"路线代表；计算开销大（population search），SBCO/RRSI 均以它为对照

## 备注
- DGM 自指性质（任务能力=自改能力）依赖 coding 域；SBCO abstract 明确指出这一点并作为其动机。
- He 2026 (2610.14662) 需要单独核实后加入文献综述（TODO）。
