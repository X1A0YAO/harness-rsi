# Lead 复核笔记：SBCO (arXiv:2608.10157) —— H1+H2 双重叠最近邻（必须正面比较）

## 基本信息（已核实 abs 页）
- 标题: SBCO: Self-Supervised, Verifier-Grounded Harness Optimization For Planning Agents
- 作者: Vivek Kulkarni, Sudipta Paul, Aounon Kumar, Nicholas Tzou, Srinivas Chappidi
- 版本: v1, 2026-08-10 提交。发表状态: 仅 arXiv，未确认。
- 链接: https://arxiv.org/abs/2608.10157

## 方法核心（摘自 abstract 原文）
- 出发点: DGM/Huxley Gödel Machine 这类自指（self-referential）自改进要求"做任务的能力 ≈ 改自身的能力"（coding 任务成立）；planning 任务不满足，自指不可用，替代方案（去自指化或显式 meta-agent 自改）计算昂贵（population/self-modification search）
- **SBCO = Self-supervised Block Coordinate Optimizer**: 给定 agentic harness，**学习一个分解的 verifier bank 和 harness policy，通过近似块坐标上升（approximate block coordinate ascent）交替优化**，用自身 graded feedback，固定 meta-agent，无人工标签
- 结果: 两个域上匹配或超过定制 self-modifying baseline，计算预算少 4-5.5×

## 与 H1 的对照（关键差异分析）
- SBCO 的 "block coordinate" 是**交替优化两块（verifier bank ↔ harness policy）**，即 2-block 块坐标上升，不是组件级（n 个 harness 组件）归因；其"分解 verifier bank"分解的是 verifier 而非 harness 本身
- H1 的差异空间: (a) 块数与结构——我们按 harness 组件（prompt/tools/memory/context/planning/recovery/verification）n 块；(b) 归因统计——配对反事实 + 交互项（Shapley/ factorial 设计）+ 置信序列决策，而非坐标上升的贪心交替；(c) 目标——SBCO 优化 harness 的输出质量，H1 估计每个组件修改的因果贡献并转化为 proposer advantage
- 但审稿人会说："块坐标上升就是你的组件级优化的特例"。**必须引用并实验/形式化对比**。注意 SBCO 的 harness policy 是否被梯度训练（"learns ... a harness policy"）需读全文确认——若是，它同时落在 H2 空间（待核实：policy 是参数化 policy 还是参数化 verifier + 规则 harness）

## 与 H2 的对照
- "fixed meta-agent" —— SBCO 明确不训练 meta-agent（与我们"黑盒方案"同一立场）；被学习的是 verifier bank 与 harness policy（在固定 meta-agent 下）。若其 harness policy 是可训练的（如小型 policy 模型/参数化），则与 H2 的"训练 improvement policy"部分重叠——**读全文时优先确认这一点**

## 未确认项
- harness 的具体参数化（policy 是什么形式）；两个域是什么；DGM/Huxley baseline 细节；是否有代码。需读 HTML 全文（TODO: 高优先级）。
