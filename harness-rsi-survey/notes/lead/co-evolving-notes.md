# Lead 复核笔记：Co-Evolving Harnesses and Models (arXiv:2609.09134)

## 基本信息（已核实 abs 页）
- 标题: Co-Evolving Harnesses and Models: On-Policy Correction Helps Weaker Models Catch Up Where Imitation Fails
- 作者: Zhou Yu, Bin Bi, Shiva Kumar Pentyala, Shubham Mehrotra, Sougata Chaudhuri, Shilpa Bhagavath, Zeyuan Chen, Ran Xu, Phil Mui, James Zhu, Sitaram Asur
- 版本: v1, 2026-09-08 提交。发表状态: 仅 arXiv，未确认。
- 链接: https://arxiv.org/abs/2609.09134

## 方法核心（摘自 abstract 原文）
- 场景: 7 个 enterprise agent tasks；先用弱模型（Qwen3-Coder、Gemma 4）evolve harness，再结合轻量微调
- 关键发现: 在 evolved harness 下用专家完整轨迹做 imitation **全面回退**（7 任务全部 -4 到 -30 分）——"disrupts model-harness fit"；同一过程在 unevolved harness 下却有效
- 解释: 弱模型学到了专家的 planning strategy 但没有执行能力，且不再匹配"围绕其原生规划风格演化出的 harness"
- 解法: **on-policy expert-correction pipeline**——meta-level MLE agent 定位弱模型自己 rollout 中的失败 turn，只让专家重写该 turn（保留模型规划风格）
- 术语: "model-harness fit"（模型-装置适配性）概念对我们的组件交互分析有借鉴价值

## 与 H1/H2 对照
- H1: 这篇的核心证据（harness 与模型权重的交互会导致非单调结果）**支持我们"组件间存在交互、整体 reward 归因困难"的动机**，可引用为 motivation。其"localizes the failing turn"是轨迹级定位（temporal），不是 harness 组件级（structural）——不同维度的 localization。
- H2: 不训练 proposer；harness evolution 部分沿用自动进化（细节未在 abstract 展开）。训练对象是弱模型本身（expert correction 数据微调）。
- 路线定位: 与 Co-Harness、Evo² 同属 "harness+weights 共进化"家族；我们 = 冻结 Executor 的纯 harness 路线 + 训练改进能力本身。

## 未确认项
- harness evolution 的具体算法（用的哪个 prior 方法/是否自研）；7 个任务的明细；弱模型/专家模型的具体型号；代码仓库（abs 页无链接）。需读 HTML 全文补充（TODO）。
