# Lead 复核笔记：Co-Harness (arXiv:2607.22688)

## 基本信息（已核实 abs 页）
- 标题: Co-Harness: Co-Evolving Harnesses and Model Weights for LLM Agents
- 作者: Zhengyu Chen, Teng Xiao, Huaisheng Zhu, Yige Yuan, Luan Zhang, Jingang Wang
- 版本: v1, 2026-07-17 提交。发表状态: 仅 arXiv，未确认会议录用。
- 链接: https://arxiv.org/abs/2607.22688

## 方法与角色（摘自 abstract 原文）
- 定位: post-training 阶段 harness 与模型权重的联合优化；交替 harness optimization 与 model optimization
- HarnessCritic: LLM-based，**分析失败轨迹、识别 harness 级失败模式、提出经过验证的局部更新**（"analyzes failed trajectories, identifies harness-level failure modes, and proposes validated local updates"）
- 模型侧: 在改进后 harness 生成的高质量轨迹上 fine-tune，**把有效 scaffolding 蒸馏进模型参数**（"distilling effective scaffolding into model parameters"）
- 实验: 200+ 小时自主案例研究（automated AI research 场景）；展示从系统崩溃恢复、提升推理效率、无人工干预发现 ensemble 策略

## 与 H1/H2 对照（关键判断）
- 注意区分: Co-Harness 的 "Critic 提出局部更新" 是 **LLM 分析驱动的启发式归因**（读失败轨迹→定位 harness 失败模式→局部 patch），没有控制变量/反事实实验/统计推断的组件贡献估计——与 H1 的"实验因果归因"有实质区别，但**审稿人会问"你的归因比 LLM-Critic 説了算好在哪"，必须实验对比**
- 模型训练对象是 **Executor**（在好轨迹上 SFT），不是训练"生成 harness patch 的 Proposer"——与我们 H2（训练 improvement policy）方向不同。Co-Harness = harness→weights 蒸馏; H2 = 学习改进 harness 本身的能力
- 与我们约束的冲突: Co-Harness 明确更新 Executor 权重；我们的设定是 Executor 冻结。可在 Related Work 中作为"harness+weights 共同进化"路线代表

## 未确认项
- 具体模型、benchmark 数字、HarnessCritic prompt 细节、是否有代码仓库（abs 页未给代码链接）——未确认，需读 HTML 全文（TODO: core-papers-verifier 或 lead 补充 https://arxiv.org/html/2607.22688v1）。
