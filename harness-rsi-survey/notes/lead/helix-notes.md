# Lead 复核笔记：HELIX (arXiv:2608.13951)

## 基本信息（已核实 abs 页）
- 标题: HELIX: Model-Harness Co-evolution for Recursive Self-Improvement
- 作者: Tianyu Fan, Chao Huang (HKUDS, HKU; 代码库 github.com/HKUDS/HELIX)
- 版本: v1, 2026-08-14 提交。发表状态: 仅 arXiv，未确认会议录用。
- 链接: https://arxiv.org/abs/2608.13951

## 方法与角色（摘自 abstract，全文细节标注"待深读"）
- 定位: model-harness co-evolution substrate —— "build harnesses for a fixed model, update the model from verified sibling trajectories, and rebuild the harnesses as model capabilities change"
- Harness 表示: typed ports, reusable atoms, recipes, product shells, runtime policies 的分解；干预显式、可审计（source-traceable substrate），保留 trajectories/test outcomes/provenance
- **与我们 H1 高度相关的机制**: "Realizing this loop requires a controlled way to evolve harnesses while preserving intervention identity and effect" —— 干预的 identity/effect 保真。这是"组件级干预"思想的近亲，但其目的是**可审计的数据生成与归因记录**，不是组件贡献的统计估计，也没有把 credit 转化为 RL advantage（待全文核实）
- Executor: 固定模型上做 harness evolution（code repair 域）；"improves task coverage by 4.0% over Pi"——Pi 模型（需确认是 Pi 之类的开源模型还是指代名）
- 模型更新: 从 verified sibling trajectories 构造 **SFT/critic/filter/preference 记录**（200-slot sibling slice → 438 条记录）——即数据生成，**未声称完成训练**（待全文核实是否真的执行了 SFT/RL 训练；abstract 措辞是 "yields ... records"，倾向数据生成）
- 实验: 仅 **one evolution round** on code repair；65-candidate portfolio；SWE-bench evaluator 评估
- 术语对照: "sibling trajectories" = 同一任务在不同 harness candidate 下的轨迹——这本质上就是我们 H1 需要的"反事实对照数据"，但 HELIX 用它来找互补行为/造训练数据，不做组件级因果归因

## 与 H1/H2 对照
- H1: HELIX 有"干预可审计"意识（ports/atoms/recipes 分解 + provenance），但公开证据（abstract）显示无组件贡献估计、无反事实差异的统计推断。**待全文核实**。
- H2: HELIX 的模型更新是"从 harness evolution 产物蒸馏进模型权重"（distill scaffolding into weights 方向与 Co-Harness 相同），不是训练一个"改进 harness 的 proposer policy"。Proposer 角色未在 abstract 出现——待全文核实 harness 候选如何生成。

## 未确认项
- Pi 具体指哪个模型；训练是否实际执行；HELIX 代码仓库内容；全文各节细节。标注: 未确认（本条仅基于 abs 页与 abstract 原文）。
