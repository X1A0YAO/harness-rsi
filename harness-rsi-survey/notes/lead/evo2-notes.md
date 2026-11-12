# Lead 复核笔记：Evo² (arXiv:2610.13025) —— 对 H2 最直接的竞争对手

## 基本信息（已核实 abs 页）
- 标题: Evo²: Evolving the Evolver through Weight-Harness Co-Evolution
- 作者: Chejian Xu, Shujian Zhang, Wenxuan Zhou, John Lambert, Beck Chen, Bo Li, Andrew Hard, Rajiv Mathews
- 版本: v1, 2026-10-09 提交（很新，截止日期前 1 个月）。发表状态: 仅 arXiv，未确认会议录用。
- 链接: https://arxiv.org/abs/2610.13025

## 方法核心（摘自 abstract 原文，逐句核实）
- **双角色 pipeline**: "a single policy serves as both a Proposer, which writes harness edits, and a Reflector, which diagnoses their effects and guides revision"
- **训练 Proposer/Reflector 本身**: "harness modifications and their execution outcomes guide the training of both the Proposer and the Reflector" —— **这正是我们 H2 的核心主张**
- **EvoTIDE 训练管线**: "recovers usable trajectories through edit extraction and prefix continuation, then combines SFT with interleaved GRPO across the two roles" —— SFT + GRPO 联合训练双角色
- 数字: Polyglot 82.1% vs 最强 baseline 62.6%；SWE-bench Verified 48.3% vs 41.0%（三个 coding benchmarks）
- 迁移: evolved harness 无需再进化即可迁移到不同任务，cross-benchmark 评估第一
- 闭源扩展: GPT-5-mini agent 24.4%→48.3%（闭源模型上做 harness 改进，但那条路线不训练权重——"extend to self-evolution with proprietary models"）

## 对 H2 新颖性的冲击（最关键的一条）
- H2 主张"区别于固定 LLM 反复生成 Patch 的传统方式，训练一个专门的 Harness Improvement Policy"——**Evo² 已经做了**（Proposer+Reflector 都被 SFT+GRPO 训练）。
- 我们 H2 若要存活，必须与 Evo² 划清界限。可能的差异化空间（初步判断，待读全文验证 Evo² 的 reward 与归因细节）：
  1. **H1 联动**: Evo² 的 GRPO reward 大概率是整体任务成功信号（bundle-level），没有组件级反事实归因 credit；"Reflector diagnoses their effects" 是 LLM 自由文本诊断而非实验归因。若属实，"credit-informed advantage" 仍是空白。
  2. **Proposer 泛化评测协议**: Evo² 展示的是 evolved harness 的迁移；是否评测了 Proposer 在未见任务域上的 zero-shot 改进能力（learning-to-improve 曲线、样本效率 vs 冻结 proposer）？待全文核实。
  3. **黑盒/闭源路线**: Evo² 自己承认 proprietary 模型走的是无权重更新路线。冻结 API proposer + 黑盒优化仍是实用空白，但学术新颖性弱。
- 审稿人必然拿 Evo² 反驳 H2；**论文 positioning 必须以 Evo² 为 primary baseline 或明确引用其训练机制并给出对比实验**。

## 与 H1 的关系
- abstract 未提组件级 credit assignment / 反事实干预 / Shapley；"diagnoses their effects" 语义模糊。待全文（HTML）核实 §方法节。

## 未确认项（需读全文/代码）
- Proposer/Reflector 的具体基座模型（开源哪个尺寸）；GRPO 的 reward 定义（任务成功率？还有别的？）；edit 粒度（patch 级/组件级）；是否有代码仓库（abs 页无链接）；三个 coding benchmarks 具体是哪三个（提到 Polyglot、SWE-bench Verified，第三个未确认）。
