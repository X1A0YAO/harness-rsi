# Lead 精读笔记：SBCO 全文 (arXiv:2608.10157v1) —— H1 最近竞品的完整解剖

> 来源：https://arxiv.org/html/2608.10157v1 （§1-§5.1 已核实；§5.2 后被截断，标注）

## 模型与角色（§4 Evaluation Protocol，原文核实）
- Task agent (Executor): **GPT-5.4-mini**（冻结）；Critic/Strategist（即 meta-agent）: **GPT-5.4-medium**（冻结）
- **"fixed meta-agent"：无任何模型被训练**。所有"优化"都是文本空间（textual gradients, TextGrad 系 Yuksekgonul et al. 2024）的 propose→grade→critique→revise 闭环

## Harness 结构化分解（§3.1，关键）
- Harness = (P, T, W)：prompt P、冻结工具集 T、工作流 W；**W 再分解为 V（学习的 verifier 集合）+ Π（执行 policy 代码）**
- SBCO 优化对象：P、V、Π 三块（T 冻结）
- **块坐标上升的具体含义**：交替 (a) 固定 P,Π 优化 V（每个 constraint 一个 verifier，先优化 signature block 再 implementation block）(b) 固定 V 优化 P 和 Π。外层按 sequenced order 遍历所有块
- **注意：块 = 3-4 个粗粒度功能块（prompt/verifiers/policy），不是我们意义上的 n 个 harness 组件（memory、context 管理、error recovery 等都不在分解里——planning 域 harness 本身简单）**

## Verifier 学习机制（§3.2）
- 每个 constraint c 学一个 verifier（程序），质量用 baseline run 的小集合构造正负例 → precision/recall/F1 评估
- **Acceptance gating**：reliability floor τP=0.80, τR=0.55，不达标不入 bank
- 5.1 结果：86% 的增益来自 F1≥0.80 的 verifier（improvement tracks verifier reliability）

## 优化细节（§3.3-3.4, Alg 1-2）
- BlockOptimize：tactical refinement（TextGrad 循环，预算 T=5）+ strategic pivot（最多 2 次；critic 看全部历史策略后提全新策略或宣布 InfoCeiling）+ keep-best ratchet
- **下游可 escalate 重开上游 verifier**（surrogate reward 与任务 reward 不匹配时）
- 评测协议：**在训练+验证全集合上报告最终性能**（作者辩解：改进是通用构件而非记忆答案；与 DGM/HGM 协议一致）；报告 train-val gap 很小（Travel 84.3/83.9, Shopping 93.7/94.8）

## 实验（§4-5.1）
- Benchmark: DeepPlanning（Travel Planning + Shopping，长程约束规划）
- Baselines: HGM（Huxley-Gödel Machine）、HGM-C（定制版）、no-op。**刻意排除 DGM-H（metacognitive 版）**，理由：原工作自己报告 metacognition 对任务性能无统计显著增益（p>0.05），只有跨域迁移收益
- 结果：Travel 84 vs HGM-C 83（持平）；Shopping 超出（+3 match, +9 case acc）；预算 4-5.5× 更少（HGM-C 用 4000 plans，naive HGM 8000 plans 无效）
- Policy 迁移：学到的 artifacts 可直接换不同 LLM backbone（"Generalization to weaker models"）

## 对 H1 的新颖性判定（基于全文证据）

### SBCO 已占位
1. "harness 不是 monolith，要结构化分解优化"的立场（明确反对 Meta-Harness/AutoHarness 的 monolithic 处理）
2. 块坐标式交替优化 + reliability gating + keep-best
3. 用可学习的 verifier（程序）作为 grounding signal
4. 训练无关（fixed meta-agent）路线的高效性论证（4-5.5× 预算优势）

### SBCO 未做（H1 剩余空间，全文证据）
1. **无反事实/因果归因**：块的"贡献"从未被估计——坐标上升只做贪心改进，不回答"这个块对最终性能贡献了多少"；没有配对实验、置信区间、显著性
2. **块粒度极粗且固定**（3 块），无组件间交互分析；escalate 机制是启发式而非交互估计
3. **泛化评测弱**：train+val 合并报告（虽然给了 gap），无真正的 held-out benchmark 协议（对比 Beyond Prompts 的 RelLift95、RRSI 的 8-benchmark OOD）
4. 域受限：planning with explicit constraints（verifier 可写程序检查约束的域）；无 coding/terminal 域
5. 无 credit→advantage 转化（无 RL）

### 结论（写入 NOVELTY_ANALYSIS）
- SBCO 占了"结构化 harness 优化"的名字和框架；H1 若只做"把 harness 拆块分别优化"= 重复造轮子
- **H1 的存活定义 = 实验性因果归因**：(a) 逐组件反事实干预（不只是贪心坐标上升）(b) 贡献的统计估计（区间/显著性，控制随机性与任务难度）(c) 组件交互项（SBCO/ModularRSI 都没有）(d) credit 可传递给学习型 proposer（SBCO 是纯黑盒）
- 防御性引用话术：SBCO 的 reliability gating（F1 floor）本质是对"verifier 组件质量"的因果代理检查——H1 把这个思想推广到全部组件并加统计推断

## 未确认项
- §5.2（qualitative/error analysis）、§6 limitations 被截断；Table 1 完整数字部分可见（Travel Composite 84 vs 83；Shopping +3/+9）；具体延迟数字未全录。代码仓库：未见链接（未确认）。
