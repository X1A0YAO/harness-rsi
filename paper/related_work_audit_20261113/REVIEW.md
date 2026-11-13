# 定向一手文献复核：贡献边界更新

日期：2026-11-13（Asia/Shanghai）。本次只检索、阅读与CPU标量验证，没有加载模型、训练或调用付费API。GPU路径诊断仍待批准。

## 检索范围与证据等级

先查本地旧笔记，再按两组检索式检索arXiv/ACL Anthology：`harness improvement component credit assignment trained proposer counterfactual budget`；`harness self improvement learning evolver counterfactual attribution evaluation budget 2026`。定向核对十篇相关主来源，其中对关键竞争关系查阅方法/实验正文。此范围不是系统综述，也不能证明某种组合在全部文献中不存在。每项原始URL、读取章节和复核边界记录在SOURCES.json。

不复制论文全文，不将摘要未提及某功能视为“论文一定没做”。下列“研究要求”是本项目的判断，不是各论文作者的结论。

## 对贡献主张影响最大的重叠

| 来源 | 已确认的相关机制 | 本项目的后果 |
| --- | --- | --- |
| [Evo²](https://arxiv.org/html/2610.13025v1)，§3.3、§4.6/Table5 | 对Proposer/Reflector做SFT与GRPO；§4.6固定搜索过程、Executor、父代条件比较训练前后evolver | 不能宣称首次训练Harness Proposer，也不能宣称首次用固定搜索控制区分训练收益。仍需检验我们的信用信号和总成本，但不是已证实的空白 |
| [HarnessEvo](https://arxiv.org/html/2609.02889)，§4.3、§6–7 | 四槽位、等搜索预算与LOI/LOO，分析预算分割和针对性分配 | 不能把“组件贡献不同、均分预算有害、归因后集中预算”当作新贡献 |
| [HarnessLens](https://arxiv.org/html/2608.27311)，§4.3、§6、Appendix C | 行为相关任务选择、配对验证、归因证据接受门槛及回归检查；显式区分批次内重评分与未运行的反事实系统 | 仅提出“归因指导验证、避免均值掩盖回归”不够；需与这种选择/验证基线比较，并统一成本口径 |
| [SkillSV](https://arxiv.org/html/2608.04562v1)，§3.2–3.3 | 固定技能的结构合法coalition、配对删除/填充、rollout预算估值 | 组件删除和预算估值已有先例；合法性、长度效应、任务配对都应是基本控制 |
| [SBCO](https://arxiv.org/abs/2608.10157)，摘要/方法概述 | verifier-grounded块坐标改进、固定meta-agent | 模块化搜索不是新概念；应说明信用估计与块搜索的具体差别 |
| [ModularRSI](https://arxiv.org/abs/2609.14857)，摘要/§3–4 | 分模块演化、集成，benchmark-disjoint任务与迁移评估 | 结构分解和benchmark-disjoint评估不是新贡献；本项目目前还没有对应真实任务证据 |
| [Beyond Prompts](https://arxiv.org/html/2609.05736v2)，§3–4 | 固定模型的预算约束选择，held-out、最差条件、重复性及可靠增益 | 不能只报挑选后的均值或单个最优Harness；要报告选择成本和回归 |
| [Harness Updating Is Not Harness Benefit](https://aclanthology.org/2026.emnlp-main.2326/)，摘要 | 区分产出有用更新与使用更新获益的能力 | Proposer学习必须与Executor受益分开；基模型能力档位不等同训练干预效果 |
| [HDA](https://arxiv.org/abs/2610.22466)，摘要 | 将演化收益拆分为过拟合、test-time scaling及剩余增益 | 不能把搜索集涨分自动解释为可迁移改进 |
| [MIPRO](https://aclanthology.org/2024.emnlp-main.525/)，摘要 | 多阶段LM程序的模块指令/示例优化及跨模块信用处理 | 信用问题并非Harness-RSI新近才出现，须覆盖更早的LM程序优化 |

旧CORE_SUMMARY关于Evo²“没有学习能力与搜索分离评测”的表述过强：这次§4.6明确给出相关控制。保留旧笔记作为历史材料，本审计与当前稿件采用已核实的更窄说法。也不沿用旧矩阵对全领域“乘积为0”的断言。

元数据异常：HarnessEvo页面同时展示编号2609.02889与提交日期2026-06-25，编号月份和页面日期不一致。本次记录其可见方法内容，不据此推断优先权；投稿前须再核对稳定元数据。未对其会议接收状态作推断。

## 容易混同的三个“归因”对象

1. **本项目toy删除信用**：固定一次采样bundle，移除其中组件，其他组件取值固定；在独立策略假设下作为score基线。
2. **HarnessEvo的LOI/LOO**：在受限槽位空间重新运行演化，然后比较冻结Harness的held-out表现，包含搜索与优化过程变化。它与第一项不同，但不是可忽略的竞品。
3. **SkillSV估值/行为证据门槛**：分别关注结构合法的内容边际价值、以及任务轨迹是否支持候选更新。这些不自动等同于无偏策略梯度。

“名称都叫反事实/LOO”不足以证明方法相同，也不足以证明新方法独特。比较前必须写出目标量、生成分布、保持不变的变量和反事实执行成本。

## 从文献复核导出的数学边界

真实Proposer若按自回归方式生成依赖编辑，删除早期编辑但保留依赖它的后续编辑，未必构成对早期score动作独立的baseline。本次 [精确CPU反例](../../credit_validity_boundary_v1/REPORT.md) 以9组有理数配置验证这一边界：相关情况下删除信用可能偏离总策略梯度，独立对照相等。

这是经典score-function基线条件的实例，不是新定理。本项目原四状态独立策略证明仍有效；不得扩写为任意真实patch分布上的无偏保证。结构合法删除、信用估计目标和policy-gradient baseline是三件需要分别审查的事。

## 仍值得检验的研究问题，不是“已确认创新”

在固定Executor、明确分布和编辑依赖下，组件信用的额外验证成本，何时被训练后Proposer在未见任务上的改进效率补偿？是否存在不值得归因、冻结搜索更优的区域？

未来审核方案至少要包含：

- 独立/依赖编辑生成规则与baseline有效性检查，合法删除和长度/执行成本控制；
- 所有训练、归因、候选筛选、验证与选择调用的总账，不能把信用探针当免费；
- Outcome训练、Full/Sparse或经证明有效的替代信用、冻结Proposer同预算搜索，以及模块化/行为验证搜索基线；
- 相同候选/同父代的局部提案质量比较，以及独立新父代Harness上的完整搜索表现，防止只测已选冠军；
- held-out任务与新初始Harness，收益、最差条件、回归率和完整种子结果；
- 不同层级证据分开：解析恒等式、数值测量、训练效率、选择后Harness增益和Proposer迁移。

本轮不启动以上真实Harness实验。现有toy、单seed以及中断长跑尚不足以填满这些证据要求，也不足以保证ACL新颖性或接收。
