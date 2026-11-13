# 从四状态机制走向语言任务：离线候选设计

**状态：方案准备，不是已实现/已运行的真实Harness实验。** 今夜原长实验失败后的
有效范围只有离线工作；本文件不授权加载模型或进入新阶段。后续已完成
[元数据审计及候选划分](ifeval_metadata_v1/REPORT.md)、手写CPU判分夹具及实际tokenizer
输入合同；模型执行尚未验证，没有任务收益数据。不能把准备工作写成学习结果。

## 1. 最小可检验的问题

先验证：在同一个固定本地Executor上，Proposer生成的两个独立组件文本修改，能否
改变真实语言指令遵循任务的结果？如果接口根本不能产生合法修改或效果完全饱和，
就不投入RL；如果冻结Proposer搜索已经足够，则不预设权重训练必要。

候选首站为IFEval的一个事前定义的可行子集。它提供可由程序检查的指令约束；
[论文](https://arxiv.org/abs/2311.07911)说明其覆盖25类指令。
[官方仓库](https://github.com/google-research/google-research/blob/master/instruction_following_eval/README.md)
允许对已生成的prompt/response文件单独评估。
[官方数据卡](https://huggingface.co/datasets/google/IFEval/blob/main/README.md)
列出541条、原始只有名为train的split，不能误称已有独立训练/测试划分。

这是语言任务上的两组件提示/自检Harness，不是代码代理、工具链或完整递归自改进。
还需要第二类任务和迁移实验才能支撑原来的论文目标。约束通过也不充分证明回答
事实正确、内容有用；不能把形式约束分数当作普遍任务能力。

## 2. 固定Executor与有实际作用的组件

候选Executor保持现有Qwen3-1.7B基座、修订、量化、tokenizer、解码设置固定。
Proposer的LoRA只用于生成修改，不能影响Executor。若后续为节省8GB显存共享同一
冻结基座，必须验证Executor路径禁用adapter且没有任何基础权重更新；这是未来
工程门槛，当前没有测试或宣称该共享实现已正确。

两个可修改槽位都是有长度上限的自然语言文本：

- `draft_instruction`：放在原任务外层的作答指导。
- `review_instruction`：指导Executor检查第一稿并输出最终回答。

每个Harness/task episode固定两次Executor生成：第一稿和自检改写。即使第一稿
看起来合规也不跳过第二次，避免方法通过条件重试次数得到未记账优势。官方判分
只用于最终回答的评价，不向最终query的自检步骤泄漏判分结果。原任务文本保持
原样，两个槽位都不能更改checker、任务、答案、解码或资源上限。

离线进展：新版[预算/task-ID合同](contract_v2/REPORT.md)已通过模拟边界检查；
真实判分依赖的[首次隔离引导失败](verifier_semantics_v1/REPORT.md)保留。后续
[只读定位](bootstrap_readonly_v1/REPORT.md)与明确计数的[第2次CPU准备](verifier_repair_v2/REPORT.md)
完成首次固定180strict/30直接检测，44控制通过。这里只验证了手写边界案例，
模型能力探针仍未执行，不能把它换算成真实任务或模型利用率。

三个必须区分的基线是：单次基础回答（另列能力/计算基线）、固定双次人工Harness、
以及在同样双次Executor预算下使用冻结Proposer进行搜索。单次与双次比较不能
单独证明组件归因或训练的价值。

## 3. 信用定义先保证合法与无偏条件

给定同一父Harness和支持任务上下文，两个修改使用**独立生成调用**；第二个槽位
不能读取第一个槽位采样出的新文本。组件内部可以自回归生成token，但组件之间
须在给定上下文下独立采样。记录独立随机流、完整组件序列log probability和
有效token mask；不能把两段串在同一生成序列后仍套用独立组件推导。

组件删除定义为“把对应槽位恢复到父Harness原文本”，保持两次Executor工作流合法。
对另一个独立生成的修改保留不变，得到baseline。反事实必须使用相同task、固定
Executor和配对解码随机设计。这样baseline不依赖本组件动作，才有score基线恒等式。
不能沿用任意相关patch的简单删除；依赖反例已见
[信用有效性边界](../credit_validity_boundary_v1/REPORT.md)。

动作合法性检查在模型评价前统一执行：结构仅含允许槽位、文本长度上限、编码可读、
无空缺引用。事前固定无效动作处理与成本；不对Full/Sparse单独重采样直到合法。
父槽位恢复、联合修改与反事实都必须能生成可运行Harness。格式合法不等于有效改进。

还必须避免“独立提议、联合超长后重采样”重新引入组件依赖：按任务上下文与每槽位
的最坏长度，在采样前保证全部组合可运行；独立的单槽位无效输出可固定映射回父
文本，并保留原序列score与无效计数，不做联合条件重采样。父槽位也须满足长度界。
若运行时发现输入预算假设错误，停止并报告，不能筛掉这一组后继续套用独立推导。

## 4. 数据与评估隔离

不沿用官方split名称作为防泄漏保证。离线审计已固定上游commit/数据SHA及一套
元数据候选ID，详见[CANDIDATE_SPLITS.json](ifeval_metadata_v1/CANDIDATE_SPLITS.json)。
正式实验仍须固定实际verifier/依赖与执行配置，候选ID不构成执行授权。

- 能力探针只用独立pilot开发池，不能据其分数重选正式测试题。
- 正式训练、开发与最终IID query按prompt去重后固定哈希划分；同prompt的变体
  必须同组。搜索、反馈、早停与RL只能看训练/开发/support。
- OOD目标为未进入RL的约束族或约束组合；多约束条目必须检查交叠。不能仅因为
  prompt ID不同就称“未见任务族”。若严格族隔离不够样本，报告不可行，另审方案。
- Proposer迁移评估：冻结权重，在未见初始Harness和任务族上，用相同support预算
  改进，再只对未参与选择的query判分。产物泛化与改进能力迁移分别报告。
- 公开数据可能出现在基座预训练中；只能主张未见本次RL/选择过程，不能宣称基座
  从未见过这些文本。

已知限制：原始9族共现图连通；当前change_case候选是单族缺席训练，不是所有族
完全隔离。所选48个OOD/support题中33个涉及语言检测异常时通过的checker，需先
做退化输出验证。不能因这个发现悄悄换族、改官方分数或据结果删题。

已完成的手写网格观察到三个非语言串通过纯语言检查，但大小写及组合检查对这些
串均拒绝。无关英文长句能通过某些形式约束。静态33条关联不等于33条已证实漏洞；
保留原ID和官方指标，并在模型运行前明确内容/退化评价或语义正确性任务及成本。

对资源可行子集的过滤只能使用事前可读的任务元数据，例如外部URL依赖、明确要求
的最低篇幅是否超过已冻结输出上限。记录所有排除条目/理由，所有方法同一子集；
不能看到模型失败后删除难题，更不能把子集成绩冒充完整IFEval成绩。

## 5. 必须实现的预算账本

主比较先固定总Harness/task评价条件区间，同时分账真实Executor调用、输入/输出
token、墙钟与GPU时间；这些不是完全相同的成本指标。两次生成的episode使调用数
更易对齐，但不同文本长度仍会改变token/时间，必须一起报告。

以下都计入各方法端到端预算：初始测量、父候选、Full删除、Sparse删除、用于选择
候选的验证、反思反馈、surrogate标签、独立监测与最终query。Proposer生成与训练
计算也另列并汇总。不能给归因预测器或oracle免费标签。

缓存键包含任务/分割、完整Harness、基座/adapter状态、tokenizer、解码设置、随机种子
和verifier修订。记录逻辑查询、cache hit与实际新计算；相同公开缓存政策适用于
全部方法。跨方法共享已有评价不能对某方法隐性免费；同时给出冷缓存成本核算。

## 6. 首次能力探针的候选上限——尚未批准

离线[阶段缓存审计](stage_cache_v1/REPORT.md)已表明：若draft完全不依赖review槽位，
删除review可复用同nonce事实draft。互异G4下共同nonce的模拟O/F/S成本8/17/12.9375，
每parent配对nonce则8/20/14，而非统一8/24/16。它只验证hash后端，不验证真实输入、
确定性、KV或adapter隔离；不能直接重算旧toy预算或将模拟调用降幅称为加速。

后续runner必须固定完整tokenized阶段输入与缓存政策，先查task-ID权限，再查缓存。
共享nonce和每parent独立nonce必须事前选择并记录，不能为了缓存命中而中途更改
随机设计。预热、去重、no-op和所有方法冷启动费用透明记账；评分不混入生成缓存。
实际token/时间成本和新任务梯度方差尚缺，当前不存在“Full更划算”的新实证结果。

这不是整套论文实验的缩小替代品，只判断接口是否可用、是否有足够变化。

| 项目 | 上限/固定值 |
| --- | --- |
| 模型/seed |现有1.7B /42 |
| Pilot开发任务 |16，不使用正式最终query |
| Harness设置 |父Harness、固定人工双次、冻结Proposer修改，各1 |
| Harness/task episodes |48 |
| Executor生成 |96，每次最多512新token、2048输入token |
| Proposer组件生成 |8，每次最多64新token、2048输入token |
| 输入token硬上限 |212,992 |
| 输出token硬上限 |49,664 |
| 模型加载 / LoRA训练更新 |1 /0 |
| 全流程时限 / 终止宽限 |30分钟 /10秒 |
| 新工件 |256MiB以内，不含既有模型 |
| 付费API |0 |

最坏token上限不是耗时预测；本地吞吐尚未测量。达到任一上限就停，不补跑、不
延长时间。Proposer的四个上下文可以使用pilot支持信息，但这只说明开发可行性，
不报告成泛化成绩。实际样本、三个Harness文本、上下文及代码都需要先冻结。

准入沿用Windows commit余量>=12GiB，运行中低于2GiB或不可读即停；模型/依赖/
长度/无效修改、资源或校验失败均保存日志并停止，不触发训练。能力门槛需根据
合法输出、严格判分是否有非饱和变化、计数完整性与同批回归率预注册；不能以
“必须看到Proposer获胜”作为实现通过标准。今晚不会执行此探针。

## 7. 之后的RL与搜索对照——大规模仅待审批

新增[实际tokenizer输入合同](input_contract_v1/REPORT.md)一次检查通过：176个候选ID
不变，最大Executor输入包络839、Proposer固定上下文331，541项控制通过。它使用
明确的分段IDs渲染，保留第一稿最多512个生成IDs，槽位独立canonical限64；因此
上界是可加的，并非根据“解码后重新分词仍不变长”的未经验证假设。

同文不同IDs控制和1408个固定长稿夹具的canonical分词差异表明：输入文本一致不
证明模型行为等价。未来cache还须绑定完整实际输入IDs和renderer修订；不能把
分段路径上界搬到canonical全文重分词路径。真实generation的终止token、异常输出
及计费未实现，不能把这项CPU PASS当实际Executor/adapter隔离或能力探针就绪。
下一项离线研究优先解决有可验证内容答案的语义任务/效用及冻结搜索对照，而不
继续堆叠四状态优化诊断。原IFEval官方分数和ID保持不变，任务选择须先于模型评分。

最少保留初始双次Harness、冻结Proposer Best-of-N、冻结Proposer读取支持轨迹反思
的搜索、Outcome-RLOO、Full-LOO、Sparse-LOO。若开发候选新方法，需另加而不是删掉
强对照。固定编辑权限、候选生成上限、Executor和支持任务采样。优化器、clip与KL
应依据可验证实现和开发协议事先固定，不从最终测试分数倒选。

独立任务、初始Harness及训练seed共同决定不确定性。先用能力探针实测单episode
成本和合法率，再编制总预算与样本量；当前不捏造本地吞吐、所需训练步数或显著性。
完整多方法、多seed和OOD矩阵必须重新提交审核，不能拆成夜间小探针绕过。

主图为累计**总评价成本**下独立query的成功率/约束遵循率，辅以达到预定性能的
成本、回归率、token和墙钟。相同测试分数时，额外归因必须说明是否抵得过成本。
训练Proposer若打不赢同预算冻结反思搜索，就不主张权重训练必要或可迁移改进能力。

## 8. 目前的判断与风险

为补内容答案缺口，另完成[GSM8K离线候选审计](gsm8k_candidate_v1/REPORT.md)：官方
冻结8792题，问题去重/官方划分交叠与数值标签冲突均为0，全部gold解析一致。固定
20夹具中官方首次marker字符串EM与唯一最终行精确数值EM分歧10项；不把格式更严
直接称语义更正确，也不覆盖旧任务分数。新增176候选ID，没有任何模型评分。

[强搜索协议](gsm8k_candidate_v1/SEARCH_PROTOCOL.md)明确五臂、支持信息、序列score、
成本账本与未见父Harness评估；提议的Harness要跨support/query复用，不能读取query
后逐题生成答案伪装成Harness改进。GSM8K官方train/test不代表任务族OOD，完整论文
仍缺跨分布任务。[有限能力预检候选](gsm8k_candidate_v1/PILOT_REVIEW.md)最多28双阶段
episode/60生成/0更新/30分钟，当前NOT_READY且今夜无GPU授权；不自动进入主训练。

后续[CPU编排实现](gsm8k_pilot_cpu_v1/REPORT.md)已通过42控制，复用旧持久账本并
将支持反馈→独立槽位生成→持久选择→封闭query的路径具体化。194调用和91评分
全是手写codec/合成答案；不当GSM8K成绩。Qwen长度、真实后端/概率与准入仍缺。

[GSM8K实际tokenizer检查](gsm8k_tokenizer_v1/REPORT.md)随后测得Executor包络764，
但原父反馈48token→JSON→重分词能在固定换行/tab夹具中膨胀到3503token。保护
正确拒绝，反馈合同需修改；不因CPU进程exit0称GPU就绪。先在新子提议采样前固定
有明确预算的反馈片段/表示，另存验证旧边界；不靠联合筛选/重采样修改组件分布。

[反馈v2](gsm8k_feedback_v2/REPORT.md)已独立完成一次CPU修正：固定片段229+payload704
给出当前pilot上下文933上界；旧换行/tab案例627，UTF8字节截断控制通过。原
Executor方法和28episode/60请求预算不变。实际tokenizer+脚本后端的完整模拟流程
通过，不构成GSM8K成绩。下一项为真实生成后端/概率、完整共享metadata日志与准入
的实现及CPU验证，今夜仍不启用GPU；多臂训练与真正跨任务迁移尚未执行。

[生成核心](generation_backend_cpu_v1/REPORT.md)随后完成60项CPU控制，明确mask/
logprob/EOS、KV和独立generator，并补完整shared日志包装器。20次callable均为
脚本小词表，无模型/CUDA。外部准入、一次加载、owned进程硬超时与实际Qwen分支
仍待完成；这些工程检查不能替代真实同成本学习与未见父/任务的改进能力证据。

[监督合同](pilot_supervision_cpu_v1/REPORT.md)随后以45个CPU控制验证准入、有限超时
和拥有进程清理；单次加载门闩使用fake callback，无模型。一次真实Windows只读
观测通过12GiB阈值并不授予GPU权限。下一步组合实际worker/最外层watchdog与新的
有限审核预算；仍不启动真实模型/训练，也不复用已耗尽的旧实验批准。

**GO：离线接口、合法删除、数据划分与预算账本验证。**
**MODIFY：用真实联合方向的有限响应替代未验证的任意权重Jacobian推断；相应CPU
参考门槛仍需解决，不能按旧实现直接执行。**
**STOP：今夜GPU/重训练、未经批准的真实Harness运行，以及把toy/代理方差当作ACL
实验完成。**

IFEval只是一个有可验证反馈的候选，不是已确认的新颖研究场景；提示/模块优化与
已有MIPRO、HarnessEvo、Evo²等高度相关。未来贡献需来自成本边界、受控学习与
迁移证据，不能把换一个数据集或已知条件期望恒等式包装成新方法。

## 一手来源与未解决项

- [官方README](https://github.com/google-research/google-research/blob/master/instruction_following_eval/README.md)：评价入口；未运行。
- [官方requirements](https://github.com/google-research/google-research/blob/master/instruction_following_eval/requirements.txt)：上游未固定版本；本地CPU夹具已另存完整版本与分发包hash，覆盖范围见修复报告。
- [官方strict评价实现](https://github.com/google-research/google-research/blob/master/instruction_following_eval/evaluation_lib.py)：逐约束与整prompt通过标记；不是事实质量判分器。
- [官方数据卡](https://huggingface.co/datasets/google/IFEval/blob/main/README.md)：字段、规模与许可证信息；正式使用前冻结版本并保留归属。
- [原论文](https://arxiv.org/abs/2311.07911)：可验证指令的设计目的。

依赖资源、checker随机性/默认参数、版本变化、任务篇幅和强语言内容质量对照仍需
离线审计。上述master/main链接是本次阅读的活动来源，尚不是复现实验的冻结版本。
