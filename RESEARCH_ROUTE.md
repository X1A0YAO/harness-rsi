# Research route v3 — 2026-11-15

## 夜间有界包已结束，等待验收；不启动新训练

按22:51侧聊指令完成原文核验、旧日志复核、COMA前提CPU和一次新题零更新探针，
不为占满整夜延长工作。[验收报告](overnight_exploration_20261115/MORNING_REPORT.md)
记录64请求/1加载/3934新token/425.221秒/0反向更新重试API。新8题四配置6/4/5/5，
strict全过；D1R1救回1回归2，仍没有胜过H0的固定改进。逐题oracle8/8不是可复用收益。
新8题已转开发，旧24题/4题同样不得冒充未见最终测试；预留12题未用于真实模型工作。

CHILL-Harness确有离线配对效果学习和冻结评价模块；CANTANTE已有组内组件文字信用。
STACKFEED不是原版数值COMA；MultiPrompter确实训练prompter，HarnessX的GRPO更新
任务执行模型。对照/重叠/未核实项见[原文表](overnight_exploration_20261115/RELATED_WORK_COMPARISON.md)。
此前宽泛“归因/学习空白”结论撤回作为当前依据，不主张首创。

当前优先审核可复用episode的support/query与parent合同。已有表上490个事后support
划分不胜H0，不能用逐题oracle、只收成功样本或增加训练步数代替预测性证据。
[路线条件与反证](overnight_exploration_20261115/CONDITIONAL_RECOMMENDATIONS.md)保留
搜索蒸馏、偏好学习、整体RL与COMA/S-CLOO分支，不预设赢家。
[下一步最小方案](overnight_exploration_20261115/NEXT_MINIMAL_REVIEW.md)仅供后续审核。

16步训练worker代码与CPU检查仍保留为待审准备，不在今晚执行或请求新训练批准。
B线GPU/旧六小时矩阵不恢复；停止本轮自主推进与模型工作，等用户验收，不建循环。

## 下一步实际学习路径：worker已实现，等待短训练审核

已实现规范操作ID+EOS序列energy softmax、G2 Outcome-RLOO直接scalar loss、行为缓存
绑定和角色/预算合约；CPU核心32项与访问22项独立通过。另预留12道项目记录未见
官方train题作为2个小型评价episode，训练仍用已见8support。REAL worker/监督器已
实现，65项CPU流程控制及9类运行时tensor byte检查通过。CPU context为虚拟硬件替身，
不代表真实NF4/AdamW；HF tokenizer、实际NF4梯度与Executor隔离须在获批运行时验证。

[具体实现报告](bottleneck_diagnostics/finite_menu_training_worker_20261115_v2/REPORT.md)
与[执行审核方案](bottleneck_diagnostics/finite_menu_training_worker_20261115_v2/IMPLEMENTATION_REVIEW.md)：
seed42、最多16更新、232Executor、212次Proposer teacher-forced前向、17反向、
一次基座加载、60分钟。本轮只做CPU，未获准GPU/训练。DRAFT_SCOPE及代码/CPU结果
已经绑定，最新host≥12GiB和首次实际loss重复性仍为执行前门槛；失败整轮停止不重试。
scope保留供后续审核，按最新夜间限制不自动开跑或发起新训练，不恢复旧六小时矩阵；
v1及标量边界探针完整保留。

有限菜单是明确的新策略参数化，不冒充旧自由生成Proposer；该pilot旨在建立真实
任务RL基线，不取代长期组件信用/可迁移Harness改进目标。后续比较必须包含原始
Proposer、BASE与忽略反馈对照、完整费用和新的独立评价，不预定S-CLOO获胜。

## 最新CPU证据：训练准入与反事实查询成本

新增模型、GPU、评分、更新均0。已有36条pipeline生成288个有序修改对比，正22/
负22/平244；正例只涉及2道已见题，全部隔离为诊断数据。固定BASE相对均匀弱父
配置已有1/36提升，不能将它当作学会利用反馈或迁移。
[经验审计](bottleneck_diagnostics/experience_readiness_cpu_20261115_v1/execution/REPORT.md)。

同一保存网格上，对假想均匀三值动作策略做精确穷举：Outcome G2、Full边缘化、
Sparse边缘化均无偏。平均条件方差0.090535/0.047325/0.109053；考虑2/5/3次无缓存
pipeline成本，平衡四题120次逻辑评价预算MSE为0.001509/0.001972/0.002726。
Full单次方差低，但本表不抵查询成本。它不是历史None删除估计器，也不代表Qwen
参数梯度或实际训练排名。
[精确报告](bottleneck_diagnostics/saved_grid_credit_20261115_v1/execution/REPORT.md)。

B线完整上游实现已保存两个CPU版本；v2在519.355MiB峰值触发512MiB停止，后续
集成未完成，不启动GPU或重试。夹具预算失败不是CUDA故障；旧联合/分项梯度重构
差异也不能证明全部直接loss无效。
[停止报告](bottleneck_diagnostics/upstream_vjp_preparation_20261115_v2/REPORT.md)。

下一次短训练准入应针对实际使用的loss/更新路径，预先固定独立评价、BASE/忽略
反馈对照、预算与停止条件；不要求冻结Proposer先胜出，不无限追加原四题诊断。
少量状态可验证学习机制，但不能据此宣称迁移或直接扩为六小时矩阵。当前没有新
训练批准；大规模实验另审。目标保持未完成，下文历史方案不提供追加执行授权。

## 最新：4题×9配置已批准完成，后续训练保持停止

用户随后明确批准的覆盖诊断已一次完成：72Executor、36全新pipeline、一次加载、
4475新token、567.303秒、0更新/反向/API/模型重试；B线GPU仍未执行。详情见
[覆盖证据](paper/config_coverage_evidence_20261115/REPORT.md)与
[完整报告](bottleneck_diagnostics/config_coverage_20261115_v1/REPORT.md)。
下方原“72请求覆盖待审”提案已由本次批准执行替代，不能据其重复运行。

按题ID哈希选择的4道已见开发题上，H0和另7配置均2/4，QUANTITIES+UNITS为1/4。
最佳固定配置不胜H0，逐题gold oracle3/4；H2事后coverage_gap与within_pool_gap均0。
QUANTITIES+RECOMPUTE一题+1、一题−1，均值抵消。35/36最终输出strict合法，
不是纯格式故障；也不证明模型能力上限或S-CLOO优势。已见开发oracle不是部署成绩。

据此将下一优先级由“候选覆盖上限检查”更新为“审核任务/语义动作空间和可验证
修改经验是否有跨题稳定收益”，不直接增加同目录候选或排序，也不立即选SFT/DPO/RL。
保留成功及回归；若以后出现可靠优例/偏好/奖励差异，再按下方条件分支决策。
所有后续模型方案另审，未使用余额不补题，正式训练保持STOP。修改前路线副本在
[RESEARCH_ROUTE_BEFORE_COVERAGE.md](paper/config_coverage_evidence_20261115/RESEARCH_ROUTE_BEFORE_COVERAGE.md)。

本节是当前计划，按用户侧聊新增指令更新；下方v2及其日志作为历史原文保留，不再
代表最新执行/批准状态。修改前完整副本在
[RESEARCH_ROUTE_BEFORE.md](paper/route_update_20261115/RESEARCH_ROUTE_BEFORE.md)。

## 当前授权与已完成工作

用户最新要求：当前零更新实验按原预算完成，之后依据结果选择搜索蒸馏、偏好学习
或RL；不预设S-CLOO更好，暂不启动任何新训练。A线已完成200请求/96完整pipeline、
1基座加载、11639新token、1285.455秒、0更新/反向/API/模型重试；B线CPU另行完成，
没有为新调研追加模型调用、改变reward/解析/采样/数据，也没有重复本轮。
详见[A/B总报告](bottleneck_diagnostics/newtask_utility_20261115_v2/REPORT_AB.md)。

旧四题失败与旧训练停止保留。A线接口筛查通过，但query H0/H1/H2正确11/9/10，
strict15/14/15（各16题）；H1救回1回归3，H2救回0回归1。4候选合法但只有2个
独特联合配置，全部support5/8，H2按编号选C0，query前已seal。没有新题平均收益信号。
H1支持集6/8未复现平均优势，不能据此直接宣布已有可靠蒸馏或偏好样本。
这些query之后是开发证据，不能再当最终测试；本pilot费用不等，不能宣布算法胜负。

B线fp64合成与保存数组核对通过≤1e−8，但约3.97%/6.04%真实NF4反向失配仍在，
完整双logit上游残差缺失；不写成修复。独立GPU数值检查只是明确预算的待审方案。
当前模型工作停止，正式训练/六小时矩阵均未启动，旧自动化保持暂停。

## 长期目标与候选贡献

学习Proposer根据父Harness和执行反馈提出有效修改的能力，并在新任务/新父Harness
上验证迁移；Executor固定，完整计算数据/搜索/训练/评价费用。S-CLOO是候选信用
机制，不是预定赢家，也不把研究目标等同于证明必须使用RL。

“冻结Executor训练改写器”“组件信用”“反思修改提示”已有直接相关先例：
[PRewrite](https://arxiv.org/abs/2401.08189)、
[Retroformer](https://arxiv.org/abs/2308.02151)、
[CANTANTE（2026预印本）](https://arxiv.org/abs/2605.13295)、
[TRUCE（ICML2026）](https://proceedings.mlr.press/v306/wu26bp.html)。
不能据这些关键词单独主张首创；[CEPO（2026预印本）](https://arxiv.org/abs/2610.34722)
也要求核对结构优化与训练对象的边界。旧notes“完全空白”等断言撤回作为当前依据。
候选贡献是：可验证的组件修改经验如何训练可迁移改进策略，以及反事实信用何时
比搜索蒸馏、偏好学习和整体奖励RL更有效。尚未由本项目实验验证，不承诺ACL录用。

## 根据结果选择路线，不预设固定学习顺序

|观察到的可靠证据|优先候选路线|限制|
|---|---|---|
|格式/合法性仍不足|接口与示范诊断|保持strict，不把合规当能力|
|人工/搜索修改有稳定正效用，提议重复或不足|验证经验蒸馏/成功样本SFT|样本是父＋反馈→修改→执行效果，不是题目→答案|
|候选上限好但support选择不可靠|评价/排序，可靠同状态偏好学习|小样本微差不是确定偏好|
|稳定执行且有可靠奖励差异|整体奖励RL/RLOO与组件信用受控比较|实际数值有效、共同初始化/暖启动、全费用|
|组合修改存在干扰|反事实信用的偏差/方差与回本条件|不预设S-CLOO优于廉价基线|
|配置收益接近/未见平均改善|任务/动作空间与候选上限检查|不能判模型能力上限，配置穷举需独立新方案|
|训练域有效、独立域无效|任务/父配置多样性与迁移|固定产物泛化与Proposer适应效率分开|

当前最贴近“候选覆盖有限、平均改进信号不足”分支。先审核现有逐题反例和动作空间，
提出小型配置覆盖诊断，不立即选择SFT、DPO或RL。推荐方案仅待审：4道已见开发题×
9配置，36完整pipeline/72Executor，1加载、45分钟、20736输出token、0更新；
见[具体预算/判断/停止条件](paper/route_update_20261115/NEXT_DIAGNOSTIC_REVIEW.md)。
它不是新最终测试，不在已结束A线预算内，不自动执行。B GPU方案也单独待审，
不借A线预算。任何新训练都另立具体任务与资源方案，旧宽泛小规模授权不覆盖这次
明确的“不启动新训练/不自动开展后续诊断”限制。

## 后续对照与可审计指标（候选，未执行）

冻结原始Proposer、强冻结反思搜索（GEPA/MIPRO等直接相关）；同一验证经验的成功
样本SFT、偏好学习；共同初始化/共同暖启动的整体奖励RL与Full/Sparse/S-CLOO。
不把零更新反思（Reflexion）与训练反思器（Retroformer/RetroAct）混为同一方法。
ScoreFlow提供偏好学习相关先例；ReST-EM是验证过滤经验的可借鉴机制，SCoRe提醒
离线SFT可能有分布偏移/行为退化，均不保证某条路线必胜。

分开报告候选oracle@N、实际support选择的收益、选择损失、有效修改率、救回/回归、
canonical候选多样性、收益−预算曲线及端到端成本。oracle用query只作事后上限诊断，
不得反向参与选择。搜集/教师/反思/反事实/训练/筛选/独立评价全部计费，不能用相同
步数或免费数据冒充成本匹配。在独立任务及新父Harness上验证改进效率，不能只报告
一个固定产物分数。具体文献摘要、状态、直接对比边界见
[调研与条件路线](paper/route_update_20261115/RELATED_WORK_AND_BRANCHES.md)。

本轮未做完整文献复现或方法审计；2026预印本状态明确保留。代码/完整日志/报告及
研究计划同步GitHub，模型/旧adapter/大梯度数组留本地。下面历史结果不覆盖、不删改。

---

# Research route v2 — 2026-11-13（历史原文）

最新授权更新：研究者已明确“小规模实验不用先询问，大规模的实验再申请批准”。
已核实原始用户消息，见[授权记录](paper/AUTHORIZATION_UPDATE_20261113.md)。后续必要的
小规模本地工作先固定目的、配置、预算和停止条件，再直接执行；大规模实验仍先提交
完整方案申请批准，不得拆分规避。以下早期阶段表中的逐项批准措辞由此更新取代，
但科学门槛、数据保留、零付费API和针对具体实验的明确暂停仍有效。旧失败不覆盖或
无界重试，任何新尝试另存预算与结果。

原始路线发布状态：目标与阶段门槛更新；当时没有授权或启动新实验。本文件反映研究者在协调聊天
“梳理当前实验思路与目标”中要求优化主聊天长期目标的指令。ACL论文与强化学习
Harness改进的长期目标保留，但发表与正收益都不是预先保证的结果。

## 长期研究问题

**在固定Executor和明确的总评价预算下，研究组件级反事实归因在什么条件下值得
其额外成本，并在证据支持时开发预算有效的方法，最终检验Proposer是否学到可迁移
的Harness改进策略。以可复现证据完成论文，而不是预设S-CLOO必须成功。**

S-CLOO、Full-LOO和残差信用都是可被否证的候选；不以保住某一方法为验收目标。
四状态环境是数学与工程测试，不构成真实Harness-RSI或递归改进证据。

## 当前证据基线

第三轮仅seed42完整，seed43 O48仅46/48步，无最终adapter/summary，seed44未启动。
同576训练评价条件：Outcome-RLOO=0.154365、Sparse=0.112279、Full=0.091516；nAUC同序。
七个冻结策略点中Full降低所测logit梯度噪声，但这没有在唯一完整训练seed中转化为
等预算收益优势。Sparse的条件方差×成本高于Outcome。不能外推为普遍有效或无效。

原始日志支持进一步检查条件辨别：各臂的状态-组件改善数量及PROMPT输出共同偏好
由paper/VERIFIED_EVIDENCE.json直接重算。共同偏好漂移提示共享参数/优化干扰，
不证明模型容量不足。Full/Sparse裁剪前参数协方差的条件期望关系，与实际AdamW/
范数裁剪后的学习表现严格分开。参考paper/EVIDENCE_LEDGER.md与现存审计。

## 阶段与停止条件

| 阶段 | 研究问题与交付 | 门槛/边界 |
|---|---|---|
| A：瓶颈定位 | 同一1.7B/同接口，正确标签监督与精确期望收益优化正对照 | 资源恢复后已完成CE48/Exact-J48：前者8项q均改善，后者均值更高但3项退化。长实验在16步因数值门槛停止；零更新路径检查改善失配但未达减半标准。固定向量与信用方差线性代理仅补充局部证据，不当作实际优化或公平预算算法成绩 |
| B：小型真实生效修改 | 本地可测试的小型Harness/配置任务；改进任务与独立测试任务分离；Outcome-RLOO/Sparse/Full及冻结Proposer搜索 | 先冻结任务、编辑/删除语义、Executor、预算、种子与停止条件并获准；不能把四状态结果更名为真实实验 |
| C：成本有效方法 | 必要时考察分配概率、归因频率、残差信用等 | 仅在简单基线与诊断支持时投入；每轮解决一个问题；候选推导不等于已评测方法 |
| D：训练必要性 | 训练与同总预算冻结Proposer搜索/Best-of-N比较 | 打平不支持权重训练必要性，可转向测量/搜索；不承诺负结果本身足以发表 |
| E：可迁移改进能力 | 未见任务、未见初始Harness上的改进效率 | 区分最终Harness变好与Proposer学会改进新Harness；缺少实验不得声称递归改进成立 |

阶段D的基线设计从阶段B开始纳入，不能等发现训练收益后再补一个弱搜索对照。
单个阶段通过不自动授权后续阶段。

阶段B离线准备更新（11月14日00:00）：已有[IFEval元数据/候选划分审计](overnight_exploration_20261113/ifeval_metadata_v1/REPORT.md)
与[两槽位/预算合同原型](overnight_exploration_20261113/contract_v1/REPORT.md)。
它们没有执行真实Harness或模型。单族holdout不等于全族隔离；checker的异常通过
分支提示必须先做退化输出有效性检查。持久账本、实际task-ID权限和模型隔离也
尚未通过。今夜原长实验失败后只有离线权限，不据此开启阶段B模型探针。

00:36补充：[合同v2](overnight_exploration_20261113/contract_v2/REPORT.md)在模拟调用
上通过了真实task-ID绑定、持久快照与预算守恒检查；真实断电/并发和模型路径仍
未验证。[checker环境引导](overnight_exploration_20261113/verifier_semantics_v1/REPORT.md)
在ensurepip阶段停止，未执行判分，未换安装工具或版本重试。不能把这次安装失败
写成checker本身通过/失败，也不借合同PASS恢复模型工作。

01:24更新：首次引导失败经[只读定位](overnight_exploration_20261113/bootstrap_readonly_v1/REPORT.md)
确认复制解释器找不到标准库；基于既有小规模离线授权，明确计数的第2次环境准备
使用物理解释器完成修复。首次固定CPU网格180strict/30检测及44控制通过，详见
[报告](overnight_exploration_20261113/verifier_repair_v2/REPORT.md)。非语言串在纯语言
检查中被接受，大小写/组合检查拒绝同组输入；无模型或真实题目利用率证据。
保留官方分数和候选ID，先明确语义效用/退化评价，不能把形式得分直接当Harness
有用改进。原训练、优化器失败与夜间GPU停止仍有效。

## 验收口径

2026-11-14 当前证据更新：[52 文件只读重算](paper/real_task_evidence_20261114/REPORT.md)
确认已有三次冻结模型真实任务/接口探针，合计 76 次生成和 4 次回放（0 更新），
不能继续笼统记作“未做真实任务推理”。第一次 worker 完成但 controller 收尾失败，
后两次执行完成；格式/输出边界和提议效用仍未达到真实学习对照的科学门槛。
[修复版 REAL worker](bottleneck_diagnostics/menu_footer_worker_cpu_v5/REPORT.md)
通过 55 文件语法和 92 项 CPU 控制；16 请求 factorial 本身仍未执行，按最新用户指令
等待审核，不恢复 GPU 或训练。CPU 工程结果不取代阶段 B–E 的学习、费用与迁移证据。

主指标：共同**总评价预算**区间上的独立测试收益曲线，以及达到预注册性能的成本。
训练、探针、反事实、筛选、surrogate标签和独立评价的调用各自计数并汇总；同时报告
token、墙钟、GPU、训练更新、回归率、状态覆盖与不确定性。当前toy的训练条件预算
与监控枚举分账是历史协议，不可直接作为未来“总成本”定义。

小样本只作描述；不挑seed、删失败、挑终点；不按已观察收益追改reward/规模。
无法把归因优势转化为预算收益时，应修改或放弃相应方法；训练打不赢同预算搜索时，
不主张训练必要性。论文论点与规模投入均由证据决定。

## 不变约束与版本关系

- 零付费API；现有本地8GB硬件为当前边界。
- 不自动补跑第三轮、扩大模型、进入真实Harness或启动新阶段。
- 模型尺寸对照、真实评估和大规模实验均需另行冻结方案并获准。
- 保留全部原任务书、权重、日志、报告；新路线不改写旧实验的先验计划或结果。
- 历史RECOMMENDATION/ALGORITHM_DESIGN里的“证明某方法优胜”和预算估计不构成
  当前实验批准。paper/NEXT_STAGE_REVIEW中的残差方案降为备选，A阶段诊断优先。
- 研究进展、负结果和可公开的复现材料同步GitHub；不上传adapter、模型缓存或凭证。
- 本路线是对原论文目标的细化，不把长期目标缩减为仅写诊断报告；完整论文仍需
  方法、真实任务证据、泛化评测和完整可审计稿件。当前目标保持进行中。
# 2026-11-14 02:08 离线计费补充

[阶段缓存合同](overnight_exploration_20261113/stage_cache_v1/REPORT.md)通过1152固定
trial，所有输出与无缓存对应项一致。两阶段依赖图、nonce和预热政策会改变Full/
Sparse边际生成成本，逻辑反事实数不能直接冒充真实调用或token成本。固定各方法
同一缓存政策、访问权限与噪声设计后，仍需实际模型/token/方差/任务效用证据。
本项只用哈希模拟，新增GPU、模型加载、训练和付费API均0；不恢复已停止的长训练。

02:22补充：[输入合同](overnight_exploration_20261113/input_contract_v1/REPORT.md)一次
实际tokenizer CPU加载通过176候选ID及541控制，最大分段输入包络839。它不等价于
canonical全文重分词或模型能力验证。下一优先级是预先明确内容正确性/效用与强
冻结搜索的成本协议，而非继续增加toy优化器诊断。今夜仍无模型/GPU执行权限。

02:40更新：[GSM8K内容答案候选](overnight_exploration_20261113/gsm8k_candidate_v1/REPORT.md)
完成8792gold/20固定夹具CPU审计和176候选组划分，未执行模型。官方EM与候选精确
数值EM不是同一指标；仅test划分也不证明族OOD。新增强冻结反思搜索、同成本
信用对照与[有限能力预检候选](overnight_exploration_20261113/gsm8k_candidate_v1/PILOT_REVIEW.md)，
具体预算不代表执行授权。今夜先补专用输入、数据隔离与生成/费用协议；不恢复训练。

03:02补充：[GSM8K CPU编排](overnight_exploration_20261113/gsm8k_pilot_cpu_v1/REPORT.md)
已将支持→提议→选择→封闭query落实成代码，42控制通过。194模拟调用/91合成
评分不是真实模型实验。下一项是专用Qwen输入检查；真实后端与能力/迁移仍未证实，
今夜GPU停止不变，不用工程PASS授权后续训练。

03:18补充：[GSM8K真实tokenizer预检](overnight_exploration_20261113/gsm8k_tokenizer_v1/REPORT.md)
使下一项更明确：Executor包络764，但原父反馈JSON重分词在固定换行/tab案例达3503，
保护拒绝后应MODIFY反馈输入合同。先另存可加/显式预算的反馈修正，不重跑v1或
恢复GPU；未覆盖Unicode截断、真实输出概率与任务收益均保留为缺口。

03:38更新：[反馈v2](overnight_exploration_20261113/gsm8k_feedback_v2/REPORT.md)以固定
片段+有界payload给出933输入上界，原换行/tab627，补齐原始字节UTF8控制。一次
53控制通过；模型/GPU/训练0。仍待真实backend、概率/RNG/KV与准入，不用本项输入
合同PASS替代真实学习与迁移。下一项只做这些代码/CPU验证，主实验预算需另审。

04:20更新：[生成核心](overnight_exploration_20261113/generation_backend_cpu_v1/REPORT.md)
完成60项CPU概率/缓存/随机流/日志控制，20次脚本callable而非模型调用。无CUDA
初始化，host准入、一次加载、外部硬超时与实际Qwen/QLoRA分支仍需验证。保持夜间
GPU0和原失败终态；后续真实预检与主实验须有具体资源预算，不宣称学习/迁移已证实。

04:52更新：[CPU监督合同](overnight_exploration_20261113/pilot_supervision_cpu_v1/REPORT.md)
以45控制验证准入、pidfd拥有进程清理和单次加载门闩，真实模型/框架0。内存一次
观测57.30GiB不构成模型运行批准。准备实际worker/外层硬超时和完整有限预算后再
审，保留旧失败及夜间GPU0，不把CPU进程测试当真实Harness、RL或迁移结果。

