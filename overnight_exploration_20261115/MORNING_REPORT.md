# 2026-11-16早间验收：有界探索完成，未训练

本包在11月15日晚完成，不为占满整夜延长工作。按侧聊指令，只做有限自主探索，
保留“不启动新训练、不预设S-CLOO更好、不调用付费API”。完成后停止自主推进，
等待验收；长期ACL论文/可迁移Harness学习目标仍未完成。

**新增实测：一次1.7B冻结模型加载、64 Executor请求、32 pipeline、3934新token、
425.221秒；0 Proposer/反向/更新/付费API/重试。** 新8题四配置正确数6/4/5/5，
全部最终输出strict合法。最好的固定配置仍是H0；review救回与回归在新题中再次共存。

## 完成、未做、失败与修订

|项目|实际完成|限制|
|---|---|---|
|原文调研|COMA原版及5项指定直接相关工作，方法/训练对象/成本对照|作者自报方法，未复现论文；非穷尽新颖性审计|
|旧日志诊断|全成功、全失败、救回回归抵消、非法输出，36条原始pipeline|不重新生成/评分，不把已见4题或24题当新最终测试|
|COMA前提CPU|144因子化、576parent、432共享方向、288critic误差恒等式；顺序依赖等反例|小bandit证明，不修复NF4，不解释AdamW实际因果|
|最小新模型探针|213历史/预留题排除，预注册新8题×4固定配置，64请求|一次模型阶段，预算已用尽；无训练或Proposer学习|
|短训练worker准备|REAL worker/监督器代码、65 CPU流程控制和9 tensor工具检查|仅待审实现；虚拟step不是实际训练，本次不发起训练审批|

worker v1流程通过后，CPU探针确认通用scalar dtype-view边界，v2在新目录修订并测试。
旧版与故障/探针全部保留；未证明原Qwen会触发它，也没有真实GPU失败被宣称修复。
本次新模型探针没有技术失败。故障注入的STOP是预期CPU测试，不能冒充GPU失败。
旧B线CPU失败与约3.97%/6.04%联合/分项重构差异仍保留；B线GPU、critic训练、
真实Proposer训练、第二轮长训练及真实Harness部署均未做。

## 三项关键发现

第一，研究重叠比旧笔记更直接。CHILL-Harness明确用离线同checkpoint配对执行训练
效果/决策模块，测试冻结；CANTANTE已有组件组内对比信用和局部提示词优化。
STACKFEED是COMA-inspired文字critic与KB状态搜索；MultiPrompter为PPO/GAE训练
prompter；HarnessX训练任务执行模型，不能直接当修改型Proposer训练。
原文、版本、方法/输入/目标/迁移/预算及未核实项见
[紧凑对照表](RELATED_WORK_COMPARISON.md)。旧“空白/无学习”等宽泛断言撤回作为当前依据。

第二，错误不只是格式。旧Emma和party各自D1R0/D1R1的draft token完全相同，且
QUANTITIES draft均已有正确计算；review改动分别带来−1/+1。非法Soup输出为EOS
11token，原拒绝原因NON_ASCII_OR_CONTROL，不是64token截断。
[事实与推断](SAVED_TRACE_FINDINGS.md)保留正确和失败片段，没有编造内部注意力原因。

新8题的D1R1相对H0救回1、回归2、净−1；固定D1切换review各1救回/1回归。
32/32最终输出strict、全部EOS；16组同draft token重复对照完全一致。正平均交互
0.25并不使组合优于H0。逐题oracle8/8与固定H0的6/8属于不同策略类；不能悄悄把
支持集反馈→可复用Harness修改改成看当前题/答案的router。
[新探针报告](new_question_interaction_v1/REPORT.md)和完整逐条输出均保留。

第三，独立性比“叫COMA”更重要。共同上下文下独立槽位的策略边缘化和预先固定
parent基线可无偏，共享参数不破坏此恒等式；顺序生成若把未来动作当baseline条件，
小反例中真实1/8梯度可被消为0。同批拟合baseline、未detach和critic factual Q误差
又是不同问题。细节、exact结果和边界见[数学检查](COMA_ASSUMPTIONS.md)。

## 可复用修改的当前证据

在保存的新8题表上，事后枚举420个2support/4query与70个4support/4query不重叠划分。
按support选固定配置的query均值0.642857/0.65，固定H0均0.75；没有胜过H0的fold。
这只是已见有限表的选择敏感性，不是490个新rollout、独立最终测试或学习曲线。
它使“把任意两题反馈直接泛化成跨题修改”更缺证据，不能由事后oracle替代。

全4配置均匀表均值0.625，常数H0已0.75；旧22个正标签也只来自两题。因此未来
平均收益上涨仍需检查是否只学常数BASE，而非根据反馈学习可迁移改进。反向、
优化器历史、模型容量和能力上限没有因本轮零更新得到因果结论。

## 调用、token、资源与复现账本

|新增真实模型费用|实际|
|---|---:|
|基座/Tokenizer加载|各1|
|Executor/Proposer请求|64/0|
|fresh pipeline|32|
|输入/新token（含EOS）|14548/3934|
|root前向/fed token|3934/18418|
|端到端秒数|425.220501|
|反向/更新/重试/付费API|全部0|

14548+3934−64=18418。30分钟模型上限内完成；启动提交余量51.789GiB，70个运行中
样本最低44.014GiB、收尾46.249GiB，cleanup确认本次拥有的进程均结束。加载后reset
的GPU峰值不当加载瞬态峰值。历史200与72请求只作来源，没有重复运行或加进新增账。

CPU数据准备49.332秒、117控制7.384秒、数学恒等式与保存日志分析耗时见RUN_LEDGER，
相关CPU阶段保守实测合计219.920秒；两次只读复算另按各120秒硬上限保守计入，
合计上界459.920秒，低于600秒合成预算；没有借额度训练。旧BOUNDS.json保留初始未选GPU快照，
随后MODEL_DECISION.json登记了清楚信息增益，才冻结/执行一次64请求探针。
数据/代码/日程/strict/gold在加载前固定，无换题、prompt追正例或BASE回退。

原日志、token/RNG/receipt、来源pin、CPU故障注入、监督/收尾、CSV和分析JSON完整
保留；发布使用校验过的归档分块，恢复方法见ARCHIVE.json与重组脚本。模型缓存、
adapter、凭证不上传。GitHub文件清单见PUBLICATION_MANIFEST；主会话回复给出已核验
commit，本地SYNC_RECEIPT保存逐blob远端校验。不能把CPU替身结果计为真实执行。

## 建议与停止点

总体MODIFY，今晚新训练STOP。搜索蒸馏/偏好学习需先有独立验证的修改或同状态偏好；
整体奖励RL可作为受门槛控制的机制试验，但尚无学习/迁移结果；COMA或S-CLOO必须
证明额外数据/反事实/critic成本回本，不能预定优于廉价outcome/parent基线。
完整条件和反证见[路线选择](CONDITIONAL_RECOMMENDATIONS.md)。

下一步最小提案检验support/query需求一致时，support效果是否预测可复用query收益：
先CPU固定类型规则与盲选，未来最多1加载/64请求/30分钟/0更新，成功/停止标准见
[待审方案](NEXT_MINIMAL_REVIEW.md)。它不是今晚续跑授权，也不是永远不训练的门槛；
16步训练worker另待明确批准，不恢复旧六小时矩阵。完成这个有界工作包后停止，
不建无限循环、不恢复自动化，等待用户明早验收。
