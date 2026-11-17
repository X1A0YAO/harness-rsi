# 固定Harness的同协议重复性诊断

**重复实验完成；训练建议MODIFY。** 本轮只验证既有两种固定Harness的收益与执行波动，不训练模型。运行状态`COMPLETE`。

## 预定设计与执行

用户在已发布NEXT_PILOT.md后授权“验证一下吧”。4道既定GSM8K旧开发题、两种固定Harness、每题每条件3次新会话，最多24条draft/review pipeline、48次API，15分钟＋5秒终止宽限，零重试。12个配对先后顺序提前封存，各6对先BASE/先QUANTITIES；不合并之前批次、不挑题、不换gold、不改严格解析器。

CPU实际依赖集成验证了完整48请求调度、截断/网络失败即停、格式错误不补采、reasoning隔离、旧提示逐字匹配及重复感知评分。0次真实CPU API调用；运行前历史记录及代码哈希检查通过。

本轮实际48次API、24/24条完整pipeline、12/12个完整配对，耗时156.846秒；响应合同通过48份，原始响应离线重放及提示/顺序审计通过。自建子进程退出已确认。没有新增Proposer生成、本地模型加载、反向或参数更新。

usage：输入11419、输出3238、总14657 tokens；输出包含reasoning 1131 tokens。记录cached input 128 tokens；缺usage的尝试0次，未知开销不填0。服务cost=null，无法报告货币费用。模型alias为glm-5.3，不代表权重版本已冻结。

## 完整结果：执行、格式、正确性分开

|Harness|完整review/计划|严格数字格式|任务正确|观测成功率|
|---|---:|---:|---:|---:|
|BASE_BASE|12/12|12/12|12/12|100.0%|
|QUANTITIES_BASE|12/12|12/12|12/12|100.0%|

分母是有完成合同的review；缺失不填错，格式不合法的完成响应按原严格指标计错。12次是4个任务的3次重复，不能当12道独立任务，也不能把24条pipeline都算独立问题。

|题目|BASE结果序列|QUANTITIES结果序列|BASE成功数|QUANTITIES成功数|BASE样本方差|QUANTITIES样本方差|配对差序列|
|---|---|---|---:|---:|---:|---:|---|
|gsm8k/train/01330|[1, 1, 1]|[1, 1, 1]|3/3|3/3|0.0000|0.0000|[0, 0, 0]|
|gsm8k/train/01438|[1, 1, 1]|[1, 1, 1]|3/3|3/3|0.0000|0.0000|[0, 0, 0]|
|gsm8k/train/03497|[1, 1, 1]|[1, 1, 1]|3/3|3/3|0.0000|0.0000|[0, 0, 0]|
|gsm8k/train/03610|[1, 1, 1]|[1, 1, 1]|3/3|3/3|0.0000|0.0000|[0, 0, 0]|

序列按repeat=1/2/3列出，1为严格格式且gold正确。二值样本方差用ddof=1；仅三次中方差为0不等于真实Executor确定无波动。逐题每条件描述性Wilson区间、最终原文与实际repeat索引保存在RESULTS.json，fresh session不能证明服务随机源独立，故不报告将12次当独立任务的显著性。

|轮次|BASE正确|QUANTITIES正确|rescue|regression|
|---|---:|---:|---:|---:|
|1|4/4|4/4|0|0|
|2|4/4|4/4|0|0|
|3|4/4|4/4|0|0|

完整配对12次中rescue=0、regression=0，描述性平均净差+0.0%。这是固定条件的执行差异，不是on-policy RLOO候选组，也不是已测得非零Advantage比例。

## 信号相对执行噪声与训练准入

两种Harness所有重复均正确，当前小题集饱和，未观测可学习的相对收益。此前单次rescue未在本轮重现；不能因满分而宣称修改有效。
同一题同一条件观察到正确性翻转的任务：未观察到；重复仅3次，不能据此排除噪声。

所有题均为反复使用的4个开发任务，题目覆盖狭窄，重复数只有3；无法从这里估计总体收益或充分排除Executor噪声。服务seed/temperature不可控、缓存/权重版本没有完整独立性保证；平衡顺序缓解先后偏差但不是共享随机数配对。

## 下一步结论与尚未验证的问题

**MODIFY：暂不训练RLOO。** 本轮不通过不断调reward、剔题或重试制造正向结果。下一阶段应先预注册完整的No-op / Random Valid Patch / Untrained Proposer奖励可学习性pilot，并使用未参与方案选择的小型独立题集，预算明确后再执行；本轮不追加请求。如果模型在小题集饱和，应在不观察新题结果的前提下固定下一份题集，而非从已见错例中挑正例。

RLOO是否有有效梯度、训练非零Advantage比例、优于未训练Proposer或GRPO、单步与两步Harness比较均未测。本轮固定QUANTITIES仅为已有选择回放；draft→review不是连续两次Harness修改。不能把现有结果包装成RL学习、迁移或局部最优证据。以ACL研究标准，本轮价值是完成接口与可归因性检查，尚不足以建立方法有效性贡献。

## 复现与留痕

源码和输出均在独立目录，不覆盖任何旧实验。prepare.py从已通过真实验收的原驱动派生新worker并封存SCHEDULE.json；node test_cpu.mjs；WSL .venv-round1/bin/python analyze.py --cpu；node各mjs语法检查；WSL Python preflight.py；node run.mjs；WSL Python analyze.py；node audit_live.mjs；WSL Python finalize.py。排他写入：任何复跑应另建同层目录，不复用已有RUN_PLAN/结果。

运行前和收尾均验证190个历史发布文件未变，封存的源文件和schedule哈希未变。EVENTS.jsonl记录每条请求/顺序/停止事件，RESPONSES.jsonl记录完整响应、final-only答案和分离reasoning，TRANSPORT.jsonl记录TLS/HTTP/usage时延。RESULTS.json保留全部review、逐题/逐轮结果、样本方差与区间；CPU_*为无API集成证据。新报告、配置和日志同步GitHub后停止。
