# 64题双Executor：两轮最终报告

P0为旧v6六次更新后的Qwen3-1.7B LoRA，非原始base。本轮支持/训练/64题query完全去重，官方test未用。两个Executor各自独立support反馈，Proposer用真实序列评分选择5种局部菜单动作，未硬编码旧QUANTITIES。统计严格格式与gold正确性，API完成不等于任务成功。

|阶段|Executor|条件|完成/64|格式合法|正确|
|---|---|---|---:|---:|---:|
|round1|qwen|BASE|64/64|64|43|
|round1|qwen|P0|64/64|64|39|
|round1|glm|BASE|64/64|64|63|
|round1|glm|P0|64/64|64|63|
|round2|qwen|BASE|0/64|0|0|
|round2|qwen|P0|0/64|0|0|
|round2|qwen|P1|0/64|0|0|
|round2|glm|BASE|0/64|0|0|
|round2|glm|P0|0/64|0|0|
|round2|glm|P1|0/64|0|0|

缺失不填0；未完成前缀可能受时限/任务长度影响，不能当无偏64题结果。

|阶段|Executor|配对差|完整配对|rescue|regression|平均差|episode bootstrap95%|
|---|---|---|---:|---:|---:|---:|---|
|round1|qwen|P0_minus_BASE|64|5|9|-6.2%|[-0.140625, 0.015625]|
|round1|glm|P0_minus_BASE|64|0|0|+0.0%|[0.0, 0.0]|
|round2|qwen|P0_minus_BASE|0|0|0|缺失|缺失/不足64配对|
|round2|qwen|P1_minus_P0|0|0|0|缺失|缺失/不足64配对|
|round2|qwen|P1_minus_BASE|0|0|0|缺失|缺失/不足64配对|
|round2|glm|P0_minus_BASE|0|0|0|缺失|缺失/不足64配对|
|round2|glm|P1_minus_P0|0|0|0|缺失|缺失/不足64配对|
|round2|glm|P1_minus_BASE|0|0|0|缺失|缺失/不足64配对|

区间以8个support-conditioned episode为簇、固定seed64042抽样10000次，只在64题配对完整时计算；不能把服务重试或多阶段请求当新题。ANALYSIS.json保留逐题结果、描述性Wilson区间与名义McNemar值，政策共享反馈与小样本须限制显著性解读。

## Proposer实际选择

|策略|Executor|8个episode动作索引计数|
|---|---|---|
|P0|qwen|{1: 8}|
|P0|glm|{1: 8}|

动作0=No-op，1=仅draft QUANTITIES，2=仅draft EQUATION，3=仅review RECOMPUTE，4=仅review UNITS。完整分布、熵、输入摘要和checkpoint参数hash保留，不将argmax不变等同完整概率分布不变。

## 学习与费用

本摘要记录训练组16、成功任务更新0，非零advantage候选比例=0.0，全同奖组比例=1.0。人工数值gate不计任务学习，零系数组不推进Adam；完整组日志保存reward/adv/logprob/梯度/更新及Adam矩范数。第一轮摘要的训练数据为空只表示阶段截取，不预判后续学习。

截至摘要：GLM尝试回执359，有usage的回执352，观测token={'input_tokens': 87088, 'output_tokens': 28384, 'total_tokens': 115472}，推理token=11738。失败或inflight缺usage不能当免费；cost未知不报货币价格。完整最终资源/清理状态见RUN_STATUS，Qwen计数和数值gate见qwen_execution。

Qwen为固定NF4基座、所有Executor调用禁用Proposer LoRA，greedy、512/64输出cap；GLM为已验收final-message合同，研究reviewer system/文本角色/4096 cap且seed不可控。跨Executor原始分数不是同成本模型比较，应分别看同Executor中的BASE/P0/P1配对。

## 可支持的结论与限制

有效Harness候选与权重更新新增收益分开：第一轮P0−BASE只检验既有checkpoint的修改；只有第二轮同期P1−P0才直接检验本轮权重更新贡献，P1−BASE不能替代。P1固定为16组结束后唯一终点，未按64题挑checkpoint；64题答案/逐题结果未进入训练或动作选择。

未穷举评价集5动作，因此精确策略期望收益缺失，不能将贪心正确率冒充精确期望。本轮单seed、小菜单、8个支持情境，不是自由代码修改、跨父Harness泛化、Two-step或局部最优证明。也没有GRPO同预算新训练分支。模型可能在预训练中见过GSM8K，当前去重仅保证未用于本项目历史任务/日志，不承诺预训练无污染。

若参数更新无有效信用或新增收益不稳定，应MODIFY/STOP，如实报告；不能因用户授权更新而制造假梯度或借额外采样宣称算法优越。第一轮报告是阶段材料，不是最终训练结论。完整query/支持/训练记录、接口边界、预算和失败见PLAN及原始日志。


## 权重贡献的进一步检查

详见[可归因性补充](ATTRIBUTION_REPORT.md)及逐题ATTRIBUTION.json；相同操作下的服务输出差不能直接归因于Proposer权重更新。


## 分条件开销

PER_CONDITION_COST.csv与COST_AUDIT.json按阶段、Executor、条件列出所有尝试、已完成stage的输入/输出token、GLM推理/缓存token和观测耗时。网络失败usage缺失是未知费用；Qwen失败途中部分生成也不能当作完整输出总数。运行counter另外记录根forward/输入量、Proposer评分、反向与更新；不是精确FLOPs。两种Harness实际生成长度可能不同，相同pipeline次数不等于相同token/时间开销。货币cost未知，不编造价格。
