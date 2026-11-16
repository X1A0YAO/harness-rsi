# 64题评价修复版：三小时时限停止，部分结果

**STOP本次执行；64题五组评价未全部完成。** 本轮冻结角色修复没有复发：32个support请求后成功恢复adapter，192次评分与全部32项策略选择已封存。最终因预定时限终止，不重试。

实际完成278条两阶段pipeline，其中support16条、query262条。557个Executor请求尝试、556份完整响应；最后一个请求被中止。0反向、0optimizer构造/更新、0付费API。

## 已执行题目的成绩与缺失范围

|策略|已执行题数|正确数|严格合法数|未执行/64|完整64准确率合法界限|
|---|---:|---:|---:|---:|---|
|H0|56|38|56|8|[0.59375, 0.71875]|
|initial_full|56|33|54|8|[0.515625, 0.640625]|
|initial_masked|54|36|52|10|[0.5625, 0.71875]|
|terminal_full|48|31|46|16|[0.484375, 0.734375]|
|terminal_masked|48|34|46|16|[0.53125, 0.78125]|

上述正确数不可写成已经完成的“正确/64”。界限只将缺失二值奖励视为未知，并非补标签。不同策略的已执行题集合不全相同，只用共同题做配对。
五策略均完整执行的episode为[0, 1, 2, 3, 4, 5]；共48道query。原定64题仍全部记录于assets，旧8题未混入。

|预声明比较（左−右）|共同题数|左正确|右正确|救回|回归|净题数|完整episode数|
|---|---:|---:|---:|---:|---:|---:|---:|
|terminal_full_minus_initial_full|48|31|31|0|0|0|6|
|terminal_full_minus_H0|48|31|33|6|8|-2|6|
|terminal_full_minus_terminal_masked|48|31|34|2|5|-3|6|
|initial_full_minus_initial_masked|54|33|36|2|5|-3|6|

主比较为terminal_full−initial_full，其余为次比较；逐题救回/回归ID和原始输出保留在PARTIAL_PAIRED_RESULTS.json、PAIRED_OUTPUTS.csv及raw pipeline。

## 训练增益与不确定性

初始与v6终点full策略在全部8个预定support episode的贪心配置相同（7个QUANTITIES+BASE，1个BASE+BASE）。这说明这6次更新没有改变这些episode上的贪心配置。已执行的同题同配置输出逐token核验一致；不能把其相同得分当作训练提升。
概率/熵仍有变化，全部32份策略及16项初始−终点比较在ANALYSIS和POLICY_TABLES.md。没有九格反事实，精确策略期望收益缺失，不能因贪心同分就断言完整分布没有变化。

|比较|完整episode bootstrap95%|题级McNemar p（辅助）|完整64差值保守界限|
|---|---|---:|---|
|terminal_full_minus_initial_full|[0.0, 0.0]|1.0|[-0.25, 0.25]|
|terminal_full_minus_H0|[-0.10416666666666667, 0.041666666666666664]|0.79052734375|[-0.28125, 0.21875]|
|terminal_full_minus_terminal_masked|[-0.14583333333333334, 0.0]|0.453125|[-0.296875, 0.203125]|
|initial_full_minus_initial_masked|[-0.14583333333333334, 0.0]|0.453125|[-0.203125, 0.109375]|

bootstrap为预定seed42、20000次episode簇重采样，仅纳入每个比较完成的完整episode；不把部分episode凑成独立任务。簇少、时限截尾可能与题长/难度相关，不能把完成前缀当无偏64题估计。退化[0,0]只反映样本无差异，不是总体等价证明；题级McNemar独立性假设不满足时仅辅助描述，次比较未作多重检验校正。缺失部分的保守界限不利用同配置的确定性推断填分。

## 资源、失败与清理限制

模型加载一次，实际计数{'Executor_requests': 557, 'Proposer_teacher_forwards': 192, 'parameter_backwards': 0, 'updates': 0, 'Executor_output_tokens': 39649, 'root_forwards': 39889, 'root_fed_tokens': 247178}；模型墙钟10788.184秒。原预算672请求、192评分、三小时、512MiB；未临时扩时、跳过重复配置或追加推理。输入/生成token及显存/内存明细见COSTS.json。最后一条请求无response，其已尝试root调用仍计入trace；39649输出token只是完整响应的总量。
预算估算不足：依据旧吞吐预期约两小时，但本轮含长输出及记录/监控开销，三小时仍未完成。终止栈位于逐次guard的目录体积扫描；没有性能对照，不能断言该扫描是唯一原因或把延时全归因于模型计算。日志请求时长可作后续只读性能分析。
原supervisor记录STOP_CLEANUP_UNCONFIRMED，不能将其改写成正常清理成功。事后独立只读/proc观察没有匹配旧worker/进程组；当时WSL uptime比旧运行更短，不能反推在原宽限内清理已确认。保留原清理信号和状态。终点base/quant checksum和fresh最终内存快照缺失；源初始/终点adapter文件SHA事后仍一致。

## 研究判断与下一步

当前不能提供完整64题收益结论；已执行配对未支持6次更新带来的贪心增益，封存配置也未改变。本轮没有新的权重训练，不追加补跑。

**STOP本次执行；MODIFY后续验证设计。** 研究目标仍是同等总预算下提高Proposer的独立Harness改进能力，当前未证实。下一阶段仅提交可审核的RLOO/强搜索公平对照提案，不自动执行。有限菜单/单H0结果不包装为自由代码编辑、跨父Harness泛化或论文贡献。

## 五组完全相同题目的对照

|策略|正确/共同题数|严格合法/共同题数|
|---|---:|---:|
|H0|33/48|48/48|
|initial_full|31/48|46/48|
|initial_masked|34/48|46/48|
|terminal_full|31/48|46/48|
|terminal_masked|34/48|46/48|

只用于共同完成的固定前缀，不能代替64题评价。后续公平对照提案见NEXT_STAGE_PROPOSAL.md，目前仅方案、未授权执行。
