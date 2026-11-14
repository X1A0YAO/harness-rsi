# Probe3：已选review操作未纠正目标数量

2026-11-14。**运行COMPLETE；联合门槛未通过，MODIFY。** 固定probe2的system+
两条fewshot数值接口与历史draft，只把review槽位由REVIEW_BASE改为主诊断已选择
的REVIEW_RECOMPUTE。8个实际请求、一次模型加载，106.7096秒，0更新/重试。

| 条件 | 严格接受 | 原gold正确 | EOS / length | 新token |
|---|---:|---:|---:|---:|
| BASE review |4/4|3/4|4 / 0|18|
| RECOMPUTE review |4/4|3/4|4 / 0|18|

四条BASE控制的生成IDs与probe2相应S1完全一致。两条件实际raw均为140、480、1440、
7680；Sophia的问题要求吃掉的量，1440仍答成总量。主诊断的合法非BASE ID
因此不能直接当有效修改：本轮严格执行了其确定性instruction，未见这四个
固定draft条件下的奖励改善。没有改gold、抽取正确数字或把3/4降低成通过。

输入2920、输出/forward36、fed2948=`2920+36-8`；8Executor/既有gold评分，
0Proposer/概率回放/更新/付费API。59项CPU控制、220来源pin先通过；一次新鲜准入
余量52.271GiB、controller新鲜收尾COMPLETE、清理确认与postflight无模型worker。
全部scope、IDs、概率、原文、资源和控制器记录保留，权重留本地。

成分信用与费用的局部信息：额外4条RECOMPUTE条件的实际返回与BASE条件逐题相同，
所以在本轮已测固定draft/4题边上的奖励差为0。它不构成Full/Sparse训练、完整
两组件梯度协方差或学习优势。若只在这个单变量、同题组的两动作表上计算，
Outcome-RLOO和删除信用都会为0；不应把反事实“去掉了随机性”写成优于便宜
同题控制。真实完整Harness还有未测路径，不能外推所有review修改均无效。

额外夜间累计3 probes、24请求、397新token、328.5647模型秒、0更新；资源/CUDA
没有故障。最后一个新问题是保留相同review指令与接口、只清空DRAFT内容，区分
错误历史draft的锚定与无draft时的目标理解。将另行冻结条件流程和上限，先过
新候选的原4/4门，才允许同次加载继续少量新任务；不把本轮失败配置改记为通过。

完整数值见ANALYSIS.json，完整日志归档与成员SHA见EXECUTION_ARCHIVE.json。
