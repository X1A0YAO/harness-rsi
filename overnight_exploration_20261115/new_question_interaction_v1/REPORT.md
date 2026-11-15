# 新8题×4固定配置：零更新review条件效应探针

执行COMPLETE，1次同一Qwen3-1.7B/NF4/BF16/SDPA冻结基座加载，无adapter；64 Executor、
32条fresh pipeline、3934新token、425.221秒，0 Proposer/反向/更新/付费API/重试。
用户侧聊允许有界自主零更新探索，具体保守上限与来源见REAL_AUTHORIZATION.json；
未借旧实验余额。技术失败会停止整轮；本次worker、监督清理和controller收尾均完成。

## 协议与数据

问题是检验旧四题之外是否仍有review条件效应翻转，不训练或评价学习效率。
先冻结PLAN、问题哈希选择、8×4完整日程和238来源pin，117 CPU控制通过后才准入。
排除213个历史/预留题ID及规范化重复、官方test重复；已预留12题未使用。先按问题
文本哈希及≤384token筛选固定8题，再解析gold。8题本次执行后转为开发证据。
不声称预训练未见、语义改写去重或任务族OOD。42用于选择与登记；生成greedy，
逐请求CPU/CUDA RNG保存/恢复，未额外设置Torch全局seed或进行多seed随机试验。

4配置的指令与原网格相同：BASE/BASE、BASE/RECOMPUTE、QUANTITIES/BASE、
QUANTITIES/RECOMPUTE。保留原系统提示、fewshot、draft512/review64、严格VALUE。
每题轮换顺序；重复draft仍重新运行并计费，没有缓存、补采样、临时改prompt或BASE回退。

## 结果

|配置|正确|strict|
|---|---:|---:|
|D0R0 BASE/BASE|6/8|8/8|
|D0R1 BASE/RECOMPUTE|4/8|8/8|
|D1R0 QUANTITIES/BASE|5/8|8/8|
|D1R1 QUANTITIES/RECOMPUTE|5/8|8/8|

|题ID|D0R0|D0R1|D1R0|D1R1|交互|
|---|---:|---:|---:|---:|---:|
|04060|1|1|1|1|0|
|04989|1|0|1|1|+1|
|07288|1|1|0|0|0|
|03859|0|0|0|1|+1|
|04084|1|0|1|1|+1|
|07106|1|1|0|0|0|
|04802|0|0|1|0|−1|
|04780|1|1|1|1|0|

交互定义R11−R10−R01+R00，均值+0.25；正交互不等于组合优于H0。D1R1相对H0
救回1、回归2、净−1；固定D1，R0→R1各1救回/1回归。固定D0，RECOMPUTE带来2回归。
16组同draft操作的重复生成token完全相同，支持在本对照中把review指令作为条件差异。
所有draft/review以EOS结束，最终32/32严格合法，错误不由64token截断或非法解析解释。

03859商店收入损失：D1 draft正确写5000×3×6=90000，两review输出450000/90000。
04802吸尘器：D1 draft把3+1+1错写4，但ceil(16/10)仍得gold2；BASE review输出2，
RECOMPUTE输出42。最终正确不保证中间算式正确；值-only review无内部推理链，不能
断言42来自fewshot回显或给出唯一内部机制。

30/32 draft含`#### <number>`占位符，两个正常终止、严格合法的review结果方向仍有
差异；没有专门占位符消融，不能认定它是唯一原因或擅自修改格式再追正结果。

事后逐题oracle8/8，但最佳固定配置H0仅6/8。它们分别对应按当前题真值选择的上限
和一套跨题配置，不能把前者当可部署收益或已学Proposer能力。均匀4配置表均值0.625，
常数H0已达0.75；这不是Qwen实际初始策略概率。未来训练须防止把只学常数BASE
当作根据反馈改进Harness。

## 已存表上的support选择敏感性

另用CPU枚举已知8题的2support/4query与4support/4query所有不重叠划分，按support
正确数选4配置、平局固定编号。420与70个事后划分的query均值为0.642857/0.65，
固定H0均为0.75，均没有优于H0的fold；见../SUPPORT_SELECTION_RESULTS.json。
这不是新的独立测试、Proposer学习或显著性结论。64次原采集费照常计入，不能将490
个组合当作490条新rollout或免费训练样本。它提示异质任务间support选择未得到支持。

## 资源、可复现性与限制

实际输入14548、新token3934、root前向3934、fed18418；14548+3934−64=18418。
启动host commit余量51.789GiB，70个运行中样本最低44.014GiB，收尾46.249GiB。
GPU峰值统计在旧加载器reset后，不能冒充加载瞬态峰值；原始metadata/telemetry保留。
64请求和1加载的今晚模型预算已用完，不再增加模型工作。

来源/完整输出/token/RNG/请求receipt/评分/监督/终止日志保留并归档；ANALYSIS.json
包含全部矩阵、效应及哈希，GRID_RESULTS.csv便于逐条查看。没有学习曲线、训练后
权重、策略熵/全词表分布或S-CLOO梯度结果；不得从greedy结果编造它们。

结论MODIFY：在8个新题上重现相反review效应，未得到固定改进的平均收益。样本小，
没有能力上限、训练因果或跨任务族结论。下一步应审核可复用episode的support/query
合同与可验证修改目标，不自动转逐题router，不启动新训练或继续搜索正例。
