# v5 Astra：真实梯度 gate 修复通过，G4任务无信号停止，尚未训练权重

**本次执行STOP；下一步研究方案MODIFY。** 代码数值路径修复并取得真实验证；没有
LoRA参数更新，没有独立query提升证据。不能把Astra代码修改等同于1.7B学会Harness
优化，更不能宣称自由代码编辑、跨父Harness元能力或递归自改进已经实现。

## 实际改变与根因证据

回读v4原始worker.log发现明确Flash Attention警告：默认反向非确定，要求设置
`torch.use_deterministic_algorithms(True,warn_only=False)`。旧代码使用warn_only=True。
本版新增StrictProposerRoles，在Proposer前向与反向期间启用严格确定性，退出时恢复
原全局状态。Executor的冻结参数、eval、禁用adapter、dtype及SDPA路径不变；没有
改变reward、解析、温度、LoRA/AdamW参数或梯度阈值。若严格模式报错，禁止fallback。
之前两版报告未突出该原始警告，定位不足；本次修订将它与实际修复结果一并保存。

本次唯一模型加载中，A1/A2相同日程及A2/A3额外四菜单前向两项比较均通过：

|检查|实测|原门槛|
|---|---:|---:|
|A1/A2梯度relative L2|0|≤0.001|
|A2/A3梯度relative L2|0|≤0.001|
|两比较cosine|0.9999999999999529|≥0.999999|
|重复loss/所选energy最大差|0|≤1e−5|
|完整六菜单重算概率最大差|0|≤1e−5|
|A1/A2/A3梯度范数|均41.1119538995|finite且非零|
|测试后参数SHA/optimizer|SHA未变、状态0条、step0|测试不得更新|
|测试梯度清理|全部grad=None|必须清理|

缓存context、energy与旧v4一致，门槛未放宽。结果支持严格确定性设置是此协议的
有效修复；不据此宣称所有历史梯度差异只有这一个原因或所有输入已被验证。正常
训练步骤的cache数值检查依然存在，只是本轮未进入任务反向。
完整gate见[原始实测](real_execution/INDEPENDENT_NUMERICAL_GATE.json)。三个人工
反向仅用于数值测试，其系数不是reward、优势或训练成绩。

## G4设计、能力接口与CPU检查

沿用已授权每组4个IID有放回联合动作，LOO advantage为Ri−其他三项均值，目标
仍为原策略期望reward；整数系数聚合/24，避免不放回校正误用。保留G4数学穷举
2048案例和1200标量等价检查，以及69项CPU流程控制；新role的正常/异常恢复与
Executor原flag保持经CPU mock验证。331个运行来源冻结，不修改旧版本。

原预算：最多232 Executor、212评分、17反向、16更新、一次加载、60分钟+30秒
终止宽限、512MiB。本版计划8组/最多8更新，保留五策略评价；gate+训练最多160
评分和11反向。与v4一致，没有叠加SFT、DPO、critic、Router或多专家训练。

新增只读delta视图，将注册候选映射为父配置的组件变更与保留项，81种配置转换
重建检查通过。该视图只用于分析，不修改actor输入或输出策略，不产生因果标签。
当前只评估单H0父配置的两个有限菜单槽位；局部组件定位、步长和成功行为保留只能
在这个有限范围解释，未覆盖未见父Harness或自由代码补丁。

## G4实际任务信号与停止原因

|组|4个候选中的不同动作数|四个reward|零优势项数|实际step|
|---:|---:|---|---:|---:|
|0|1|0.5,0.5,0.5,0.5|4|0|
|1|1|1,1,1,1|4|0|
|2|1|1,1,1,1|4|0|
|3|1|0.5,0.5,0.5,0.5|4|0|

16候选均为QUANTITIES＋BASE。按预定义重复占比1−unique/4，每组75%；全重复组
比例100%；16/16优势为0，四组全部零信用，实际有效更新0。每个候选均fresh执行，
没有去重后补抽、强制不同动作、改温度、追正例或借额度重试。触发原条件
STOP_NO_LEARNING_SIGNAL_IN_FIRST_FOUR_GROUPS，训练评价流程终止。

四组相同参数、不同support上下文的概率/熵已记录在behavior文件与CSV；不能将
上下文之间的差异说成训练变化。G4提高候选数量并未在这条固定seed轨迹产生有效
比较，不能泛化成G4总是无效。数值问题与缺信号是两个独立问题，本次前者通过，
后者仍阻止学习。此结果不说明1.7B容量不足或RL不可行。

## 成本、缺失证据与限制

一次模型/Tokenizer加载；44 pipeline、88 Executor请求；40 teacher评分，其中
16用于gate、24用于四组行为cache；3次人工gate反向、0次任务反向、0次更新；
4885生成token；4925 root调用、39392 fed token；全轮829.392810秒。0重试、
0付费API。详细输入/完成串计数、内存及GPU观测见[ANALYSIS.json](ANALYSIS.json)，
不要将teacher评分token当自由生成token或root计数当全部checkpoint重算内核数。

初始adapter及失败时adapter/optimizer、三份gate梯度均保存，未生成训练后权重。
参数hash跨四组保持不变，optimizer step尝试0。失败路径没有执行正常终点的基座
quant哈希和新鲜最终内存快照，这两项标缺失；owned进程清理已确认。

H0、initial_full/masked、terminal_full/masked的独立query均未运行，query gold
未读取。未获得修改净收益、有效修改率、回归率或成功行为保留的独立评价，也无
训练前后BASE率/熵/错误动作过度自信变化可报告。有限菜单未穷举对应九格reward，
精确策略期望缺失，不能拿已采样奖励代替。CSV是四组采样记录而非已学习曲线。

## 调研与后续判断

[新颖性修订](RELATED_WORK_UPDATE.md)核实Harness Learning、Harness-R1、JIT-Agent、
ScoreFlow、metaTextGrad及CoHARL；“冻结solver、RL训练修改型Proposer”已有直接先例，
不是本项目首创。RLOO/G4和局部编辑类比也不是论文贡献。应研究同总预算下可靠、
可迁移修改的具体机制并与强整体reward/父配置/搜索和学习型修改器比较。

Astra本会话仅提供代码、审查与研究分析，没有新增教师示范训练或外部教师API；
未验证文字归因不作为因果标签。多专家/Router仍是后续候选设定，不在本轮实现。

**STOP本次执行；MODIFY后续采样/学习信号方案。** 数值修复已获得当前gate支持，
但没有权重学习和独立收益证据；不建议在原初始分布下直接扩大时长或多seed。任何
下一次改变探索分布/初始化/停止窗口都需明确目标、校正、预算及对照，不能临时
修改reward或用教师答案填充信号。本轮不追加实验。保存并同步后停止等待审核。
