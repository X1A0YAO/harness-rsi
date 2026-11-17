# 回归惩罚λ的离线反事实重评分

**本轮仅CPU读已有标签：0模型加载/调用、0反向/更新、0付费API。没有修改训练reward、参数或解析器。** 当前待执行pilot保持停止。

## 定义与可比较性

Rλ=[救回−(1+λ)回归]/N，λ=0、0.5、1。双方都对/都错计0，格式非法沿用旧正确率0；无格式奖励或成本项。父H0统一为BASE/BASE，但不同运行绝不合并父标签。每个表使用父与所有列出候选的共同实际题集；Noop定义为0仅在已观测父标签上加入，绝不据此补其他缺格。
λ0减去固定父分，不改变同批候选准确率排序；同状态RLOO的优势甚至完全不变，因此不能靠减父分解决零优势。λ>0改变了回归的效用权重和优化目标，不能叫保持原正确率目标无偏。所有同奖与平局保留，本轮没有模拟选优，也没有Noop优先tie-break。
名次采用竞争排名（1+严格高分的候选行数）；方法别名和重复动作保留供审计，所以可能跳号。Noop最优判断按“修改是否严格正分/零分/全负”进行，重复Noop别名不制造唯一最优。行数不等于独立修改数。

## 来源清点与缺失

|来源|可用记录|协议/处理|
|---|---|---|
|bottleneck_diagnostics/config_coverage_20261115_v1|4|pinned frozen NF4/BF16/greedy; original strict metric, H0 BASE/BASE|
|overnight_exploration_20261115/new_question_interaction_v1|8|pinned frozen NF4/BF16/greedy; original strict metric, H0 BASE/BASE|
|bottleneck_diagnostics/newtask_utility_20261115_v2|96|same-run raw frozen greedy two-stage pipelines|
|bottleneck_diagnostics/finite_menu_training_worker_20261115_v2|28|own-run frozen Executor/adapter-disabled contract; no parent reuse across versions|
|bottleneck_diagnostics/finite_menu_training_worker_20261116_v3|0|own-run frozen Executor/adapter-disabled contract; no parent reuse across versions|
|bottleneck_diagnostics/finite_menu_training_worker_20261116_v4|0|own-run frozen Executor/adapter-disabled contract; no parent reuse across versions|
|bottleneck_diagnostics/finite_menu_training_worker_20261116_v5|44|own-run frozen Executor/adapter-disabled contract; no parent reuse across versions|
|bottleneck_diagnostics/finite_menu_training_worker_20261116_v6|116|own-run frozen Executor/adapter-disabled contract; no parent reuse across versions|
|bottleneck_diagnostics/eval64_frozen_20261116_v1|16|own-run frozen Executor/adapter-disabled contract; no parent reuse across versions|
|bottleneck_diagnostics/eval64_frozen_20261116_v3|278|own-run frozen Executor/adapter-disabled contract; no parent reuse across versions|

旧4题九格和新8题四格来自各自已审计CSV；旧效用验证8support/16query来自raw flow。v6训练按每组2题分别处理；v6新8题评价按2episode；截尾64题的五组共同比较仅48题、6episode。早期零pipeline数值失败不产生候选收益。eval64-v1只有support父反馈，没有可比较候选。
训练组允许复用**同一次运行**更早的train_parent结果：同题、固定模板、greedy冷KV、冻结Executor禁用adapter。它们不是新鲜同期父重复；旧失败路径缺终点量化hash等限制仍保留，没有据新调用验证。不同run的同题标签不互补。CSV/原始pipeline/行为表/协议描述共638个来源文件SHA见SOURCE_MANIFEST.json，运行后逐一复核。
缺失/不可完整排名：[{'set': 'eval64_frozen_20261116_v3/ep6', 'reason': 'No common observed parent/candidate tasks; no ranking'}, {'set': 'eval64_frozen_20261116_v3/ep7', 'reason': 'No comparable parent or candidate'}]。截尾ep6虽有部分策略结果，但没有全部四策略共同题，不排名；不把不存在的terminal结果当0。未执行请求完全排除。

## 主要候选集的逐候选分数与名次

### grid4x9/all

N=4，父正确=2；数据角色=saved_development。

|候选|候选正确|救回|回归|净提升|λ0分/名次|λ0.5分/名次|λ1分/名次|
|---|---:|---:|---:|---:|---|---|---|
|NOOP_definition|2|0|0|0|0.000000/1|0.000000/1|0.000000/1|
|D0R1|2|0|0|0|0.000000/1|0.000000/1|0.000000/1|
|D0R2|2|0|0|0|0.000000/1|0.000000/1|0.000000/1|
|D1R0|2|0|0|0|0.000000/1|0.000000/1|0.000000/1|
|D1R1|2|1|1|0|0.000000/1|-0.125000/8|-0.250000/8|
|D1R2|1|0|1|-1|-0.250000/9|-0.375000/9|-0.500000/9|
|D2R0|2|0|0|0|0.000000/1|0.000000/1|0.000000/1|
|D2R1|2|0|0|0|0.000000/1|0.000000/1|0.000000/1|
|D2R2|2|0|0|0|0.000000/1|0.000000/1|0.000000/1|

### grid8x4/all

N=8，父正确=6；数据角色=saved_development。

|候选|候选正确|救回|回归|净提升|λ0分/名次|λ0.5分/名次|λ1分/名次|
|---|---:|---:|---:|---:|---|---|---|
|NOOP_definition|6|0|0|0|0.000000/1|0.000000/1|0.000000/1|
|D0R1|4|0|2|-2|-0.250000/4|-0.375000/4|-0.500000/4|
|D1R0|5|1|2|-1|-0.125000/2|-0.250000/2|-0.375000/2|
|D1R1|5|1|2|-1|-0.125000/2|-0.250000/2|-0.375000/2|

### utility/initial

N=8，父正确=5；数据角色=former_support。

|候选|候选正确|救回|回归|净提升|λ0分/名次|λ0.5分/名次|λ1分/名次|
|---|---:|---:|---:|---:|---|---|---|
|NOOP_definition|5|0|0|0|0.000000/2|0.000000/2|0.000000/1|
|C0|5|0|0|0|0.000000/2|0.000000/2|0.000000/1|
|C1|5|0|0|0|0.000000/2|0.000000/2|0.000000/1|
|C2|5|0|0|0|0.000000/2|0.000000/2|0.000000/1|
|C3|5|0|0|0|0.000000/2|0.000000/2|0.000000/1|
|H1|6|2|1|1|0.125000/1|0.062500/1|0.000000/1|

### utility/query

N=16，父正确=11；数据角色=former_independent_query_now_development。

|候选|候选正确|救回|回归|净提升|λ0分/名次|λ0.5分/名次|λ1分/名次|
|---|---:|---:|---:|---:|---|---|---|
|NOOP_definition|11|0|0|0|0.000000/1|0.000000/1|0.000000/1|
|H1|9|1|3|-2|-0.125000/3|-0.218750/3|-0.312500/3|
|H2|10|0|1|-1|-0.062500/2|-0.093750/2|-0.125000/2|

### finite_menu_training_worker_20261116_v6/query_common

N=8，父正确=6；数据角色=former_query_now_development。

|候选|候选正确|救回|回归|净提升|λ0分/名次|λ0.5分/名次|λ1分/名次|
|---|---:|---:|---:|---:|---|---|---|
|NOOP_definition|6|0|0|0|0.000000/5|0.000000/5|0.000000/5|
|initial_full|7|1|0|1|0.125000/1|0.125000/1|0.125000/1|
|initial_masked|7|1|0|1|0.125000/1|0.125000/1|0.125000/1|
|terminal_full|7|1|0|1|0.125000/1|0.125000/1|0.125000/1|
|terminal_masked|7|1|0|1|0.125000/1|0.125000/1|0.125000/1|

### eval64_frozen_20261116_v3/query_common

N=48，父正确=33；数据角色=former_query_now_development。

|候选|候选正确|救回|回归|净提升|λ0分/名次|λ0.5分/名次|λ1分/名次|
|---|---:|---:|---:|---:|---|---|---|
|NOOP_definition|33|0|0|0|0.000000/3|0.000000/1|0.000000/1|
|initial_full|31|6|8|-2|-0.041667/4|-0.125000/4|-0.208333/4|
|initial_masked|34|6|5|1|0.020833/1|-0.031250/2|-0.083333/2|
|terminal_full|31|6|8|-2|-0.041667/4|-0.125000/4|-0.208333/4|
|terminal_masked|34|6|5|1|0.020833/1|-0.031250/2|-0.083333/2|

全部42个集合、212个候选行的N/父/候选正确、strict、救回/回归、三分数及名次见CANDIDATE_SCORES.csv；所有组/episode/逐题表亦在ALL_SETS.md。

## Noop最优与正分修改比例（不依赖tie-break）

下表分母为各分层中至少有一个实际修改的集合；每行“无救回/救回抵消/正净转非正”是集合级事件，可重叠。任务切片和整表汇总不是新增独立数据。训练重复组仅描述，不给二项置信区间；不跨题集求一个总体比例。

|分层/单位|λ|有效集合|Noop唯一最优=全部修改负|与修改并列最优|存在正分修改|无救回可用|有救回但全部非正|正净提升被罚至非正|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|eval64_frozen_20261116_v3_query/aggregate|0.0|1|0/1|0/1|1/1|0/1|0/1|0/1|
|eval64_frozen_20261116_v3_query/aggregate|0.5|1|1/1|0/1|0/1|0/1|1/1|1/1|
|eval64_frozen_20261116_v3_query/aggregate|1.0|1|1/1|0/1|0/1|0/1|1/1|1/1|
|eval64_frozen_20261116_v3_query/primary|0.0|6|3/6|1/6|2/6|1/6|3/6|0/6|
|eval64_frozen_20261116_v3_query/primary|0.5|6|4/6|0/6|2/6|1/6|3/6|0/6|
|eval64_frozen_20261116_v3_query/primary|1.0|6|4/6|1/6|1/6|1/6|4/6|1/6|
|finite_menu_training_worker_20261115_v2_train/primary|0.0|4|0/4|3/4|1/4|3/4|0/4|0/4|
|finite_menu_training_worker_20261115_v2_train/primary|0.5|4|0/4|3/4|1/4|3/4|0/4|0/4|
|finite_menu_training_worker_20261115_v2_train/primary|1.0|4|0/4|3/4|1/4|3/4|0/4|0/4|
|finite_menu_training_worker_20261116_v5_train/primary|0.0|4|0/4|3/4|1/4|3/4|0/4|0/4|
|finite_menu_training_worker_20261116_v5_train/primary|0.5|4|0/4|3/4|1/4|3/4|0/4|0/4|
|finite_menu_training_worker_20261116_v5_train/primary|1.0|4|0/4|3/4|1/4|3/4|0/4|0/4|
|finite_menu_training_worker_20261116_v6_query/aggregate|0.0|1|0/1|0/1|1/1|0/1|0/1|0/1|
|finite_menu_training_worker_20261116_v6_query/aggregate|0.5|1|0/1|0/1|1/1|0/1|0/1|0/1|
|finite_menu_training_worker_20261116_v6_query/aggregate|1.0|1|0/1|0/1|1/1|0/1|0/1|0/1|
|finite_menu_training_worker_20261116_v6_query/primary|0.0|2|0/2|1/2|1/2|1/2|0/2|0/2|
|finite_menu_training_worker_20261116_v6_query/primary|0.5|2|0/2|1/2|1/2|1/2|0/2|0/2|
|finite_menu_training_worker_20261116_v6_query/primary|1.0|2|0/2|1/2|1/2|1/2|0/2|0/2|
|finite_menu_training_worker_20261116_v6_train/primary|0.0|8|0/8|6/8|2/8|6/8|0/8|0/8|
|finite_menu_training_worker_20261116_v6_train/primary|0.5|8|0/8|6/8|2/8|6/8|0/8|0/8|
|finite_menu_training_worker_20261116_v6_train/primary|1.0|8|0/8|6/8|2/8|6/8|0/8|0/8|
|grid4x9/aggregate|0.0|1|0/1|1/1|0/1|0/1|1/1|0/1|
|grid4x9/aggregate|0.5|1|0/1|1/1|0/1|0/1|1/1|0/1|
|grid4x9/aggregate|1.0|1|0/1|1/1|0/1|0/1|1/1|0/1|
|grid4x9/task_slice|0.0|4|0/4|3/4|1/4|3/4|0/4|0/4|
|grid4x9/task_slice|0.5|4|0/4|3/4|1/4|3/4|0/4|0/4|
|grid4x9/task_slice|1.0|4|0/4|3/4|1/4|3/4|0/4|0/4|
|grid8x4/aggregate|0.0|1|1/1|0/1|0/1|0/1|1/1|0/1|
|grid8x4/aggregate|0.5|1|1/1|0/1|0/1|0/1|1/1|0/1|
|grid8x4/aggregate|1.0|1|1/1|0/1|0/1|0/1|1/1|0/1|
|grid8x4/task_slice|0.0|8|0/8|6/8|2/8|6/8|0/8|0/8|
|grid8x4/task_slice|0.5|8|0/8|6/8|2/8|6/8|0/8|0/8|
|grid8x4/task_slice|1.0|8|0/8|6/8|2/8|6/8|0/8|0/8|
|utility_initial/aggregate|0.0|1|0/1|0/1|1/1|0/1|0/1|0/1|
|utility_initial/aggregate|0.5|1|0/1|0/1|1/1|0/1|0/1|0/1|
|utility_initial/aggregate|1.0|1|0/1|1/1|0/1|0/1|1/1|1/1|
|utility_query/aggregate|0.0|1|1/1|0/1|0/1|0/1|1/1|0/1|
|utility_query/aggregate|0.5|1|1/1|0/1|0/1|0/1|1/1|0/1|
|utility_query/aggregate|1.0|1|1/1|0/1|0/1|0/1|1/1|0/1|

截尾6个共同episode：Noop唯一最优3/6→4/6→4/6；与修改并列最优1/6→0/6→1/6；存在正分修改2/6→2/6→1/6。λ1使1/6集合中原正净修改不再正分。这是保存候选的风险偏好变化，不是RL训练后Noop概率或策略塌缩率。
v6八个训练组：三种λ均为2/8存在正分、6/8与修改平局，没有额外Noop唯一最优。旧v2/v5的四个重复组分别为1/4正分、3/4平局；这些运行重用了题，绝不合计为更多独立试验。

## 排序为何变化：拒绝有害与潜在过度保守

1. 旧4题网格D1R1：救回1、回归1、最终2/4与Noop相同。λ0同分0，λ0.5为−0.125，λ1为−0.25。其他2/4且无救回/回归的修改仍为0。额外惩罚区分了同样准确率的稳定行为与一救一损，符合显式更重视回归的偏好。
2. 新8题四格：D1R0和D1R1均救回1、回归2，三种λ已全负；Noop在λ0就唯一最优。这里加强Noop偏好主要是合理拒绝净有害修改，而非惩罚新制造的保守性。
3. 旧8support效用表H1：救回2、回归1，分数0.125→0.0625→0，临界λ=1。λ1抹掉了原本+1/8的净正确数优势，但仍应保留平局，不能用Noop优先规则宣称修改全败。
4. 截尾共同48题masked：救回6、回归5，原净+1/48；分数1/48→−1.5/48→−4/48，临界λ=0.2。两个正系数都让它低于Noop。若最终目的只看正确题数，这是明确的保守代价；若一次回归本就比救回更昂贵，也可以是合理拒绝，须外部效用偏好支持。full为救回6/回归8，所有λ均负。
5. v6旧8query救回1、回归0，三种λ均+0.125，惩罚不会拒绝这类无回归收益；这个优势在初始策略已经存在，不能归功于训练。
排序变化完整清单见RANK_CHANGES.csv，区分严格反转与平局拆分/合并。不是所有名次变化都是严格反转。

正分条件为rescue>(1+λ)regression；若regression>0，临界λ*=rescue/regression−1，等号为与Noop平局。无回归且有救回的修改对所有λ保持正分。
两题reward高度离散：救回+1/2，单次回归为−1/2、−3/4、−1；一救一损为0、−1/4、−1/2。二值N=2且净提升>0时不可能同时有回归（救回+回归≤2），所以λ无法将这种正净提升罚至非正；v6两题课程的λ不敏感不能外推较大题集。父全对无救回空间，父全错无回归空间，λ的作用强依赖父正确比例。v6课程据旧开发差异选题并重复，不能据其比例确定系数。

## λ建议、统计与泄漏边界

- λ0：保留准确率最大化目标，最便于与原训练比较；对同准确率不同损益不区分，也不解决零优势。建议保留为主要科学参照。
- λ0.5：回归权重1.5，适合作为预注册风险敏感候选；已会拒绝6救5损的弱净收益，不能称为无代价改进。
- λ1：回归权重2，最保守；会把2救1损变平局。只有外部确认回归代价接近两倍，才有充分理由优先选它。
现有日志不足以选出最佳λ。样本小、候选池有限、训练组重复、64题截尾，保存表并不是新策略抽样或训练反事实。这里是条件于已保存二值标签的精确算术，不给虚假的“λ效果显著性”；泛化不确定性无法由重复分表消除。宏比例仅在相同分层/单位按集合等权，整表的微计数仅在该同一题集累加，不跨来源池化，别名也不是独立候选。
如果用本分析选择λ，所有用到的旧query立即成为开发诊断；无新确认性评价。以后必须独立封存题集验证，不能用本表选λ后在本表宣称泛化。不得据正结果挑系数、挑题、改reward或重启训练。

**建议MODIFY：认可回归惩罚作为明确风险目标，但不立即改训练reward。保留λ0对照；是否使用0.5或1先由回归效用偏好决定，再预注册独立验证。** 本轮到此停止。
