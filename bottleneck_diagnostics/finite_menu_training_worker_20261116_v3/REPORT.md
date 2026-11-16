# v3：独立真实数值 gate 已执行，梯度一致性未过，训练未启动

**GO / MODIFY / STOP：本次执行STOP；数值路径后续方案MODIFY；不批准扩大训练。**
依据用户新授权，在新目录把数值gate与随机奖励信号分离，并完成不同动作对采样的
严格校正与CPU验证。唯一一次实际模型尝试在独立gate阶段停止：缓存、loss均一致，
但梯度relative L2与cosine两项不满足冻结阈值。未放宽阈值、未重试、未追加探针。
**本次14个Proposer评分前向、2次人工数值测试反向；0 Executor、0任务训练组、
0参数更新、0生成token、0付费API。** 旧v2零优势早停仍为失败记录，未覆盖或改写。

## 预先冻结的修改、目标和预算

完整执行前协议见[RUN_PLAN.md](RUN_PLAN.md)、[DRAFT_SCOPE.json](DRAFT_SCOPE.json)、
[授权](USER_AUTHORIZATION.json)与[相对v2差异](DIFF_FROM_V2.patch)。同一1.7B基座、
NF4 double/BF16 SDPA、seed42、fresh FP32 q/v r8 LoRA和AdamW参数，reward、strict
解析、训练/支持/query隔离、五种评价对照均不变。没有critic、组件信用或新分支。

独立gate需2次反向，故预先将训练日程从16组减为原日程前15组，最多15实际更新。
这使全部原对照仍可容纳：gate14评分＋训练90 cache/至多60反向重算＋评价48评分
=212；gate2反向＋训练15=17；parent24＋训练120＋query80=224 Executor≤232。
保持原60分钟、1次加载、512MiB及全部token上限，不消费剩余额度重试或追加工作。

新采样：先i~π，再j~π(·|j≠i)，有序对proposal为q(i,j)=πiπj/(1−πi)。仅两个CPU
uniform、无拒绝循环、不追非零reward。原IID G2 h(i,j)=0.5(Ri−Rj)(score_i−score_j)，
由于h(i,i)=0，`E_q[(1−πi)h]=Σi≠j πiπj h=grad Eπ[R]`。实现把行为策略数值w=1−πi
detach后乘原scalar loss，保留原目标策略；不是直接把强制不同样本套入IID公式。
它不保证不同动作有不同收益，也不证明神经网络梯度或学习效果改善。

精确CPU穷举4组策略×512二元reward表=2048案例，每表72有序对，最大梯度偏差
1.9429e−16。未经校正的最大偏差0.313413，表明校正不可省略。此有限bandit平均
trace方差校正后0.103596、原IID0.137901，所有案例校正方差不大于IID；该结果不是
实际Qwen参数梯度方差、学习曲线或等预算迁移优势。[数学结果](MATH_CPU_RESULTS.json)。
65项CPU集成控制、17文件语法检查通过，包含失败无Executor/更新、完整224请求/
15虚拟step/17虚拟backward流程。CPU虚拟step不是模型训练。[CPU结果](CPU_RESULTS.json)。

## 真实 gate：实测与阈值

gate在任何Executor请求和训练采样之前运行。context为旧首组的两个训练support题，
父输出固定为`[NUMERICAL_GATE_TEST_ONLY_NOT_AN_EXECUTOR_OUTPUT]`，其布尔字段是人工
测试值。动作(BASE,BASE)与(QUANTITIES,BASE)，energy系数−0.5/+0.5。**系数、测试
scalar和假反馈均不记作任务reward/advantage/模型成绩。** 没有读取query gold。

|检查|实测|冻结门槛|结果|
|---|---:|---:|---|
|Windows新鲜commit余量|44.3381GiB|≥12GiB|通过|
|本地模型、依赖、GPU|固定revision/9文件、4060Ti约8GiB，加载1次|原冻结规格|通过|
|完整菜单重算概率最大差|0|≤1e−5|通过|
|完整/所选重算energy最大差|0|≤1e−5|通过|
|直接scalar / 归一化scalar|均0.12493771314620972|差≤1e−5|通过|
|A1 / A2 scalar差|0|≤1e−5|通过|
|所选energy重复最大差|0|≤1e−5|通过|
|A1 / A2梯度范数|61.63984238 / 61.60126152|finite且非零|通过|
|梯度relative L2|**0.008245816392（约0.8246%）**|≤0.001（0.1%）|**失败，约门槛8.25倍**|
|梯度cosine|**0.999966177967**|≥0.999999|**失败**|
|测试梯度清理|全部grad=None|必须清理|通过|
|参数hash / optimizer状态|参数SHA未变，状态条目0，step尝试0|不得更新|通过|

完整数字和部分阶段证据见[实际gate](real_execution/INDEPENDENT_NUMERICAL_GATE.json)。
该实际文件与全部日志也纳入可恢复归档。两个原始梯度张量、初始与失败adapter状态
均保存；报告不以CPU通过代替真实gate，也不把gate反向当成训练更新。

## 失败说明与解释边界

A1与A2具有相同的所选输入、完成串、参数、恢复的RNG、所选energy和直接scalar；
仍观测到超过门槛的梯度差，故正确执行停止。这证明本协议下forward/cache一致
不足以代替backward一致性检查，不能直接说明模型能力、强化学习有效性或信用分配。

**两次完整调用日程并不完全相同。** A1为完整cache重算，先两个所选有梯度前向，
再四个未参与loss的无梯度菜单前向，然后同一直接scalar backward；A2仅重算两个
所选并backward。因此不能把该差异直接宣称为完全相同调用序列下的随机不确定性。
本次没有单独区分额外前向顺序、量化/低精度、SDPA、checkpoint等可能影响，日志
不支持把原因归到其中任何一个。也未执行旧完整上游VJP或新的梯度重构比较。

gate finally已清测试梯度、恢复RNG，参数SHA仍为初始值，optimizer状态为空；
failure checkpoint在此后保存。没有用人工测试梯度step。失败路径未执行正常结尾
的基座/quant-state哈希，故该项缺失；不能由adapter未变推断整个基座终点检查通过。
监督器确认本轮owned进程均结束，收尾按失败协议不新增Windows查询，无新鲜最终
内存快照；没有拿缓存观测冒充最终值。

## 实际费用与未执行比较

|费用|实际|硬上限|
|---|---:|---:|
|基座/Tokenizer加载|各1|各1|
|Executor / fresh pipeline|0 / 0|232 / 原116上限，本版计划112|
|Proposer teacher前向|14：6 cache、6重算、2重复|212|
|其中grad-enabled前向|4|包含在上述14中|
|人工gate反向 / 任务反向|2 / 0|总17|
|任务采样组 / 参数更新|0 / 0|本版各最多15|
|teacher输入 / 被评分完成串token|5696 / 70|输入每次≤2048、完成串≤16|
|自由生成新token|0|66816|
|root调用 / fed token|14 / 5696|67028 / 976128|
|reservation起端到端秒数|131.627461|3600＋最多30秒终止宽限|
|重试 / 付费API|0 / 0|0 / 0|

5696是实际teacher输入总量；70是teacher-forced被评分token，并非新生成token。
checkpoint子模块重算的计算包含在2次backward中，不另伪装成免费工作；root调用
不是内核/全部子模块调用总数。运行中commit余量最低36.9254GiB，无已记录内存准入
失败。逐teacher记录中已见的加载reset后peak allocated为1,597,520,384字节；缺少
第二次反向后的GPU快照，不能把该值称为完整工作峰值或加载瞬时峰值。

重复动作率、零优势率均为**缺失/不适用：真实训练组分母0**，不是0%。不同动作CPU
抽样通过不能当成实际训练的重复动作统计。initial/terminal full/masked和H0的独立
query对照均未运行，配对收益、救回/回归、反馈屏蔽效应、BASE选择率与过度自信/熵
训练前后变化、训练后KL和精确期望收益全部缺失。没有任何query奖励格可以填补。
gate里人工context的菜单概率不是自然support/query评价，不用于替代这些指标。

[TRAINING_CURVE.csv](TRAINING_CURVE.csv)只有表头：没有训练组，因此不存在真实学习
曲线；不把人工测试scalar/梯度画成学习进展。完整机器可读结果见[ANALYSIS.json](ANALYSIS.json)。

## 保存、复现与下一步建议

原始CPU故障注入、数学穷举、冻结源/日程绑定、新授权、14次实际token输入与energy、
人工系数、gate指标、两原始梯度、初始/失败adapter/optimizer、root与资源遥测、
监督器、traceback、收尾状态全保存。旧版54个已发布文件与2份旧adapter状态哈希
核验未变，289个冻结来源未变，详见[只读审计](STOP_AUDIT.json)。归档逐成员SHA、
CRC与发布分块见`publication/ARCHIVE.json`，包含本次adapter与梯度，不含基座缓存
或凭证；分块可用已发布重组脚本恢复到新的zip路径。

**STOP：新尝试已结束，不在本次授权内重启、追加GPU探针或训练。**
**MODIFY：后续若继续，先审核数值路径诊断，明确区分完全相同调用日程重复与完整
cache重算后的日程差异，沿用预注册门槛并独立计费。** 当前不建议直接扩大或再原样
重跑训练；不建议为“通过”而事后放宽阈值。本轮未实施任何这样的后续实验。

本次回答了如何在原预算内独立触达真实反向gate，并给出了保持目标不变的采样校正；
尚未回答Proposer能否学到可迁移改进。完成或失败均停止的授权已执行，保存同步后
等待用户审核；没有把这次失败推断为RL不可行或S-CLOO更优。
