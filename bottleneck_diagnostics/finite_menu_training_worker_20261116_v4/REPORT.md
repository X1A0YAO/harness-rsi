# v4：每组4候选已实现；相同调用顺序的真实梯度 gate 失败，未训练

**结论：本次执行STOP，后续数值路径方案MODIFY，不扩大训练。** 用户要求的每组
4个候选已改为IID有放回G4、匹配的leave-one-out基线，并通过数学及CPU流程检查。
但唯一一次实际模型尝试在A1/A2相同调用顺序检查失败：relative L2=0.008515871802、
cosine=0.999963942658，均未达到原门槛。**0 Executor、0真实训练组、0更新；
A3和全部query评价未运行。** 未靠增加采样绕过数值检查，没有放宽阈值或重试。

## 授权、修改和完整预算

依据用户经侧聊01a1d340-7fed-7a21-84ca-544dd438c3f7转交的“同步给主聊天，同时
采样次数调成4次”以及原有限边界推进。旧v2/v3失败版本、日志、梯度及权重全部保留。
同一Qwen3-1.7B NF4 double/BF16 SDPA、seed42、fresh FP32 q/v r8 LoRA，AdamW
lr1e-5/wd0/betas(.9,.999)/eps1e-8/clip1，reward、strict解析、温度与数据隔离不变。
[执行前冻结方案](RUN_PLAN.md)、[授权](USER_AUTHORIZATION.json)、[版本差异](DIFF_FROM_V3.patch)。

每组4候选×2reward题×2stage=16 Executor，故固定只用原日程前8组，最多8实际更新，
没有为凑16步删减对照。计划账本：gate0 Executor/16评分/3反向；parent24请求；
训练128请求/48 cache＋至多48所选重算/8反向；原五策略×8query共80请求/48评分。
**合计232 Executor、160评分≤212、11反向≤17、8更新≤16。** 仍为一次模型加载、
60分钟及最多30秒终止宽限、512MiB，输出≤66816 token及其余root/fed上限不变。
本次在gate早停，未用剩余额度启动任何别的工作。

## G4估计器与CPU依据

四个联合动作独立按原factorized目标π(d,r)有放回采样，共8个CPU uniform。
不要求4个不同动作、不调温度、不重采样到非零reward；即使重复也保留fresh执行
成本和结果。Ri仍是两道reward题的strict均值，Ai=Ri−sum(j≠i)Rj/3，
`L=−sum_i Ai logπ(ai)/4`。LOO基线与ai独立，因此期望上保持grad Eπ[R]。
没有把v3的G2不同动作对校正当作G4公式，也没有用包含自身reward的组均值baseline。

令ki=2Ri、T=sumki，按slot/action聚合整数numerator
`n(s,a)=−sum_{i:ai,s=a}(4ki−T)`，使用`sum n(s,a)E(s,a)/24`。
每槽整数系数和严格为0，normalizer在数学上抵消；重复动作聚合后最多六个非零
energy项。保留零差、失败和退步，前4组全无任务信号仍按原规则停，gate通过不等于
任务存在学习信号。学习后AdamW零梯度历史移动需单独标注，不能当新reward梯度。

CPU精确穷举4组策略×512张二元reward表，每表6561个有序G4组，用等价495个
multinomial计数穷举，最大梯度偏差7.0777e−16；1200次normalized/direct loss比较
最大差2.2204e−16。[数学结果](MATH_CPU_RESULTS.json)。69项流程控制及17文件语法
通过，包括相同日程失败、A3失败、无任务信号、完整232请求/8虚拟step/11虚拟
backward和独立query封存流程。[CPU结果](CPU_RESULTS.json)。它们不是Qwen训练或
G4实际有效比较数量的证据，CPU虚拟step不计真实更新。

## 独立真实gate：完全相同pass顺序先失败

固定旧首组两个training-support题，父反馈为测试标记，不取任务奖励或query gold。
四个测试动作在BASE/QUANTITIES draft与同一BASE review间各重复两次；人工整数
numerator−8/+8、denominator24，使用与G4训练同一个linear_form函数。人工测试
系数不写成任务reward/advantage或成绩，不执行测试optimizer step。

cache六菜单后，A1和A2都执行同一个函数/分支：zero_grad→恢复同一RNG→所选
(0,0)与(0,1)两次有梯度前向→相同direct scalar→backward。两pass的所选输入/
完成串、顺序、参数和loss均一致。A3原定增加四个未参与loss的无梯度前向，只有
A1/A2通过才执行；本次按第一次失败即停，没有运行A3。

|指标|实测|冻结门槛|结果|
|---|---:|---:|---|
|加载准入commit余量|43.2958GiB|≥12GiB|通过|
|固定模型/依赖/本地9文件/GPU|1次加载，4060Ti约8GiB|原冻结规格|通过|
|缓存六energy与π|有限且合法|合法缓存/概率归一|通过缓存构造；不是完整重算通过|
|A1/A2所选energy与缓存最大差|0 / 0|≤1e−5|通过|
|direct scalar A1/A2|均0.08329181373119354|差≤1e−5|通过，差0|
|缓存normalized scalar|0.08329180876413982|与direct差≤1e−5|通过，差约4.97e−9|
|A1/A2所选energy重复差|0|≤1e−5|通过|
|A1/A2梯度范数|41.18843036 / 41.21321194|finite且非零|通过|
|相同日程梯度relative L2|**0.008515871802（约0.8516%）**|≤0.001（0.1%）|**失败，约门槛8.52倍**|
|相同日程梯度cosine|**0.999963942658**|≥0.999999|**失败**|
|A3额外前向梯度比较|缺失：未运行|相同原门槛|不记通过或失败|
|完整六菜单π重算|缺失：计划在A3执行|最大差≤1e−5|不记通过|
|清理与参数/optimizer|grad全None、参数SHA未变、状态0条、step尝试0|测试不更新|通过|

[实际gate完整记录](real_execution/INDEPENDENT_NUMERICAL_GATE.json)与两份原始梯度
均保存。缓存π不能替代尚未执行的完整概率重算，forward/loss一致也不能替代
backward门槛。新数据明确显示，在这里相同的pass内调用顺序也会出现超过门槛的
梯度差；因此额外四个菜单前向不是此类差异出现的必要条件。

限制：相同pass顺序不等于证明两个pass的全部内部库状态、allocator或完整历史
bitwise一致；没有分离NF4/BF16、SDPA、checkpoint或内部状态的因果影响。A3未跑，
所以也未排除额外前向还可能有影响。相较v3，人工scalar从±0.5改为±1/3以共用
G4整数实现，不能把跨版本数值变化单因果归为调用顺序。当前结论来自v4内部比较，
不是跨版本强推断，不是模型能力不足、强化学习不可行或组件信用无效的证据。

## 成本、缺失分析与保存

|实际费用|数值|
|---|---:|
|基座/Tokenizer加载|各1|
|Proposer teacher前向|10：6 cache＋2 A1＋2 A2|
|其中grad-enabled前向|4|
|人工测试反向 / 任务反向|2 / 0|
|Executor / pipeline / G4训练组 / 更新|全部0|
|teacher输入token / 被评分完成串token|4075 / 50|
|生成新token|0|
|root调用 / fed token|10 / 4075|
|reservation起全轮秒数|167.577870|
|重试 / 付费API|0 / 0|

50个完成串token是teacher-forced评分，不是自由生成新token；checkpoint子模块
重算计在2次backward内，root计数不是全部kernel计算量。运行中commit余量最低
35.3508GiB。逐teacher记录中已见加载reset后peak allocated为1,597,518,336字节；
没有第二次反向后的GPU快照，不能当完整工作峰值或加载瞬时峰值。失败路径按设计
未做正常终点基座/quant hash与新鲜最终host查询，这两项明确缺失。owned子进程
清理已确认，没有新模型工作存活。

G4不同动作数、重复率、零优势率、有效任务更新比例均**缺失/不适用：0训练组，
分母0**，不写作0%。初始Proposer/H0/训练后与initial/terminal masked独立query
都未运行；配对收益、救回/回归、反馈使用、BASE选择率、熵/KL与过度自信训练前后
变化、精确策略期望收益全部缺失。gate人工context不能替代它们，query gold读取0。
[CSV](TRAINING_CURVE.csv)仅表头，没有虚构学习曲线。[机器可读分析](ANALYSIS.json)。

保存69项CPU控制原始日志与故障注入、数学验证、309来源绑定、预算、新授权、10次
实际token输入/energy、两梯度、初始及失败adapter/optimizer、资源/role/root日志、
traceback和收尾结果。旧v3的132个已发布文件、四份原始tensor状态以及v2两份旧
adapter状态哈希核验未变。[只读审计](STOP_AUDIT.json)。完整归档及逐成员SHA/CRC、
分块恢复清单见`publication/ARCHIVE.json`，包含本次adapter与梯度，不含基座缓存/
凭证。旧失败未覆盖，未把本次人工反向标成真实训练。

## 建议与停止点

**STOP本次执行；MODIFY后续数值路径方案。** G4已经实现并通过解析/CPU检查，但
增加采样无法修复已在任务采样前暴露的梯度一致性问题；目前不恢复训练、扩seed或
原样自动重跑。下一份方案应围绕保存的同日程证据定位反向稳定性，并独立审阅任何
新GPU工作，不能为通过事后放宽阈值。本轮未实施任何新的探针或后续训练。

完成保存和GitHub核验后停止、等待审核。未取得训练与迁移证据，不预设任何信用
方法优越，也不将单次严格gate失败升级为RL不可行结论。
