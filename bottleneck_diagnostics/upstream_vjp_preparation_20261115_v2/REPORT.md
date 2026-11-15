# B线完整上游VJP实现：CPU准备停止，未准入GPU

本目录是可审阅实现，不是已获准的模型诊断。AUTHORIZATION_PENDING.json保持未批准；
没有REAL_RESERVATION、real_execution、Qwen加载、CUDA操作或训练更新。

## 实现范围

实现A1/A2重复联合loss、D完整双logit向量VJP、B加权margin重构、旧策略概率和参数hash
核验、全局/逐参数差异、一次性激活、内存准入及限时监督。若未来获准，协议最多32次
pair前向、18次参数反向、1次logit导数、2352输入token、一次基座和一次快照加载、
600秒、0次更新；具体见IMPLEMENTATION_REVIEW.md。预算是待审上限，非实际执行量。

## 实际CPU结果

v1先完成输入准备，CPU夹具在首次D向量VJP后触发资源停止；原代码/trace完整保留在
../upstream_vjp_preparation_20261115_v1。v1未记录精确RSS，不能补造峰值。

v2仅改CPU分配器环境、垃圾回收/空闲堆释放和停止遥测，没有改向量VJP数学、公共
autograd调用、浮点精度、REAL执行路径或512MiB/120秒上限。

v2失败为`RuntimeError('Tiny CPU context budget')`：21.647秒，峰值531820KiB
（519.355MiB），超过524288KiB上限7532KiB（7.355MiB）。计数17次tiny前向、
3次tiny参数反向、1次tiny logit导数；这些不是Qwen推理或参数梯度。
通过的6项前置控制不等于整套集成通过；完整full_pass、后续故障注入、worker集成及
admission_cpu检查均未完成。不能将尚未执行的检查计为PASS。

停止证据：CPU_FAILURE.json、cpu.log、cpu_execution/full_pass/CPU_RESOURCE_STOP.json
和paths/engine_failure.json；部分A1/A2数组和上游残差也保留。
prepare.log及IMPLEMENTATION.json保留输入与来源固定信息。

## 结论

STOP本版CPU准备，不执行GPU、不重试、不自动放大预算。失败表示本次夹具超出约定
CPU资源上限，不证明数学错误、GPU加载失败或所有直接训练loss无效。
torch的显式grad_tensors路径导入symbolic_shapes是观察到的源码关联，不是唯一内存
原因的因果证明。后续若重设计，应分别登记CPU框架固定开销、实际工作数组与整进程
RSS，并重新完成集成；不能通过静默改公式、dtype或隐藏内存来求通过。

旧约3.97%/6.04%差异仍是特定联合/分项反向重构比较，不是直接联合loss不可信的证明。
短训练应检查拟实际采用的loss及更新路径，不要求所有诊断重构先达到完全一致。
