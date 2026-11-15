# 有限菜单RL短训练：实现与CPU集成报告

范围注记：本报告仅涉及未执行的训练worker准备。随后侧聊维持“不启动新训练”，
今晚不发起此worker的训练审批。独立64请求零更新探针计入
[夜间验收报告](../../overnight_exploration_20261115/MORNING_REPORT.md)，不激活本worker。

状态：READY_FOR_EXECUTION_REVIEW，GPU/训练尚未批准，真实NF4 gate尚未执行。
长期ACL/组件反事实信用/可迁移Harness改进目标仍未完成。本轮没有实际训练成绩。

## 已实现

REAL worker与同一实验engine、一次性激活与显式审批绑定、60分钟全局监督、最新
内存准入、原始NF4加载、Executor/Proposer角色切换、有限菜单序列评分、行为缓存、
首次实际scalar loss重复反向gate、最多16次AdamW step、终点封存、5种query对照、
完整日志/检查点和失败即停路径。具体预算与判断见IMPLEMENTATION_REVIEW.md。

沿用已验证的CPU policy核心：完整ID+EOS原始logprob的slot-menu softmax；G2优势
和为0使归一化项精确抵消，至多4条已选序列构成同一scalar loss。原32项核心控制和
22项access控制保留在finite_menu_training_preparation_20261115_v1，不冒充旧自由生成。
模型为同一1.7B，fresh LoRA，不加载历史toy adapter。未改变strict数值解析或操作含义。

为保持固定Executor，不调用会recast基座的kbit准备函数；冻结原始基座dtype，新增
FP32 LoRA并启用非重入checkpoint。Executor每次根调用均强制eval、禁用所有adapter；
Proposer启用adapter、train/dropout0。最终核验原始基座tensor/quant_state SHA与dtype。
这些是真实运行必须满足的断言，本次没有加载模型来声称它们已在NF4上通过。

## 实测CPU结果

|检查|实际结果|范围限制|
|---|---|---|
|worker/engine集成|65项通过，14.391秒，25844KiB峰值|硬件context为虚拟替身；0真实optimizer step|
|运行时tensor byte工具|9类通过，15.037秒，481104KiB峰值|真实CPU Torch字节导出；0反向/更新|
|来源与故障证据复核|269来源pin通过，15文件AST通过|不是NF4 gate|

完整CPU主流程走116条pipeline、232次Executor回调、16个虚拟更新回调、17个虚拟
反向回调；虚拟teacher前向175（上限212）。这些是控制流计数，不是模型推理或学习。
单独故障：首梯度不一致、cache漂移、parent修改参数、请求失败、前4组无信号、终点
恢复错误，全部终止且没有outer-query请求或query gold读取。前5类在任何虚拟step前
停止；终点恢复错误保留已走的虚拟训练计数，不编造零步。

验证了完整组预留、禁止借用其他phase预算、默认CLI拒绝未授权、CPU seam不能进入
REAL目录、角色异常后复原、超时只清理拥有的子进程、低内存不启动、收尾没有时间时
不挤入host查询。default授权仍false，没有REAL_RESERVATION或real_execution。

细节见CPU_RESULTS.json、CPU_TENSOR_RESULTS.json、EVIDENCE_AUDIT.json、CPU各日志；
cpu_execution完整原始日志打包为CPU日志归档，ARCHIVE.json列出文件SHA与分块。
CPU工具字节oracle来自独立Python struct，并检查scalar FP32/64/int64/bool/BF16/FP16、
非连续、空、带requires_grad输入和多种分块大小；没有优化或修改tensor参数。

## 旧版本与修订

v1的65项流程控制通过后，通用byte导出scalar边界由独立CPU探针确认。v1全部保留。
v2先flatten再dtype-view，真实hash路径调用已测helper。当前bnb.as_dict将nested_offset
转成Python float，未证明原Qwen模型一定触发旧边界；没有一次真实GPU失败被“修好”。
原512MiB B线VJP准备没有重试，3.97%/6.04%重构问题也未被本轮宣称解决。

## 待批准范围与停止条件

仅seed42，同一1.7B，最多一次基座/Tokenizer加载、16采样组/16 step、232 Executor、
212 teacher前向、17参数反向、60分钟（另最多30秒终止宽限，当前清理上限10秒）。
先检查最新host commit余量≥12GiB和本地依赖/权重SHA。首次非零组同参数/RNG重复
真实scalar loss反向；relative L2≤1e-3、cos≥0.999999、所选energy/cache一致≤1e-5。
未通过时0次step停止。OOM、依赖/数据/来源/时限失败、前4组无信号均整轮停止、不重试。
不补题、不放宽解析、不回退BASE、不扩规模、不调用付费API、不恢复旧六小时矩阵。

监督会在总时限内预留15秒收尾。失败检查点仅在剩余时间/512MiB artifact预算允许时
保存，失败也记录原因，不为保存而越过上限。初始/终点adapter与optimizer本地保留；
完整代码、日志和报告及权重清单/哈希同步GitHub。

五种query对照为固定H0、初始full/masked、终点full/masked，各8题且重复配置付费重跑。
终点与所有策略先封存，再读query gold。报告救回、回归、相对初始/H0、反馈消融、
菜单精确KL/熵和完整费用；不按query选权重/超参。工程过关且终点full至少多对1题、
相对H0不退步、回归≤1才建议另审重复验证；2episode/8query不作显著性或充分迁移结论。

结论：GO仅限提交这份受门槛控制的执行方案审核。真实加载/反向/AdamW仍待批准，
不把CPU替身结果记入研究学习曲线。当前实际Qwen加载/GPU/参数更新/付费API均0。
