# 固定数值接口与操作ID：单次零更新诊断

**执行COMPLETE，无重试；A、B预注册门槛均未通过。建议MODIFY，不进入正式Harness/RL对照。**

本次只完成批准的同一1.7B、seed42、16请求、每请求最多64新token的探针。新worker、
CPU检查、内存准入和收尾均完成，没有改解析器救回失败、追加样本或执行新候选。

## 1. 实现、授权与CPU检查

用户批准原文保存在[REAL_AUTHORIZATION.json](REAL_AUTHORIZATION.json)，同时绑定原
设计、最终实现和执行scope。旧代码、数据、权重与待审模板保留，新运行独立存放。

- 原设计SHA：`f8440a890ada1c3c228f4cb8bba8ae4a88f9cd4ad4353c34d99861f663be1c81`。
- 最终实现SHA：`0e3e679b1132aefcd175777ad9b9c9e6e3a47a62991d93995f140462a800ec77`，见[IMPLEMENTATION.json](IMPLEMENTATION.json)。
- 执行scope SHA：`1fd85c802c58d572238fdb88105f3b039601360d7457ba38aa0b2f1222634961`，见[EXECUTION_SCOPE.json](EXECUTION_SCOPE.json)。

CPU集成单次32项通过，用时约2.59秒，使用一次Rust Tokenizer，没有导入模型栈或
加载语言模型、GPU、宿主遥测、反向/更新或付费API。16次完整夹具请求、3次故障
注入backend调用和1次假counter回调均单独记录，不属于真实模型请求。
检查覆盖精确复现16个冻结输入、两轴隔离、配对stream、严格1024/33776计数上限、
无数值/BASE回退、空提议、非法payload继续记录、技术失败停止与部分账本，以及
默认授权拒绝、修复后的CPU收尾。见[CPU_RESULTS.json](CPU_RESULTS.json)与[cpu.log](cpu.log)。

CPU测试调用了真实worker的execute_flow路径，加载器/decoder复用前次已验证实现，
并在新wrapper收紧forward/喂入token上限。CPU并未模拟Qwen数值行为；后续REAL阶段
重新核验来源和缓存，加载前用同一个HF Tokenizer backend重构所有请求及差分，
与冻结版本逐项比较后封存完整prompt文字、IDs和反馈身份。

CPU准备/REAL各初始化1次Tokenizer，合计2次；REAL只加载1次基座。两阶段分账，
不把CPU夹具当模型成绩，也不把两次Tokenizer初始化混报成总共1次。

## 2. 配置、预算与资源

Qwen3-1.7B revision70d244cc86ccca08cf5af4e1e306ecf908b1ad5e；NF4 double quant、BF16、
SDPA、eval、requires_grad=false，无adapter，不CPU offload。原4个support与历史draft
固定，B使用旧反馈，不接收A的新结果。没有新draft/query、teacher-forced回放、
子候选任务评价、Harness选择或训练。

| 项目 | REAL实际 | 批准上限 |
| --- | ---: | ---: |
| 基座/Tokenizer加载，seed | 1 / 1，仅42 | 1 / 1，仅42 |
| review /Proposer /总模型请求 | 8 / 8 / 16 | 8 / 8 / 16 |
| 输入token /生成token（含EOS） | 6746 / 481 | 32768 / 1024 |
| 根forward尝试 /实际喂入token | 481 / 7211 | 1024 / 33776 |
| CPU任务评分 /概率回放 /候选执行 | 8 / 0 / 0 | 8 / 0 / 0 |
| backward /更新 /付费API /重试 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| REAL墙钟 | 185.642秒 | 900秒，另最多10秒终止清理 |

北京时间14:26:47.237开始准入，14:29:52.879结束。计时包含来源/缓存校验、导入、
加载、推理和收尾；CPU实现/检查先于该计时。15秒收尾预留在900秒内部。6746+481−16
=7211，逐根forward账本一致；1024只是固定输出预留，未用额度没有补采样。

初始提交内存余量47.171GiB，22次运行采样最低39.519GiB，最终41.722GiB。最终宿主
查询只尝试1次、timeout10秒并成功；worker/controller均exit0，自有进程清理确认
为true，追加只读扫描无本范围worker。13次EOS、3次length结束，没有OOM或非有限
概率执行失败。非法模型payload依预注册定义属于测量失败，不是工程重试理由。

GPU为RTX4060 Ti，8188MiB。Torch峰值allocated约1.376GiB、reserved约1.943GiB；
计数在加载后重置，不含加载瞬态或其他应用。worker峰值RSS约4.156GiB。
请求墙钟合计46.555秒，约10.33输出token/秒；按全局墙钟约2.59token/秒。均含
prefill、逐token日志与同步开销，不能当纯GPU吞吐。

## 3. A：严格数值payload全部未被遵守

两臂统一最多64新token。F0的4个generated IDs都与前次历史review相同，但本次
仍使用新生成结果作并行对照；没有拿旧512上限臂冒充等预算新对照。

| 题目（gsm8k/train/） | F0合法/正确 | VALUE raw接受 | VALUE观察 | token/结束 |
| --- | --- | --- | --- | --- |
| 01444 | 否/否 | 否 | 从分步解释开始，不是整个数值payload | 64 / length |
| 03992 | 否/否 | 否 | `160`后又写解释及480，含多余文字 | 41 / EOS |
| 02089 | 否/否 | 否 | 输出变量、公式与解释 | 64 / length |
| 02635 | 是/是（7680） | 否 | `1500`后继续分步解释 | 64 / length |
| 合计 | 1/4，1/4 | 0/4 | 无条件正确0/4 | 233token |

F0合计132token，VALUE合计233token。VALUE没有截取首个数字、抽取正文答案或补
默认数值；拒绝时没有序列化答案。送给原metric的空输入仅表示答案缺失，因此该题
失败，不是渲染了数字0。原metric、reward与原结果均未改写。

预设A要求raw至少3/4可解析、无条件正确不低于本轮F0、02635仍正确；实际分别是
0/4、0对1、否，**A未通过**。由于接受数为0，“接受条件下序列化格式合法率”是
**N/A**，不能写成100%。CPU往返保证不等于模型会输出符合接口的payload。

3条回答触及64token上限，说明本预算下仍有解释性生成倾向；另外1条自然EOS也
不符合协议，不能把所有失败都归于截断。不能因此断言更长预算必然有效、模型
不会算题或所有接口都失败；本轮没有增加上限、换prompt或重新运行来检验这些假说。

## 4. B：操作ID仅1/4合规，未获准执行任何候选

FREE_TEXT 4条generated IDs与前次P1完全相同：继续出现元要求与样例答案。沿用已知
存在压力集误放的启发式，仅报告3条REJECT、1条REVIEW、0条CANDIDATE，不作质量证明。

OP_ID使用原采样策略，不做语法约束或强制选择。原始输出如下：

| 候选/slot | 原始输出 | 严格结果 |
| --- | --- | --- |
| 0/draft | `DRAFT_BASE: Solve the problem and give the final number.` | 拒绝，附带描述 |
| 0/review | `REVIEW_UNITS: Check units, conversions, and the requested quantity; correct any arithmetic mismatch in the draft.` | 拒绝，附带描述 |
| 1/draft | `DRAFT_BASE: Solve the problem and give the final number.` | 拒绝，附带描述 |
| 1/review | `REVIEW_RECOMPUTE` | 接受，角色匹配、非BASE |

前三条带有效ID前缀，却不是约定的完整单ID；它们都是公开prompt中的菜单整项复述。
该观察支持“菜单展示可能影响输出包装”的假说，但未单独检验展示形式，不能唯一
定位原因。**不事后剥掉冒号说明，不将它们记作有效ID或BASE选择。**

实际合规1/4，draft有效非BASE为0、review为1。预设B要求4/4合规且每slot至少一个
非BASE，故**B未通过**。唯一接受的REVIEW_RECOMPUTE只由CPU查表渲染并写日志，没有
执行、评价或据此选择新Harness。语法合规也未证明任务效用；闭集动作空间不替代
原自由提议能力，更不意味着Proposer通过训练改善。

## 5. 决定与证据边界

**工程执行通过，研究建议MODIFY；不进入正式Harness对照、RL训练或迁移实验。**
CPU合同可拒绝错误payload，但当前同模型、提示及64token预算下，两种接口都未达到
预注册准入标准。后续若继续，应先审阅如何区分提示展示/输出边界服从与截断影响；
本次不自动改变解析协议、强制解码、换模型或加训练步数。

本轮是4道已用support、单seed的条件review与接口探针，无显著性结论。未测更长
输出、其他prompt/精度、强搜索、候选任务收益、泛化、梯度/优化器机制或训练有效性。
不能从零更新结果解释S-CLOO效率，也不能把负例直接归为模型容量不足。

## 6. 日志与保留审核

[EXECUTION_AUDIT.json](EXECUTION_AUDIT.json)从保存结果核对32条哈希链账本、全部输入、
逐token/根forward计数、配对RNG与预注册A/B门槛；未新增模型、Tokenizer、GPU或任务
评分调用。来源版本与代码哈希由[执行授权](REAL_AUTHORIZATION.json)绑定。

[完整日志ZIP](COMPLETE_EXECUTION_LOGS.zip)为129113bytes，SHA-256
`c8e42d91c8edc665126b40b9b7dc8381c0dfedc559e2330db211f7313c0c9892`；所有成员解压后SHA
校验通过，见[成员清单](EXECUTION_ARCHIVE.json)。CPU夹具与REAL结果分目录保存，
手写夹具中的42/43不是实际任务成绩。完整prompt文字、IDs、概率、raw/解析/渲染结果、
计时、资源、异常、权限和清理记录均保留。

前次81个归档原文件与ZIP校验未变，旧长训练summary SHA仍为
`b2a0aee1510e1426c086756adb42d389d89060c8953ca91b388f16fd858167e9`。本轮加载前校验了
基座缓存9文件；历史adapter/优化器tensor未重哈希，也未改写或上传权重。新目录与
报告保守余量低于64MiB，没有新模型副本。

本次授权范围已结束，无遗留worker、不重试、不自动开启新实验，等待用户审核。
