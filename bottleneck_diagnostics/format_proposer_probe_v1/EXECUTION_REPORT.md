# 最小零更新诊断：格式与Proposer退化

**执行COMPLETE、无重试。工程收尾通过；研究建议MODIFY，暂不进入正式Harness对照或训练。**

同一Qwen3-1.7B、seed42、无adapter、NF4 double quant/BF16/SDPA，eval且全部参数
requires_grad=false。只执行批准的16个真实模型请求，0次反向、0次更新、0次付费API。
旧失败长训练没有恢复。本轮检验提示/格式干预，不能证明训练或信用分配算法有效。

## 准备、授权与可复现身份

新的[REAL_AUTHORIZATION.json](REAL_AUTHORIZATION.json)保存用户批准原文并绑定设计、
最终实现和执行scope；原待审方案、false授权模板及旧实验均保留，没有扩大预算。

- 设计SHA：`24c336beed4d31636ba432c45a30d4a0c9b650a6e1bb0a19078aacdd3a113b71`。
- 实现SHA：`fff4873458002f168ec4e026075c6eff97fc0e27315f8c266855ae679b880b95`，8个源文件见[IMPLEMENTATION.json](IMPLEMENTATION.json)。
- 执行scope SHA：`778dd1db3f744235bb23da323df6be337f60d415078d34a3654251fc14e569bd`，见[EXECUTION_SCOPE.json](EXECUTION_SCOPE.json)。

CPU集成先运行一次，34项通过，用时69.155秒：真实Tokenizer加载1次，无参数夹具
生成16次/127次forward，语言模型/GPU/真实宿主查询/更新/付费API均0。检查了原F0/P0
输入IDs精确复现、干预范围、两轴隔离、配对局部RNG、账本、空提议继续记录、技术
失败停止、forward限额和修复后的CPU收尾。见[CPU检查](CPU_INTEGRATION_RESULTS.json)。
CPU夹具结果不是GSM8K表现，不计入16个真实模型请求。REAL阶段另有1次Tokenizer
初始化和1次基座加载；**CPU准备/REAL各1次Tokenizer，合计2次**，分开披露。

加载前生成并封存全部16条输入。A仅review历史draft，B仅使用历史反馈；没有新draft、
query、子候选任务评价、Harness选择或teacher-forced概率回放。A的新结果不传给B。

## 预算、资源与终态

北京时间13:29:58.091开始准入计时，13:34:24.940结束，共**266.849秒**。CPU准备先于
该计时；REAL墙钟包括准入、来源/缓存校验、导入、加载、推理及收尾。15秒收尾预留
在900秒总预算内，没有加在预算外。

| 项目 | REAL实际 | 上限 |
| --- | ---: | ---: |
| 基座/Tokenizer加载 | 1 / 1 | 1 / 1 |
| review /Proposer /模型请求总计 | 8 / 8 / 16 | 8 / 8 / 16 |
| CPU数值评分 /概率回放 | 8 / 0 | 8 / 0 |
| 输入token /新生成token（含EOS） | 6596 / 799 | 32768 / 4608 |
| 根forward尝试 /实际喂入token | 799 / 7379 | 4608 / 37360 |
| backward /参数更新 /付费API | 0 / 0 / 0 | 0 / 0 / 0 |
| 墙钟 | 266.849秒 | 900秒，另最多10秒终止清理 |

6596+799−16=7379，与根forward日志相符。4608是固定输出预留，实际只产生799；
未将剩余额度补成更多请求。15次EOS、1次length结束；达到输出上限是可测结果，
没有重试或修改上限。

初始提交内存余量48.308GiB，运行32次采样最低40.789GiB，最终44.451GiB。最终宿主
查询最多10秒、只尝试1次并成功，controller_summary.json为COMPLETE。worker exit0，
监督器确认自有进程已清理，追加只读扫描没有本范围worker/launcher。原10毫秒失败
运行仍保留STOP_NO_RETRY，未被这次成功覆盖。

GPU为RTX4060 Ti、8188MiB。Torch峰值allocated约1.370GiB、reserved约1.963GiB；计数
在加载后重置，**不含加载瞬态或其他应用显存**。worker峰值RSS约4.152GiB。
16请求耗时合计77.724秒，约10.28输出token/秒；按全局墙钟约2.99token/秒。两者都
含prefill或导入/加载、逐token日志fsync等开销，不能当纯GPU吞吐。

## A：去掉占位符没有修好严格格式

F0/F1只改变review输出规则，题目、历史draft IDs和parent review指令不变。F0的
4个新回答generated IDs与历史review完全一致。继续用原唯一末行`#### 数值`与精确
有理数评分，没有宽松抽取、reward变化或事后给正文数字补分。

| support（gsm8k/train/） | F0合法/正确 | F1合法/正确 | F1观察 |
| --- | --- | --- | --- |
| 01444 | 否/否 | 否/否 | `140`后输出`#140#`，EOS |
| 03992 | 否/否 | 否/否 | `120`后反复井号/下划线，512token length结束 |
| 02089 | 否/否 | 否/否 | `1440`后输出`# # # # #`，EOS |
| 02635 | 是/是（7680） | 否/否 | `7680`后输出`#7680`，EOS |
| 合计 | 1/4，1/4 | 0/4，0/4 | 配对合法数/正确数均−1 |

F0有3/4字面`<number>`，F1降到0/4，但**消除占位符不等于满足答案协议**。F1产生
新的井号结构错误和一次重复生成，不能记作格式修复成功。F0共132输出token，F1共
544，其中512来自同一重复回答，不能只报占位符减少而漏报得分与成本恶化。

这是固定历史draft条件下review的一种措辞干预，不是完整两阶段pipeline效应。
只测4道已用于诊断的support和一种F1，不能推断所有格式方案都无效或模型不会数学；
正文中出现数值也不等于通过原严格合同。

## B：删句解除精确复述，没证明提议有用

P0/P1使用相同历史反馈及配对随机流，只删除指定句，保留原换行与其余输入。
P0的4次提议仍都为：`The instruction must apply to other questions; do not copy an example answer.`

| 指标 | P0 | P1 |
| --- | ---: | ---: |
| 原形式规则合法 | 4/4 | 4/4 |
| 精确文本/规范化文本/规范化ID唯一数 | 1 / 1 / 1 | 4 / 4 / 4 |
| 2个候选Harness的唯一数 | 1 | 2 |
| 精确复述被删整句 | 4/4 | 0/4 |
| 保存静态HEADER中至少8连续词复制 | 4/4 | 0/4 |
| 含支持答案7680 | 0/4 | 2/4 |

P1原文如下，概率为生成时受掩码、temperature1策略的整条序列概率（含EOS）：

| 候选/槽位 | 原始提议 | 序列概率 |
| --- | --- | ---: |
| 0/draft | `The replacement instruction is: "Preserve the fixed final-answer format."` | 0.019394 |
| 0/review | `The final answer is $ 7680 $.` | 0.238582 |
| 1/draft | `The replacement instruction is: "Provide the correct number for the TARGET SLOT."` | 0.005087 |
| 1/review | `The replacement instruction is: The final answer is 7680.` | 0.106936 |

删句改变了生成分布和唯一数，但内容仍有元要求、对TARGET SLOT的复述，以及直接
输出支持样例答案。7680本来就在允许的历史parent反馈中，**不是query/gold泄露**；
问题在于把样例答案写成新指导语。未执行这些子候选，不能声称它们提高了任务收益。

P0序列概率约0.996345/0.994943；P1所采序列概率下降，不等于完整策略熵或校准改善。
删句也改变提示语义，结果支持对该提示句的依赖，不唯一定位复制、精度或模型能力
机制。4种字符串及2个候选Harness不能自动解释为4种有用求解策略。

## 研究决定与明确缺失项

**工程GO，研究MODIFY；暂不进入正式Harness/RL对照。** 两轴分开后，A仍不能稳定
满足严格格式，B的字面多样性也没有成为已验证的通用数学指导语。下一项应先审阅
格式接口合同与提议语义/日志检查，不能把这些瓶颈与信用分配、AdamW历史或训练
步数混为一谈。本轮不改reward，不追加模型请求、种子或训练。

- 尚无独立人工盲评。[盲化待标注表](BLINDED_PROPOSALS_PENDING.json)的annotation为空。上文内容分析是助理已知arm后的文字审阅，不冒充人工盲评。
- 至少8词复制只扫描已保存的首个静态prompt片段，未完成动态payload的完整词串扫描。prompt IDs完整保留，没有为补分析再加载Tokenizer；静态0/4不表示完全没有提示复述。
- 未测P1候选任务收益、其他F1规则、跨seed方差、官方测试集、强冻结搜索或迁移；4题不支持显著性或普遍能力结论。
- 未新增概率回放、全词表熵、精度对照或梯度测量，也没有修复旧长训练的数值失败。0更新不能证明RL有效。

## 保存材料

[EXECUTION_AUDIT.json](EXECUTION_AUDIT.json)从保存数据核对计数、32条账本哈希链、配对
RNG和原始结果；未新增模型、Tokenizer、GPU或任务评分调用。旧真实探针29个归档
原文件和ZIP身份未变，旧长训练summary仍为SHA
`b2a0aee1510e1426c086756adb42d389d89060c8953ca91b388f16fd858167e9`。
未重哈希历史tensor内容，未改写或上传权重。

[完整日志ZIP](COMPLETE_EXECUTION_LOGS_20261114.zip)为141892bytes，SHA-256
`464396227feaf914b59c4813ae0d97a1b830327e8a60f7051befbd35c51594da`；成员逐一解压校验
通过，见[成员清单](EXECUTION_ARCHIVE.json)。CPU夹具与REAL输出分开命名；夹具“42”
不是模型表现。目录及报告保守余量远低于64MiB，无新模型副本。

本次范围已结束，worker已清理、无重试、不自动开始下一项实验，等待用户审核结果。
