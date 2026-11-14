# 待审核：输出格式与Proposer退化的最小零更新诊断

**仅方案，尚未加载模型；当前授权false。建议先审阅，不启动真实Harness对照或训练。**
收尾修复的[22项CPU检查](../telemetry_closeout_v2/REPORT.md)已通过；下一项worker与
prompt/账本集成尚未实现，不能声称已通过GPU执行准备。拟保持同一1.7B、单seed42，
最多16个模型请求、15分钟、0次更新。审批不恢复旧失败实验，也不增加付费API。

## 要区分的两件事

上次parent query为2/4，manual为0/4；35/40个Executor输出含字面`<number>`；
4个Proposer槽位都复述同一句HEADER文字。自然EOS结束且最长208token，未触及输出
上限。这分别提示格式服从与提议退化的问题，不能用低得分直接归因于归因算法或模型
总体能力。本轮将两条干预分开，禁止把新格式结果馈给Proposer。

| 轴 | 固定输入 | 唯一干预 | 新模型请求 |
| --- | --- | --- | ---: |
| A：最终格式 | 原parent的4道support、原draft IDs、parent review指令、评分和greedy解码 | F0原输出规则 / F1更明确的规则 | 4题×2=8次review |
| B：提议退化 | 原parent/support反馈、ACTOR_SYSTEM、slot、seed与局部随机流、采样参数 | P0原HEADER / P1只删除被复述的那句 | 2候选×2slot×2=8次提议 |

不重新生成draft，不做子候选任务评价，不选择新Harness，不读取新query，不增加概率
回放请求。总共16次生成；8次CPU数值评分不是模型请求。保存生成时的原序列概率，
不扩成精度/词表熵/强化学习诊断。

## A：固定旧draft，只改变review末行措辞

固定旧support顺序：`gsm8k/train/01444`、`03992`、`02089`、`02635`。
旧draft与review receipt为0/1、2/3、4/5、6/7；IDs、原review prompt和来源均已哈希绑定。
每题执行F0再F1，各冷KV、greedy、最多512新token。原draft不清洗、不替换占位符。

F0逐字保留：

```text
End with one final line: #### <number>. No text after it.
```

F1只替换该规则，不给示例数值或gold：

```text
End with exactly one final line containing four hash signs, one space, and the computed numerical answer. Write the actual number, not placeholder words or angle brackets. Put no text after that line.
```

模型加载前应验证F0实际prompt IDs逐题等于历史review prompt；F1除规则所在静态尾段
外的IDs完全相同。两臂使用同一个固定draft及review guidance。8个新回答按原唯一末行
`#### 数值`、精确有理数评分，不引入更宽松抽取或更换reward。

输出逐题格式合法/数值正确、字面占位符、EOS/length、token数与配对变化。格式改善
且正确数改善支持“措辞对固定draft的末行输出有影响”；格式改善但仍答错则暴露
剩余数学错误。F1无改善只能说明这次措辞不足，不能认定模型无能力。
这是**固定历史draft下review的条件效应**，不是重新运行两阶段pipeline的因果效应；
不得将其扩写成端到端能力或统计显著性。

## B：冻结旧反馈，只删除一句提示

原`shared_context`、parent槽位与4个support反馈在运行前冻结，绝不使用A的新输出。
P0 prompt IDs必须逐字节重现历史4次Proposer请求。P1仅从HEADER删除下句文字，
**保留原换行与其余分隔结构**，不改角色、其他措辞、payload、槽位或反馈截断规则：

```text
The instruction must apply to other questions; do not copy an example answer.
```

顺序为candidate0 draft P0/P1、candidate0 review P0/P1，再candidate1同顺序；同一配对
使用历史对应stream_id和相同局部Generator初态，temperature1、无top-k/p截断。
各请求冷KV；随机提议不因输入相同缓存。不同候选保持原来的不同随机流。

每臂记录4个原始提议：原形式合法率、精确文本/规范化ID唯一数、2个候选Harness的
唯一数、原句复述率、是否转而复述其他长提示片段（至少8个连续词）、结束原因与
生成logprob。精确匹配和规范化文本要分别保存，不能只报去重后的成功样本。

事后隐藏P0/P1标签逐条人工注释：是否包含可执行的数学求解/核验步骤，还是仅复述
“应该泛化/不要抄答案”等元要求；保留全部原文和标注依据，不用付费judge。
这项语义标注只作诊断，不参与选择或启动更多推理。删句后文本变多样，只支持对
提示句的依赖；删句也改变了提示语义，不能唯一证明复制机制。不同文本不等于有用
Harness，且本轮不评价这些候选在题目上的收益。

## 预算：单次、不能用未耗额度补采样

| 项目 | 硬上限 |
| --- | ---: |
| 模型/Tokenizer加载；seed | 1 / 1；42 |
| review /Proposer /总生成请求 | 8 / 8 / 16 |
| 原序列teacher-forced回放 | 0 |
| CPU任务评分 /条件review episode | 8 / 8 |
| 单prompt /review输出 /Proposer输出 | 2048 / 512 / 64 token |
| 生成输入 /新生成token（含EOS） | 32768 / 4608 |
| 根forward尝试 /实际喂入token上界 | 4608 / 37360 |
| backward /参数更新 /付费API /新增模型副本 | 0 / 0 / 0 / 0 |
| 全局墙钟（含准入、校验、加载、收尾） | 900秒 |
| 总墙钟内收尾预留 /终止清理宽限 | 15秒 /最多10秒 |
| 新工件（含日志、归档和4KiB终态预留） | 64MiB |

生成上界为8×512+8×64=4608，输入上界为16×2048；KV增量实际喂入上界为
32768+4608−16=37360。15分钟是停止上限，不是完成预测。worker在原总deadline−15秒
前结束，不能把预留加到总预算外；清理宽限仅用于终止已拥有的进程，不继续推理。

同一缓存Qwen3-1.7B revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`，NF4 double
quant、BF16、SDPA、eval、无adapter。当前宿主RTX4060 Ti 8GiB；不CPU offload，不换
模型、精度、解码或扩大题目数。范围与来源见[PROPOSED_SCOPE.json](PROPOSED_SCOPE.json)。
当前scope规范化SHA为`24c336beed4d31636ba432c45a30d4a0c9b650a6e1bb0a19078aacdd3a113b71`。

## 停止条件与解释规则

1. 来源/缓存/软件身份、F0/P0原始IDs、非干预片段或配对随机流校验失败，立即STOP，
   不加载/不继续模型；Tokenizer阶段若发现任何prompt超过2048，不裁剪、不换题重试。
2. 仅在新鲜Windows提交余量至少12GiB、GPU身份与占用可核对且无重复worker时加载。
   运行中余量低于2GiB、遥测未知/超时、OOM、非有限概率、错误mask/位置/IDs、账本
   不一致、持久化失败、超预算或超时立即STOP_NO_RETRY；保留已完成及未完成请求账本。
3. 采用修复后的收尾合同：本地大小检查不启动宿主查询；最终宿主查询最多10秒，
   剩余不足10秒则停止，不能使用旧遥测或沿用worker成功来宣告整轮通过。
4. 重复、提示句复述、格式非法、空提议或语义无用是待测结果，**不重采样、不按结果
   改prompt或提前筛选**。本轮不执行子候选，因此不沿用旧主流程“少于2/4合法即停止
   后续子候选推理”的门槛；所有16个固定请求只受上述工程/资源失败条件中止。非法
   token、控制符、非有限值等技术合同失败仍立即停止。这一差异需在新授权中认可。
5. 不按4题结果做效应显著性或自动进入RL判断。A改善与B退化可同时成立；A不改善也
   不排除更好的格式方案。无论结果如何，都不自动启动真实Harness、多seed训练或
   全词表精度对照。失败停止且不重试，部分结果与缺失项原样报告。

## 必须补充的日志与实施前置项

保存版本/授权/来源哈希、全局与worker deadline、完整prompt IDs及片段差分、固定draft
与反馈哈希、stream/RNG前后状态、每请求arm/题目/slot/序号、根forward尝试、逐token
ID与选中logprob、实际输入/输出费用、文本/格式/数值结果、全部提议及重复标记、
每请求起止时间、宿主遥测、GPU allocated/reserved峰值（若可读）及错误、清理与完整
controller终态。无法获得的资源指标写缺失，不把端到端吞吐当纯模型吞吐。

[当前设计检查](DESIGN_CHECKS_V2.json)只验证47项来源身份、旧请求/stream快照和预算
算术，没有加载Tokenizer，因此**尚未验证F1/P1的真实token拼接**。待审核后先实现
新worker与独立run目录/锁，完成renderer、配对隔离、资源账本、输出失败与截止时间
的CPU集成检查，并把实现哈希加入执行scope。若用户批准按此方案执行，将把该批准、
最终代码哈希和CPU检查绑定留档；若实现改变已批准的预算或干预，则需重新审阅。

当前[授权模板](AUTHORIZATION_PENDING.json)仍为false，没有GPU入口或后台作业。
旧实验的失败状态、数据和权重均不变。本次提交到此停止，等待用户审核。
