# 真实任务能力与序列概率探针：2026-11-14

**决策：MODIFY，暂不进入正式真实 Harness 对照实验。执行终态为 STOP_NO_RETRY，训练保持停止。**

模型 worker 完成了冻结任务流程，但控制器在收尾遥测失败。本轮证明了此环境下
固定模型可以生成、评价并回放序列概率，未证明整个 REAL 控制流程通过，也未证明
Proposer 提议有用、组件归因有效或强化学习有效。历史训练、晨报、CPU检查及权重均保留。

## 授权、版本与实际预算

侧聊转达的用户原文为：“让主聊天继续做这个30分钟的真实任务能力探针，同一1.7B、
最多64个模型请求、不训练，失败就停止。完成后告诉我能否进入真实Harness对照实验。”
该授权的来源聊天、原文、任务书 SHA 与冻结 scope 摘要绑定于
[AUTHORIZATION.json](real_authorization_20261114/AUTHORIZATION.json)。原默认拒绝模板
未改写；本次是独立的新授权，不追溯修改夜间零GPU权限或失败长训练的终态。

冻结方案规范化 SHA-256：`1832a221ee2427d87bc3638e644fda4bc12965fb75d573850d9bc77894479544`。
36项来源文件、准备清单及原生模型9个文件身份检查通过，没有修改冻结实验实现。
Qwen3-1.7B revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`，seed42，NF4 double quant、
BF16、SDPA、eval、全部参数 requires_grad=false，无 adapter。实测显卡为 RTX 4060 Ti
8188 MiB；本轮没有改模型、解码、题目、奖励或评价合同。

| 项目 | 实际 | 上限 |
| --- | ---: | ---: |
| 基座/Tokenizer加载 | 1 / 1 | 1 / 1 |
| 支持/query/合计逻辑episode | 16 / 12 / 28 | 16 / 12 / 28 |
| Executor生成/Proposer生成 | 40 / 4 | 56 / 4 |
| 生成/原序列回放/高层请求合计 | 44 / 4 / 48 | 60 / 4 / 64 |
| 生成prompt/回放输入/合计输入token | 9551 / 2284 / 11835 | 122880 / 8192 / 131072 |
| 新生成token（含EOS） | 4755 | 28928 |
| 根forward尝试（含4次回放） | 4759 | 28932 |
| backward/参数更新/付费API | 0 / 0 / 0 | 0 / 0 / 0 |
| 全局执行秒数（含前置核验） | 702.224 | 1800，另10秒清理 |

北京时间12:27:29开始计全局预算，12:39:11结束。48是高层请求数，不是forward次数。
8个缓存命中来自候选1复用候选0的4个支持结果，以及selected=parent复用4个query结果。
缓存命中未补采样。全部44次生成均以EOS结束，最长208token，未触及512/64输出上限。
28个评分结果及全部请求、生成IDs、文本、RNG、逐token概率均保存。

## 整体失败及资源限制

首次人工内存查询余量56.45 GiB；控制器准入51.63 GiB，持续82次采样的最低余量
39.9899 GiB，超过运行停止门槛2 GiB。worker峰值RSS为4,357,116 KiB；这是进程RSS，
不是显存峰值。没有保存峰值GPU allocated/reserved或完整GPU利用率轨迹，不能补推。
初始桌面显存占用约1314 MiB；WDDM下各进程用量为N/A，仅核对到无项目/Python模型作业。

`gpu_supervision/supervisor.json`记录worker exit0、WORKER_EXITED_OK和
`confirmed_no_live_owned=true`。但冻结的`launch.py`在收尾调用`telemetry(.01)`，REAL分支
因此给Windows PowerShell宿主内存查询仅0.01秒，实际抛出TimeoutExpired。随后launcher
exit1，未写出controller_summary.json。详见[原始launcher日志](real_authorization_20261114/launcher.log)
与[EXIT.json](real_authorization_20261114/EXIT.json)。**这是终止性执行检查失败，不可改记为成功。**

未重试该查询、未重启worker、未修补冻结实现后重跑。收尾时的新鲜内存值缺失；
之前的82次成功采样不能替代它。只读审计另行核对了账本、预算和已保存结果，不能
事后免除运行失败。所有模型子进程已清理；最终只读进程扫描未发现本范围worker/launcher。
旧长训练summary的SHA-256仍为`b2a0aee1510e1426c086756adb42d389d89060c8953ca91b388f16fd858167e9`。

监督墙钟573.211秒；4755token除以此墙钟约8.30token/s，除以含前置核验的702.224秒
约6.77token/s。两者都含加载、导入、逐token日志fsync及遥测开销，**不是纯GPU生成吞吐**。
归档前运行/授权工件3,065,155bytes，无损日志ZIP255,639bytes，远低于128MiB预算；
没有新增模型副本或上传权重。

## 冻结任务表现

| 阶段 | Harness | 正确数 | 格式合法数 | 说明 |
| --- | --- | ---: | ---: | --- |
| support | parent | 1/4 | 1/4 | 原父指令 |
| support | manual | 0/4 | 0/4 | 固定人工指令 |
| support | candidate0 | 0/4 | 0/4 | 采样子方案 |
| support | candidate1 | 0/4 | 0/4 | 与candidate0相同，4个缓存命中 |
| query | parent | 2/4 | 3/4 | 独立于support的4题 |
| query | manual | 0/4 | 0/4 | 不用于重选 |
| query | selected | 2/4 | 3/4 | support选中parent，其缓存副本 |

support封存选择为parent，query开始前已持久化；没有按query换方案。selected与parent
的query相同是选择及缓存的结构性结果，不是一次额外独立重复。两个新候选的query
**没有评价**，不能把其support的0/4外推为query分数。

| query ID（gsm8k/train/） | parent | manual | selected |
| --- | --- | --- | --- |
| 06053 | 格式非法 | 格式非法 | 同parent |
| 01729 | 正确，27 | 格式非法 | 同parent |
| 02869 | 正确，80 | 格式非法 | 同parent |
| 02403 | 格式合法但答案错误，3780 | 格式非法 | 同parent |

这些8个support/query题来自已冻结pilot的官方训练集记录。query与support不重叠，
但不是官方测试集、任务族OOD或已证明无污染的泛化评价。4题query不支持效应显著性、
训练功效或稳定改进结论。评分是原定唯一末行`#### 数值`的精确有理数合同，不冒充官方EM。

## 提议与格式退化

4/4个槽位在原形式规则下合法，原始序列均为16token（含EOS），但**只有一种文本**：

> The instruction must apply to other questions; do not copy an example answer.

这与Proposer提示的HEADER中的一句文字完全相同；候选0/1的两个槽位都相同。
“形式合法”没有保证其提供了具体的数学改进指令，本轮也没有观察到有用的候选多样性。
没有事后增加语义过滤或把它记为原合法性检查失败。

35/40个Executor输出（含draft/review）含字面`<number>`。例如首道support的review
文字算出140，却将最终行写成`#### <number>.`，原评分因此判为格式非法。所有生成均
自然EOS终止，当前现象不能归为本轮输出长度截断。与此同时query有一个格式合法的
错误答案，所以**也不能把全部错误解释成格式问题**。未另换宽松评分抬高成绩；未测
更明确输出措辞的反事实效果，不能认定prompt是唯一原因或断言模型不会做题。

两种slot上下文下，该重复序列的记录logprob分别为−0.003662109375和−0.005069732666，
对应受掩码、temperature1、无top-k/p截断策略下的序列概率约0.996345、0.994943。
不同候选使用不同局部随机流，仍得到相同文本。4755个被选token日志中3498个logprob
在当前float32计算中恰为0。这些是当前解码与精度下的保存数值；没有完整词表分布、
策略熵、独立精度对照或校准数据，不能据此给出全策略熵或唯一数值根因。

## 原序列回放

4次回放各读取571token，共2284token，不产生新token。两次draft槽位的最大逐token
logprob差为3.8146973×10⁻⁶，序列差−5.7220459×10⁻⁶；两次review槽位分别为
1.4114380×10⁻⁴和+1.3351440×10⁻⁴。EOS、目标IDs、mask、长度与账本检查通过。
这按预定合同仅为描述性结果，没有事后设通过阈值，也不是PPO/反向训练数值准入。

## 是否可以进入正式对照

**当前不具备直接进入正式真实Harness或多seed RL对照的充分条件，建议MODIFY。**

1. 推理、固定任务评分、支持集封存和概率回放已实际运行；REAL控制器收尾仍失败。
   应在新的可审阅版本中修复10毫秒遥测合同，先做不加载模型的真实宿主遥测/截止时间检查。
   本次没有实施该修复，也不以“纯收尾问题”为由重开本次运行。
2. 需先区分输出格式服从与数学错误，并改善Proposer的有效候选多样性。下一项宜为
   单因素、固定题目、零更新的最小格式/提议诊断，先冻结比较合同、预算和停止条件；
   不直接把本轮0/4归因于组件信用分配或改奖励。
3. 训练有效性、Full/Sparse/Outcome等预算效率、强冻结搜索基线、多seed方差和迁移均
   未在本轮测量；0更新无法授权这些结论。正式对照的可完成组数和完整时间预算仍需实测后审阅。

本轮范围已结束，失败后没有重试；不恢复原六小时训练，也不启动下一项模型诊断或正式对照。

## 可复现材料

- [只读结果与请求账本审计](real_authorization_20261114/AUDIT.json)：重新核对保存数组/日志，未加载模型/Tokenizer、未新增评分调用。
- [完整无损日志归档](REAL_COMPLETE_LOGS_20261114.zip)：请求、原始输出、逐token trace、flow ledger、资源遥测、监督与授权材料。
- [ZIP成员SHA清单](real_authorization_20261114/ARCHIVE.json)：逐成员解压后重算校验通过，ZIP SHA为`fecb983840acff8614cc054876f5b4ca75237696cb77da27288caedff3f57036`。
- [原执行包装器](execute_authorized_20261114.py)、[只读审计程序](audit_real_20261114.py)；冻结实现和旧CPU结果未覆盖。

注意worker_summary中的COMPLETE只指worker流程；本报告与原始launcher共同保留整体STOP，
不得把只读审计PASS、worker exit0或清理成功替换为整轮执行PASS。
