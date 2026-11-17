# GLM新响应合同：真实验收与固定Harness对照

**真实接口验收GO；训练准入仍为MODIFY。** 新进程1.1.0完成16次真实API请求、8条draft/review pipeline；均满足glm-responses-final-message-v1，TLS有效、HTTP200、服务model=glm-5.3。0次重试、0本地模型加载/反向/更新。此前v1/v2/v3及接口修复结果未覆盖。

## 本轮协议与预算

承接用户“现在继续实验吧”，只运行PLAN.md提前限定的最小真实验收。沿用既有实验室GLM授权和配置，不读出、输出或硬编码key，不改TLS/代理/模型。使用原4道已见开发题和固定QUANTITIES+BASE选择，不新采样或训练Proposer。BASE+BASE为基线；只改变draft instruction一个组件。

16份渲染提示与旧版在相同draft输入下逐字匹配；真实review只接收新合同的final-only draft。reasoning及顶层output_text保存在响应审计中，不能进入数值解析或下游会话。CPU重放全部16份实际raw_response再次得到相同answer。严格数字解析器未改，不从说明文提取数字；gold仅本地评分，不发给API。

本轮16/16请求，8/8任务pipeline，正式耗时53.984秒，上限900秒＋5秒收尾；自建子进程退出已确认，未重启其他MCP会话。usage输入3733、输出1218、总计4951 tokens；其中服务记录reasoning tokens=589，包含在输出中。所有16次usage完整；cost均null，无法报告货币费用。每请求4096输出上限保持不变，未为错答案重试。

## runnable、格式与任务正确性分别统计

runnable/响应合同：16/16完成；最终review严格格式合法：8/8。下表正确率使用原gold，不能因完成执行而计为成功。

|Harness|严格格式|任务正确|成功率|描述性95% Wilson区间|
|---|---:|---:|---:|---:|
|BASE_BASE|4/4|3/4|75%|30.1%–95.4%|
|QUANTITIES_BASE|4/4|4/4|100%|51.0%–100.0%|

|题目|BASE最终消息|QUANTITIES最终消息|rescue|regression|
|---|---|---|---:|---:|
|gsm8k/train/01330|45|45|0|0|
|gsm8k/train/01438|10|5|1|0|
|gsm8k/train/03497|60|60|0|0|
|gsm8k/train/03610|1|1|0|0|

配对n=4，rescue=1、regression=0、净差=+25%。两侧exact McNemar p=1。区间和p值仅作小样本描述：这些是反复使用的固定开发题，非随机抽样总体，不能据此宣称显著、可重复或泛化收益。没有独立重复，因此无法估计每题每Harness的Executor方差，也不能给出相对噪声的可靠效应。

01438的BASE draft把制作当天算作day1，得到day4=10；review返回纯数值10。题目问制作后第四天，保留原gold=5，故记错。QUANTITIES返回5并记对。这次是最终答案内容的真实差异，非reasoning污染、解析放宽或网络缺失；不因存在语义解读差异更换gold或剔除任务。

## 与旧结果的关系

旧v3原主评分BASE3/4、QUANTITIES4/4保持不变；旧差异在01330，来源是reasoning与final拼接。旧保存响应的final-only离线诊断两组4/4，是另一分析口径，不能覆盖历史主分或作为本轮独立重复。

本轮同样3/4对4/4，但错误转移到01438，不能用相同汇总数宣称复现同一个rescue。本轮01330两组均45。旧v3的01438 BASE final为5，而新批次为10：说明不同运行可出现差异，但新合同也改变了传给review的draft内容，故不能把跨协议差异全部归因于服务随机性。应在同一新协议下做预定重复。

## 能否开始RLOO

尚不能。本轮只有两个固定Harness的接口验收，没有on-policy候选组、Reward/Advantage/Log-probability训练日志或梯度更新。RLOO有效梯度、非零Advantage比例、RLOO优于未训练Proposer、GRPO同预算对比均为未测，不能将一个rescue虚构成RL训练信号。本轮没有新Proposer生成，无法证明模型学会利用GLM反馈。

No-op/Random Valid Patch/Untrained Proposer的完整可学习性pilot仍未完成。没有第二次Harness修改：draft→review是Executor两阶段，不是Two-step Harness Intervention；本轮无法判断局部最优或两步额外收益。

协议限制仍包括研究评审system、角色文本化、4096输出cap、不可控解码seed/temperature及模型alias版本；不能与旧Qwen原512/64 greedy做严格同成本能力比较。BASE始终先执行、固定小题集和无重复也限制因果解释。

## 后续最小工作与复现

优先补同协议重复性诊断，见NEXT_PILOT.md：建议4题×2固定Harness×3次完整重复=24条pipeline、48次API、15分钟、0训练，预定平衡顺序；这是待独立分配预算，未启动。即使观察到稳定案例，也仅允许规划完整奖励可学习性pilot，不能直接宣称ACL级方法贡献或扩大训练。

CPU检查：node test_cpu.mjs；WSL .venv-round1/bin/python analyze.py --cpu。真实执行：node run.mjs；评分：WSL Python analyze.py；审计：node audit_live.mjs 与 WSL Python finalize.py。文件排他创建：复跑必须复制源码到同层新目录，不得复用已含RUN_PLAN/结果的目录。已有bridge、CA和授权实验室额度为真实请求前提。

本轮CPU集成：16份旧提示逐字比较、4个真实依赖假transport端到端场景（成功/截断/网络错误/格式错误）、严格评分与缺失数据测试通过，0真实CPU API调用；真实16份raw-response及prompt重建审计通过。138个历史已发布文件哈希保持不变。所有请求、逐候选固定修改、两阶段结果、单独推理、usage及完整响应位于EVENTS.jsonl、RESPONSES.jsonl、TRANSPORT.jsonl；汇总见RESULTS.json。

**结论：接口已可用；现有数据不足以证明Harness稳定改善，更不足以证明RLOO有效。最值得解决的是同协议下修改收益相对执行波动的可辨识性。到达16次预算后停止，无追加请求或训练。**
