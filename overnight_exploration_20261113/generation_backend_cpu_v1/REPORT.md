# 生成后端核心：CPU概率、KV与日志验证

**一次CPU验证通过60项控制；20次参数为空的脚本callable调用。没有语言模型/
tokenizer加载、CUDA初始化、实际模型forward、backward或训练。**

本项把实际生成所需的手动采样循环和Qwen兼容forward桥接写成代码，不使用
HF generate的隐含默认参数。仍不提供加载模型/启动GPU的入口；没有调用付费API。
执行23.22秒，峰值RSS约476.29MiB，低于预注册
1536MiB；8GiB仅为动态库映射的虚拟地址空间上限。worker/launcher均exit0，无重试。

## 已具体化的实现

- `TorchProvider`只接受外部已加载、eval且全部参数冻结、无adapter的callable。
  本地Qwen3源码确认支持cache_position/position_ids及logits_to_keep=1，避免prefill
  对全部输入位置投影整词表；源码SHA与4.57.1版本已固定，没有执行Qwen。
- 每请求past=None开始，首步完整prompt、后续单token，显式all-one attention mask
  与连续位置；只取最后一步logits。请求结束/失败均释放本后端持有的past引用。
  不在角色间复用KV，不调用全局empty_cache。CPU弱引用检查不能证明真实CUDA
  allocator或模型内部没有保留内存。
- logits先转float32，屏蔽固定ID后用同一logsumexp分布打分/采样。Proposer为
  temperature1/top_p1/top_k0及独立Generator，Executor masked greedy；原始EOS
  包含在计费和动作序列score中。没有长度平均logprob或遗漏终止选择。
- 通过stream身份派生固定seed；请求内fork Torch全局RNG，记录CPU/可用CUDA及局部
  RNG状态/哈希，结束校验全局状态恢复。CPU测试实际只走CPU分支，不证明CUDA
  RNG或Qwen数值可重现。设备必须明确，CUDA分支不在本轮启用。
- 输入/策略/任务ID/上限与预期不符时在callable前拒绝；非有限允许logits、写盘
  或缓存长度错误毒化后端，拒绝继续。deadline只在步骤间检查，不能中断挂死
  kernel；全流程含加载的外部watchdog仍缺，不能把它当硬时限完整实现。

## 数学与固定控制

以六维CPU logits检查三个允许项权重1/2/3，另三项虽占主导也被屏蔽。float32
logprob与标量float64参考的最大观察差2.17e-08，
低于预注册5e-7；BF16输入按其已舍入实际值比对，不假装恢复原始理想logits。
这是小词表固定数值检查，不是151936维Qwen分布或所有kernel的误差上界。

| CPU夹具 | 接受请求 | 脚本callable调用 | 终态拒绝后续请求 |
| --- | ---: | ---: | --- |
| first_eos | 1 | 1 | 无需停止 |
| length_stop | 1 | 3 | 无需停止 |
| stream_replay | 4 | 14 | 无需停止 |
| wrong_top_k | 0 | 0 | 是 |
| actor_query | 0 | 0 | 是 |
| wrong_EOS | 0 | 0 | 是 |
| actor_cap65 | 0 | 0 | 是 |
| padding_input_ID | 0 | 0 | 是 |
| expired | 0 | 0 | 是 |
| nonfinite_in_Engine | 1 | 1 | 是 |
| trace_begin_failure | 1 | 0 | 是 |
| trace_step_failure | 1 | 1 | 是 |

EOS首步只用一次callable；长度停止没有多算一步。采样流A在插入另一流/greedy
请求后重放，生成ID与logprob相同，局部RNG起止哈希一致。脚本callable故意消耗
全局torch.rand，fork仍恢复CPU状态。请求均从冷KV开始，位置/mask/cached长度吻合。
无参数fixture不属于预训练模型，20次调用不能写成20次真实模型诊断。

固定策略/权限负控、过期deadline均在forward前拒绝。NaN后的Engine集成负控
保留512输出token预留，status=failed_unknown_usage；终态API拒绝不再执行callable。
请求/逐token日志失败也停止，不凭已知部分用量退款。这些都是一次CPU测试内的
预注册故障注入，不是重跑旧失败或增加实际模型尝试。

## 完整日志与仍缺的真实验证

新增`LoggedFeedbackRenderer`在新子提议前将完整shared上下文及截断stats持久化，
不再只保留hash；写入失败不返回可供采样的context。它另存包装器，不改反馈v2。
后端保存请求开始、逐token、结束/失败、局部与全局RNG状态及计数；日志fsync
本身有开销，未来端到端成本应包含它，不用CPU耗时预测GPU吞吐。

只读审计没有导入Torch：核对所存RNG状态hash、采样流重放、选中token标量概率、
KV长度/位置以及失败账本，未再次调用任何后端。15个完整日志成员以
无损gzip/tar保留，逐成员SHA通过。磁盘完全不可写或断电仍可能留下部分日志，
外层持久预留用于保守记账，不声称真实断电恢复/并发已经验证。

**GO：CPU生成核心与日志合同。MODIFY：还缺真实Qwen/QLoRA的logprob、KV、GPU RNG/
显存/吞吐验证，以及宿主准入、一次加载、owned进程watchdog和明确GPU预算。**
**STOP：今夜模型/GPU/训练，所有原失败自动恢复。**

当前没有真实GSM8K/IFEval模型分数、RL/多seed结果或迁移；完整ACL目标仍未达成。
下一步仅准备这些准入/加载/监督代码与可审核预算，不自动启用真实后端或扩大规模。

[计划](PLAN.md)、[后端](decoder.py)、[共享日志包装器](logging_feedback.py)、
[来源接口SHA](SOURCE_CONTRACT.json)、[CPU结果](RESULTS.json)、[独立审计](AUDIT.json)、
[完整日志包](execution.tar.gz)、[成员hash](LOG_ARCHIVE_MANIFEST.json)、[原始stdout](cpu.log)。
