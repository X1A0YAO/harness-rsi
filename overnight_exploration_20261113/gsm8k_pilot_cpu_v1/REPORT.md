# 零训练能力预检的CPU编排实现

**一次CPU检查通过42项控制；194次模拟生成、91次合成评分，9.36秒。真实模型、
tokenizer、GPU、Executor和训练均0。没有运行GSM8K模型评测。**

本项把上一轮28episode/60请求设计落实成可审阅的编排代码，而不是再写一个训练
想法。只用手写UTF8字节codec、脚本化答案和合成标签验证控制流；真实数据仅用于
8个实际候选ID/公开question字段检查，不把脚本输出当成这些题的模型表现。

## 实现范围

`protocol.py`冻结两条父/人工指导文本、公共`#### <number>`输出合同、GSM8K候选
前4support/后4query的实际ID映射、独立槽位接口及分段模板。原题可重建，完整ID
表示与实际Qwen长度仍需下一项tokenizer检查。Proposer接收自然语言父文本、同一
支持问题前缀/父最终输出前缀及正确性bit；没有gold标签字段或query内容。父输出
可能自然等于正确值，这不算额外泄露gold解答。没有把数字token列表误当父文本提示。

`runner.py`先评价父支持轨迹，同时冻结四个不可变提议请求再调用后端；每请求
记录独立stream标签、完整实际输入与采样设置。各槽位只按自身输出判断合法，
原始生成序列/logprob与有效canonical槽位都保存。四次生成后少于两项合法则停止，
没有联合筛选、重采样或cache省下预算后的扩展。stream标签只证明调度身份，
不证明真实GPU随机流已正确恢复/隔离。

EOS在原始输出计费与Proposer序列score中保留，只在转入有效槽位/第二阶段时移除
最后一个EOS。非末尾EOS、其他控制ID、未知终止类型、长度/测量不一致均停止。
模拟logprob是预设常量，用于验证保存/求和含EOS；**不是实际模型归一化概率验证**。

复用冻结contract_v2持久账本，不改旧模块：调用前资源预留并fsync，完整输入也
先写盘，再允许后端调用。成功才以测量输出替换预留；失败未知用量仍按最大输出
收费。输入写盘失败则留reserved receipt且后端0调用。查询在选择结果成功fsync
之后才开放；task-ID权限和选中状态检查先于完整episode缓存查询。缓存不存判分，
命中仍增加逻辑episode并重新执行合成评分，未给选择/预热免费费用。

## 固定控制结果

| CPU夹具 | 模拟调用 | 合成评分 | 未完成/未知receipt |
| --- | ---: | ---: | ---: |
| complete | 60 | 28 | 0 |
| query_swap | 60 | 28 | 0 |
| ties_and_cache | 52 | 28 | 0 |
| query_denial | 0 | 0 | 0 |
| low_validity | 12 | 4 | 0 |
| backend_fail | 1 | 0 | 1 |
| usage_mismatch | 1 | 0 | 1 |
| control | 1 | 0 | 1 |
| insufficient_budget | 7 | 3 | 0 |
| request_write_failure | 0 | 0 | 1 |
| expired_deadline | 0 | 0 | 0 |

完整流程恰好28逻辑episode/60模拟请求；query中选中候选比父更差也不会倒选。
交换query文本/标签仍保持支持选择和四个提议输入完全相同。平局优先父，重复
query命中4次缓存后只有52请求，但未多采样/补题。低合法性时12请求后停止；
少预算时第8次后端调用前拒绝。到期负控在第一次推理前拒绝。

backend/计量/控制ID三类故障均保留512输出预留，终态后重复API调用负控被拒绝，
没有新增后端调用。这些是固定CPU故障注入，**不是实验失败后重试，也不是新的
GPU尝试**。实际原长训练/优化器失败保持原终态。

独立审计不导入编排器或后端：重读全部journal，逐行核对sequence/hash，重新从
receipt导出资源守恒，再用原始请求和返回ID长度核对输入/含EOS输出/序列score。
全部194次调用、91次合成评分均对上，共191个完成receipt、
4个预期故障保留receipt。没有为审计再次运行模拟后端或评分。

## 不等于真实能力预检通过

手写字节codec与Qwen分词不同，不能据此声称GSM8K输入都在2048内，也不套用旧
IFEval839上界。尚无真实backend、GPU准入/全局含加载watchdog、实际mask-normalized
序列概率、采样随机流/KV隔离、模型输出质量或吞吐结果。没有LoRA、训练或迁移。
持久账本仍是单写者快照，不宣称真实断电/并发经过验证。

下一可行离线动作是用现有Qwen tokenizer对本次GSM8K专用模板、全部候选ID及支持
反馈最大片段做一次有界CPU输入检查；之后再补实际生成后端及可核查的概率/资源
门槛。当前不提供可直接启动GPU的命令，不将模拟PASS改成今晚GPU许可。

**GO：离线编排合同。MODIFY：真实tokenizer/生成后端及准入仍缺。STOP：今夜GPU、
模型加载/训练与所有旧失败自动恢复。完整ACL目标仍未达成。**

所有执行目录原件留本地；[完整无损日志包](execution.tar.gz)保留
32个文件，逐成员SHA与原件一致，见[manifest](LOG_ARCHIVE_MANIFEST.json)。
包中complete/query_swap等分数都是明确的CPU合成夹具。公开文件包括计划、源码、
PREPARED、RESULTS、cpu.log、exit_code与本次只读AUDIT，不上传模型/adapter/数据缓存。
