# 两槽位Harness与预算合同：CPU原型检查

**PASS_CPU_CONTRACT_ONLY，不是可直接执行真实实验的runner。** 一次stdlib测试进程
完成8组边界检查，exit0；未导入Torch/Transformers，无网络、模型、GPU、训练或
真实任务判分。所有输入都是手写夹具，不是IFEval成绩或训练样本。

通过的边界包括：

- 9个两槽位文本组合中，恢复某槽位不依赖该槽位新提议的文本，另一个修改保留。
- 未声明的运行参数修改、空文本及NUL输入拒绝。
- 两个组件请求共享同一父上下文hash，采用不同stream标识；query阶段及额外
  新组件字段拒绝。此元数据约束不是采样独立性的统计或运行时证明。
- 缓存键对基座、量化、tokenizer、解码、任务内容与checker变化敏感；启用actor
  adapter的Executor身份和把query当selection拒绝。
- 调用前预留最坏输出token；预算耗尽在start前拒绝。只有实测完成才能释放未用
  输出额度，失败保留完整预留，不把未知资源误报为零。
- 必须有draft/review两个完成阶段；重复receipt/阶段拒绝。缓存命中仍计逻辑
  episode，真实计算与逻辑评价条件分账。

夹具中一个冷episode和一个缓存episode共计2个逻辑条件、2个模拟调用，完成实测
token为输入10、输出7；模拟失败保留5个输出token的上限。它们都是合同单元，
没有对应真实推理。完整检查与源码SHA见[RESULTS.json](RESULTS.json)，日志见[cpu.log](cpu.log)。

## 接真实runner前仍须处理

当前Ledger是可信单进程内部的内存原型，事件对象含共享可变字典，并不是不可变、
持久化或抗篡改日志。必须在外部调用之前持久写入独立事件快照，并验证重启/部分
失败后的守恒，才能用于正式预算审计。此测试没有覆盖崩溃恢复或并发。

访问控制目前检查声明的phase/split标签；接入数据时还必须对照冻结manifest核对
真实task ID，不能信任调用者把query ID标成train。采样stream标识也不能替代
实际生成调用审计。没有tokenizer的文本字节上限不是64token策略约束。

Executor adapter实际禁用、基础权重恒定、两次生成、缓存命中身份与版本、token
计数等都需要以后在真实runner中验证。当前没有实例化或导出这样的runner，不能
把本原型测试通过当作模型执行许可或环境能力结果。
