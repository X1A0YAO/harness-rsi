# 预算日志与真实task ID绑定：CPU合同检查

**PASS_CPU_JOURNAL_CONTRACT_ONLY。** 一次stdlib进程完成6组边界检查，全部通过，
没有模型、Executor、verifier、GPU、训练或付费API。16个receipt均为手写模拟
调用，不能计入真实任务结果。旧contract_v1源码/结果保持不变。

## 修补的两个具体缺口

第一版只检查调用者声明的split标签。现在Registry绑定已冻结候选manifest的
SHA及真实task ID：把OOD/IID query ID标成train，或交给训练Proposer上下文，
都会在预留/调用前拒绝。两个组件请求同时形成不可变bytes副本，调用者后续
修改原context不会改变已记录请求。它仍不能检测反馈文本是否暗含被复制的query
信息，也不证明实际模型采样独立；实际runner尚未实现。

第一版事件列表包含可变共享字典。新日志在操作返回前写独立完整状态快照，
flush并调用fsync，包含sequence、previous hash、registry身份和资源计数。
预算由所有receipt重新推导：未完成/失败保留最坏token额度，只有实测完成释放
未用输出，缓存仍计逻辑episode。读回每条快照都检查守恒，不依赖最后一行自称的
计数。整数receipt键先统一为JSON字符串，12条receipt测试覆盖了两位编号排序。

## 实际验证

| 边界 | 结果 |
| --- | --- |
| query真实ID伪装train、caller修改context |拒绝跨split；已生成请求不变 |
| 调用前预留已落盘、两阶段完成及缓存 |计数匹配；旧快照未被后续修改 |
| pending/failed恢复 |保留5个未知输出token上限；仅只读，不重启调用 |
| 已存在journal的新writer |拒绝 |
| 尾部撕裂、hash不符 |拒绝，不自动截断修复 |
| 重算hash但更改预算计数 |receipt守恒检查拒绝 |
| 注入fsync错误 |writer进入停止状态，后续start拒绝，预留保留 |
| 12个连续receipt |hash链和资源计数可读回 |

冷两阶段加一个缓存episode的夹具总计2个逻辑条件、2个模拟调用、输入10、输出6。
全部快照、故意损坏的测试副本及哈希保留在test_artifacts，见
[RESULTS.json](RESULTS.json)与[cpu.log](cpu.log)。损坏副本用于预先声明的拒绝测试，
不是实际实验记录损坏。

## 边界仍然存在

这是单writer的完整快照原型，日志空间随状态增长；尚未证明大训练预算下的存储
效率。fsync调用和错误注入没有模拟真实断电、文件系统掉盘或多进程并发。hash链
用于完整性检查，不阻止有权限者重写整个链。恢复函数只读，不会据文件状态认定
worker已退出或自动重跑未完成调用。

当前依然缺少真实模型/adapter隔离、tokenizer上限、实际两次Executor调用、吞吐和
checker有效性。故不把这次PASS当作真实实验runner已就绪或夜间GPU授权。下一步
继续明确判分环境缺口与总预算方案；原模型/优化器失败均不重试。
