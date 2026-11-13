# 预热旁路隔离与Windows提交内存证据 — 2026-11-13

**跳过预热后实际权重加载仍OOM；本次已停止。四次模型加载失败附近都出现Windows
虚拟内存不足事件2004，系统提交量达到上限的约99.64%。** 这是新发现的明确宿主机
资源限制；不能继续仅凭“GPU空闲6GB”认定运行环境足够，也不把它误写为已通过干预
实验证明唯一根因。模型前向、收益监控、反向和训练更新均为0。

## 本次有限隔离

依据已核实的[小规模授权](../../paper/AUTHORIZATION_UPDATE_20261113.md)，执行前冻结
PLAN.json（SHA256 `45103d265feaab30c60b2be5f1a3ef30f4cce98b026d7d0d3df43667d10ad020`）。
预算为原生副本模型加载1次，成功后最多8个无梯度前向，600秒上限及30秒终止宽限。
没有安装依赖、更换模型、调整量化/LoRA/训练参数、改变分配器、调用付费API或下载。

唯一干预是把可选caching_allocator_warmup临时替换为记录日志的no-op；跳过次数为1，
随后恢复原函数。依赖文件、原始模型初始化代码和已有实验记录均未修改。9个模型
文件的字节哈希重新核对通过。新包装代码仅做语法检查，未把它误报为GPU预验证。

加载越过预热，进入首个权重分片，再在以下位置失败：

```text
create_quantized_param
→ bitsandbytes.nn.Params4bit.to
→ _quantize
→ self.data.contiguous().to(device)
→ CUDA OutOfMemoryError: request24MiB
```

异常记录CUDA free约6.03GiB、Torch allocated约840.56MiB、reserved未用部分约25.44MiB。
原始堆栈保存在[driver.log](launcher/driver.log)。未产生成功初始化结果或策略概率表。
wrapper和工具会话均退出1，进程已核实结束，超时未触发，没有重试。
因此**预热旁路不是已验证修复，且失败并非只发生于预热那一次大申请**。

## Windows事件提供的新证据

实际运行期间的Windows计数器快照为：提交72011264000字节、提交上限74296348672
字节，剩余约2.13GiB。该快照不是峰值。随后从System日志读取到更接近失败时刻的
Resource-Exhaustion-Detector事件2004，其SystemInfo记录如下（北京时间）：

| 时间 | 对应加载事件 | 已提交 / 上限（十进制GB） | 剩余提交额度（MiB） |
|---|---|---|---:|
|17:35:01|首次加载随后SIGBUS，约12秒后进程退出|74.028 / 74.296|255.484|
|17:51:27|原生路径预热OOM|74.028 / 74.296|255.574|
|18:11:48|带精确请求记录的预热OOM|74.033 / 74.296|250.859|
|18:24:00|本次旁路后量化权重搬运OOM|74.030 / 74.296|254.367|

原始事件描述均为Windows诊断虚拟内存不足，并列出vmmemWSL等进程；不据这个
“最大进程”列表认定某个程序是故障源或擅自终止它。事件的原始描述、抽取的
SystemInfo和快照分别保存于execution/windows_resource_events.json、
windows_commit_events.json及windows_memory_snapshots.jsonl。审计重算占用率和余量。
四个事件还显示有约6.6–7.4GB物理内存未被使用：物理空闲不等于有足够提交额度。

Microsoft说明，系统commit不能超过commit limit；该上限由物理内存与分页文件
共同支持，分页文件当前实际使用率也不能单独代表可继续分配的额度。
见[官方分页文件说明](https://learn.microsoft.com/en-us/troubleshoot/windows-client/performance/how-to-determine-the-appropriate-page-file-size-for-64-bit-versions-of-windows)。
这为本机事件的解释提供背景，不是对具体CUDA失败的独立因果证明。

本机AutomaticManagedPagefile=true，当前C盘分页文件约38399MiB。检查时C盘约55GB、
D盘约508GB可用；没有更改分页文件、关闭应用、重启WSL或重启Windows。程序退出后
提交量下降，但不足以说明下次完整加载时也有余量。进程private bytes之和与系统
commit不是同一计数范围，不用二者差值宣称未解释的“内存泄漏”。

## 结论和恢复条件

建议 **STOP追加GPU加载，MODIFY运行资源条件**。当前最有证据的优先问题是宿主机
提交额度接近上限，而非已证明的模型容量不足、权重损坏或分配器开关错误。原生
文件路径、独立分配及预热旁路均不能消除资源限制；不要继续无界试参数。

下一次模型尝试前新增只读检查[check_host_memory.ps1](../check_host_memory.ps1)：
要求Windows提交余量至少12GiB，否则不准入GPU加载。12GiB是结合已观察到的WSL
内存增长和GPU需求留出余量的**保守工程阈值**，不是实验证明的最低要求，也不保证
成功。真正恢复验证仍应保留原配置、记录宿主机峰值，并核对初始策略。

可通过减少当前工作负载提交量，或审阅后调整分页文件容量来改善余量；这涉及用户
正在使用的应用或Windows全局设置，本轮均未操作。小规模实验授权继续有效，但
不会据此自行关闭程序或改系统资源配置。

无新策略数据或学习曲线；正对照仍0更新，第一至第三轮的研究结论不变。论文目标
尚未完成。本次代码、事件证据、完整失败日志和[AUDIT.json](AUDIT.json)同步GitHub，
权重不上传。审计PASS仅表示记录与预算一致，绝非模型加载成功。
