# CUDA最小分配诊断 v1 — 等待单独批准

**本轮已完成只读源码排查与CPU检查，未执行任何GPU分配或模型加载。**
提出最多两个全新进程的分配器对照，零模型、零训练，先回答CUDA基础分配是否能
复现故障，避免在尚未隔离问题时继续加载整个模型。

## 新证据：异常用量可能是“不可用”标记

本机torch/version.py声明2.9.1+cu128、git commit
`5811a8d7da873dd699ff6687092c225caffcf1bb`。
对应[PyTorch源码](https://github.com/pytorch/pytorch/blob/5811a8d7da873dd699ff6687092c225caffcf1bb/c10/cuda/CUDACachingAllocator.cpp#L1016-L1065)
的reportProcessMemoryInfo把NVML的usedGpuMemory直接格式化为用量。
[NVIDIA文档](https://docs.nvidia.com/deploy/nvml-api/620/api/structnvmlProcessInfo__v1__t.html)
说明WDDM下该字段不可用；[NVIDIA头文件](https://github.com/NVIDIA/gpu-monitoring-tools/blob/master/bindings/go/nvml/nvml.h)
定义不可用标记为-1，字段类型是unsigned long long。

CPU复核：把-1表示成无符号64位数，再按GiB保留两位小数，会得到
`17179869184.00 GiB`，与日志完全相同。这支持“不可用标记被当作用量展示”的
解释，**不是实际占用，也不能把它认定为16GiB隐藏显存**。旧进程的原始NVML
返回值未被捕获，因此保留“高度一致的解释”而非已现场验证的判定。
这解释显示异常的可能来源，**不解释CUDA为什么拒绝1.60GiB分配**。

另一个可检验假设来自[PyTorch官方仓库的用户复现报告#192330](https://github.com/pytorch/pytorch/issues/192330)：
不同硬件/环境下，WSL的expandable_segments曾在很小分配时失败，而普通分配成功。
该报告的错误为driver error999，和本次OOM不同；它仅支持做开关对照，不能视为
本机诊断或直接套用其中的补丁。没有升级软件、设置未验证的新变量或修改驱动。

当前空白WSL查询未发现PYTORCH_ALLOC_CONF、PYTORCH_CUDA_ALLOC_CONF或
CUDA_VISIBLE_DEVICES继承值；上次失败进程未完整记录继承环境，无法追溯保证。
本方案会记录这三个变量，并在两个子进程中显式清除新版同义变量以消除优先级歧义。

## 冻结方案与边界

| 项目 | 范围 |
|---|---|
| 模型、训练、反向、收益查询 | 全部0 |
| 进程数 | 最多2个，串行，每个配置一次，无重复 |
| 固定顺序 | native backend + expandable_segments:False，然后True |
| 显式张量请求 | 每臂依次64KiB、64MiB、1640MiB，最多共6次 |
| 请求dtype | uint8，以字节精确控制payload |
| 内存使用 | 每次zero写入、同步、读取首尾元素验证，然后删除并empty_cache；不同时持有多个测试张量 |
| 最大活跃测试payload | 1719664640字节，约1.602GiB；上下文及分配器额外开销另记，非总显存硬上限 |
| 超时 | 每进程240秒；整体600秒，另有最多30秒强制终止宽限 |
| 失败策略 | 任一异常停止该臂后续尺寸；普通异常保留第二个预定配置对照；信号终止或超时则停止整个流程 |

1640MiB接近旧日志四舍五入显示的1.60GiB，**并非重建出的原始精确请求字节数**。
该测试不加载Transformers、bitsandbytes、模型文件或tokenizer，不能验证QLoRA、
预热总估算量、模型fit或联合反向。训练参数和任何历史结果不变。

使用与此前相同的PYTORCH_CUDA_ALLOC_CONF变量名，两个子进程都固定backend:native，
只改变expandable_segments布尔值；清除可能覆盖它的PYTORCH_ALLOC_CONF。
记录实际allocator backend、设备/版本、每次请求前后显存与Torch峰值、完整异常和
C++栈。CPP符号外部解析关闭，减少诊断挂起风险。没有修改进程外环境或系统设置。

最多6次指的是脚本显式torch.empty请求，不包含CUDA上下文或PyTorch内部失败重试。
先False后True是固定顺序，非随机交叉重复设计；两进程隔离不等于设备重置，时间
变化仍可能干扰对照。即使False成功/True失败，也只说明这一次开关差异相关，不能
直接确认驱动根因或宣布某个训练配置已修复。两者成功则该最小测试未复现故障。

## 已验证与未验证

[CPU_VALIDATION.json](CPU_VALIDATION.json) 已验证Python/shell语法、资源范围常量、
不可用标记格式化，以及approved:false在Torch导入前被拒绝。执行过程没有导入Torch，
GPU分配、模型加载、训练均为0。GPU路径未测试，方案实现不等于诊断已通过。

[PLAN.json](PLAN.json) SHA256：
`0c8c944ecb247911525644367578b18d52ef7cf810efed9cff7fe18851e1e058`。
批准后才可创建被git忽略的human_approval.json，字段为approved:true、上述
plan_sha256和引用真实批准消息的human_message_reference；不得以持续目标指令代替批准。

未执行的命令：

```bash
bash bottleneck_diagnostics/allocator_probe_v1/launch.sh bottleneck_diagnostics/allocator_probe_v1/human_approval.json
```

需要单独批准的原因：上一次[加载方案](../load_diagnostic_v1/REVIEW.md)限定最多一次
GPU模型加载且失败停止；其[结果报告](../load_diagnostic_v1/REPORT.md)明确把CUDA
最小分配定位留待另行审阅。本方案是新增GPU诊断，不把先前的有限批准扩展成持续
调参或训练授权。无付费API、下载、原生副本重复制、模型重试或训练恢复。
