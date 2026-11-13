# 原始预热跟踪与精确请求对照 — 2026-11-13

**模型加载预热再次OOM；相同元素数、dtype和字节数的独立首次分配，在两种配置下均成功。**
本轮训练更新、模型前向、收益枚举均为0。问题范围收窄到模型加载上下文中的分配，
尚未确定底层根因；不能宣布加载已修复或模型容量不足。

## 授权、固定范围与实际执行

本轮依据已核实的[最新小规模授权](../../paper/AUTHORIZATION_UPDATE_20261113.md)直接执行，
不再逐项询问。大规模实验仍需先申请批准。每项工作均在启动前保存独立预算、源哈希
和停止条件，没有覆盖旧失败或把大实验拆分。

1. warmup_trace_v1：最多一次原生模型加载、成功后最多8个无梯度前向，整体600秒
   加30秒终止宽限。实际1次加载尝试，预热1次，显式torch.empty1次，失败后停止。
2. exact_allocation_v1：使用跟踪得到的精确请求，两个独立进程各一次首次张量分配，
   不加载模型；单进程240秒，整体600秒加30秒终止宽限。实际2次请求均完成并释放。

两项均未超时、未重试、未训练、未调用付费API、未下载或复制新模型文件；两项进程
均已结束。原生副本的9个文件在加载前重新校验通过。原训练代码与依赖文件未改动。

## 原始预热中的观测

模型仍为同一Qwen3-1.7B，原始NF4/BF16 QLoRA初始化与seed42不变；继续使用
expandable_segments:True，实际backend=native。预热函数保持原字节码，函数局部
torch代理记录后原样调用torch.empty，没有改dtype、shape、device或requires_grad，
也没有跳过预热。全局torch.empty未替换，临时预热入口在finally中恢复。
CPU代理测试验证参数、返回对象、异常对象透传及原函数globals不变；日志和资源查询
仍会改变时序，不能称为完全无扰动跟踪。

| 观测 | 结果 |
|---|---|
| device map | 311项，全为设备0 |
| quantizer | Bnb4BitHfQuantizer |
| 请求元素数 | 860287488 |
| dtype / requires_grad | float16 / false |
| 精确请求字节数 | **1720574976** |
| 请求前CUDA free / total | 7406092288 / 8585216000字节 |
| 请求前Torch allocated / reserved | 0 / 0 |
| 返回 | torch.OutOfMemoryError，无empty_return事件 |
| 外层退出码 | 1 |

完整记录见[执行事件](execution/warmup.jsonl)与[driver.log](launcher/driver.log)。
捕获了C++栈，异常由CUDACachingAllocator的malloc错误出口抛出；该栈没有给出
驱动拒绝分配的更底层原因。模型初始化段至失败约11.784秒，不包含前置导入/校验。

日志仍显示不可能的NVML进程用量，沿用此前“不可用标记被格式化”的有依据解释，
但不把该显示异常当作OOM根因。本次没有重新查询旧失败进程的原始NVML值。

## 精确首次分配对照

上一轮最大payload是1640MiB=1719664640字节。本次原始预热请求比它大910336字节，
因此补做与本次请求一致的float16独立对照，并去掉之前的两次小分配，作为每进程
第一个显式测试张量。配置仍是native backend的False/True各一个新进程，顺序固定。

| expandable_segments | 请求字节数 | 分配、写入、同步、首尾检查 | held reserved | 释放后allocated/reserved |
|---|---:|---|---:|---|
| False | 1720574976 | PASS | 1721761792 | 0 / 0 |
| True | 1720574976 | PASS | 1740636160 | 0 / 0 |

两进程外层均退出0，独立对照wrapper也退出0。前置free/total同为7406092288 /
8585216000字节，测试payload释放后Torch记录归零。不同reserved符合分配粒度差异，
不代表性能优劣。此处的“首次”指首次显式测试张量；CUDA上下文初始化仍可能申请资源。
完整记录保存在[exact_allocation_v1/execution](../exact_allocation_v1/execution/summary.json)。

## 结论与下一步

已排查：文件结构/字节校验通过，普通读取和CPU mmap通过；近似大小的uint8请求
以及本次精确大小float16首次请求均可在独立进程成功。无法用“该字节数或dtype本身
无法分配”解释加载失败，也没有支持“关闭expandable_segments才成功”的对照结果。

仍未排查：模型初始化过程中的库/设备状态、调度与时序差异、其他加载上下文影响。
独立请求和加载跟踪不是同期随机交叉的完整因果实验，不能把失败确定归因于
Transformers、bitsandbytes或某个驱动特性。更早SIGBUS是否同源仍未知。

建议 **MODIFY**：后续若做修复隔离，可在另一个明确预算的小规模尝试中，只跳过
可选的缓存预热，继续原权重加载并严格核对初始策略；这属于待验证的加载路径变更，
不是已验证修复。本轮未执行预热旁路、参数调整或训练恢复。若实际权重加载也失败，
应停止该有限尝试并保留栈，不继续无界改配置。

没有策略学习结果、学习曲线或新的S-CLOO比较。正对照98步尚未开始，第三轮结论
保持原样，长期论文与迁移Harness目标未完成。

## 审计与复现

[DIAGNOSTIC_AUDIT.json](DIAGNOSTIC_AUDIT.json) 从保存结果核对源哈希、精确字节数、
次数、退出码和释放状态。审计PASS表示记录一致，不表示模型加载成功。审计不导入
Torch，也不产生GPU或收益调用。PLAN.json与CPU_VALIDATION.json保留执行前范围；
启动命令见README。授权审计记录只保留哈希公开，不上传本地批准文件或模型副本。
