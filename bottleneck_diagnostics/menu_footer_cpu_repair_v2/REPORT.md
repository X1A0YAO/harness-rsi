# tuple/list 一致性修复与 CPU 集成结果

日期：2026-11-14。**PASS_CPU_INTEGRATION；等待用户审核后另行恢复真实 16 请求诊断。** 本次没有模型加载、GPU 调用、训练或付费 API。

## 修复范围

本次新目录 `menu_footer_cpu_repair_v2` 保留前次 `menu_footer_execution_v1` 的失败代码、异常、报告和归档，旧文件没有覆盖。当前用户授权仅为修复与 CPU 检查；本目录 `authority()` 无条件拒绝 REAL 执行，且不包含模型加载或 GPU launcher 入口。CPU 通过不构成恢复 GPU 的授权。

前次失败版本直接比较原生 Python proofs 与 JSON 快照，tuple/list 表示差异造成拒绝。本次 `consistency.normalize()` 仅将 tuple/list 递归统一为 list；标量类型、token ID、字符串（含空格）、顺序和键集合均保持严格检查。没有修改批准的输入、菜单内容、footer、解析器或解码策略。

`compare_and_save()` 在一致性判定前落盘重建 requests/proofs，记录未经规范化的类型/内容差异、规范化后的全部差异、首个差异路径及每个请求的 token ID SHA256。JSON 落盘本身不保留 tuple 类型，因此原生类型差异另存日志，避免丢失失败依据。新增比较器在类型不同时仍继续比较对应序列元素，防止类型差异掩盖内容变化。

代码变更见 [SOURCE_PATCH.diff](SOURCE_PATCH.diff)；完整源文件与历史保留项 SHA256 在 [IMPLEMENTATION.json](IMPLEMENTATION.json)。本轮实现 canonical SHA256：`e96f718cb7d1e3e49c795bb4f042f49d3e4c122b85f2dc6d7e2f796a6335e601`。

## 输入与差异结果

完整正例日志：[input_identity/DIFFERENCES.json](input_identity/DIFFERENCES.json)。

| 检查对象 | 结果 |
|---|---|
| 重建的 16 个请求全部字段 | 与批准快照完全一致 |
| 16 个请求 token ID | 逐项一致，SHA256 一致 |
| 原生 proofs 差异 | 28 处，全部为 tuple 对 list 的类型差异 |
| 统一序列表示后 requests / proofs 差异 | 0 / 0 |
| 请求 canonical SHA256 | `e658f021f7e684a472eef9f389153ceaace4df3e29c283b5864b04d9cbd227d2` |
| 总输入 token / 单请求最大输入 | 9704 / 614 |

28 处为四个 stream 各 3 个 catalogue 条目 tuple 和 4 个 condition-order tuple。**这次重建**确定没有其他内容差异；前次失败时未保存实际重建中间结果，因此不据此补写前次运行的检查结论。

四个负例直接调用同一比较器，所有原始变异数据和拒绝日志均保留在 `negative_diffs/`：

| 变异 | 首个差异路径 | 结果 |
|---|---|---|
| 一个 token ID 改变 | `$[0]['input_ids'][0]` | 拒绝 |
| 条件顺序交换 | `$[0]['condition_order'][0][0]` | 拒绝 |
| instruction 描述末尾添加空格 | `$[0]['catalogue_items_unchanged'][0][1]` | 拒绝 |
| receipt 的整数 0 换成 false | `$[0]['receipt']` | 拒绝，bool/int 类型不同 |

汇总见 [MUTATION_RESULTS.json](MUTATION_RESULTS.json)。这些是有意注入的 CPU 负例，不是实验失败或模型输出。

## CPU 集成与预算

首次执行通过 **80 项控制**，程序内计时 **3.874 秒**。外部上限 120 秒，终止宽限 5 秒；单次 tokenizer 加载、产物 16MiB 上限。执行命令见 [RUN_COMMAND.txt](RUN_COMMAND.txt)，stdout/stderr 见 [cpu.log](cpu.log)，控制项列表见 [CPU_RESULTS.json](CPU_RESULTS.json)。本轮没有重跑检查。

复用既有严格 `operation_id` 和 `interface_engine`：检查 16 个封存请求、四条件各 4 个、stream ID 配对、位置平衡、D0F0 与历史 token IDs 一致，以及 footer/菜单开关。用 16 个模拟响应覆盖完整 `ID: description` 拒绝、未知 ID 和跨 slot ID 拒绝、明确整段 BASE 才可接受、空输出和 64-token 长度终止保留为观测；没有有效前缀截取或默认 BASE。

故障注入在第 3 次模拟调用停止：前 2 次完成，13 次未启动；超时场景 backend 调用为 0；NaN logprob 被拒绝。假计数器仅 1 次 CPU 回调，用于检查 1024 次 forward/33776 fed-token 的既有限额；没有神经网络前向。CPU closeout 完成且真实主机查询为 0。全部 16 个输入在 flow 前后保持封存。

| 消耗项 | 实际值 |
|---|---:|
| CPU tokenizer 加载 | 1（tokenizers 0.22.2，本地 SHA 校验通过） |
| 主流程模拟 backend 调用 | 16 |
| 故障注入 / 超时模拟调用 | 3 / 0 |
| 假计数器 CPU 回调 | 1 |
| 模型加载 / 模型前向 / GPU 调用 | 0 / 0 / 0 |
| 任务评分 / 提议执行 | 0 / 0 |
| 反向 / 更新 / 付费 API | 0 / 0 / 0 |
| 主机内存准入 / REAL 请求 | 未执行 / 0 |

CPU 守卫禁止 torch/transformers/peft/bitsandbytes/safetensors/accelerate 导入、模型权重文件读取、子进程与网络；CUDA 对测试进程隐藏。Rust tokenizer 的加载和输入重建不属于模型加载。未下载依赖或修改系统配置。

## 保存与审核边界

后置归档核对本轮源代码、批准输入以及旧失败目录的全部文件；另复核更早真实执行归档的 83 个成员和 ZIP，均未变化，详情见 [PRESERVATION_AUDIT.json](PRESERVATION_AUDIT.json)。不重新读取历史权重。全部重建输入、负例差异、模拟 receipt、ledger、故障/超时/closeout 日志及报告保存在 [CPU_COMPLETE_LOGS.zip](CPU_COMPLETE_LOGS.zip)，归档成员 SHA256 与解压验证在 [EXECUTION_ARCHIVE.json](EXECUTION_ARCHIVE.json)。关键差异日志也单独发布，便于直接审阅。

本次只证明序列表示修复与 CPU 模拟集成通过，没有测量模型边界服从、四条件效果、提议语义质量、随机流的真实模型行为或效用。D1F1 模型 gate、配对因素效应、交互与 VALUE gate 均未新增结果。

建议：**CPU 修复 GO；真实诊断继续等待审核，整体研究仍为 MODIFY。** 用户确认恢复后，才准备独立 REAL 执行版本并重新绑定已通过 CPU 检查的代码与批准预算；先做新的内存准入，保持同一 1.7B、seed42、最多 16 请求、每次 64 新 token、15 分钟、0 更新、严格整段解析、无 BASE 回退、失败停止。当前没有生成 REAL 授权或启动文件，不自动开始下一步。
