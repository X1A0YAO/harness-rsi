# REAL worker 修复与 CPU 集成报告

日期：2026-11-14。**语法检查通过；REAL worker CPU 集成 92 项控制通过。** 真实 16 请求诊断仍未恢复，等待用户审核。本次没有模型加载、GPU 调用、训练、内存准入或付费 API。

## 修复过程与失败保留

本次修复分两个独立目录，完整记录中间失败：

1. `menu_footer_worker_cpu_v4` 修复 v3 的字典字面量语法错误；新目录 7 个 Python 文件及活动依赖共 53 个文件语法通过。但 CPU 集成在 76 项控制通过后，发现 REAL worker 的 `from decoder import Trace` 间接导入 `torch`，被 CPU 守卫拒绝。保留该版本、原始异常、模拟日志与失败归档，没有在该目录覆盖代码或重跑。
2. 当前 `menu_footer_worker_cpu_v5` 将原 `Trace` 类拆为纯标准库 `trace_writer.py`，worker 改从该模块导入。再次先做完整语法检查，再完成 CPU 集成。保持禁止模型栈导入的守卫，没有通过放宽守卫解决隔离问题。

当前用户任务授权修复并完成 CPU 检查，以上是 CPU 开发迭代；不是恢复或重试真实模型诊断。更早的 `menu_footer_execution_v1`、`menu_footer_cpu_repair_v2` 和 `menu_footer_real_v3` 均未改写。v3 的失败源码依然保留原语法错误，不导入它，也不替它补写成功结果。

原语法错误的最小修复为字典说明字段补齐 `: True`。`trace_writer.Trace` 的类 AST 与旧 decoder 中的 Trace 完全相同；canonical JSONL、独占创建和持久化行为通过检查。新 logger 只依赖标准库和现有 canonical 序列化函数，未更改 decoder、严格整段 operation-ID 解析、BASE 规则、菜单、footer、reward 或训练参数。

变更见 [SOURCE_PATCH.diff](SOURCE_PATCH.diff)，实现与历史源文件 pin 见 [IMPLEMENTATION.json](IMPLEMENTATION.json)。本版实现 canonical SHA256 为 `80538f105cc20e450cd2f26bc139855b15460dcfef6a8c1a2e11d8e15113d701`。

## 先语法、后集成

[SYNTAX_RESULTS.json](SYNTAX_RESULTS.json) 记录 **55 个文件全部通过**：新目录全部 **9 个 Python 文件**，包括准备器、集成脚本、worker、launcher、日志模块和归档脚本；另外检查活动依赖。历史失败源码只做原始字节 SHA 保留，不属于活动语法检查范围。

语法门通过并生成封存后，才运行 CPU 集成；CPU 脚本本身还检查语法报告状态和 SHA，防止跳过该门。完整命令见 [RUN_COMMANDS.txt](RUN_COMMANDS.txt)，原始 stdout/stderr 见 [prepare.log](prepare.log)、[cpu.log](cpu.log)。本版 CPU 集成首次运行通过 **92 项控制**，程序内计时 **5.5759 秒**，外部上限为 120 秒加 5 秒终止宽限；产物上限 16MiB。

## REAL worker 主体的 CPU 集成

直接调用本版 `factor_worker.run()` 的成功和故障路径，保持真实的输入重建、差异检查、流控、strict parser、receipt/ledger、错误记录及结果汇总代码。测试期间仅将授权、模型 runtime、主机检查和 GPU 依赖替换为明确标记的 CPU stub；完成后恢复原 runtime 与授权函数。

| 检查 | CPU 结果 |
|---|---|
| worker 成功路径 | 完成 16 次模拟响应，输入 9704 token，预算守恒 |
| worker 技术故障路径 | 第 3 次模拟调用注入失败，写出 STOP_NO_RETRY，无成功汇总 |
| 模拟 loader / codec 回调 | 每个路径各 1 次；总计各 2 次，均不是模型/tokenizer 加载 |
| 单独 flow 技术故障 | 2 次完成、第三次失败，13 次未启动，不追加调用 |
| 已过期 deadline | backend 调用 0 次 |
| 非有限 logprob | 拒绝 |
| 根计数器限额 | 使用假对象验证 1024 forward / 33776 fed-token 限额 |
| 严格解析 | 完整 `ID: description`、未知 ID、错误 slot 均拒绝，不截取前缀、不回退 BASE |
| BASE | 仅整段明确输出对应 BASE 时接受 |
| 空输出与 64-token 截断 | 保留为模拟观测，不重采样 |
| closeout | CPU_FIXTURE 完成，真实主机查询 0 次 |
| 默认授权 | REAL 授权缺失时拒绝，未产生真实启动记录 |

实际 worker 路径日志在 `cpu_execution/worker_success/`、`cpu_execution/worker_technical_failure/`；汇总单独发布在 [REAL_WORKER_INTEGRATION.json](cpu_execution/REAL_WORKER_INTEGRATION.json)。这些目录中的 `worker_summary.json` 是模拟运行产生的原样结构，其中 nominal `model_loads=1`、forward 字段代表注入回调，**不是实际模型加载或神经网络前向**；每个路径有 `FIXTURE_NOTICE.json` 明确说明。对外实际资源统计使用 [CPU_RESULTS.json](CPU_RESULTS.json)，不将这些名义字段算作模型消耗。

## 输入与差异日志

16 个重建请求的全部字段和 token IDs 与批准快照逐项相同；proofs 的 28 处原生差异全部为 tuple/list 表示差异，统一序列表示后内容差异为零。总输入 9704 token，最长输入 614 token；请求 canonical SHA256 仍为 `e658f021f7e684a472eef9f389153ceaace4df3e29c283b5864b04d9cbd227d2`。

输入检查在每个 worker 路径中同样实际执行。比较前保存重建 requests/proofs，差异日志保留原生类型、规范化后差异、首个差异路径及逐请求 token SHA。主检查见 [input_identity/DIFFERENCES.json](input_identity/DIFFERENCES.json)。单 token 改变、条件换序、描述多空格、bool 替换整数四个负例均被拒绝，见 [MUTATION_RESULTS.json](MUTATION_RESULTS.json) 和 `negative_diffs/`。没有修改原始输入来满足比较。

## 实际资源消耗与限制

| 项目 | 当前 v5 | 本次修复合计（v4 + v5） |
|---|---:|---:|
| CPU 集成执行 | 1 | 2（v4 失败，v5 通过） |
| CPU Rust tokenizer 加载 | 1 | 2 |
| 模拟 backend 调用，含注入失败调用 | 38 | 57 |
| 假计数器 CPU 回调 | 1 | 2 |
| 真实模型加载 / 模型前向 / GPU 调用 | 0 / 0 / 0 | 0 / 0 / 0 |
| 反向 / 更新 / 付费 API | 0 / 0 / 0 | 0 / 0 / 0 |
| 真实任务评分 / 提议执行 | 0 / 0 | 0 / 0 |
| 内存准入 / REAL 请求 | 未执行 / 0 | 未执行 / 0 |

v5 的 38 次模拟调用为主 flow 16 + flow 故障 3 + worker 成功 16 + worker 故障 3。v4 的 19 次为主 flow 16 + flow 故障 3；其 worker 失败发生在调用模拟 backend 之前。模型栈导入、权重读取、子进程、网络均受 CPU 守卫禁止；CUDA 隐藏。v4 对 torch 的导入尝试被拦截，v5 无模型栈导入。

本结果证明新 worker 的 CPU 路径与控制逻辑可用。模型加载器、真实 CUDA 分配、真实随机流行为、资源监督子进程、真实 host closeout 及模型输出质量本次均未执行；保留其既有版本和测试证据不等于本轮重新验证。四个模型条件、配对效应、交互、D1F1 模型 gate 和 VALUE gate 没有新增结果。

## 保存与后续审核

所有历史文件 pin、旧真实执行归档的 83 个成员和 ZIP 均复核未变，详情见 [PRESERVATION_AUDIT.json](PRESERVATION_AUDIT.json)。不重读历史模型权重。当前全部代码、输入、差异、模拟响应与 ledger、成功和失败路径、closeout、报告封存在 [CPU_COMPLETE_LOGS.zip](CPU_COMPLETE_LOGS.zip)，成员 SHA256 与无损解压验证见 [EXECUTION_ARCHIVE.json](EXECUTION_ARCHIVE.json)。本次 v4 中间失败另有独立 `CPU_FAILURE_LOGS.zip`，同样同步。

**建议：CPU 修复 GO，真实模型诊断等待审核；整体研究仍为 MODIFY。** 没有生成 REAL 授权文件、执行 scope 或启动计时。若后续批准，保持同一 Qwen3-1.7B、seed42、最多 16 请求、每次 64 新 token、15 分钟、0 更新；先重新检查内存准入，严格整段解析，不回退 BASE，失败停止。任何后续代码改变都需重新绑定实现并完成相应 CPU 检查，本报告不自动授权恢复执行。
