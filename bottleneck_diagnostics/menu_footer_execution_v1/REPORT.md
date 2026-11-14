# 菜单展示 × footer 一致性对照：CPU 集成失败，停止执行

日期：2026-11-14。结论：**STOP（本次执行）；研究路线仍为 MODIFY**。

本次批准的 16 请求 GPU 对照没有启动。新 worker 已实现并封存，但首次 CPU 集成检查在重建输入与批准快照比较时失败。按用户“失败即停、不重试”的要求，未修复后重跑，未检查内存准入，未加载模型，没有任何真实模型结果可分析。

## 批准范围与实际消耗

批准范围为同一 Qwen3-1.7B、seed 42，D0/D1 菜单展示 × F0/F1 footer 四条件，每格 4 个请求，合计最多 16 请求，每次最多 64 新 token，15 分钟，0 次更新。保持严格整段 operation-ID 解析，不截取有效前缀，不回退 BASE；工程失败停止整轮。

方案：[原 REVIEW](../display_boundary_audit_v1/REVIEW.md)。批准方案 canonical SHA256：`45877e0244e0d161422bf0137b23e48114c68bc7fc200a4ce4c041914d141147`。新代码及复用依赖 SHA256 已封存在 [IMPLEMENTATION.json](IMPLEMENTATION.json)。授权原文保存在 `freeze_execution.py`；默认 `AUTHORIZATION_PENDING.json` 保持禁止运行，因 CPU 未通过，没有生成 REAL 授权文件。

| 项目 | 实际值 |
|---|---:|
| CPU 集成执行 / 重试 | 1 / 0 |
| CPU tokenizer 加载 | 1 |
| 通过的 CPU 控制项 | 3 |
| 模拟 backend 调用 | 0 |
| 内存准入 | 未到达 |
| REAL tokenizer / 模型加载 / 模型请求 / GPU 调用 | 0 / 0 / 0 / 0 |
| 反向 / 更新 / 付费 API | 0 / 0 / 0 |
| REAL 15 分钟计时 | 未启动 |

一次 shell 调用包含封存实现和 CPU 检查，工具记录用时 8.26 秒；这不是单独的 CPU 测试耗时，失败前未写出精确 CPU 耗时。CPU 检查外部设置了 120 秒上限和 5 秒终止宽限，并以退出码 1 提前结束。

## 失败证据与只读定位

完整原始异常见 [cpu.log](cpu.log) 和 [CPU_FAILURE.json](CPU_FAILURE.json)：

```text
factor_common.py, prepared:
RuntimeError: Frozen inputs/proofs changed
```

失败前只有 `CUDA_hidden`、`tokenizer_version`、`tokenizer_SHA` 三项通过。tokenizer 为 0.22.2，本地 tokenizer.json SHA 校验通过；CUDA 对该进程隐藏，模型栈导入、权重读取、子进程和网络由 CPU 检查禁止。失败发生在调用任何模拟 backend 之前。

这暴露了本轮新增一致性比较中的实现错误：`build_factorial.prepare()` 的 `condition_order` 及 `catalogue_items_unchanged` 含 Python tuple；持久化 JSON 再读取后对应元素为 list。新增 worker 直接比较 Python 对象，tuple 与 list 不相等，即使其 JSON 内容一致也会拒绝。

停止后的静态源码审计仅用 AST 和既有 JSON 构造类型差异见证，没有重建输入、再次加载 tokenizer 或重跑 CPU 集成。首个 stream 的顺序 `[(0,0),(1,0),(0,1),(1,1)]` 与 JSON 的嵌套 list 直接比较为 false，JSON 规范化后该见证相等。证据见 [READ_ONLY_SOURCE_AUDIT.json](READ_ONLY_SOURCE_AUDIT.json)。

**限制：**失败路径没有先保存实际重建的 requests/proofs。因此只能确定存在上述必然导致拒绝的类型问题，不能声称它是唯一差异，也不能声称重建 token IDs 已通过逐项一致性检查。后续流控、严格解析、故障注入、计数器、closeout 控制项本次均未运行，不得把旧 CPU 检查或未运行的检查当成本轮通过。

## 四条件结果与研究判断

| 条件 | 真实请求 | 严格有效 ID | 非 BASE | 长度截断 |
|---|---:|---|---|---|
| D0F0 | 0 | 未测量 | 未测量 | 未测量 |
| D1F0 | 0 | 未测量 | 未测量 | 未测量 |
| D0F1 | 0 | 未测量 | 未测量 | 未测量 |
| D1F1 | 0 | 未测量 | 未测量 | 未测量 |

两个因素的 8 对配对比较、交互、D1F1 的 4/4 gate、各 slot 非 BASE 要求以及原正对照均未测量，不能记成 0 成功率或 gate 的模型失败。没有新增关于模型输出边界、提议语义或 64 token 截断的因果证据。先前 VALUE gate 和研究限制保持不变。

## 保存、后续修复建议

所有新增内容单独保存在本目录，保留失败版本；没有修改旧 worker、严格解析器、reward、训练参数或旧结果。`IMPLEMENTATION.json` 的全部源文件与输入 pin，以及前一次完整日志归档的所有成员和 ZIP 校验均在只读审计中复核；不重新读取历史模型权重。全量本次代码、CPU 日志和停止记录打包在 [COMPLETE_FAILURE_LOGS.zip](COMPLETE_FAILURE_LOGS.zip)，成员 SHA256 及解压验证见 [EXECUTION_ARCHIVE.json](EXECUTION_ARCHIVE.json)。这是失败归档，不是模型结果归档。

下一步最小修复建议是新建版本，比较前将重建 proofs 做统一 JSON 规范化，同时在一致性门前保存重建 inputs/proofs 和首个差异路径；继续逐项检查原始 token IDs，禁止修改批准输入来迎合检查。先在 CPU 模拟套件中验证，再重新确认内存准入。**本次没有实施这项修复或重试，亦没有授权后续自动执行**。任何后续模型执行仍应使用原 16 请求上限、严格整段解析、零更新及失败停止要求。
