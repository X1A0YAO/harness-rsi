# REAL worker CPU 集成：解析失败，停止本轮

2026-11-14。状态：**STOP_NO_RETRY_CPU_PARSE**。用户批准的真实 16 请求诊断未启动。

## 失败与实际消耗

新增 REAL worker 的 CPU 集成脚本在 Python 解析阶段失败，退出码 1：

```text
cpu_integration.py, line 172
SyntaxError: ':' expected after dictionary key
```

完整异常保留在 [cpu.log](cpu.log)。`FIXTURE_NOTICE.json` 的 dict 字面量中，说明字段 `nominal_model_load_and_forward_fields_in_worker_summary_are_stub_callbacks_only` 后遗漏了 `: True`。这是本次新增测试代码的语法错误，不是模型、显存、修复版 tuple/list 比较或严格解析器的运行结果。

Python 未执行脚本主体，因此没有 CPU 控制项通过，也没有程序内 `CPU_FAILURE.json`；后置 [TERMINAL_STATUS.json](TERMINAL_STATUS.json) 根据外部 stderr 记录解析失败，不伪称由 worker 写出。

| 项目 | 实际情况 |
|---|---|
| 实现与依赖 SHA 封存 | 完成，见 IMPLEMENTATION.json |
| CPU 集成启动尝试 / 重试 | 1 / 0 |
| 已执行 CPU 控制项 / 模拟 backend 调用 | 0 / 0 |
| tokenizer 加载 / 模型加载 / 模型请求 | 0 / 0 / 0 |
| GPU 调用 / 反向 / 参数更新 / 付费 API | 0 / 0 / 0 / 0 |
| 内存准入 | 未开始 |
| REAL 15 分钟计时 / 16 请求诊断 | 未开始 / 未执行 |

包含实现封存和 CPU 启动的外部命令工具记录为 6.29 秒，不能据此声称 CPU 套件实际运行耗时。外部 CPU 检查设定为最多 120 秒加 5 秒终止宽限；本次解析错误立即结束。不存在新的四条件结果、配对因素效应、交互或 D1F1 gate 观测，不能把“未测量”记成 0 成功率。

## 本次实现与保留范围

新目录 `menu_footer_real_v3` 复用原封存 loader、decoder、资源监督与 closeout；将已通过 CPU 的 v2 一致性比较接到 REAL worker 的 `prepared(..., out/'input_identity')`，保留输入与差异日志。新增 CPU 检查原计划覆盖 REAL worker 主体的成功和失败路径，用明确标记的 CPU stub 替代模型、主机检查和 GPU 依赖。**这些新增检查本次一项也未执行，不能引用 v2 的 80 项结果为本轮 REAL worker 放行。**

用户授权原文、模型与方案预算以及全部源文件 pin 在 [freeze_execution.py](freeze_execution.py)、[IMPLEMENTATION.json](IMPLEMENTATION.json) 中。默认授权文件保持 false；未生成 `REAL_AUTHORIZATION.json`、`EXECUTION_SCOPE.json` 或 REAL 启动标记。严格整段 operation-ID 解析、无 BASE 回退和批准输入均未修改。

此前 `menu_footer_execution_v1` 失败版本、`menu_footer_cpu_repair_v2` 成功版本及旧实验未覆盖。后置静态审计复核所有已封存源文件与历史版本，以及较早真实执行归档的 83 个成员和 ZIP；结果见 [PRESERVATION_AUDIT.json](PRESERVATION_AUDIT.json)。没有读取或改写模型权重。全量本次代码、原始日志、封存和停止记录见 [COMPLETE_FAILURE_LOGS.zip](COMPLETE_FAILURE_LOGS.zip)，成员 hash 与无损解压验证见 [EXECUTION_ARCHIVE.json](EXECUTION_ARCHIVE.json)。

## 建议与执行边界

建议 **STOP 本次执行，整体研究仍为 MODIFY**。最小后续修复为在新版本补齐该 dict 项，并在封存前对全部新增 `.py` 先做 AST 语法检查，再执行 CPU 集成。语法通过后仍需完成 worker 运行路径检查、重新检查内存准入，才可执行原定模型诊断。

按本次“失败即停、不重试”，没有修改已封存失败代码、重新启动 CPU 检查或继续 GPU 工作；上述修复只作建议，本次没有实施。
