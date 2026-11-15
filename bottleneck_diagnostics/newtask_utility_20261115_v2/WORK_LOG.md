# 2026-11-15 A/B线进度

用户侧聊明确授权独立新题A线零更新pilot及B线CPU检查；旧夜间账本不重置。

B CPU已完成3.766秒/143000KiB；fp64与保存数组核对通过，旧3.97%/6.04%失配不变。GPU数值方案只待审。

A v1因把完整语料gold_audit登记当实际题使用而准备失败，无模型调用；v2精确区分该源登记，177历史题ID仍排除。8support+16query/原源SHA与H0/H1及协议封存，181项CPU控制通过。

新鲜commit47.932GiB通过；一次模型加载进行中。已生成8个合法操作ID组成4候选：C0 BASE/RECOMPUTE，C1/C2/C3 BASE/BASE；不补样，不缓存。严格按支持选择seal后才query。

## 实验与分析结束

{"model_loads": 1, "requests": 200, "Executor_requests": 192, "Proposer_requests": 8, "input_tokens": 51677, "output_tokens": 11639, "model_wall_seconds": 1285.454575061798, "parameter_updates": 0, "backwards": 0, "paid_API_calls": 0, "model_retries": 0}

A/B报告和终态资源账本已保存；模型清理完成，正式训练及独立GPU数值检查均未执行。
