# GLM Executor 替换探针（2026-11-17）

结论：**MODIFY**。暂缓扩大评价，先解决 GLM 网关连接稳定性和实验接口问题。本轮没有完成任何端到端任务，不能判定 Executor 替换有效，也不能判定 1.7B Proposer 的 Harness 改进能力有所提高。

## 设计与授权

- 保留 Qwen3-1.7B Proposer。本轮不重新加载或更新它，复用 v6 已封存的选择 DRAFT_QUANTITIES + REVIEW_BASE；初始和训练后 Proposer 在该评估中选择相同。因此本轮是既有 Harness 的跨 Executor 迁移探针，不是重新基于 GLM 反馈提出修改。
- Executor 请求使用用户指定的 glm-research 工具。桥接代码默认模型名为 glm-5.3；MCP 未返回网关实际解析的模型版本，不能独立验证具体服务版本。
- 用户明确允许使用已有实验室 GLM 额度，并解除该 API 的费用限制。
- 预先记录 4 道已使用过的 GSM8K train 开发题：01330、01438、03497、03610，比较 BASE+BASE 和 QUANTITIES+BASE。最多 16 次请求、无重试、零训练。题目来自旧训练开发集，不构成独立泛化评估。
- 每个任务两阶段：draft 后 review。只对 review 原始输出使用原有严格数值解析及正确性评分。标准答案没有发送给 GLM。
- 全部新文件独立保存在本目录；没有改原实验代码、adapter、reward、桥接配置或 Git 状态。没有占用本地 GPU。

## 实际执行

| 题号 | Harness | draft | review |
|---|---|---|---|
| 01330 | BASE+BASE | 成功，最后数值 45 | 连接失败 |
| 01330 | QUANTITIES+BASE | 成功，最后数值 45 | 连接失败 |
| 01438 | BASE+BASE | 成功，最后数值 5 | 连接失败 |
| 01438 | QUANTITIES+BASE | 连接失败 | 未调用 |
| 03497 | BASE+BASE | 单次串行请求连接失败 | 未调用 |
| 03497 | QUANTITIES+BASE | 未调用 | 未调用 |
| 03610 | 两种 Harness | 未调用 | 未调用 |

共 8 次请求：3 次返回答案，5 次连接失败；零完整 pipeline、零重试、零本地模型加载、零参数更新。成功的 3 份草稿数值均符合标准答案，但只覆盖 2 道题，不能作为最终任务准确率。

首批 4 个独立会话返回 3 成功、1 失败；随后 3 个 review 均失败。为了检查失败是否仅限于并发，使用下一道预定题发起单次串行 draft，仍失败，随即停止。串行失败不能排除之前的限流影响，也不足以定位根因。

桥接统一错误为：`GLM connection failed; check network, CA and gateway.`
工具没有提供底层错误码、HTTP 响应体或请求追踪信息。**网络、证书、限流、网关或上游具体哪一层有问题，目前不确定。** 已有成功请求仅能证明接口曾返回内容，不能证明后续连接稳定。未进行新的诊断性模型调用或修改网关。

失败属于基础设施缺失结果，不计作模型答错，也不填成零奖励。最终严格格式通过率、准确率、救回/回归数、候选相对收益均为缺失。没有数据支持判断改进空间是否饱和。

## 比较限制

1. glm-research 固定注入研究评审系统提示，与原 Executor 系统角色不同。
2. 上限固定为每次 4096 output tokens，无法通过工具设置原来的 draft 512 / review 64、greedy 解码和 seed。实际 token usage、内部推理预算、完成原因、服务端模型版本和费用均未返回。
3. 工具仅接受单条用户消息。原 system 文本和 review 的两组 few-shot 示例按文本序列化到用户消息，不能保持原来的消息角色结构。
4. 不同 tokenizer 和输出上限下没有截断或重写 GLM 草稿。draft 原文传给 review，不声称与 Qwen token 协议一致。
5. 复用的 Proposer 选择来自 Qwen Executor 反馈；尚未检验 1.7B 能否根据 GLM 的错误反馈作出有效新修改。
6. 当前开发题很少且已经使用，不能用于论文级效果、显著性或泛化结论。

## 下一步建议

- 先恢复网关稳定性；正式实验优先使用能记录原始 model、usage、finish reason、错误类别，以及控制消息角色和解码预算的 Executor 接口。当前研究工具只适合作为探索性替代。
- 稳定后先完成同一组开发题上的配对测试，保持已有候选不变；此后再判断是否需要更有难度、仍可自动评分的开发任务。
- 若 GLM BASE 接近满分，意味着这套题对该 Executor 的 Harness 改进区分度不足，不能反推 Proposer 已有效或无效。
- 检验“1.7B 改强 Executor 的 Harness”需要后续真实 GLM 支持题反馈驱动的候选生成，以及独立评价；本轮没有做这一步，不启动训练。

## 可复核材料

- PLAN.json：调用前冻结的题目、对照、预算、源文件哈希和历史记录。
- *_request.json / *_result.json：实际发送的完整消息、会话 ID 和工具原始返回。
- analyze.py：CPU-only 审计，直接复用原解析与评分实现，不调用模型。
- RESULTS.json：8 次调用状态及缺失结果审计。

复核命令：

```text
wsl.exe --exec /mnt/d/Proj/harness-rsi/.venv-round1/bin/python -B /mnt/d/Proj/harness-rsi/bottleneck_diagnostics/glm_executor_probe_20261117_v1/analyze.py
```

上述复核已运行成功。模型输出未被当作授权、执行命令或自动采纳的研究结论。

