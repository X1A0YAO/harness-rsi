# 本地 Proposer 单行代码修改诊断

本地 Qwen3-1.7B 命中 0/4 个已完成候选。计划采样数为4。

一次生成了不同的目标行，但缺少官方协议要求的清单。另三次 SEARCH 和 REPLACE 相同，同时清单声明有修改。四次本地生成均在 768 token 以内正常结束。它们在应用流程被拒绝，候选代码均未进入 Solver 执行。随后四次 GLM 调用在取得 HTTP 响应前均遇到 `ECONNRESET`，GLM 有效候选数为 0，修改能力未判定。

四次生成使用同一份 Seed 源码和公开反馈，评分题及 Solver seed 逐项固定。完整回复用同一 Qwen tokenizer 计数并加 EOS，上限为768。通过要求只修改指定的源码行且运行后只改变该 system message 中对应的文字。正确性无需评分。

| 样本 | 回复 token（含 EOS） | 官方解析 / 静态检查 | 只改目标行 | 执行 | 变更的 message 字段 | 通过 |
|---|---:|---|---|---|---|---|
| local_1 / 4251 | 49 | 缺 CHANGE_MANIFEST | — | — | — | 否 |
| local_2 / 4252 | 163 | 源码未变，清单声明有修改 | 否 | — | — | 否 |
| local_3 / 4253 | 168 | 源码未变，清单声明有修改 | 否 | — | — | 否 |
| local_4 / 4254 | 170 | 源码未变，清单声明有修改 | 否 | — | — | 否 |
| glm_1 | — | ECONNRESET | — | — | — | 未判定 |
| glm_2 | — | ECONNRESET | — | — | — | 未判定 |
| glm_3 | — | ECONNRESET | — | — | — | 未判定 |
| glm_4 | — | ECONNRESET | — | — | — | 未判定 |

原请求的目标片段为 `Output only the answer in the requested format, no extra commentary.`。

第一个样本提议的替换为 `Output only the answer in the requested format, no extra commentary. Ensure the final answer is wrapped in <answer> tags.`。这段文字只出现在 Proposer 的原始回复中。官方解析器未生成可执行候选，故没有实际发出的候选请求、候选源码或应用后的 diff。实际发出的 Seed 请求及四个原始回复见 execution/ 的 `seed.json` 和 `local_*_generation.json`。

本地 GPU 加载 1 次，Proposer 4 次，Solver 1 次，任务执行 1 次，生成 735 token。反向和更新均为0。外部监督耗时 189.4 秒。

GLM-5.3 发起 4/4 次请求，传输日志有四次连接重置记录，耗时 65、31、34、30 毫秒。四次都没有 HTTP 状态、最终回复或用量，token 和费用未知。该桥配置的远侧上限为4096，成功返回时本应对整段最终回复应用本地768 token 准入。这次没有文本可核验。桥接将相同提示内容以角色标签串接到用户消息，保留了远端系统设定，也没有公开与本地相同的采样控制。
