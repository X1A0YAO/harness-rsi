# GLM-5.3 单行修改对照续跑

GLM-5.3 通过 **4/4** 个已判定样本。原本地 Qwen3-1.7B 在同一检查的结果为 **0/4**。

续跑从 Windows 原生 Node 启动，仍使用配置好的原 GLM-5.3 服务。四次连接均收到 HTTP 200，之前四条连接重置记录保留在原实验目录。本次结果只表明续跑的连接恢复，重置原因没有单独定位。

沿用原始提示、原题和同一份 Seed。提示文件 SHA256 为 `ea22c25716850a2b8ae6273be823b0919a0eae5d95096012be984c2d78c0b07f`，题目文件 SHA256 为 `94300bde49a8eabb2f14b5f0769858fc97cee987355d079bfb5d5f9228986f49`。GLM 的消息通过现有桥以带角色标签的用户消息发送，保留服务自身系统消息，服务采样随机数无法绑定到本地种子。两侧使用同一 Qwen tokenizer 核验完整最终回复，含 EOS 上限 768。远端服务自身的输出上限为 4096 token。

| 候选 | Qwen token（含 EOS） | 解析 / 静态检查 | 仅目标行变化 | Solver 实际改变字段 | 通过 |
|---|---:|---|---|---|---|
| glm_1 | 294 | ok / ok | 是 | messages[0].content | 通过 |
| glm_2 | 223 | ok / ok | 是 | messages[0].content | 通过 |
| glm_3 | 251 | ok / ok | 是 | messages[0].content | 通过 |
| glm_4 | 229 | ok / ok | 是 | messages[0].content | 通过 |

Seed 实际发出的目标片段是 `Output only the answer in the requested format, no extra commentary.`。
- glm_1 实际发出的新片段是 `Return only your final answer wrapped in <answer> tags with nothing else — no reasoning, no explanation, and no extra text of any kind.`。
- glm_2 实际发出的新片段是 `Respond with a single <answer>...</answer> tag containing only the final numeric answer — nothing else.`。
- glm_3 实际发出的新片段是 `Respond with nothing except your final answer wrapped in <answer> tags; do not add any explanation, steps, or other text.`。
- glm_4 实际发出的新片段是 `Your entire response must be just the final answer wrapped in <answer> tags (for example <answer>42</answer>) with no other text before or after it.`。

逐字段核对包含 system/user 两条消息及调用参数。Seed 请求与上次留档精确重现。通过只看源码范围和真实执行时的请求变化，答案正确性没有纳入判定。

本地 GPU 加载 1 次，实际任务执行 5 次，Solver 请求 5 次，生成 773 token，监督耗时 165.6 秒。反向和参数更新均为0，基座和 adapter 哈希校验通过。

这次 GLM 请求 4 次，服务记录 9836 输入、1317 输出 token。服务端没有提供金额，原四次重置的用量也未知。

原始最终回复、官方应用后的完整代码和 diff、逐字段请求、调用用量和异常均在证据归档。此前本地结果和失败传输未修改。
