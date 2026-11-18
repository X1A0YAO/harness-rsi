# Reasoning Gym · 单句反馈 A/B 对照

固定已经部署的本地 Qwen3-4B NF4、原 Seed、官方 patched grader、修复后的文本 Solver 接口、同一批题及逐题配对 seed。A 使用原先两道 dev 题面、Seed 输出和分数。B 仅在原 evidence 内末尾追加 `The answer tags were parsed successfully, but the numeric answer was incorrect.`。先以原 grader 和修复接口的原始 trace 核验四道所示 dev 样例。正对照结果、正确答案和算法提示均不进入追加反馈。

每组每族三个槽位。A 仅在原始消息、原始 token 化、生成配置、seed、补丁、题目、修复后执行链与评分可核验时复用已封存的六个候选和分数。本轮使用上一实验的 Seed 实测记录作共同配对对照。B 按原同族分支 seed 重新生成六次。先封存六个原始输出和应用检验，再跑原有 dev 和独立题。重复、无效、空补丁与运行错误保留。未应用槽位按上轮方式填 Seed 原分并另报计零；已应用补丁的单题运行或评分错误计零。独立题已用于前序实验，沿用作固定配对评估。

仅一次加载，6 个新 Proposer 请求，每个至多 1024 新 token。最多 24 个新任务、48 个 Solver 请求（每题至多两次，每次至多 256 新 token）、累计 18,432 新 token、25 分钟。零 API、零反向、零更新。CPU 审计可复用已保存的 Solver 文本，跟踪候选实际执行的代码和请求，确认没有改变评估返回值。所有门禁在 GPU 前检查，若运行出现基础设施失败则停止，保留已有证据。
