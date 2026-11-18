# Reasoning Gym 单步 Base 资源适配

使用已部署的 Qwen3-4B NF4，冻结同一模型作为 Solver，复用原作者 seed、pinned prompt、分支提示、SEARCH/REPLACE 与 manifest、官方 shape/static validator 和 Reasoning Gym patched grader。沿用官方实现，当原始答复没有完整标签时传原文本给 grader，并记录标签缺失。Solver 默认 T=.7 / top-p=.8 / top-k=20 / presence penalty 1.5，Proposer T=.6 / top-p=.95 / top-k=20。两侧禁用思维输出以适配规模。每候选一次试验，两个角色分别最多 1024 和 256 新 token，Proposer 输入最多 6144 token，Solver 保留单题最多2次调用。

maze 和 count_primes 各冻结2道生成 dev 与2道独立评分题（总计8道）。种子见 CONFIG_v4，检查 feedback 和独立评分题不重叠，也检查历史的几组同族切片。dev 的 Seed 反馈供本族三个独立分支共用。同一道题在 Seed 和候选间配对 Solver seed。候选均先做 dev，再做独立评分。未应用补丁的槽位按原作者报告约定计作该族 Seed 分，另列失败计零。已应用补丁的单题运行错误计零。单独记录可执行率、可达 AST、真实调用和逐题得失。禁止按独立分数淘汰或补抽候选。

最多1次加载、6次本地 Proposer 生成、32次任务执行、56次 Solver 请求、20480 个新 token、25分钟，外部 API、反向和更新均0。失败停止，保留证据。少样本区间不能用于复刻论文数值。公开出处未取得原作者 SFT/RL 检查点、语料、固定 dev/held-out 或 evidence banks，本轮实现为语料缺失条件下的 Base 流程验证。论文 Qwen3.5-4B、8候选、25/75题、最多3次尝试、长生成及 format-varied 等与本轮有差异。
