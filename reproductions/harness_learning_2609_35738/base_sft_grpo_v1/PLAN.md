# Reasoning Gym 的 Base → SFT → GRPO 单卡比较

本轮使用原项目的 seed Harness、标准 SEARCH/REPLACE 与 CHANGE_MANIFEST、官方补丁解析、梯度目标和有效性 reward ladder。依赖上一次已经验证的官方源码、grader 和本地 Qwen3-1.7B NF4。同一基座承担 Proposer 和冻结 Executor，Executor 角色关闭 adapter。保留原始响应、完整补丁源码、每题请求和评分，以及三阶段可重载的 PEFT adapter 和优化器状态。

在官方 SFT 模型、语料和固定题集未取得的情况下，本轮是单卡适配。GLM-5.3 根据已保存的 maze 公开失败轨迹生成最多两条独立候选，复用官方的生成、运行筛选、只监督回复三步。教师可见同一 SFT prompt 和长度提示，每请求最多4096输出 token，最多195秒，使用已授权实验室渠道。每个候选在独立 SFT 筛选题上通过 score≥max(parent+0.08,0.40)、静态检查、源码去重、完整学生 token 长度检查和任务执行检查才可入选。监督目标是教师最终答复，教师推理单独记录。因为只有一个训练族，语料占比和交叉验证无法复刻。没有通过筛选的示范时跳过 SFT 和 GRPO，并保存 Base 评价。

训练族 maze，独立评价族 count_primes。已公开的 maze seed 2026111701 两条运行作为 SFT 反馈。生成器按 seed+index 取样，各新切片 seed 间隔至少 100。SFT 筛选 maze 2026112001，RL 反馈 maze 20261120101，RL 奖励 maze 20261120201，评价反馈 count_primes 20261121101，独立评价 count_primes 20261121201。每切片两题。新题按固定 seed 和索引生成，对照上轮全部题目逐题去重。独立评分题仅在训练检查点锁定后加载。三个 Proposer 样本共享独立评价反馈、初始 Harness、候选数2、采样 seed 4251/4252、相同配对 Executor seed 和完整题目。两个候选都计入评价。无效候选按0任务分，不能作为已实际执行。单列未修改 seed Harness，全部结果按题配对且同时报告成功数、可运行率、行为变化。可达性审计只在实际评分后用于报告。

SFT 完整回复交叉熵，屏蔽 prompt，等权 token，不截断，QLoRA r8、alpha16，AdamW lr 1e-4、max grad norm 1，4遍固定顺序、每示范每遍一次更新，最多8次。GRPO 从保存的 SFT checkpoint 重载 adapter、新建 AdamW lr 1e-6，K4，一个上下文一次更新，标准化、token mean、clip 0.2、dual clip 3、无 KL；保留上轮按实际截断采样 support 计算 logp 的本地实现。全部候选同奖时跳过反向/更新，归档同权重的终点尝试并如实标记。复用上一轮 temperature/top-p/top-k 与上下文配置，保持同一打分和模型限制。边界内完成一次内存准入及模型加载。训练过程中若非有限、回放概率不匹配或资源失败，记录并停止，保留已完成结果。

本地阶段上限为40分钟、一次模型加载、最多10个 Proposer 请求、32次任务执行、60个 Solver 请求、30720新 token、12前向/12反向、8次SFT和1次GRPO优化器更新。两个训练目标使用现有 Qwen3 依赖以及 CPU 数值和接口测试。任务级超时、温度、padding/EOS 与实际模型版本同上一轮。外部请求限上述两个教师请求。单次规模，没有重复采集或追加更新。
