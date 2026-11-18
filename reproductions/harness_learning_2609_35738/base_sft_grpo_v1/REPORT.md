# Reasoning Gym 小试结果

教师完成 2/2 个请求，0 条示范通过筛选。实际 SFT 更新 0 次，GRPO 更新 0 次。

本轮使用 GLM-5.3 教师和本地 Qwen3-1.7B NF4 学生。冻结 Executor 使用相同基座，禁用 Proposer adapter。原论文 SFT 产物和35B教师未取得，因此结果属于单卡适配。[来源核查](SOURCE_CHECK.md) [冻结方案](PLAN.md)

## 教师筛选

| 候选 | 原 Harness 任务分 | 入选门槛 | 候选任务分 | 学生回复 token（含 EOS） | 结果 |
|---|---:|---:|---:|---:|---|
| demo_0 | 0.0 | 0.4 | 0.5 | 1237 | 超出 768 token 上限 |
| demo_1 | 0.0 | 0.4 | 0.0 | 1146 | 得分和长度均未通过 |

教师实际用量 4732 输入、5371 输出 token，覆盖 2/2 个请求。服务端金额字段为空。原始提议、接口记录、筛选分数及拒绝理由均随运行保存。
- demo_0 两道筛选题的得分为 [1.0, 0.0]，执行路径为 `[{'index': 0, 'solver_calls': 1, 'path': 'fallback_llm'}, {'index': 1, 'solver_calls': 0, 'path': 'bfs'}]`。
- demo_1 两道筛选题的得分为 [0.0, 0.0]，执行路径为 `[{'index': 0, 'solver_calls': 1, 'path': 'fallback_llm'}, {'index': 1, 'solver_calls': 0, 'path': 'bfs'}]`。

两个教师补丁均通过官方解析和静态检查，且改变了可达执行逻辑。第一条仅救回一道题，救回来自改过提示后的 Solver 回退。两条补丁的 BFS 分支均在各自触发的题上答错。这个两题结果无法估计回退策略跨题收益。两条回复皆以 Qwen tokenizer 重新计数，完整监督目标都超过原定的 768 token 上限。

## 独立对照

| 条件 | 候选 | 可运行候选 | 答对/实际执行 | 两道题的平均任务分 |
|---|---:|---:|---:|---|
| Seed Harness | — | — | 0/2 | [0.0, 0.0] |
| BASE Proposer | 2 | 2 | 0/4 | [0.0, 0.0] |
| SFT Proposer | 缺失 | — | — | — |
| GRPO Proposer | 缺失 | — | — | — |

Base 的两个非空代码补丁都增加了不可达语句。去掉直接出现在 return 后的语句后，可达 AST 与 Seed 相同。四个配对运行的 Solver 请求和返回答案逐项相等。可运行率因此为 2/2，观察到的任务分增益为 0。两道题上的 0/2 成功率对应描述性 Wilson 95% 区间约 [0,0.66]。未得到训练检查点，SFT 与 GRPO 的独立成绩均缺失。

独立集只有两道 count_primes 题。相同题在两个候选之间重复，有效样本量不能按候选与题的乘积计算。未执行的候选在策略平均任务分中计 0，在实际执行分母中排除。逐题分、补丁语义和实际请求差异见原始执行记录及 OBSERVATIONS.json。

分工在数据预处理时固定。训练和教师筛选不读取独立评价题或答案。评价脚本在 TRAINING_SEALED.json 生成后才打开测试文件并校验哈希。冻结方式和数据文件的实际哈希以 SEAL.json 为准。CONFIG.json 中继承自上轮的 data_sha256 与 plan_sha256 对应上轮资产。

## 完成度与资源

本地耗时 302.0 秒，退出码 0。一次性计数为 `{"model_loads": 1, "task_executions": 14, "solver_requests": 12, "new_tokens": 2098, "proposer_requests": 2}`。

复现命令使用前一轮已经固定的 WSL Python 环境。在仓库根目录执行 `teacher_prompt.py` 和 `check_cpu.py`，由 Windows Node 执行 `collect_teacher.mjs`，再用 WSL Python 执行 `prepare.py` 和 `launch.py`。CPU 检查验证了目标 token 的损失及梯度、官方补丁执行和随机小模型的 PEFT 保存重载。GPU 阶段验证了 Base adapter 重载，冻结 Executor 的参数和量化哈希前后一致。实际数据、完整补丁、教师接口和执行轨迹随日志归档。Base adapter 文件保留本地，在 OBSERVATIONS.json 中列出 SHA256。

**MODIFY**。预算内没有入选示范，三阶段比较受阻。应先确认教师能在既定协议和长度内生成通过实测筛选的完整修改。
