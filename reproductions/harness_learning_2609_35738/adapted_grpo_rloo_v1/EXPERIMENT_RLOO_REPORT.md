# Harness Learning 资源适配：GRPO / RLOO 第一轮小试

最终状态：**COMPLETED_BOUNDED_PILOT**；外部监督退出码 0。

本轮是官方协议/奖励的单卡适配验证，**不是原论文数值复现**。保留了全部历史实验。

**核心结论：MODIFY，先解决提议语义，暂停追加训练。** 原版parser可以接收补丁，
但12个候选中11个可运行，其修改都落在无条件`return`之后。去除这些直接不可达
语句后，11个候选的可达AST全部等于seed；另1个因缩进语法错误被拒绝。
独立题上3个可运行候选共6次配对执行，Solver请求和答案全部与seed一致。
“源码变化/AST变化”的初始gate不等于“行为变化”，本轮该gate不充分。
原始状态、奖励和代码不做事后重写；只读审计新增于SEMANTIC_AUDIT.json。

因此本轮不是“RLOO/GRPO已经训练但无效”，而是两个真实采样评分组都没产生训练信号。
两组奖励均为[0.3,0.3,0.3,0.3]，非零A为0/8，零优势组2/2；实际GPU反向/更新均0。
两臂终态快照的112个LoRA张量逐项等于初始化，Adam状态均为空；没有训练后的P1。

## 实现、CPU与来源

- 官方源码固定13946cdeb24057cb3fcdb95c62c6faec642679c7；未修改upstream。
- Reasoning Gym固定21e6d2a9a581b3e11aafe711abfd37402f8482d5，加官方patch；hash f953b6aa3fcc3a63匹配。
- 60个CPU测试用例最终通过（完整57通过+修复用例单独1通过+缓存接口2通过），另4项EOS控制；最终470文件语法通过。
- 实际Torch/Transformers/PEFT的小随机CPU模型分别验证两种非零梯度/参数更新、旧概率、缓存拒绝和Solver逐字节不变。这些不算真实任务学习。
- 真实生产run()的CPU scripted-generation集成实际走过40个子进程任务、36次模拟Solver、12次模拟Proposer和两种零更新组；不算GPU成绩。
- CPU失败均保留，详见CPU_PREPARATION_FAILURES.md。官方固定数据的逻辑题canary缺失，官方脚本跳过；不将hash等同于完整原始数据复核。

官方来源：[论文](https://arxiv.org/html/2609.35738v1)、[源码](https://github.com/AlvinZH04/Harness-Learning/tree/13946cdeb24057cb3fcdb95c62c6faec642679c7)、[奖励定义](https://github.com/AlvinZH04/Harness-Learning/blob/13946cdeb24057cb3fcdb95c62c6faec642679c7/he_rl/reward/README.md)。

## 资源及复现偏差

| 项目 | 本轮 |
|---|---|
| 初始化 | Qwen3-1.7B NF4 + fresh r8 FP32 LoRA；没有使用历史菜单adapter |
| 缺失产物 | 官方SFT权重/432轨迹/证据池/固定评价数据/日志未取得；Base→RL不能称SFT→RL复现 |
| 数据 | 生成的替代切片，maze训练、count_primes OOD；每切片2题，10题hash互斥 |
| 输出 | Proposer768、Solver384；双EOS，支持局部代码修改及最多2个Solver请求/题；细则见RUNTIME_SURFACE.md |
| 训练 | seed42，K4，每算法最多1组/1更新，共享初始化/题目/奖励/配对采样seed |
| 预算 | 一次加载，60任务/60Solver/24Proposer，最多2更新、12反向，60分钟，失败不重试 |

没有更换为GSM8K、没有新增答案格式0.5分、没有将菜单动作冒充代码修改。独立子进程只收源码和公开问题；评分entry留在父进程。

## 实际执行与成本

```json
{
  "counts": {
    "model_loads": 1,
    "task_executions": 38,
    "solver_requests": 34,
    "new_tokens": 5893,
    "proposer_requests": 12,
    "teacher_forwards": 0,
    "backwards": 0,
    "updates": 0,
    "root_forwards": 5893
  },
  "supervision": {
    "returncode": 0,
    "elapsed_s": 718.1723517629999,
    "owned_child_exit": true,
    "retry": false
  },
  "completed_generations": {
    "proposer": 12,
    "solver": 34
  },
  "rollout_prompt_tokens": 33149,
  "rollout_completion_tokens": 5893,
  "truncated_generations": {
    "proposer": 0,
    "solver": 0
  },
  "task_Proposer_Solver_external_API_calls": 0,
  "GLM_development_requests": 2,
  "GLM_tokens": null,
  "GLM_money": null,
  "token_scope": "Logical completed generation inputs/outputs; not FLOPs, not teacher/checkpoint recomputation tokens. Incomplete request is not inferred."
}
```

初始Windows内存准入：`{"observed_utc": "2026-11-17T15:23:42.2935296Z", "committed_bytes": 56009195520, "commit_limit_bytes": 85241937920, "available_physical_mib": 12686, "headroom_gib": 27.225112915039062}`。

GPU准入：`{"free_MiB": 5197, "minimum_MiB": 4096}`。

## 独立正确性与代码有效性

| 条件 | 任务族 | 成功/实际题执行 | task score |
|---|---|---:|---:|
| seed_baseline | maze | 0/2 | 0.0000 |
| seed_baseline | count_primes | 0/2 | 0.0000 |
| fixed_tool | maze | 2/2 | 1.0000 |
| fixed_tool | count_primes | 2/2 | 1.0000 |
| seed_repeat | maze | 0/2 | 0.0000 |
| seed_repeat | count_primes | 0/2 | 0.0000 |
| untrained (2/2可运行候选) | maze | 0/4 | 0.0000（失败候选计0） |
| untrained (1/2可运行候选) | count_primes | 0/2 | 0.0000（失败候选计0） |

grpo 独立后测未运行：{"status": "NOT_RUN_ZERO_UPDATES", "adapter_equal_initial": true}。

rloo 独立后测未运行：{"status": "NOT_RUN_ZERO_UPDATES", "adapter_equal_initial": true}。

Task score来自原grader；能解析、能编译、能运行或得到有效性奖励，均不等同于答对或相对seed改进。候选不按heldout成绩筛选；同一2题反复使用，不能把所有候选×题当成独立样本。

每族只有2个独立问题；seed另重复1轮仅能提供极粗的执行波动观察，不能可靠估计方差或给出算法显著性结论。未将oracle best-of-N当部署效果。

仅供描述的每族n=2 Wilson 95%区间：0/2约[0,0.658]，2/2约[0.342,1]。
这些宽区间也不足以证明固定工具在任务族分布上的稳定优势；不能将多个候选在
同两题上的重复执行当作更多独立题。fixed_tool是人工按公开规则编写的BFS/质数计数，
不属于Proposer学得的工具，也没有使用评分entry或参考答案。

![独立题描述统计](PILOT_TASK_SCORES.png)

这是描述性分数图，不是学习曲线：真实更新数为0，没有曲线可报告。

## 配对训练组与有效梯度

| 算法 | 奖励 | 非零A/候选 | 实际更新 | 梯度范数(clip前) |
|---|---|---:|---:|---:|
| grpo | [0.30000000000000004, 0.30000000000000004, 0.30000000000000004, 0.30000000000000004] | 0/4 | 0 | 未反向 |
| rloo | [0.30000000000000004, 0.30000000000000004, 0.30000000000000004, 0.30000000000000004] | 0/4 | 0 | 未反向 |

停止/结论标记：`ALL_TRAINING_GROUPS_ZERO_ADVANTAGE_NO_LEARNING`。

GRPO使用sample-std标准化、token级ratio/clip0.2与负优势dual_clip3、token-mean；RLOO使用其他样本均值基线、完整序列logp求和后组平均，不做长度归一化/clip。两者KL=0、无critic、各组只更新一次，旧缓存绑定基座/采样/adapter/prompt/响应。全同奖精确返回0，不造信号。

重要识别限制：在同一初始组且ratio=1时，两种完整组梯度仅差正的标量：g_RLOO/g_GRPO=(std+1e-6)*total_completion_tokens/(K-1)。因此一轮、相同AdamW/梯度裁剪主要检查工程和尺度，无法区分长期算法效率。裁剪在单次on-policy更新前通常不激活；不能据此称PPO稳定性已得到验证。

只读核验确认两臂完整rollout缓存逐项相同（包括prompt、completion、support、old-logp、
奖励及参数/采样上下文）；各花4 Proposer候选、8次奖励题执行。零优势跳过了真实
NF4非零梯度gate，故不能声称该GPU路径的反向稳定性已获验证，也不能估计梯度方差。

## 为什么没有可学习信号

以grpo_train_0为例，模型的SEARCH只有`async def solve(...)`一行，REPLACE却粘贴
与原版相同的整段函数。官方文本替换忠实插入这段函数，原函数体仍保留在首个
`return`后，成为不可达重复代码。不是本地applier擅自追加/修改；CPU按原始生成
文本独立重放官方parser/static checks，12/12与保存源码和状态完全匹配。

本轮可确定的主要瓶颈是**可运行但没有实质行为变化的提议**；有效性奖励本身不能
区分它们。不能通过改reward、丢弃这些候选或增加优化器步数来制造正信号。
原版SFT初始化缺失是重要外推限制，但本轮不能证明“SFT一定能修复”或“1.7B能力不足”。

本次Proposer 12/12、Solver 34/34都未触发输出截断，未发生OOM；PyTorch峰值
allocated约1.664GiB（不是整张卡总用量）。所以这次零优势不来自实际截断或资源失败。
seed两轮都答错，只能描述本小样本内未见救回，不能推断一般Executor方差为0。

## One-step / Two-step

未执行：本轮零训练信号、零更新后停止，不为补齐矩阵重新加载模型。

原RESULTS.json中的预置文字按“完整计划56次执行，剩4次”解释未做two-step；
**实际只执行38次，剩22次**，因为零更新省略了两臂后测。该预置理由不适用于
实际计数，在此更正；不改写原日志。未使用额度不等于授权第二次加载或追加阶段。

没有两步结果，不推断已证明局部最优。正式比较需要第二次修改只见公开feedback，并为独立重复one-step安排相同总执行预算。

## 研究判断与下一步

**MODIFY**：本轮实际任务更新数=0。验证了代码接口和CPU梯度实现；真实NF4
非零梯度gate未触发。下一优先级是提议的可达行为变化，而不是优化器或优势方差调参。

- RLOO是否产生有效任务梯度：没有；组内A严格全0，按规则未反向。CPU合成梯度不作任务学习证据。
- 非零优势比例：0/8候选，两个零优势组；硬件梯度范数/方差未测量，不填造数值。
- RLOO是否胜过未训练Proposer：没有训练后模型，不能声称胜出或算法失败。
- 是否胜过Executor随机波动：当前题量/重复数不足以可靠确认，不将平均数差异称稳定收益。
- 算法对比：一组/一更新不足以估计学习效率；原版SFT初始化、模型大小、长输出和固定数据缺失构成重大外推限制。
- 下一步先核实原SFT产物能否取得；另备4候选、8任务、16 Solver、一次加载、15分钟、零更新的协议范围澄清对照，见NEXT_MINIMAL_DIAGNOSTIC.md，仅供审核。此次不执行。
- ACL标准：当前不是可投稿的有效性证据；需要可执行修改、独立任务收益/救回与回归、跨任务多seed和等预算重复验证。

GLM实际用于两个独立开发审查；未读本地文件、未执行测试、未接触独立测试答案。采纳点均本地核验；工具不暴露usage/金额，故token与费用标缺失，不声称已测得提效。

## 可复现产物

参见RUN_COMMANDS.md、CONFIG.json、IMPLEMENTATION_v2.json、DATA.json、CPU测试/JUnit、real_execution原始日志与CHECKPOINT_MANIFEST.json。模型/optimizer .pt只保存在本地，清单给出哈希；GitHub是否上传以发布清单为准。

收尾只读核对：训练实现冻结哈希全部未变，所有自有模型/任务进程已退出，基座/量化/
buffer哈希前后相同。首次WSL git status将Windows CRLF工作树误报为dirty；独立
Git blob核查354个官方文件中5个原字节相同、349个仅CRLF差异，其他差异0。
保留首次误报日志，结论以POSTFLIGHT_v2.json为准；没有改动源码或Git配置来消除告警。

GitHub发布范围是代码、配置、报告/图及可重组的完整文本日志/执行源码归档；
三个本地.pt快照（约19.4MB）不上传，均已给出SHA256，不能把GitHub报告称为远程权重备份。
