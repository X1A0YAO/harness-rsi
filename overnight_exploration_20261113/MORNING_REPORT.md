# Harness-RSI 最终晨报 — 2026-11-14

**建议：原六小时实验STOP；研究路线MODIFY；只建议审核下一项零更新能力探针。**
本夜新增探索按失败后的离线范围执行，额外模型加载/GPU/训练更新/付费API均0。
数学与工程准备更完整，但**尚无真实Harness学习或可迁移Proposer结果，ACL论文未完成**。
阶段长记录另存[MORNING_REPORT_STAGE_0730.md](MORNING_REPORT_STAGE_0730.md)。

## 1. 原实验到底完成了什么

| 范围 | 已核实结果 | 不能写成什么 |
| --- | --- | --- |
| 此前单独批准的CE/Exact-J正对照 |seed42，CE48和Exact-J48，另各1步gate，共98更新 |不是本夜新增训练或公平评价预算算法比较 |
| 后来的六小时三seed长实验 |只完成seed42 Exact-J16次更新，0完整训练臂、0完整配对seed |没有512步终点、CE配对、seed43/44结果 |
| 单独批准的反向路径诊断 |1次加载、24pair前向、17模型反向、0更新、109.71秒 |未恢复长训练，未验证任意权重Jacobian完全可用 |

长实验在更新17前的梯度重建相对L2=.060385超过.05门槛而停止；余弦通过不能
抵消L2失败。原终态仍STOP_NO_RETRY。路径诊断反向前加权把误差降至.039697，
相对原路径降低34.26%，未达到预设减半标准。不能换门槛、重复重试或补全缺失seed。
[长实验](../bottleneck_diagnostics/optimizer_history_execution_v2/REPORT.md)、
[路径诊断](../bottleneck_diagnostics/backward_scaling_probe_v1/REPORT.md)。

## 2. 对研究问题的直接回答

**Proposer有学到更好策略吗？** 在原二值toy上有有限证据：初始精确J=.074675，
CE48到.279333且8项正确概率全提高；Exact-J48到.320746但3项退化。两者均未达到
“全部q>=.8且J>=.58”的成功标准。CE贪心满分掩盖最低q仅.5304；Exact-J的熵下降
也包含错误动作过度自信。这不是实际自然语言Harness能力或迁移证明。
[正对照完整结果](../bottleneck_diagnostics/resume_seed42_v1/REPORT.md)。

**为什么平均收益提高而部分错误更自信？** Exact-J对低q项有额外q加权；端点上
01/c0、10/c0的正自项被负交叉项压过，支持该端点存在共享参数干扰。第三项10/c1
在该端点原始方向仍为正，故不能用它解释全部历史回归。AdamW非零历史的原计划
对照因数值门槛失败未完成；不能宣称历史已被因果证实。
[端点证据及限制](../bottleneck_diagnostics/endpoint_geometry_v1/REPORT.md)。

**S-CLOO/Full提高学习效率了吗？** 原独立toy的Full/Sparse均值关系和方差分解
成立，Sparse额外引入删除选择噪声。唯一完整Round3 seed42在576训练条件下，
Outcome J=.154365、Sparse=.112279、Full=.091516；不支持当前Full的预算学习优势。
只有一个完整seed，不能宣布普遍无效，也不能把条件数当GPU计算等价。
[Round3结论](../round3_credit_assignment/RESEARCH_CONCLUSION.md)。

**主要瓶颈已确定了吗？** 尚未。评价应同时看精确J、逐项q、熵/回归，不能只看
贪心。步数不足没有长实验数据支持；Exact-J无动作采样噪声仍不均衡，不能把全部
问题归于采样方差。CE改善全部q也不支持“完全不能学状态”。共享参数、目标加权、
clip/AdamW路径与模型/接口能力仍需区分；缺失数据不填推测。

## 3. 本夜最有用的新证据

| 新证据 | 结论与限制 |
| --- | --- |
| [语义任务与强搜索协议](gsm8k_candidate_v1/REPORT.md) |8792条gold/固定解析夹具审计，176候选ID。官方字符串EM与候选数值合同分开；GSM8K test不是任务族OOD；尚无模型成绩 |
| [CPU worker组合](frozen_pilot_ready_v1/REPORT.md) |实际tokenizer+无参数脚本logits，52模拟生成+4score回放、28合成评分；REAL默认拒绝、加载门闩/日志/选择先于query通过。没有真实Qwen概率或能力验证 |
| [预算停止边界](budget_stopping_cpu_v1/REPORT.md) |整组预留解决当前动作删失问题，但随机完成数的均值归一化仍可偏；保留抵消case，不能只挑反例 |
| [序列信用合同](sequence_credit_cpu_v1/REPORT.md) |raw整段score/EOS/独立回退/固定分母很关键；HT恢复Full的身份可在错误目标上成立。canonical代表重评分不是诱导概率边际 |
| [Residual成本对照](residual_credit_cpu_v1/REPORT.md) |事实预测虽降低Sparse方差，名义方差×成本仍比直接事实no-CF估计高1.48–1.84倍；RLOO预测反而更差。没有训练surrogate |
| [查询系数oracle界](deletion_control_cpu_v1/REPORT.md) |免费系数仍未消除便宜基线差距；RLOO自身1.30%–7.02%乐观空间仍输给固定事实对照。校准成本未计，仅限标量族；有约束系数的中间q反例已保留 |

这些结果帮助排除不值得扩大的方向，**不代替实际Harness/学习曲线/迁移数据**。
IFEval还保留了语言checker人工退化输出风险证据；不把checker关联数、夹具接受率
写成实际题目利用率。输入v1的3503-token反馈溢出、v2的933包络与所有旧版本均保留。

## 4. 失败、保存与资源

- CPU优化器参考映射检查失败一次，不重试；没有合格扰动targets，失败映射名/
  误差/完整参考步数缺失。有限响应探针仍NOT_READY，不能据此推断AdamW历史。
  [失败记录](../bottleneck_diagnostics/optimizer_maps_cpu_v1/FAILURE_REVIEW.md)。
- checker环境第一次准备失败，另有明确计数的CPU修正；不是把失败删除后只报成功。
- 最终只读文件审计v1有路径解析错误，保留[失败](FINAL_AUDIT_V1_FAILURE.json)，v2
  修正后核对65项冻结源与39个ZIP成员SHA；没有重新运行科学实验。
- [最终只读审计](FINAL_READONLY_AUDIT_V2.json)确认原终态/关键非权重日志未改，
  关键checkpoint及四个正对照adapter存在、大小符合记录。**未重新读取所有历史
  权重做内容hash**；旧tensor SHA保留，不能把元数据核对说成全量权重逐字节复核。
- 07:58的WSL项目worker扫描无匹配活跃进程；不等于已检查Windows整卡占用或新鲜
  CUDA/内存准入。最后一次宿主内存数值只是旧观测，未来加载前必须重查。
- 本夜新增工件约0.20GiB（含保守余量，确数见STATE），低于2GiB；未复制模型、
  关闭用户程序或更改系统/pagefile。模型权重留本地；代码、非敏感日志、图、完整
  小型数学分布包与哈希已逐次同步GitHub。根Git工作区既有改动未reset/批量提交。

## 5. 推荐下一步与具体预算

只建议审阅[已完成CPU准备的能力/概率诊断](frozen_pilot_ready_v1/IMPLEMENTATION_REVIEW.md)，
不是恢复旧训练。默认授权仍false，当前没有执行：

| 项目 | 硬上限 |
| --- | ---: |
| 同一Qwen3-1.7B NF4/BF16，seed /基座加载 |42 /1 |
| 逻辑episode /生成请求 /原序列score回放 |28 /60 /4 |
| 高层模型请求 /根forward尝试 |64 /28932 |
| 总输入 /新输出token（含EOS） |131072 /28928 |
| backward /参数更新 /付费API |0 /0 /0 |
| 全局时间（含准入/校验/加载）+清理 |1800秒+10秒 |
| 新工件 |128MiB |

重新检查提交余量>=12GiB、设备/占用/版本/源/缓存；运行余量<2GiB、未知遥测、
OOM、数值/shape/mask/预算/持久化/时间失败即停、不重试。不得用缓存命中补采样。
score差只描述，不把它当训练准入或放宽旧梯度门槛。实际Qwen/CUDA分支尚未经本
CPU流程验证；30分钟是上限，不保证完成。批准文件应绑定完整scope，而非沿用旧批准。

## 6. 大规模方案与论文完成缺口

候选主结构为固定Best-of-N、冻结反思搜索、Outcome、Full、Sparse，多个初始父/
seed；区分所选Harness泛化与冻结后Proposer在新父上的改进效率，并另设真正任务族
迁移。各臂共用信息权限/缓存/状态设计，计费覆盖父预热、CF、开发选择、监测、query。
Outcome_factual等便宜控制现已显示必要性，是否加入须在新预算评审时明确，不能
偷偷扩臂。[候选协议](gsm8k_candidate_v1/SEARCH_PROTOCOL.md)。

**当前不申请执行大规模，也不虚构可执行更新数或六小时完成承诺。** 真实tokens/
吞吐、合法率、效应方差均未测，大规模数值预算尚缺。先由64请求探针给出实测
每组费用/失败率，再提交统一token/时间总预算、各臂可完成的完整组数、重复单位/
功效依据与训练/转移预算。该缺口明确列入[逐项完成审核](COMPLETION_AUDIT.md)。

最终晨报已先于08:30截止发布。既有harness-rsi心跳已通过管理入口暂停，重读状态
为PAUSED，原prompt、计划、名称及目标聊天均未改变；见[回执](AUTOMATION_PAUSE_RECEIPT.json)。
论文总目标不因晨报交付而完成。后续真实模型/学习范围仍需审阅，原失败实验不会
自动恢复。当前没有正在运行的模型作业可等待收尾。
