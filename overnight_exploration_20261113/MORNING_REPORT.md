# Harness-RSI 夜间报告（阶段版，尚非最终晨报）

**截至2026-11-14 01:24 Asia/Shanghai。** 此文件先行保存当前证据，后续只追加真实
完成内容。最终晨报截止为11月14日08:30；当前夜间任务尚未标记完成或暂停。

## 结论先行

**MODIFY：停止扩大当前toy长训练，保持原失败停止规则。** 数学、收益监测和局部
向量证据已经较多，仍未证明低方差信用能转化为同总成本学习收益，更没有真实
Harness或Proposer迁移结果。今夜有效授权只有离线工作，不用剩余GPU额度补跑。

## 原六小时实验的实际结果

| 项目 | 实际 |
| --- | --- |
| 完成训练 |仅seed42 Exact-J16次更新 |
| 未执行 |第17次更新、CE、seed43/44 |
| 完成配对seed |0 |
| 停止门槛 |t=16梯度重建相对L2约6.04%，超过原5% |
| 状态 |STOP_NO_RETRY，未自动恢复 |

不能给不存在的三个seed统计平均、误差条或配对差异。完整原始记录见
[长实验报告](../bottleneck_diagnostics/optimizer_history_execution_v2/REPORT.md)。

## 已有机制证据，而非本夜新训练

- CE48在同模型上改善全部8项正确概率；Exact-J48平均收益更高但3项退化。
  这说明平均收益隐藏局部回归；不能直接证明容量不足或指定AdamW根因。
- 已单独批准的零更新路径检查完成：反向前加权将失配从6.04%降到3.97%，改善
  34.26%，没有达到预设减半标准；不是测量工具完全修复。
- t=16固定向量的逐项误差界保留两个XOR负向内积；不是有限参数移动的实测响应。
- 固定线性几何代理中，均衡状态下Full名义方差成本为Outcome的13.57%，均匀
  Sparse为116.74%。理想采样方差优势仍可能与实际学习脱节；它不是实际QLoRA
  协方差测量。父样本oracle仅约3.18%的乐观优势尚未计其信息成本。

来源分别为[正对照](../bottleneck_diagnostics/resume_seed42_v1/REPORT.md)、
[路径检查](../bottleneck_diagnostics/backward_scaling_probe_v1/REPORT.md)、
[向量符号](../bottleneck_diagnostics/response_robustness_cpu_v1/REPORT.md)、
[信用几何代理](../bottleneck_diagnostics/credit_geometry_proxy_cpu_v1/REPORT.md)。

## 本夜新增工作与失败

一次CPU-only优化器参考检查读取原联合梯度与保存状态，在严格公式/舍入一致性
断言停止，exit1，无重试。没有生成可用targets或结果表。日志未保存失败映射名、
误差大小及精确完成的完整向量参考步数；只能给出1–5次，另有3次小向量CPU步。
这些都是一次性CPU张量副本，不是模型训练。不能用缺失指标判断历史作用。

失败实现保留，详见[失败审阅](../bottleneck_diagnostics/optimizer_maps_cpu_v1/FAILURE_REVIEW.md)。
这是一项可观测性不足的验证失败，不是AdamW数学错误或模型能力上限的证据。

提出[直接有限响应设计](../bottleneck_diagnostics/finite_response_v1/REVIEW.md)：
使用保存的真实联合梯度，比较等位移范数的raw/H/reset方向，两种尺度，共64前向、
0反向、6次显式临时参数扰动。**CPU前置未通过，当前NOT_READY且未执行。**

另形成[真实语言任务候选协议](NEXT_REAL_TASK_DESIGN.md)：IFEval可行子集、两个
独立生成的自然语言槽位、父槽位恢复的合法反事实、固定双次Executor、严格总成本
账本、强冻结反思搜索与独立query迁移。后续已完成
[数据元数据审计](ifeval_metadata_v1/REPORT.md)：541条唯一题目，事前规则保留513条，
候选ID划分176条；没有模型分数、verifier运行或训练。原9族图连通，单族holdout
不能冒充全族隔离。所选48个OOD/support中33个涉及语言检测异常通过的checker，
已补做下面的手写边界网格。实际题目/模型利用率尚未测量。

[两槽位与预算合同原型](contract_v1/REPORT.md)完成8组CPU边界检查，包括调用前
预留、失败保留上限与query标签访问拒绝。它还是内存原型，事件持久化和真实task
ID权限未完成，不是可直接运行真实模型的实验代码。

后续[合同v2](contract_v2/REPORT.md)已用冻结task ID和完整持久快照通过6组CPU
检查，覆盖失败保留预留、只读恢复和写盘错误停止。仍未验证真实断电、并发或
模型/adapter/tokenizer路径，不能宣称真实runner完成。

[首次checker环境准备](verifier_semantics_v1/REPORT.md)在venv/ensurepip阶段失败，
当时未下载依赖/执行网格；旧失败与部分环境完整保留。后续[四个只读探针](bootstrap_readonly_v1/REPORT.md)
发现复制解释器的标准库落到/install并缺少encodings；物理基础解释器正常。

据此另记**累计第2次环境准备、1次明确的CPU修复**，改用物理creator并预检stdlib，
保留原版本、题目与fixture字节。[环境修复及首次判分网格](verifier_repair_v2/REPORT.md)
完成：setup458.31秒、约101.78MiB；30次直接检测、180次strict，44项控制全通过。
数字/标点/emoji在纯英语/法语12个固定检查中均接受，大小写/组合24检查均拒绝。
无关英文长句在10/24形式检查中接受。两个detector seed未观察到差异，不推断
全局确定性。原官方模块SHA未变，未增加或替换测试字符串。

这是手写夹具证据，不是实际IFEval题目、模型reward-hacking率或可迁移学习结果。
静态33/48关联不等于33个漏洞题；此次没有在所测大小写输入复现非语言串异常利用。
这条判分证据与旧toy优化退化是不同问题，不把它倒用为旧训练失败的原因。

## 夜间累计预算

- 额外GPU探针、模型加载、GPU时长、训练更新、付费API：均0。
- CPU优化器检查1次，失败后不重试。
- 源文件获取1次、元数据审计1次、合同CPU测试1次，均通过；没有执行verifier。
- 合同v2 CPU测试1次通过。checker环境准备累计2次：1次失败、1次有依据的CPU修复；
  固定网格实际执行1次，无网格重跑，30检测/180strict。没有重跑原训练/优化器。
- 原长实验失败使“最多2探针/60分钟/96更新”的条件额度不能用于今夜GPU工作。
- 权威状态见[STATE.json](STATE.json)；后续触发不能重置额度或把旧批准当成新批准。

## 候选方向与建议

| 方向 | 当前信息价值与边界 | 建议 |
| --- | --- | --- |
| 继续原三seed长训练 |违反原失败停止；测量一致性未修复 |STOP |
| 只优化Sparse组件抽样 |已有oracle显示改进空间有限，且信息未免费 |低优先级 |
| 直接有限响应验证 |可绕开任意权重Jacobian假设；CPU参考仍未通过 |MODIFY，先补可观测性与独立审阅 |
| 真实语言任务接口、合法归因及成本账本 |直接补齐论文缺失的环境与强对照设计 |GO，仅离线准备 |
| checker退化输出与异常策略 |固定CPU网格验证纯语言异常接受，大小写/组合对同组输入拒绝 |MODIFY，保留官方分数并预注册任务效用与退化评价 |
| 完整RL、多seed、OOD主实验 |当前无能力/吞吐数据，不能承诺预算或性能 |仅形成待审批方案 |

后续大规模方案必须在小型能力检查后，用实际token/episode成本、合法修改率、
效果覆盖和波动决定样本量/预算，包含Outcome、Full、Sparse、强冻结搜索及迁移。
本阶段不伪造一个“足以中稿”的结果或未经实测的本地运行时估计。论文目标仍未完成。
