# 机制证据状态更新：2026-11-13

这是追加的当前状态，保留旧路线、旧证据清单及其冻结哈希；不是ACL论文完成声明。

2026-11-14 当前补记：三次冻结任务探针已有实际生成与格式/接口结果，详见
[52 文件只读重算](real_task_evidence_20261114/REPORT.md)。真实任务仍没有归因学习、
等总成本训练对照或改进能力迁移证据；旧 toy 排名的解释不因此改变。16 请求
factorial 的 worker 通过 55 文件语法和 92 项 CPU 控制，但真实模型阶段等待审核。
本文下方按时间追加的“未执行”表述保留为当时状态，不当作当前全部历史。

| 问题 | 当前证据 | 尚缺什么 |
| --- | --- | --- |
| 同一1.7B是否能改善已知映射 | seed42 CE48的8项q全部改善且贪心全对；精确J=0.27933；Exact-J48的J=0.32075但3项退化 | 全八项高置信拟合、跨seed稳定性 |
| 共享参数方向冲突是否可见 | Exact-J48的两个XOR项在重建方向为负；后来t=16与已保存联合梯度的固定向量内积仍负，且逐项误差界保留符号 | 独立margin反向向量自身的数值误差、真实有限步响应和历史因果，不能把局部向量当已执行训练 |
| AdamW历史是否解释旧退化 | 旧48步缺失矩和逐步位移；新六小时实验仅完成seed42 Exact-J16，t=16重建门槛失败后停止 | 非零历史对照尚未完成；不能用t=0零历史恒等检查代替 |
| 数值门槛为何失败 | 保存数组CPU分解发现抵消放大相对误差；已批准路径检查：反向前/后加权失配3.97%/6.04%，改善34.26%，未达减半标准 | 缩放解释不完整；kernel/精度、非严格确定性等尚未区分，不能恢复旧长实验 |
| 信用估计的方差优势是否值成本 | 既有数学/七个冻结策略点支持Full相对Sparse的条件方差改进；唯一完整seed42的等训练条件学习仍Outcome更高 | 多seed、总成本公平对比、实际参数/优化过程的可靠测量 |
| 共享几何是否消除Full的理想方差成本优势 | 新CPU固定t=16映射：均衡状态名义方差成本O245.906/F33.374/S287.079；Full优势仍在 | 这是任意权重映射未验证的线性代理，不能当实际QLoRA协方差或解释历史F48学习结果 |
| Proposer是否能迁移改进Harness | 仍只有受限四状态toy与既有数学/工程诊断 | 固定Executor真实编辑、独立任务测试、冻结Proposer同预算搜索基线与迁移实验，尚未获本轮执行授权 |

可支持的当前论文方向是“组件归因的方差收益与预算/优化收益并不等价，需同时计成本、参数几何与评价覆盖”；这是待继续检验的研究问题，尚不是已完成的普遍结论或创新性证明。不能将工程数值失败包装为S-CLOO无效定理，也不能将解析无偏/低方差包装成学习与迁移优势。

优先事项：零更新路径诊断已完成但未修复测量一致性。下一项应考虑直接记录真实联合方向的有限响应及历史/重置优化器响应，避免默认复用任意权重Jacobian；当前未执行此项。长实验保持停止，不放宽已失败门槛。真实Harness和大规模投入仍需单独审核。

来源：[正对照](../bottleneck_diagnostics/resume_seed42_v1/REPORT.md)、[端点诊断](../bottleneck_diagnostics/endpoint_geometry_v1/REPORT.md)、[中断长实验](../bottleneck_diagnostics/optimizer_history_execution_v2/REPORT.md)、[已有数组CPU定位](../bottleneck_diagnostics/gradient_mismatch_cpu_v1/REPORT.md)、[待审核路径协议](../bottleneck_diagnostics/gradient_mismatch_cpu_v1/PATH_REVIEW.md)。

后续完成的来源：[路径检查](../bottleneck_diagnostics/backward_scaling_probe_v1/REPORT.md)、[固定向量符号](../bottleneck_diagnostics/response_robustness_cpu_v1/REPORT.md)、[信用/几何线性代理](../bottleneck_diagnostics/credit_geometry_proxy_cpu_v1/REPORT.md)。

夜间补充：使用原联合梯度与保存AdamW状态的独立CPU参考检查在严格数值门槛停止，
没有产生可用目标或模型响应。缺失逐映射失败指标，不能宣称已经区分历史影响。
见[失败审阅](../bottleneck_diagnostics/optimizer_maps_cpu_v1/FAILURE_REVIEW.md)。
新的[有限响应设计](../bottleneck_diagnostics/finite_response_v1/REVIEW.md)仍NOT_READY；
原长实验失败后的夜间范围只有离线工作。真实语言任务的
[候选协议](../overnight_exploration_20261113/NEXT_REAL_TASK_DESIGN.md)已具体化，但
当时尚无数据划分、模型能力检查、RL或迁移结果，不进入论文已完成证据。

2026-11-14 00:00离线更新：现在已完成541条IFEval元数据审计及176条候选ID划分，
不是模型评价。原数据9族共现图连通，不能把候选单族holdout称为全族隔离。
所选48条OOD/support中33条涉及语言检测异常时通过的checker，需要先验证退化
输出风险。合同原型的8组CPU边界测试通过，但持久日志、真实task ID权限、
tokenizer与Executor隔离尚未实现/验证。当前优先补这些离线基础，而不是重复
旧优化器失败或开始GPU；见[数据准备报告](../overnight_exploration_20261113/ifeval_metadata_v1/REPORT.md)
和[合同原型边界](../overnight_exploration_20261113/contract_v1/REPORT.md)。

00:36更新：[合同v2](../overnight_exploration_20261113/contract_v2/REPORT.md)已在模拟
调用上验证真实task-ID绑定、持久快照和预算守恒，仍无实际模型/断电/并发证据。
[判分环境准备](../overnight_exploration_20261113/verifier_semantics_v1/REPORT.md)在
venv/ensurepip阶段停止，未下载依赖、未执行checker、无动态风险率。按范围不重试，
不要把合同PASS或安装失败解释为语言任务效果或checker已经通过/失败。

01:24更新：通过只读路径对照定位首次引导的标准库查找错误，另记第2次CPU准备
成功。首次手写网格完成180strict+30检测，44控制通过；数字/标点/emoji在纯语言
检查12/12接受，在大小写/组合24检查均拒绝。无关英文长句10/24接受，体现形式
约束与内容效用边界。该网格不是实际IFEval题目、模型利用率或RL/迁移证据。
原环境失败保留、累计修复尝试为1，原训练和优化器尝试不重跑；见
[只读定位](../overnight_exploration_20261113/bootstrap_readonly_v1/REPORT.md)及
[修复/判分夹具](../overnight_exploration_20261113/verifier_repair_v2/REPORT.md)。

02:08更新：[阶段缓存成本合同](../overnight_exploration_20261113/stage_cache_v1/REPORT.md)
一次CPU检查通过1152trial。互异G4的Full模拟调用从无复用24降到每parent配对nonce20，
共同nonce17；Sparse16→14/12.9375，Outcome8。计入预热并保留重复/no-op情景。
这是执行图的有条件计数，不是模型加速、实测梯度方差或学习收益；不可据此改写
旧toy预算/排名。噪声设计与各方法统一缓存政策将决定未来成本比较的合法性。

02:22更新：[实际tokenizer输入合同](../overnight_exploration_20261113/input_contract_v1/REPORT.md)
保留176个候选ID，最大分段输入包络839，541控制通过。分段保留IDs与canonical
全文重分词不保证模型行为等价；未来cache必须绑定实际IDs。一次CPU tokenizer加载
不是模型权重加载或真实Harness运行。任务语义效用、generation/score、adapter与
采样随机流隔离、训练和迁移均未补齐，不能因长度通过扩大模型阶段。

02:40更新：[GSM8K候选](../overnight_exploration_20261113/gsm8k_candidate_v1/REPORT.md)
用内容数值答案补任务定义：8792gold审计与20固定夹具通过，官方/候选EM分歧10项。
这不是实际模型成绩，官方test也不是族OOD。五臂强搜索/信用协议与28episode能力
候选已具体化但未实现/运行模型；它们不构成训练必要性或可迁移改进能力证据。

03:02更新：[预检CPU编排](../overnight_exploration_20261113/gsm8k_pilot_cpu_v1/REPORT.md)
完成42项数据流/持久计费控制，194模拟生成与91合成评分。模型、实际tokenizer、
GPU和训练均0；CPU日志不补足真实任务学习、训练必要性或迁移证据。

03:18更新：[真实tokenizer检查](../overnight_exploration_20261113/gsm8k_tokenizer_v1/REPORT.md)
发现父反馈JSON重分词的预算边界：Executor764内，换行/tab人工反馈可达3503并被
guard拒绝。反馈合同需修改；这不是模型失败率、训练机制或迁移结果，也不授权GPU。

03:38更新：[反馈v2](../overnight_exploration_20261113/gsm8k_feedback_v2/REPORT.md)补齐
可加933-token上界及UTF8边界。53控制和60调用完整模拟通过，仍为CPU准备。任务
收益、真实序列概率、训练必要性和改进能力迁移没有新证据，原长期研究问题不变。

04:20更新：[生成核心CPU检查](../overnight_exploration_20261113/generation_backend_cpu_v1/REPORT.md)
补齐参数为空的脚本logits概率、KV与日志合同，60控制/20次fixture调用。无Qwen/
CUDA/训练，不能将小词表数值误差当实际模型梯度/学习瓶颈已经修复；原科学缺口不变。

04:52更新：[CPU监督](../overnight_exploration_20261113/pilot_supervision_cpu_v1/REPORT.md)
完成45工程控制和一次只读内存观测，无模型/GPU。只补准入/进程/加载门闩接口，
对组件归因学习效率、训练必要性和可迁移改进能力仍没有新增实证结论。

06:05更新：[预算边界](../overnight_exploration_20261113/budget_stopping_cpu_v1/REPORT.md)
与[序列score检查](../overnight_exploration_20261113/sequence_credit_cpu_v1/REPORT.md)
新增固定人工策略的精确反例/有效控制。前者区分动作删失和随机分母，后者表明
Full/Sparse身份可在错误目标上成立；raw整段score/EOS、逐组件回退与固定分母是
独立要求。均非实际Qwen训练/能力证据，不能解释旧数值失配或恢复旧失败。

06:40更新：[Residual成本gate](../overnight_exploration_20261113/residual_credit_cpu_v1/REPORT.md)
补七旧策略的有限统计：便宜预测可减Sparse噪声，但面对同信息的便宜no-CF基线
未显示值得成本的方案；oracle与初始表信息均显式计费。预备成本主导的局部有利
案例、条件/IID状态差异、2D clip和全部分布保留。没有拟合模型/训练，不能把此
方差比较升级为训练效率或迁移结论，原数值工具失败与GPU停止决定不变。

07:30更新：[固定系数查询界](../overnight_exploration_20261113/deletion_control_cpu_v1/REPORT.md)
只读既有分布，允许人口梯度不逐bundle匹配Full。免费oracle系数下，事实/状态类
在H64仍无自身成本优势，RLOO小幅空间未超过固定事实基线；校准仍未测。有限
端点结论保留有约束反例，并核对Q-Prop先例。没有新模型/训练或修复旧数值失败。
