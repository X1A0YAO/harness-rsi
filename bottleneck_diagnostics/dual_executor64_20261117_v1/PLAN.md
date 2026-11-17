# 64题双Executor、单Proposer更新前后实验（运行前冻结）

授权：用户经主/侧聊协调明确要求“先跑一轮，用64题，Executor Qwen1.7B和GLM5.3，Proposer Qwen1.7B；检查第一轮后权重更新，再第二轮”。此前暂不训练限制由本次明确授权取代。主聊天执行，侧聊不发实验请求；既有实验室GLM费用授权与仅网络失败间隔退避重试许可继续有效。

## 冻结设计

GSM8K来源：本地已校验的openai/grade-school-math revision3101c7d5072418e28b9008a6636bde82a006892c，train.jsonl SHA256=17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465。不碰官方test。先扫描历史实验/配置/归档中的train IDs，连同同文本重复题排除，再用独立抽样seed20261117固定112题：64 query、32 support、16 reward/train，三者及旧题去重；不运行新模型后筛题。64题按封存顺序分8个episode，每episode8题；每个Executor在每episode用各自2道独立support产生BASE反馈（合计32题），反馈不共享。16个训练组按episode0..7、Qwen/GLM交替，各使用独立1道训练题。

本轮唯一P0：旧finite_menu_training_worker_20261116_v6的terminal_adapter_optimizer.pt（6次真实更新后的adapter），文件SHA184b885070a06493bd09f592bf9b035f9d8346b8d67422b67d271604f986894c，参数SHA a27c6605d81a1c08de5df2e572a53e3cd6beba0d9a46cc2dd1b11458777ad614。P0不是原始base或旧initial。只加载其LoRA权重，AdamW从空历史开始；P0快照永久保留。Qwen3-1.7B base revision70d244cc86ccca08cf5af4e1e306ecf908b1ad5e、NF4 double quant BF16、LoRA r8/alpha16/q_proj+v_proj/FP32/dropout0。两Executor固定：同一Qwen禁用全部adapter、base冻结；GLM5.3使用已验收1.1.0/final-message合同、新专属进程。反馈摘要沿用旧接口的公开问题前64 token、最终消息前16 token及严格格式/正确性标记；完整执行记录另存，不把摘要当完整trace。

受控动作5种：No-op、仅draft QUANTITIES、仅draft EQUATION、仅review RECOMPUTE、仅review UNITS，每次最多改一个槽。Proposer根据该Executor的2条support真实反馈，为两槽全部规范ID+EOS计算完整序列log-likelihood；5个合法联合操作的能量为两槽能量之和，softmax定义本轮有限策略。不是自由代码编辑，也不继续硬编码QUANTITIES。每Executor/episode选argmax（预定平局取菜单最前）并先封存全部P0选择，再开启64题第一轮。

第一轮：64题×2 Executor×BASE/P0=256 pipeline。第二轮（仅确有任务更新后）：同64题×2 Executor×BASE/P0/P1=384 pipeline，全部为同期执行；各题按任务索引循环条件顺序，跨Executor分别分层报告，不能把GLM服务随机性当权重收益。P1为唯一固定16组训练结束的最后成功checkpoint，不按64题选择最佳步数。P0和P1均使用同一封存support反馈，避免混入新反馈。不得将query题目、答案或逐题结果用于训练、动作搜索、checkpoint选择。

## 训练规则（在任何新query结果前固定）

单seed42，最多16个on-policy组、每组K=4 IID有放回采样；一个混合Executor训练分支，8组Qwen/8组GLM严格交替，不扩算法/seed/adapter。每组在1道封存训练题执行4个候选；严格格式且正确为1，否则0；不另加相对奖励、惩罚、格式补偿或历史最优信号。LOO A_i=r_i−其余3项均值，loss=−mean(A_i log π_i)。完整规范序列包含EOS、排除prompt/pad；同组版本绑定，缓存与更新前重算能量abs差≤1e-5，禁止陈旧数据重复更新。sum A_i=0，因此菜单log-normalizer梯度精确相消，可用合并后的所选序列线性项求梯度；没有coverage重采样、重要性权重或假奖励。

AdamW lr1e-5、betas(.9,.999)、eps1e-8、weight_decay0、foreach/fused False，clip_grad_norm1，最多16次真实更新。零优势/全同奖组跳过optimizer.step且不推进Adam历史；重复候选原样保留，不重采样。记录奖励、优势、logprob、熵、梯度/更新/Adam矩范数、参数hash及每组checkpoint。若16组均无有效更新，保存零信号结论，停止，不伪造P1或启动第二轮。数学与实际依赖CPU检查先通过，真实零更新数值gate使用已验证的三次反向重复/额外前向检验（relL2≤.001、cos≥.999999、标量/能量差≤1e-5），人工gate不作为任务训练信号且清梯度。

第一轮仅用于确认接口/完成性、是否全部饱和、固定修改是否有差异；不会据其改算法、reward、步数、checkpoint。若两个Executor的BASE和P0全部64/64，则预定停止训练（任务已饱和）；其他情况按固定16组计划执行，是否能更新由独立训练题决定。第一轮阶段报告先保存；若看完64题才改变方法，这64题必须明确转开发，不能继续确认性宣称。

## 独立预算和停止

评价640 pipeline=1280请求（Qwen640、GLM640）。支持32 pipeline=64请求（各32）；训练64 pipeline=128请求（各64）。合计最多736 pipeline/1472逻辑Executor请求，Qwen736、GLM736。smoke使用预定support第0个episode的4个实际pipeline（每Executor2题），不另加题/调用。GLM网络重试最多每条2次，整轮最多10次，等待30/60秒；仅明确连接中断/timeout/临时连接错误可重试，全部尝试计费留痕，成功不重采。HTTP鉴权/拒绝/截断/结构/模型不符失败即停；错误答案/格式不合法是结果，不重采。最多746次实际GLM请求。未知是否已到达上游的失败也算尝试，不当免费。

Qwen draft/review max_new_tokens512/64、greedy；GLM仍有研究reviewer system、文本角色、4096每请求cap和不可控解码seed，明示不等推理成本。GLM理论输出上限746×4096=3055616，实际输入/输出/推理/缓存token和时延全部记录；另设100万GLM实际usage token硬停（失败usage未知单列，不冒充总成本完整）。Qwen实际生成上限211968 tokens；Proposer评分上限450、任务反向≤16＋gate3、更新≤16。本地模型最多加载1次；GPU进程最长6小时，整轮8小时（含准备后正式模型/服务阶段），最多30秒终止宽限，产物2GiB上限。资源不足不扩容或重载。正式前Windows提交余量≥12GiB、至少4GiB显存空闲、native/adapter哈希和依赖检查；运行中余量<4GiB或数值/显存错误停止整轮。

CPU进度与请求回执排他写入。允许断点保留和分析已完成结果；本轮失败不自动重新加载GPU或扩大预算。GLM仅在上述网络重试许可内恢复同一请求。任何停止不将缺失填0，不只取有利完成前缀。保存全部旧数据、新日志、checkpoint标识和报告，同步GitHub。成功与否均如实报告，未授权多步/真实Harness代码修改。
