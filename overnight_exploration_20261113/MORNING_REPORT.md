# Harness-RSI 夜间报告（阶段版，尚非最终晨报）

**截至2026-11-14 07:30 Asia/Shanghai。** 此文件先行保存当前证据，后续只追加真实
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

[宿主准入/单次门闩/拥有进程监督](pilot_supervision_cpu_v1/REPORT.md)一次通过45
控制，7.51秒。9个假进程均收尾，pidfd信号不触及独立哨兵；低/未知准入、压力/
遥测中断、TERM抵抗、遗留子孙和重复fake load都按规则处理。没有真实框架/
tokenizer/模型/GPU。04:43的一次Windows只读观测提交余量57.30GiB，通过工程阈值
但不授权或触发GPU；未来还需新鲜准入。真实worker/外层watchdog与Qwen仍待验证。

[生成核心CPU验证](generation_backend_cpu_v1/REPORT.md)已实现Qwen兼容注入接口和
显式masked采样、含EOS序列score、冷KV、局部generator及逐token日志。一次60控制
通过，23.22秒/476.29MiB；20次脚本callable调用，实际语言模型/权重/tokenizer/
GPU/训练均0。CUDA未初始化；小词表logprob最大参考差2.17e-8不代表Qwen误差上界。
完整shared/截断metadata包装器已补，写盘失败停止。真实Qwen与GPU RNG/显存/吞吐
仍待实测，外部准入/加载/硬超时尚缺，不能因CPU PASS启用GPU。

[反馈v2修正](gsm8k_feedback_v2/REPORT.md)已另存并一次通过53控制，实际tokenizer+
固定检查29.83秒。采用ID片段输入，32固定布局给出229+704=933输入上界；原换行/
tab3503→627，UTF8字节截断控制补齐。ASCII等可能更长，不把它当统一省token、
模型速度或学习收益。Proposer系统角色和表示改变，不能作只去JSON的单因素归因。
完整模拟仍28episode/60调用/28合成评分，未扩大原预检预算。真实backend/概率、
RNG/KV、完整共享元数据日志及准入还缺，未加载模型或运行GSM8K/训练。

[真实Qwen的GSM8K输入检查](gsm8k_tokenizer_v1/REPORT.md)完成28.11秒tokenizer-only
CPU加载。Executor的176候选包络最大764通过，但原48-token父反馈经过JSON重分词
在固定换行/tab夹具中达到3503token，原2048guard正确拒绝。建议MODIFY反馈合同，
不能把exit0当整套预检就绪。Unicode截断控制预设字符均单token，明确未覆盖，
不推断普遍安全。新Codec列出292个未来屏蔽ID，实际生成/mask归一化仍未验证。
没有模型、GPU、评分或训练；不缩短后重测v1，也不据此恢复旧失败。

[GSM8K能力预检CPU编排](gsm8k_pilot_cpu_v1/REPORT.md)把28episode方案落实成代码：
复用旧持久账本，固定实际ID权限、EOS/score字段与先选后查。一次42控制通过，
194模拟调用、91合成评分、9.36秒；没有实际模型/任务分数。查询交换、平局cache、
低合法性、预算/时间/后端/写盘故障都保留原日志。32文件无损归档逐成员SHA通过。
仍缺专用Qwen输入/概率、真实backend与GPU准入，不自动开始能力预检或主训练。

为避免将形式合规等同于内容有用，完成[GSM8K内容答案候选](gsm8k_candidate_v1/REPORT.md)
离线审计：五份冻结源4,925,364字节，89.78秒，无重试；7473train+1319test共8792题，
所定义的问题重复/跨split重叠/同题标签冲突均0。全部gold最终值可解析且一致，均为
整数；未验证每份人工题解无误。20个固定解析夹具通过、两个明确不同指标分歧10项。
不把单位尾缀造成的格式拒绝叫数学错误，不把夹具分歧率叫模型利用率。

新增176候选ID与[五臂强搜索/信用成本协议](gsm8k_candidate_v1/SEARCH_PROTOCOL.md)。
GSM8K test不是任务族OOD；候选Harness要对支持/查询复用，query不进入Proposer提示。
[零训练能力预检候选](gsm8k_candidate_v1/PILOT_REVIEW.md)最多28episode/60生成/30分钟，
只是待完善方案，未执行、未授权今夜GPU，也不代替后续多seed主实验/真正迁移。

[实际tokenizer输入合同](input_contract_v1/REPORT.md)另完成一次CPU-only加载：原176个
候选ID、2112个夹具输入、352个槽位恢复检查、541控制通过。明确分段渲染时，
Executor输入包络最大839、Proposer上下文331；耗时60.40秒、峰值RSS184.64MiB。
第一稿保留原生成IDs使长度可加；1408个固定长稿review输入与canonical全文重分词
的IDs不同，不能宣称模型行为相同。这些是ASCII夹具，不是模型输出分布。

因此未来缓存必须绑定实际IDs和renderer修订，真实终止token/计费/adapter/RNG/
score保存仍待实现。这次通过不解决IFEval内容效用缺口，下一优先级是预先明确
有可验证语义答案的任务与强冻结搜索对照，尚不运行任何模型或真实Harness。

另完成[阶段缓存成本合同](stage_cache_v1/REPORT.md)：1152个固定trial、16,002次
哈希模拟调用、10,656个逻辑episode，缓存输出均与无缓存对应项一致。互异四提议
在无复用/每parent配对nonce/共同nonce下，Full调用分别24/20/17，Sparse分别
16/14/12.9375，Outcome均8。旧phase键在no-op例中会重复算相同生成。预热费用
全额计入；真实task-ID授权先于缓存查询。所有结果与无损完整日志均保存。

这只验证执行图/缓存/计费身份。没有真实token、GPU吞吐、任务方差、收益或学习
结果。共同nonce可能改变噪声相关性；当前新环境不能沿用旧toy方差宣布Full胜出。
它提示后续等预算应按实际边际调用与token核算，而不只用逻辑反事实数乘常数。

- 额外GPU探针、模型加载、GPU时长、训练更新、付费API：均0。
- CPU优化器检查1次，失败后不重试。
- 源文件获取1次、元数据审计1次、合同CPU测试1次，均通过；没有执行verifier。
- 合同v2 CPU测试1次通过。checker环境准备累计2次：1次失败、1次有依据的CPU修复；
  固定网格实际执行1次，无网格重跑，30检测/180strict。没有重跑原训练/优化器。
- 原长实验失败使“最多2探针/60分钟/96更新”的条件额度不能用于今夜GPU工作。
- 阶段缓存CPU合同检查1次、无重试；16,002次均为哈希模拟，不计作实际判分。
- 输入合同1次实际tokenizer CPU加载、无重试；独立审计没有再次加载tokenizer。
- GSM8K源获取/stdlib审计各1次，无重试；8792gold和20手写夹具仅作CPU parser检查，
  没有真实Executor、模型、tokenizer、训练或付费API调用。完整元数据日志无损压缩保留。
- GSM8K编排CPU检查1次，无重试；194后端/91评分都是固定合成夹具，不计为模型
  生成或真实基准成绩。故障后的重复API拒绝是预先指定负控，无新增后端调用。
- GSM8K实际tokenizer检查1次，无重试；夜间累计tokenizer-only加载现为2次。
  6有效人工反馈类型及1未覆盖控制不构成真实模型失败率或任务成绩。
- 反馈v2修正1次、无重试；增加1次tokenizer-only加载（夜间累计3），60模拟生成/
  28合成评分，不计作模型任务成绩。v1原件与未覆盖控制未改写，未重置GPU额度。
- 生成核心CPU Torch过程1次，无重试；20次参数为空的脚本callable调用，0实际模型。
  终态拒绝和故障为固定CPU负控，不扩增模型/训练额度。只读审计没有重新importTorch。
- 监督CPU过程1次，无重试；6假根+2假子孙+1哨兵，fake loader callback2次、真实
  模型加载0；实际Windows只读内存查询1次，无后续查询。原始43执行文件无损保留。
- 权威状态见[STATE.json](STATE.json)；后续触发不能重置额度或把旧批准当成新批准。

## 候选方向与建议

[固定系数的查询价值界](deletion_control_cpu_v1/REPORT.md)只读前一轮分布，0.8818秒、
39.43MiB、4545控制；没有新policy/reward/模型/训练。对便宜Y与零均值删除控制Z，
固定lambda、独立q给出V=V0+2lambdaK+lambda²L/q。免费最优系数下的线性成本乘积
在常数q上有端点最优；[0,1]系数约束有明确中间q反例，不能写成部分查询总无效。

H64下事实/状态类仍不值得加查询；RLOO相对自身有1.30%–7.02%乐观空间，却比
固定Outcome_factual乘积高1.77–2.29倍，且校准费用未计。H1/4状态类7/7有利的
自身比较保留，H16为5/7；IID8D面板均无查询优势。所有结论仅限这三个标量控制
族和原始logit矩，非真实token/GPU/LoRA学习。Q-Prop主源核对确认系数自适应已有
先例，不构成新颖性声明。独立84组/504矩审计通过，113,971字节完整日志保留；
图v1纵轴重叠另存v2修正，数值过程未重跑。下一步应收束晨报/缺口审核，今夜GPU0。

[Residual成本gate](residual_credit_cpu_v1/REPORT.md)完成七个旧概率表、四状态/G4/
13方法的完整有限分布，7.24秒、56.68MiB、5863控制。均值误差<=4.95e-15，旧O/F/S
协方差逐项一致。32唯一Python toy reward输入仅建分析表，真实Executor/模型/
tokenizer/Torch/GPU/训练/付费均0。没有拟合surrogate，也没有添加训练seed。

事实预测的residual比Sparse条件方差低24.75%–30.66%，但名义方差×成本是直接
Outcome_factual的1.48–1.84倍；RLOO预测比Sparse更差。固定状态表收16标签，保留
同表便宜控制；H=1预备成本主导的5/7有利乘积也未删。Oracle-alpha全付Full12。
原始恒等式与非线性logit裁剪分开；独立重算364raw+1092clip矩通过，完整原始
数组/日志1,467,739字节无损包SHA核对。派生同总预算面板明确标为事后描述算术。

结论仍MODIFY：不能只凭优于Sparse就开始拟合/训练；需要正面比较便宜基线和
查询收益。条件/状态噪声可改变预算排名，但此固定logit统计不解释旧balanced
LoRA学习或6%数值失配。下一优先级仍是实际任务能力/概率与成本数据，今夜不跑。

[序列score/回退检查](sequence_credit_cpu_v1/REPORT.md)把数学边界落实到变长动作：
27策略、675原始序列对、7668带权结果一次精确枚举，0.5609秒、2843控制。正确
raw整段sum/EOS的Outcome、Full、Sparse均等于解析梯度；token平均、遗漏EOS、
canonical代表score代换或丢invalid bundle在全部27点偏离目标。HT向Full的均值/
协方差身份在正确与错误score两边都成立，因此不能单凭它验证训练梯度。

只mask已为零的无效组件、固定分母仍正确；精确诱导有效动作score亦正确且满足
Rao-Blackwell身份，但后者是人工小树oracle，不是免费LM边际化方法。已存atom
独立中心矩审计270张完整协方差通过，56,868字节无损完整日志含逐项SHA。未加载
模型/tokenizer/训练，不解释旧6%数值问题。新增[SCORE_CONTRACT](sequence_credit_cpu_v1/SCORE_CONTRACT.md)
规定raw概率/终止/分母/纳入；不修改旧训练参数，真实KL/PPO仍未验证。

[等预算边界的解析诊断](budget_stopping_cpu_v1/REPORT.md)补齐两项不同要求：当前
动作/所抽组件决定是否被保留，会破坏原信用估计的纳入机制；预留整组最坏成本
则能使启动条件可预测，但不保证随机完成组数N下的E[sum h/N]无偏。固定策略
Bernoulli例B=3,p=1/2给出5/16对真实1/4，且E[sum h]=mu E[N]仍精确成立。
216个分数精确case、2457终止路径、587控制一次通过，枚举0.0506秒。固定N非空
63case均无偏；POST_DRAW在B>=2的63case恰好抵消，完整保留，未只挑偏差case。
没有把抽象评价成本当实际模型费用/免费提议，不解释旧固定成本toy的数值失败。
待审主协议补入整组准入、纳入概率与归一化日志；不改历史实验或宣称新颖算法。

[worker组合检查](frozen_pilot_ready_v1/REPORT.md)另完成一次真实tokenizer+人工脚本
CPU流程，90.29秒、707.77MiB、103项控制（含来源SHA检查）。52模拟生成+4零新token
score回放、630参数为空callable调用、28合成评分；4cache命中不补采样。185账本
记录及完整73,570字节日志归档的成员SHA审计通过，无第二次执行/tokenizer加载。
实际模型/GPU/训练/宿主查询仍0，CUDA未初始化；今夜tokenizer加载累计4次。

REAL默认拒绝、CPU授权不能用于REAL、重复controller拒绝均发生在重库导入前；
single callback与marker、fsync后选择再query、owned进程退出确认通过。近点质量
夹具score差0仅证索引/费用，不证明Qwen数值精度。待审范围明确为最多60生成+
4回放、131072输入、28928输出、28932根forward尝试、1800秒+10清理、0更新；
批准标志仍false。无实际Qwen能力、吞吐、成本方差、学习或迁移结论。

| 方向 | 当前信息价值与边界 | 建议 |
| --- | --- | --- |
| 继续原三seed长训练 |违反原失败停止；测量一致性未修复 |STOP |
| 只优化Sparse组件抽样 |已有oracle显示改进空间有限，且信息未免费 |低优先级 |
| 直接有限响应验证 |可绕开任意权重Jacobian假设；CPU参考仍未通过 |MODIFY，先补可观测性与独立审阅 |
| 真实语言任务接口、合法归因及成本账本 |直接补齐论文缺失的环境与强对照设计 |GO，仅离线准备 |
| 阶段缓存与边际成本 |1152模拟合同通过；实际模型确定性/输入依赖、token和方差仍未测 |MODIFY，冻结统一缓存和噪声设计后再评审模型探针 |
| checker退化输出与异常策略 |固定CPU网格验证纯语言异常接受，大小写/组合对同组输入拒绝 |MODIFY，保留官方分数并预注册任务效用与退化评价 |
| 完整RL、多seed、OOD主实验 |当前无能力/吞吐数据，不能承诺预算或性能 |仅形成待审批方案 |
| 内容答案任务与强搜索 |GSM8K数据/指标、输入、生成及worker组合CPU检查通过；真实Qwen尚未运行 |MODIFY，具体64请求待审范围已备；今夜不运行模型 |

后续大规模方案必须在小型能力检查后，用实际token/episode成本、合法修改率、
效果覆盖和波动决定样本量/预算，包含Outcome、Full、Sparse、强冻结搜索及迁移。
本阶段不伪造一个“足以中稿”的结果或未经实测的本地运行时估计。论文目标仍未完成。
