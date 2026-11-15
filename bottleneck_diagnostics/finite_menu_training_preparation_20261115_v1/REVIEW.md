# 待审：有限菜单Proposer的最小真实任务RL学习验证

状态：CPU准备阶段，未获GPU/训练批准，尚未实现完整REAL worker/监督器，不能直接执行。
本方案不是重试已停止的B线VJP集成，也不是恢复六小时矩阵。旧数据/权重/失败版本保留。

## 研究问题与训练对象

先验证同一Qwen3-1.7B的QLoRA Proposer能否从执行收益学会选择Harness修改。
Executor保持原基座NF4/BF16/SDPA、greedy、draft512/review64 token、原严格VALUE评分。
复用同一基座仅为节约显存：Executor必须禁用LoRA并eval/no_grad，Proposer使用LoRA；
需要真实隔离核验，不能把训练后的adapter带入Executor。没有付费API或真实Harness部署。

Proposer每slot仅选择旧目录中的三个注册操作，两个slot独立条件于相同父Harness和
support执行反馈。将每个完整操作ID加EOS的原始序列log likelihood作为energy E_j(a)，
再在该slot三个energy间softmax，定义明确的有限动作策略。它使用原始token logprob之和，
包含EOS，不做长度平均、不回退BASE、不改变操作含义或数值解析。
这是新受限策略参数化，不冒充旧自由生成Proposer，不能外推自由文本自改进能力。

两独立联合动作a,b在相同两个reward题上各跑全新draft+review，R为两个严格正确值的均值。
Outcome G2：A_a=R_a-R_b，A_b=-A_a；
L=-[A_a log pi(a)+A_b log pi(b)]/2。
同一slot的归一化项因advantage之和为0而抵消，因此可只对至多四个已选序列重建
一个直接scalar loss再backward；这不是用近似重构梯度替换实际联合loss。
全部六个行为energy先无梯度缓存以采样；梯度前向重新计算所选序列并核对缓存。
不归一化advantage，不用PPO多轮更新，不增加KL/entropy奖励，不改reward。

## 候选固定设置（等待实现与审核，不执行）

seed42；同一1.7B、4-bit QLoRA、r8/alpha16/dropout0/q_proj+v_proj；
AdamW lr1e-5、weight_decay0、max_grad_norm1、每组一次更新，共最多16次step。
零advantage组也登记，标准AdamW零梯度step可能因历史状态移动参数，需要原样记录。
不使用早停挑选最佳权重；最终只评估登记终点。不能将16步无显著收益当模型能力上限。

训练题使用前轮8道support（已见开发题）；预先执行其H0反馈，全部计费。
每组从8题中预先固定两个support、另两个不重叠reward题，不根据收益挑题或父配置。
Proposer只见support题/父执行结果/严格与正确反馈，不见reward题或答案。
父Harness固定H0，所以本pilot不能验证新父Harness迁移。

另取12道项目记录未出现的官方train题，按问题哈希选取，不按答案/收益/模型输出筛选；
排除旧题ID、规范化重复、官方test题规范化重复，不声称基座预训练未见。
分两独立适应episode，每个2support+4query，共4support/8query；query不进入提议、
训练、超参调整、选择或停止决定。运行后这批题不能继续当最终未见测试。

对每个episode，冻结初始/训练终点Proposer各用full-feedback和masked-feedback，
确定性选择两slot最高概率ID（并列按既定ID序）。masked保留support问题，遮去父输出与
正确性/strict反馈。五种评价：固定H0、初始full、初始masked、终点full、终点masked。
重复配置仍重新执行、照常计费。最多两episode，仅为小型适应测试，不是充分迁移证据。

## 精确资源上限

|项目|上限|
|---|---:|
|基座/Tokenizer加载|各1次|
|训练parent反馈|8 pipeline /16 Executor|
|训练16组×2候选×2reward题|64 pipeline /128 Executor|
|评价support反馈|4 pipeline /8 Executor|
|5评价策略×8query|40 pipeline /80 Executor|
|Executor合计|232请求 /116 pipeline|
|六行为energy缓存|96 teacher-forced前向|
|所选序列梯度前向|最多64；首次重复gate额外最多4|
|评价4策略×2episode×6energy|48 teacher-forced前向|
|Proposer teacher-forced前向合计|最多212；每次输入≤2048，完成串含EOS≤16token|
|参数反向|最多17（首次重复2次，余15次各1次）|
|Optimizer step|最多16|
|Executor新token|最多116×(512+64)=66816|
|Executor root前向|最多66816|
|root前向合计|最多67028|
|root实际fed token|最多976128（Executor541952+Proposer434176）|
|总时限|60分钟，另最多30秒终止宽限|
|新增artifact|512MiB，禁止全词表logits归档|

teacher-forced评分并非免费：逐次登记输入长度、完成串长度、耗时/设备/显存；不能只报
232次Executor而隐藏212次Proposer评分。没有自回归Proposer生成，但有实际模型计算。
上限不授权凑满或移作补题。最终实现必须CPU核对这些守恒式，不多留未解释的请求余额。

## 训练前门槛与失败即停

先完成REAL worker CPU集成、role隔离、来源pin、query访问拒绝和全局限时控制；目前未完成。
新的CPU核心校验仅tiny张量，0模型加载/参数更新，120秒/768MiB进程RSS；这是新直接loss
路径的独立预算，不提高或继续已停止的512MiB B线VJP夹具。超过上限即停，不重试。

实际GPU加载前新鲜host commit余量≥12GiB，检查原分页文件、设备、依赖、本地权重SHA。
不改系统资源，不下载模型。一次加载失败或OOM、依赖/语法/来源/数据/时限失败即停止整轮，
不重试、不换BASE/解析/precision/模型、batch或token上限，也不恢复旧实验。

首次非零训练组先在同一参数/RNG、相同标量loss上做两次反向；要求相同energy/行为概率
（absolute≤1e-5）、梯度finite、global relative L2≤1e-3且cos≥0.999999。
这是拟实际使用的loss重复性检查，不要求旧margin/向量VJP重构一致。门槛失败0次更新即停。
每次重算选择energy与缓存abs差≤1e-5；只依赖当前行为策略做一次step。
前4组若没有非零advantage，停止为STOP_NO_LEARNING_SIGNAL，不补采样、不改奖励。
因此gate前最多4组采样，不能先对未经gate的零组执行step；零组记为未更新采样组，
gate通过后的零组标准step如上。16是固定采样组数上限，实际step可以少于16。
不根据外层query成绩提前停止或选择checkpoint。

## 必须日志与判断

保存逐组support/reward题ID、parent反馈、完整input/completion token、候选energy、
归一化概率/熵、采样RNG、动作、两题收益及两候选advantage、cache与重算差、loss、
梯度范数/裁剪率、LoRA参数和更新hash、更新范数、AdamW状态范数/step、实际预算；
保存初始化和终点adapter、optimizer、完整请求/评分/失败/终止日志。
记录Executor adapter禁用证据与固定输入隔离检查；校验也必须计入正式请求预算，
若实际实现需要额外模型校验，须更新预算后再审，不能借用未用额度自行加调用。

工程GO：全部门槛与预算/来源守恒通过，adapter确有非零更新且Executor保持隔离。
学习证据分别报告训练目标变化、终点full相对初始full及H0的query救回/回归/净收益，
以及(full-masked)训练前后差异；8query不做显著性或能力上限断言。
只有工程通过且终点full至少多对1题、相对H0不退步、回归≤1，才建议另审重复seed/episode。
未达门槛如实记MODIFY或STOP，不挑另一个指标宣布成功。S-CLOO/Full/Sparse比较需后续
共同初始化、共同任务/采样和完整等预算协议，本次不运行也不宣称其优势。
