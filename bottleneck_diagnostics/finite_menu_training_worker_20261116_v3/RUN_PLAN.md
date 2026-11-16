# 新授权 v3：独立数值 gate + 校正的不同动作对 Outcome-RLOO

用户通过侧聊01a1d340-7fed-7a21-84ca-544dd438c3f7明确授权本次修改后尝试；旧v2因
前四组重复动作、零优势而停止，全部产物保留，不改写为成功。本次只加载一次同一
Qwen3-1.7B NF4 double/BF16 SDPA，seed42、fresh r8/q-v/FP32 LoRA，其余参数不变。

## 保持原总上限，减少一个训练组容纳独立 gate

硬上限仍为：232 Executor、212 Proposer teacher前向、17反向、16更新、1基座与
Tokenizer加载、60分钟及最多30秒终止宽限、512MiB，0付费API、失败不重试。
独立gate占2次反向，因而本版最多15次真实训练更新，预先固定只用旧日程前15组；
不运行第16组，不借未用query/请求预算额外训练，不把最大16理解为必须16。

|阶段|Executor|Proposer评分前向最多|反向最多|更新最多|
|---|---:|---:|---:|---:|
|独立数值gate|0|14 = 6 cache + 6完整重算 + 2所选重复|2|0|
|8训练parent＋4评价support parent|24|0|0|0|
|旧日程前15训练组|120|90六菜单cache＋60所选重算|15|15|
|原五策略×8独立query|80|48，八个策略上下文×六菜单|0|0|
|计划合计|224≤232|212|17|15≤16|

输出最多112×576=64512≤66816 token；root上限64512+212=64724≤67028；fed上界
224×2048+64512+212×2048=957440≤976128。实际各输入与ID+EOS长度门槛均不变。
全轮时钟从唯一reservation开始，包含准入、加载、gate、训练、评价、收尾；不延时。

## 在任何Executor请求、更新前执行真实数值 gate

使用旧日程首组的两个training-support ID/题目；父反馈固定为标记文本
`[NUMERICAL_GATE_TEST_ONLY_NOT_AN_EXECUTOR_OUTPUT]`及false布尔值，不取query或
任务奖励。固定不同联合动作(BASE,BASE)和(QUANTITIES,BASE)，人工energy系数
−0.5/+0.5仅用于测试。明确不将它们记成任务reward、advantage或学习成绩。

先无梯度缓存六个energy/完整概率；A1完整重算六个energy（两个所选有梯度、其余
无梯度），验证完整缓存energy与概率绝对差≤1e-5，并比较归一化完整菜单scalar与
直接两energy scalar之差≤1e-5。对直接scalar反向一次；恢复同一RNG/参数，A2仅
重算两个所选并重复同一个直接scalar反向。必须两梯度finite且非零、relative L2
≤1e-3、cos≥0.999999、重复loss和energy差≤1e-5。这里验证了同一直接scalar梯度
的重复一致性；没有宣称又对归一化scalar独立求了一次梯度。

gate不step；finally清理全部测试梯度、恢复RNG，验证参数hash未变且optimizer状态
为空，再允许训练。任一失败即停，无阈值放宽或额外请求。完整partial证据也保存。
门槛仍包括新鲜Windows commit余量≥12GiB、运行中≥2GiB、固定本地文件/依赖/GPU。

## 重复采样处理与不变的目标

目标仍为原factorized有限菜单策略π(d,r)=πd(d)πr(r)在同一reward题组上的期望收益。
先i~π，再在其余8格直接CDF抽j，q(i,j)=πiπj/(1−πi)，i≠j；只用两个CPU uniform，
无拒绝重采样，不要求Ri≠Rj，不换题/模型/parent/精度或追正例。

原IID G2梯度为h(i,j)=0.5(Ri−Rj)(score_i−score_j)。重复项h(i,i)=0，因此
E_q[(1−πi)h(i,j)] = Σi≠j πiπj h(i,j) = grad Eπ[R]。
实现把w=1−πi作为**detached行为策略数值**乘原direct scalar loss，不对q或w求导。
两槽log-normalizer仍抵消；不是把不放回样本未经校正送入IID公式。
若π数值退化使条件分布或w无效，停止，禁止fallback。更新前仍绑定同一context、
参数及完成串SHA；真实cache重算差≤1e-5检查每次训练都保留。

在初次任务非零信用前，零优势组跳过step；前4组若仍全部零信用则按原条件停止。
初次非零后保留原AdamW零梯度组处理与历史日志，不把历史移动称为新reward信号。
独立gate的通过不等于任务已经提供学习信号。

## 对照和结论边界

原8开发训练、4独立support/8query、两个episode、五种query策略完全保留。
initial/terminal full/masked配置均在读query gold前封存；masked只遮蔽parent_final、
strict、correct三字段，是评价干预而非新增训练分支。不得选query最好checkpoint。
报告完整成本、人工gate与任务奖励的分离、重复/零优势比例、配对救回/回归、BASE
概率、熵/KL及错误联合动作置信度；未覆盖九格则精确期望标缺失，可给确定性界。
单seed≤15步不构成迁移充分证据、RL无效或S-CLOO更优。完成/失败后保存、同步并停止。
