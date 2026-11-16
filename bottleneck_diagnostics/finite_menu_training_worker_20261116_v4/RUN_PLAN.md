# v4新授权：每组4个IID候选，先检查相同调用顺序再检查额外前向

用户侧聊01a1d340-7fed-7a21-84ca-544dd438c3f7明确要求“采样次数调成4次”，允许在原
有限预算内新尝试；旧v2/v3失败均保留。本版不继承其成功状态，也不补跑其剩余额度。

## 不变与预算

同一Qwen3-1.7B NF4 double/BF16 SDPA、seed42、fresh FP32 q/v r8 LoRA，AdamW
lr1e-5/wd0/betas(.9,.999)/eps1e-8/clip1；reward、strict解析、温度、数据和五对照不变。
硬上限仍232 Executor、212 Proposer评分、17反向、16更新、1次基座/Tokenizer加载、
60分钟及最多30秒终止宽限、512MiB；0付费API、失败即停、不重试。

每组4候选×2reward题×draft/review=16 Executor，因此固定只运行旧16组日程的前8组，
**最多8次实际训练更新**，不为凑16步删对照。完整预留账本：

|阶段|Executor|Proposer评分最多|反向最多|更新最多|
|---|---:|---:|---:|---:|
|独立gate|0|16：6cache＋A1 2＋A2 2＋A3 6|3|0|
|8训练parent＋4评价support parent|24|0|0|0|
|8组×4候选训练|128|48 cache＋48所选重算|8|8|
|原五策略×8独立query|80|48|0|0|
|合计|232|160≤212|11≤17|8≤16|

每组最多六个非零系数菜单energy，重复动作先聚合整数系数，不是8个独立梯度图。
输出仍最多116×576=66816 token；root最多66816+160=66976≤67028；fed最多
232×2048+66816+160×2048=869632≤976128。输入≤2048、ID+EOS≤16。
全轮时钟从唯一reservation之前/准入起覆盖加载、gate、训练、评价和收尾；不用剩余
预算新探针、增加组数或重启。任何检查/资源/运行失败即停，完整保存partial证据。

## G4采样与目标

四个联合动作分别按同一两槽独立目标π(d,r) IID有放回抽取，共8个CPU uniform；
不要求不同动作，不调温度，不重采样到非零reward，不去重省调用。所有候选fresh
执行，即使重复配置也付完整pipeline成本。记录不同动作数、1−unique/4重复率、
全重复组数、零优势项数/组数、非零梯度与实际参数移动/有效更新数。

Ri是原两道reward题strict正确率均值，仍为{0,.5,1}。Ai=Ri−sum(j≠i)Rj/3，
L=−sum_i Ai logπ(ai)/4。独立LOO基线与ai独立，所以E[−grad L]=grad Eπ[R]；
不是带自身reward的组均值baseline，也不使用v3的G2不同动作对校正。
sum_i Ai=0，两槽log-normalizer精确抵消。令ki=2Ri、T=sumki，按动作聚合整数
numerator n(s,a)=−sum_{i:ai,s=a}(4ki−T)，实现共享linear_form=sum nE/24。
每槽整数numerator和严格为0，避免由浮点聚合产生虚假normalizer残差。

保留真实零差reward、失败和退步；初次任务非零系数前跳过step，前4组仍全无信号
则停止。学习开始后按原AdamW处理零梯度组并记录历史移动，不宣称是新reward信号。

## 与随机奖励解耦的真实gate

固定旧首组两个training-support题，父反馈为测试标记，不用query gold或任务奖励。
四个测试动作(BASE,BASE)/(QUANTITIES,BASE)各重复两次，人工numerator −8/+8、
denominator24，仅测试共享linear_form及非零反向，绝不记作任务reward或成绩。

先无梯度缓存六菜单，之后按同一参数和恢复的RNG：
1. A1：zero_grad→同两条所选有梯度前向→同一direct scalar backward。
2. A2：与A1完全相同的调用顺序和函数；比较repeatability。失败立刻停止，不做A3。
3. A3：同两条所选前向后，加入四个未参与loss的无梯度菜单前向，再同一backward；
   比较A2/A3并重算完整概率。失败停止，不进入训练。

冻结阈值不变：energy/probability/loss差≤1e-5；每个gradient有限且非零；两项梯度
比较relative L2≤1e-3、cos≥0.999999；重复所选energy差≤1e-5。A1/A2只比较明确
pass内的相同日程，不宣称完整历史/allocator/内部库状态全部相同。
测试不step；finally清grad恢复RNG并检查参数SHA未变和optimizer状态空。只有所有
gate检查通过才执行任何Executor或训练采样。准入commit余量≥12GiB，运行<2GiB停。

## 对照与解释

原8开发训练题、4独立support＋8query、两episode不变。H0、initial_full/masked、
terminal_full/masked各8query，全部终点封存和配置选择后才读query gold。masked只
遮蔽parent_final/strict/correct，是评价输入干预，不新增训练。query不选checkpoint。
未覆盖九格则精确期望标缺失，不能用greedy或人工gate标量替代。单seed≤8步只能
检验机制；不证明广泛迁移、RL不可行或组件信用优越。完成/失败后报告、同步并停止。
