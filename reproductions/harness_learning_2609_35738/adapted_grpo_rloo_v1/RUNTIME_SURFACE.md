# 冻结的本地执行适配

训练两臂的Proposer均T=.6,top_k20,top_p.95；Solver基线按官方seed请求T=.7，
代码修改请求的temperature/top_p/top_k在本地支持范围内实际生效。
允许temperature[0,2]、top_p(0,1]、top_k[1,20]；T=0为贪心。
Solver max_tokens=min(代码请求,384)，每道题最多2个串行模型请求，单题120秒；
全轮仍最多60 Solver请求，不能因代码增加调用而扩大总量。
Solver强制无thinking，原版Solver长输出下限不保留。变更thinking/超出所支持消息
或采样schema的候选按运行失败记录，不静默回退。这些是单卡范围限制，不是原版功能。

原始官方llm_acall的网络包装器由独立CPU子进程内的同签名本地RPC代替；
model参数指向唯一冻结Solver，不能改为外部endpoint。真实Python源码经过官方parser、
静态检查和loader后实际执行；候选自身计算可以不调用Solver，逐题记录实际请求数。
子进程只收到源码/问题/时间上限，不含评分entry、metadata、参考答案或上级环境凭据。
官方exec/eval guard及网络禁用生效，但不将它宣称为针对恶意代码的完整系统沙箱。

原生generation_config的EOS为151645和151643（后者也为PAD ID）。生成任意一个
立即停止，并将该实际生成位置计入logp；没有补PAD或人工补EOS。CPU静态检查验证
双EOS、单EOS及错配拒绝，旧单EOS实现与第一次seal保留，GPU前重新冻结v2。

RLOO和GRPO各1组K4、最多1更新；只有真实奖励不全等才做梯度gate。
gate使用其中一个真实非零优势候选的对应损失贡献，重复2次比较梯度；它不是全组
梯度方差估计。实际完整组更新和Solver隔离另行核对。零优势组不反向、不创建Adam状态。

完整流程CPU集成使用显式scripted generation double和错误Solver回答；实际官方
补丁、加载器、独立子进程、grader、reward、两个零更新组、缓存绑定均经真实调用。
其40次CPU模拟task/36次模拟Solver/12次模拟Proposer不计入真实GPU实验预算或成绩。
随机小型Qwen/PEFT的CPU梯度测试同样不计为真实任务学习。
