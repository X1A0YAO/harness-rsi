# 待审B线：真实双logit VJP与重复反向，0更新

状态：只实施代码与CPU检查；**没有GPU执行批准，没有模型加载或训练**。原A线200
请求与覆盖72请求均已结束；本方案不借其预算，也不恢复旧六小时训练。

沿用[原待审预算](../training_numerics_cpu_20261115_v1/GPU_ZERO_UPDATE_REVIEW.md)：
同1.7B/NF4双量化/BF16/SDPA/train、LoRA rank8/alpha16/dropout0/原gradient checkpointing，
seed42，最多1次基座加载、1次第16步快照安装、32pair前向、18参数反向、1次logit-only
导数、2352输入token，0生成/optimizer/更新/reward/API。600秒含准入/校验/加载/收尾，
额外最多10秒终止清理；工件512MiB，保存梯度256MiB，新增CPU工作数组≤512MiB。
REAL框架/模型映射RSS另记并由宿主12GiB准入/2GiB停止约束；“新增CPU工作数组”
不是声称NF4模型进程总RSS≤512MiB。CPU集成进程本身RSS≤512MiB、120秒，CUDA隐藏。

顺序：A1八pair联合loss+完整upstream[8,2]+联合梯度；A2相同RNG重放联合loss和梯度；
D八次对各pair直接torch.autograd.backward(zi, saved_full_upstream_i)，不把g0设为−g1；
B八次用真实目标权重−w×margin。恢复每路径原RNG，不改变dropout/SDPA模式来求通过。
完整两logit实际upstream及精确反对称残差、logits/loss/dtype/reduction/scale/参数顺序/
RNG/参数hash/逐参数误差都保存。只有8个tiny CPU输入图通过不代表实际NF4通过。

边界澄清：A2/A1重复性门槛失败立即结束，不进入D/B，实际最多16前向/2参数反向。
D/A1与B/D误差是本诊断要测的结果；若重复性通过，两条仍在原32/18上限内完成并
如实记数值工具gate FAIL，不把其当Runtime错误后重试。非有限、旧概率>1e−5偏离、
来源/参数变化/预算/持久化/资源/超时故障立即失败停止、不补路径、不重试。

数值工具门槛原样保留：global relativeL2≤1e−3、cos≥0.999999；参数参考norm≥1e−6
时relativeL2≤1e−2，更小时absoluteL2≤1e−7；CPU fp64≤1e−8。比较分块float64，
保存原float32梯度再累计，避免在反向后偷偷换精度。零全局梯度不当作可验证通过。
这个门槛不替代旧“误差减半”失败，不是普遍梯度精确性的理论保证。

实际代码使用单一vjp_engine，CPU真Torch微型图与REAL共享；worker先授权后导入模型。
激活需要单独批准文件绑定PENDING_SCOPE/IMPLEMENTATION/CPU_RESULTS；false模板无法
创建REAL执行目录。无命令会自动生成approved=true。原init_model的配置在新runtime
显式保持，先用唯一tokenizer核对8条实际输入ID再加载，root hook独立守恒32次。
checkpoint内部重算归入反向成本，不冒充额外pair请求；墙钟、RSS与工件全部记录。

核查直接loss可重复与分项重构一致是两回事。A2通过只证明该端点/目标的重复性，
不证明所有SFT/RLOO loss都正确；D/B通过也不是任意Jacobian、AdamW历史或任务收益
证明。任何小训练仍需明确目标、数据、费用与用户批准，当前不启动。
