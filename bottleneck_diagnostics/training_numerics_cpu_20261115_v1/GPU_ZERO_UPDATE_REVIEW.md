# 待审核：双logit上游注入与反向路径诊断

状态仅方案；用户批准B线CPU不含此GPU检查。A线独立200请求/90分钟不能借用。
本方案不批准任何训练，也不恢复旧六小时轨迹。

同一1.7B NF4/BF16/SDPA、seed42，只加载一次基座并安装一次已保存Exact-J第16步LoRA
快照。保持原train/dropout状态并在每路径恢复同一已保存RNG，参数hash、layout和旧
概率比较全部记录。没有optimizer、扰动、reward查询或更新。

顺序与最坏预算（各“前向”指一次原pair完整模型前向，不是token生成请求）：

1. A1：8 pair前向，原联合EXACT_J；一次logit-only autograd导数并完整保存[8,2]
   上游float32张量，再一次参数backward，保存联合梯度。
2. A2：相同恢复后8前向+1联合backward，测重复性。若A2/A1门槛未过立即停止，不做后两项。
3. D：8 pair各自前向+1backward，直接注入A1完整双logit上游向量，逐项梯度加总。
4. B：8 pair各自前向+1backward，按A1目标logit实际权重构造−w×margin。与D比较，
   单独测反对称近似；不把特定loss贡献说成任意权重可复用Jacobian。

总计最多32 pair前向、18参数backward、1 logit-only导数、0生成请求/新token、
0更新/optimizer/paidAPI。输入最坏2352token（旧8pair合计588×4；CPU预检须再核对）。
最多1次基座加载/1次checkpoint安装，600秒包括准入/加载/推理/收尾，另最多10秒强制
清理；工件≤512MiB，保存梯度≤256MiB，新CPU内存≤512MiB。先语法/CPU集成与独立
来源审计，准入commit≥12GiB，运行<2GiB或未知遥测停止。任一计数/来源/非有限/
持久化/OOM/时间或资源问题停止、不重试。未使用余额不补其他路径。

比较均以原参数顺序的float64 CPU范数报告：全向量relative L2、cosine、最大绝对误差，
逐参数error norm/target norm、error energy、sign disagreement，以及上游双logit
sum残差的绝对/相对最大值。每项保存确切loss、reduction、dtype、actual upstream、
scale/unscale（本案均1）、hook计数、RNG与参数hash；不只报一个平均误差。

前瞻数值工具筛查：A2/A1 relative L2≤1e−3且cosine≥0.999999；非零norm≥1e−6的
每参数relative L2≤1e−2，较小norm参数absolute error norm≤1e−7。D/A1和B/D同样
报告并应用此界。CPU fp64夹具仍≤1e−8。上述是新诊断的保守工作界，不替代旧预设
“B误差减半”失败，也不是理论保证。若只A重复失败，主要定位到重复性/执行条件，
不能继续声称上游注入根因；D不过而A重复过，联合/分项路径仍不可等价；D过但B不过
才支持scalar-margin近似在该端点/方向有影响。都过也仅验证该端点/方向，不能直接
进入CE、AdamW历史或正式训练。
