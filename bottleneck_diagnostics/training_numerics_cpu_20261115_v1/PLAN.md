# B线独立CPU数值检查（已批准CPU，GPU未批准）

来源：侧聊01a1d340-7fed-7a21-84ca-544dd438c3f7转达用户“训练数值检查单独推进”。
同版研究讨论稿20261115。120秒、512MiB RSS、最多3保留版本；0模型加载、
0 GPU前向/反向、0更新、0API。保存npy只读mmap，不加载Qwen或adapter。

检查A/B/C保存数组SHA、形状、参数顺序/shape/offset、实际float32权重、分量误差；
不把当前结果覆盖旧3.97%/6.04%失败。CPU fp64微型tanh网络，联合VJP与逐输出VJP、
sum/mean、loss scaling/unscale、参数顺序，独立有限差分检查；相对L2≤1e−8。
CPU合成不是NF4/SDPA验证。保存数据缺失的完整两logit上游张量不推测。
超时/RSS/非有限/持久化/数学门槛失败即停止，保留版本，不自动启动GPU。
