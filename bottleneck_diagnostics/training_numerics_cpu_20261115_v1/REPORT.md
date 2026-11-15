# B线：CPU数值验证完成，真实NF4反向仍未修复

执行3.766秒，peak RSS143000KiB（约139.65MiB），低于120秒/512MiB。
0基座或adapter加载、0模型前向/反向、0GPU、0参数更新、0API。只读保存的npy mmap，
不写旧梯度或权重；一版通过，无重试。完整参数顺序、shape、offset、实际权重及误差
分量见RESULTS.json，源码与stdout保留。

保存A/B/C数组SHA与原result匹配；参数layout逐项name/shape/numel一致，1605632维守恒。
CPU重算B相对A为0.03969678579239155，C为0.060382531601086385，与旧结果到1e−12
一致。此为旧3.97%/6.04%失配的再现，不能说已修复或重新通过旧GPU门槛。
保存权重是原float32值提升到float64，不是重新舍入或替代权重。

独立tiny fp64 tanh网络：联合VJP与逐输出加总相对L2为1.0431e−16；sum/mean对应
1/8与loss scaling1024/unscale误差0；逐参数中心有限差分相对L2为4.3154e−11，均
小于预先1e−8门槛。重排参数负对照误差1.32256，被明确识别。42次CPU标量函数评价，
这是numpy显式链式法则与有限差分，不是PyTorch/NF4/SDPA实测自动微分。

原EXACT_J是四state负期望收益的mean，八个margin贡献已含相应实际上游权重；
原worker没有GradScaler。保存数据不含A的完整双logit上游张量，无法重构其精确
反对称残差，不能归零或推断该残差不是原因。没有实际模型重复反向、kernel对照、
新loss方向或AdamW历史反事实。

建议MODIFY：CPU数学与保存数组核对通过，训练保持STOP。独立GPU诊断的具体预算、
误差界和停止条件见GPU_ZERO_UPDATE_REVIEW.md，**尚未执行，需审核；不借A线预算**。
