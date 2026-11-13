# 必需日志：足够比较几何、历史与实际位移

本文件是待审核字段规范，不是已运行结果。所有数组按同一固定参数名顺序映射，保存 shape、dtype、numel、device 和 SHA-256。没有 optimizer 张量及参数映射时，不接受“重现了历史”的结论。

## 全轮

- 用户授权原文与精确方案哈希；源代码及依赖版本、基座九文件与revision、tokenizer、action IDs、初始LoRA哈希。
- 启动UTC与monotonic时间、共享deadline、宿主commit charge/limit/headroom、采样错误、GPU环境、磁盘剩余和新增工件字节数。
- model_load、optimizer_create、pair_forward、full_backward、logit_only_derivative、optimizer_update、monitor_reward_enumeration 的 attempted/completed 分开计数。
- 完整stdout/stderr、信号、worker PID/PGID、退出码与进程组清理结果。被中断的一步不能伪装成已完成；不完整轨迹不能进入完整对比表。

## 每个真实训练步

`arm, seed, step_before, step_after, global_update, loss_pre, raw_grad_norm, clip_scale, clipped_grad_norm, actual_update_norm, cosine(-loss_grad, actual_update), theta_before_sha256, theta_after_sha256, optimizer_step_counters, max_logit_gradient_error, elapsed_seconds, peak_allocated/reserved_bytes, cumulative_budget`。

记录完整optimizer参数组与其哈希；发生任何配置变化立即停止。clip因子记录实际执行值，不以1/raw_norm的近似代替实现中的epsilon。所有被优化参数必须有预期的梯度与状态；缺失项明确记录，不能默默跳过并仍宣称所有step相同。

每步位移和梯度在CPU用于标量摘要后可释放；**非检查点不要求永久保存完整向量**。因此本轮仍不宣称能离线重建每一中间步的完整几何。检查点之外的整体历史由真实优化器持有，检查点保存其完整状态。

## 每个监测点

四状态×两组件×两动作的全部概率、正确q、margin、entropy、精确J、逐状态J、min-q、两组件区分度、错误动作概率、科学成功标记、监测时间、token及reward枚举计数。

checkpoint保存步号必须区分**已有t次更新**与**下一次t+1更新**，避免错把更新后概率与更新前梯度配对。

## Exact-J六个机制检查点

必存张量：

1. θ_before与θ_after（adapter权重），真实原始gradient与实际clip后gradient；实际位移也保存或可由两组θ精确重算。
2. 优化器在step前与step后的完整 `state_dict`：每参数exp_avg、exp_avg_sq、step；完整param_groups、参数ID到稳定参数名的映射。不得只保存矩范数。
3. 八个正确margin梯度矩阵G（float32）与参数布局；实际联合梯度同G重建梯度的一致性结果、每对概率复现误差。
4. CPU及CUDA RNG、Python和NumPy RNG、模型train/eval标志、梯度checkpoint设置及其哈希。若未使用某RNG，也注明而非留空猜测。

必存派生值：

- K、梯度范数/余弦矩阵、raw方向自项/交叉项/净响应、真实loss梯度符号关系。分别保存 `a_iᵀ(-g_raw)` 与Gram重建响应、逐项差及Cauchy误差上界；整体重建误差过关不能代替单项符号的稳健性检查。
- H/M0/V0/MV0四种映射使用的θ、h、τ、超参数来源哈希；四方向的raw norm、单位响应、margin余弦和近零标记；adaptive/decay分量；条件差与交互项。
- CPU H预测θ_after与真实θ_after的逐元素ULP误差摘要、位移相对L2、真实step状态一致性。
- 实际下一步八项margin/q/J变化、线性预测与残差、近零带内外符号。不能拿CPU反事实位移的线性预测填成实际观测概率。

本地完整张量与checkpoint总计≤2 GiB；上传GitHub的仅为配置、日志、小型矩阵、摘要、报告、图和大文件SHA-256。2 GiB是总新增结果上限，不是每checkpoint上限。写入前估计下一文件大小，保留至少5 MiB用于终止日志；触顶停止而不是删除旧数据或静默丢日志。

## 缺失或失败的报告

分别列出已尝试与已完成操作、最后完整checkpoint、部分步是否已调用step、缺失字段及其对结论的限制。若真实优化器历史缺失，则该点只能报告raw几何，不能报告H/M0/V0/MV0的历史对比。若初始或中间历史无法验证，本轮停止，不构造虚假的状态继续。
