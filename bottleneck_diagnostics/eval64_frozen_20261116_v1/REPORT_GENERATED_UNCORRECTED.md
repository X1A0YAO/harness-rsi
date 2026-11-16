# 64题冻结adapter独立评价

状态：**STOP_NO_RETRY**。本轮0次反向、0次optimizer.step、0付费API；仅评价v6保存的初始及唯一6步终点。

64道query全部新选，排除旧8题、历史ID/已预留用途及规范化题目重复；按预先固定哈希，不用gold/输赢选题。GSM8K版本、ID、文本hash、排除来源见DATA_AUDIT.json及assets。

8个episode各共享2道新support及8道query。两adapter用同一父Harness反馈，全部策略封存后REAL才读取query gold。64题是配对题数，独立适配单位最多8个，不是64个。

|策略|正确/64|严格合法/64|
|---|---:|---:|

主比较terminal_full−initial_full。其余为预声明次比较，未作多重检验校正。

|配对比较|救回|回归|净题数|episode bootstrap 95%|
|---|---:|---:|---:|---|

逐题ID/输出见PAIRED_OUTPUTS.csv及原始pipeline；逐episode变化、配置、概率和熵见ANALYSIS.json。
不确定性：20,000次seed42 episode簇bootstrap，只有8簇时区间不稳定；若没有观测差异，[0,0]只是经验bootstrap退化，不能证明总体等价。另给出的McNemar p假设题对独立，存在episode聚类时仅作辅助描述。

重复同配置的fresh执行核验一致次数：0。相同配置成绩相同不记为学习提升。没有九格反事实，不报告精确策略期望。

实际计数：None。模型墙钟：{'status': 'STOP_NO_RETRY', 'global_elapsed_seconds': 378.84658885002136, 'cleanup_cap_seconds': 10, 'maximum_authorized_cleanup_seconds': 30, 'retries': 0}。预算672 Executor、192 Proposer评分、一次加载、3小时、512MiB；CPU和同步时间单独核算。
新训练、SFT、教师数据、重选checkpoint、额外种子均未执行。冻结基座及adapter来源校验保留，完整监督日志包含内存、显存和清理状态。

**STOP。** 本轮结束停止，等待用户决定下一步，不追加训练。

## 配置与概率变化

|策略|episode配置频率|
|---|---|
|initial_full|{}|
|initial_masked|{}|
|terminal_full|{}|
|terminal_masked|{}|

初始到终点贪心配置相同比例：{'full': 0.0, 'masked': 0.0}。

|episode/条件|同一配置|draft熵变化|review熵变化|最大概率变化|
|---|---|---:|---:|---:|

输入/输出与资源明细见COSTS.json：`{'Executor_input_tokens': 7616, 'Executor_generated_tokens': 2148, 'Proposer_scoring_input_tokens': 0, 'Proposer_scored_completion_tokens_not_generated': 0, 'min_running_commit_headroom_gib': 29.236026763916016, 'max_observed_GPU_allocated': 1389979136, 'max_GPU_peak_after_loader_reset': 1511667200, 'memory_admission': {'observed_utc': '2026-11-16T10:23:45.3475954Z', 'committed_bytes': 44389765120, 'commit_limit_bytes': 85241937920, 'available_physical_mib': 14164, 'headroom_gib': 38.04655075073242}, 'final_memory': None}`。GPU峰值是loader reset后的观测值，不代表加载瞬态峰值。
