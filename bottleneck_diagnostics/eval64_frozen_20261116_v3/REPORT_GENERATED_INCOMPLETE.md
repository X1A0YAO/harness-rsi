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

重复同配置的fresh执行核验一致次数：150。相同配置成绩相同不记为学习提升。没有九格反事实，不报告精确策略期望。

实际计数：None。模型墙钟：{'status': 'STOP_NO_RETRY', 'global_elapsed_seconds': 10788.183551073074, 'cleanup_cap_seconds': 10, 'maximum_authorized_cleanup_seconds': 30, 'retries': 0}。预算672 Executor、192 Proposer评分、一次加载、3小时、512MiB；CPU和同步时间单独核算。
新训练、SFT、教师数据、重选checkpoint、额外种子均未执行。冻结基座及adapter来源校验保留，完整监督日志包含内存、显存和清理状态。

**STOP。** 本轮结束停止，等待用户决定下一步，不追加训练。

## 配置与概率变化

|策略|episode配置频率|
|---|---|
|initial_full|{'(0, 0)': 1, '(1, 0)': 7}|
|initial_masked|{'(0, 0)': 1, '(1, 0)': 7}|
|terminal_full|{'(0, 0)': 1, '(1, 0)': 7}|
|terminal_masked|{'(0, 0)': 1, '(1, 0)': 7}|

初始到终点贪心配置相同比例：{'full': 1.0, 'masked': 1.0}。

|episode/条件|同一配置|draft熵变化|review熵变化|最大概率变化|
|---|---|---:|---:|---:|
|0/full|True|-0.0127918|0.0202093|0.00632974|
|0/masked|True|0.0639961|-0.00853269|0.0358194|
|1/full|True|0.0505262|0.00917356|0.0226145|
|1/masked|True|0.181137|-1.18881e-06|0.0863692|
|2/full|True|0.0566876|-0.00759229|0.0178816|
|2/masked|True|-0.0206088|-0.000446094|0.00746561|
|3/full|True|-0.021203|-8.47482e-06|0.0602308|
|3/masked|True|-0.015129|-0.0172731|0.00464057|
|4/full|True|0.0407238|-0.00416039|0.0111331|
|4/masked|True|0.0336802|-0.00405576|0.0346524|
|5/full|True|0.0905509|-0.00759165|0.0257051|
|5/masked|True|0.144707|-0.00803913|0.0557897|
|6/full|True|0.0861886|-0.000906369|0.0351105|
|6/masked|True|-3.18302e-06|-0.00729246|0.00115577|
|7/full|True|0.0591945|-6.50567e-05|0.0161952|
|7/masked|True|-0.0272579|0.0110862|0.00781163|

输入/输出与资源明细见COSTS.json：`{'Executor_input_tokens': 132846, 'Executor_generated_tokens': 39649, 'Proposer_scoring_input_tokens': 75192, 'Proposer_scored_completion_tokens_not_generated': 960, 'min_running_commit_headroom_gib': 26.219676971435547, 'max_observed_GPU_allocated': 1389979648, 'max_GPU_peak_after_loader_reset': 1537126400, 'memory_admission': {'observed_utc': '2026-11-16T10:51:31.3126312Z', 'committed_bytes': 45215891456, 'commit_limit_bytes': 85241937920, 'available_physical_mib': 14145, 'headroom_gib': 37.27716064453125}, 'final_memory': None}`。GPU峰值是loader reset后的观测值，不代表加载瞬态峰值。
