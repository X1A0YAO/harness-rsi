# 4开发题×9配置覆盖诊断（用户已批准，0更新）

用户2026-11-15明确批准：最多72Executor、一次加载、45分钟，先CPU及内存准入；
失败即停、不重试，保留旧数据/完整日志并同步GitHub。B线GPU另审，暂不训练。
具体前序方案：paper/route_update_20261115/NEXT_DIAGNOSTIC_REVIEW.md。

从newtask_utility_20261115_v2/DATA.json原24道已见开发题，按SHA256(UTF8题ID)
升序取前4，不看答案/正确与否。原support/query标签保存为历史来源，这4题全部
只作development，不是新独立最终测试。问题、gold和来源SHA冻结。

同一Qwen3-1.7B原revision，NF4双量化/BF16/SDPA/eval，无adapter，seed42，greedy。
Draft沿用512token推理/####接口；review沿用system数值规则、两条5/42示例及64token
严格VALUE；原CATALOGUE与gold评分均不改，不放宽解析，不回退BASE。

draft三个操作固定BASE/QUANTITIES/EQUATION；review固定BASE/RECOMPUTE/UNITS。
编号D0R0…D2R2为行优先，9配置×4题=36完整pipeline，每条新生成draft+review。
按题块运行，每块配置顺序按块编号循环移位；全部配置/题公开，不按输出改顺序，
不缓存/复用相同draft，不新增Proposer或概率回放。CPU固定分段模板与最大512draft
拼装包络，实际单输入超2048直接停，不运行时删改。

最多72Executor，0Proposer；draft512/review64，总新token/根forward20736（含EOS），
总输入147456，保守根fed168192，1模型加载、0反向/更新/API，新增工件256MiB。
45分钟从新鲜准入计时，含来源/加载/推理/收尾；内留15秒，最多10秒终止清理。
CPU准备上限120秒/256MiB；任何检查失败保存并停止本轮，不自动新版本重试。
Windows commit≥12GiB准入，5秒监督；<2GiB/未知遥测/OOM/非有限/来源/持久化/
计数/超时等技术故障立即停止、不重试。错误/非法VALUE为测量，不补题或放宽规则。

诊断数学：r_t(d,r)为该题严格数值正确0/1；draft条件效应r_t(d,r)−r_t(0,r)，
review条件效应r_t(d,r)−r_t(d,0)；非基线组合交互为
I_t(d,r)=r_t(d,r)−r_t(d,0)−r_t(0,r)+r_t(0,0)，d,r∈{1,2}。
报告逐题与均值、完整矩阵、strict/正确、费用与退化，不当组件信用梯度或方差。

最佳固定配置按4题正确总数最大、平局编号最小；逐题oracle是事后逐题最大。
H0=D0R0、前次H1=D1R2、所选H2=D0R1。分解H2对9配置最佳的事后差距为：
coverage_gap=best_grid−best_old_pool；within_pool_gap=best_old_pool−H2，旧独特
候选池只含D0R0/D0R1。二者和=best_grid−H2。这是已见开发题诊断，不是实际
原选择器的最终测试损失或可部署策略；不能用oracle挑配置后宣称泛化。

相同输入的重复draft、旧记录可比配置的生成IDs做保存日志配对；若不同如实报告
并限定解释，不丢失败样本/重跑。数学/计费/输入/角色由CPU独立夹具验证后才加载。
有交互只提供信用研究动机，不证明S-CLOO胜出；配置无收益也不证明模型能力上限。
后续SFT/偏好/RL都根据证据另审。本轮不启动任何训练或B线GPU数值检查。
