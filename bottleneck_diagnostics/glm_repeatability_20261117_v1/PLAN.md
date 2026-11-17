# 固定Harness重复性诊断（预注册）

授权：用户在上一轮报告建议的“4题×2固定Harness×3次独立会话，最多48次API、15分钟、零训练”后回复“验证一下吧”。沿用原实验室GLM额度授权，不读取或显示API key。

本轮4题固定为gsm8k/train/01330、01438、03497、03610，gold与原题不变。不因为之前01438出现差异而筛选题目。两种Harness固定为BASE_BASE与QUANTITIES_BASE，仅draft instruction不同，review instruction固定BASE。没有新Proposer采样或本地模型加载。

三轮全新执行，共12个任务/轮次配对、24条完整draft/review pipeline、最多48次真实API请求。每条stage新开会话且关闭，不带旧上下文。原服务没有可控seed/temperature，不把fresh session等同统计独立的服务随机源。按repeat和task索引奇偶交替条件先后，12对中6对先BASE、6对先QUANTITIES；SCHEDULE.json在真实运行前创建、哈希封存，不能见结果换顺序。旧批次不作为本轮重复，不合并评分。

资源：15分钟硬上限＋最多5秒终止宽限，单请求195秒，原bridge每请求4096输出token上限，理论总输出上限196608 tokens。输入、推理与总token按服务usage记录；cost=null时不估造费用。0更新、0反向、0本地模型加载、0额外网络gate、0重试。网络/HTTP/拒绝/截断/合同失败停止整批；合法响应中的错答案与格式错误按原严格接口记分，不重试、不补采。只终止本批自建进程。历史记录不覆盖。

分析提前确定：逐题每条件成功数/3、二值样本方差（ddof=1）、原始结果序列、描述性Wilson区间；12个配对逐一报告rescue/regression和净差，分别按repeat与4个任务汇总。主研究单位仍是4个已用任务，不能将12个重复当12个独立任务。无显著性或泛化保证，重复仅3次，未观测方差不能等同真实方差为0。完整缺失不填0、不补采，分母明确显示。

判断：新合同错误则接口不准入；全对则当前题集饱和；救回不稳定/差异消失或有反向regression时，不具备RL准入证据。即使同一任务连续3次rescue且无regression，也仅为进一步独立pilot的候选案例，不直接启动训练。记录误差与服务缓存元数据，不改reward/gold/解析规则，不挑正结果。固定两Harness诊断不能替代No-op/Random Valid Patch/Untrained Proposer可学习性pilot；不测试Two-step。本轮结束必须保存报告、日志并同步GitHub，停止，不扩大。
