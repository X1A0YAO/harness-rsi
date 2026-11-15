# A线：独立新题冻结模型效用pilot（已批准，零更新）

授权来自2026-11-15侧聊01a1d340-7fed-7a21-84ca-544dd438c3f7转达。
用户：“把这份计划同步给主聊天，让他先按这个预算完成独立新题上的零更新验证，
训练数值检查单独推进，完成后汇报结果，暂时不要启动正式训练。”
同版讨论稿及build_doc.py封存，不直接改导师文档，不使用昨日耗尽的夜间预算。

Qwen3-1.7B原revision/NF4双量化/BF16/SDPA/eval全冻结，无adapter；同现有4060Ti，
seed42。Executor greedy/coldKV；Proposer原temperature1/top_p1/top_k0采样，每候选×
槽位独立sha256流，保留原解码器RNG状态及restore检查。禁止付费API/训练/重试/BASE回退。

数据：本地pin住的GSM8K train来源，不下载。扫描历史实验/论文文档中的
gsm8k/train/NNNNN和test ID，封存文件SHA与排除集；仅排除全语料gold_audit.jsonl的
源数据登记（另封存SHA，不当模型使用），实际请求/预留题ID仍全部排除；按历史ID恢复问题并排除归一化
重复问题。排除所有预留候选ID、旧四题、官方test同归一化问题；新增集合内部也去重。
先以不依赖答案的question token≤384过滤，再按sha256('42|'+归一化问题)排序取前24；
前8support、后16query。归一化为casefold后Unicode字母数字word序列。完整题/来源/ID/hash
落盘，gold仅计分侧读取。只称项目记录范围内新题，不宣称预训练未见或语义完全去重。
CPU可能读query以冻结模板，不进入Proposer上下文；query一经模型评价即作开发证据。

H0=DRAFT_BASE+REVIEW_BASE。H1=DRAFT_QUANTITIES+REVIEW_UNITS，在任何新题分数前
冻结。相同六操作目录、两槽位；不扩展自由文本。Draft沿用历史512token推理接口与
####尾行规则（中间结果不评分）；review沿用system重复数值规则+两条5/42格式示例+64
token严格VALUE接口。两阶段除相应操作定义外完全一致；不把draft改为只有数值。

顺序：H0完整support8题→父反馈seal→8个Proposer请求（C0draft/review…C3）→
H1及全部完整合法候选support→support选H2 seal→query H0/H1/所选H2。每条完整pipeline
新生成draft+review，不跨配置/重复候选缓存。每题配置顺序循环平衡；H0support先做是
形成提议的必要依赖。反馈固定每题question前64token、review前16token（最大合法UTF8
前缀，规则固定）、strict/correct布尔及父两instruction；无gold、H1/候选分数、query。
所有4候选使用同一反馈，没有逐候选优化。独立stream只依赖scope/seed/candidate/slot。

Proposer采用已验证D1独立ID展示+同序定义、F1只返回ID；完整payload用原operation_id。
任一槽位非法则整个候选不执行，两槽位仍都采样；重复或BASE都记录且不补样。
support正确数最多者入选，平局候选编号最小，即使不胜H0也进入query。全非法则无H2，
只报H0/H1，不伪造选择。选择落盘前query model/scoring访问禁止，不按query重选。

CPU先固定每题各draft/review的prefix/slot/suffix与最大512draft拼装；不运行时删题、
缩feedback或截历史draft来塞输入。全部输入≤2048，不符合即技术停止，无补题。
feedback固定前缀规则本身不是按运行长度临时调整；Proposer若仍超长即停止不重写。
错误答案、length终止、VALUE拒绝或完整操作非法作为观测；技术/非有限/来源/计数/
持久化/超时/OOM/未知遥测失败立即停止、不重试。

最大96pipeline=192Executor+8Proposer=200请求；输出55808（96×512+96×64+8×64，含EOS），
输入409600，根forward55808，根fed465408（保守未减各请求1）。draft512/review64/actor64，
单基座加载1，模型阶段5400秒从新鲜准入开始，内留15秒收尾，最多10秒强制清理，新增工件
512MiB。未用预算不补跑。准入Windows commit≥12GiB，5秒监督；运行<2GiB或遥测未知停止。
无optimizer/反向/更新/API。B线CPU另记，不借此预算做GPU数值检查。

前瞻判断：可执行的H0/H1/H2各query格式≥14/16，且至少1完整合法且非全BASE候选为
筛查通过；H2−H0净救回≥2且回归≤1只称探索信号。分别列strict、correct、救回/回归、
support-query变化、全部搜索/评价费用和直接部署费用。小样本不作显著性/等预算算法/
训练有效性/迁移结论。保留昨日各失败，不以本轮新标准改写旧门槛。
