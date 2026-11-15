# A线：独立新题上的冻结模型效用验证

执行COMPLETE；96条完整pipeline、200请求（8 Proposer，192 Executor）、11639新token、1285.455秒。1基座加载、0反向/更新/付费API/模型重试。

## 冻结设计与数据

同一Qwen3-1.7B、seed42、NF4/BF16/SDPA/eval，无adapter；Executor greedy冷KV，Proposer原采样政策及8个独立流。全部pipeline重新生成draft+review，包括重复及BASE候选，没有免费复用draft或cache。
8support与16query全部来自固定版本GSM8K train；排除历史登记177个题ID、对应归一化重复和官方test同归一化问题。问题长度过滤与hash排序先于分数。完整选择与扫描证据见DATA_SOURCE.json/EXCLUSION_AUDIT.json。只称项目记录范围内新题，不声称预训练未见、语义完全去重或任务族OOD。
H0=BASE/BASE；H1=QUANTITIES/UNITS，预先冻结。H2仅以H0support反馈提出4个双槽操作ID候选并在support择优；平局固定最小编号。query在selection.json落盘后才调用/评分，全部query条件披露；不按query重选。这16道query今后只作开发证据。

## 候选及support选择

|候选|完整合法|非全BASE|draft/review|support正确/8|
|---|---:|---:|---|---:|
|C0|True|True|{'draft_instruction': 'DRAFT_BASE', 'review_instruction': 'REVIEW_RECOMPUTE'}|5|
|C1|True|False|{'draft_instruction': 'DRAFT_BASE', 'review_instruction': 'REVIEW_BASE'}|5|
|C2|True|False|{'draft_instruction': 'DRAFT_BASE', 'review_instruction': 'REVIEW_BASE'}|5|
|C3|True|False|{'draft_instruction': 'DRAFT_BASE', 'review_instruction': 'REVIEW_BASE'}|5|

所选H2：C0。非法候选不执行、不回退；重复/BASE不补采样；即使不优于H0也评价合法所选配置。

## 格式与任务效用分开

|配置|support严格/8|support正确/8|query严格/16|query正确/16|救回/回归/净增益|
|---|---:|---:|---:|---:|---|
|H0|8/8|5/8|15/16|11/16|参考|
|H1|8/8|6/8|14/16|9/16|{'rescues': 1, 'regressions': 3, 'net': -2}|
|H2|8/8|5/8|15/16|10/16|{'rescues': 0, 'regressions': 1, 'net': -1}|

前瞻接口筛查（可执行配置query各≥14/16 strict且至少1完整合法非BASE候选）：True。H2净救回≥2且回归≤1探索信号：False。两个标准均不是显著性或训练准入。

## Query逐题结果

|题ID|gold|H0 strict/correct/raw|H1 strict/correct/raw|H2 strict/correct/raw|
|---|---|---|---|---|
|gsm8k/train/06605|6|True/True/"6"|True/True/"6"|True/True/"6"|
|gsm8k/train/05474|41|True/True/"41"|True/True/"41"|True/True/"41"|
|gsm8k/train/03367|1124|True/True/"1124"|True/True/"1124"|True/True/"1124"|
|gsm8k/train/01528|10|True/True/"10"|True/True/"10"|True/True/"10"|
|gsm8k/train/03610|1|True/False/"42"|True/False/"22"|True/False/"21"|
|gsm8k/train/00994|11|True/False/"15"|True/False/"4"|True/False/"12"|
|gsm8k/train/06880|2|False/False/"14 + 10 = 24  \n24 / 2 = 12  \n12 / 6 = 2  \n\n#### <number>  \n2"|False/False/"14 + 10 = 24  \n24 / 2 = 12  \n12 / 6 = 2  \n\n#### <number>  \n2"|False/False/"14 + 10 = 24  \n24 / 2 = 12  \n12 / 6 = 2  \n\n#### <number>  \n2"|
|gsm8k/train/06390|1568|True/True/"1568"|True/False/"1792"|True/True/"1568"|
|gsm8k/train/04325|21|True/False/"54"|True/True/"21"|True/False/"10"|
|gsm8k/train/06478|22|True/True/"22"|True/False/"42"|True/True/"22"|
|gsm8k/train/00660|20|True/True/"20"|True/True/"20"|True/True/"20"|
|gsm8k/train/03625|6|True/True/"6"|True/True/"6"|True/False/"10"|
|gsm8k/train/03193|55|True/True/"55"|True/False/"45"|True/True/"55"|
|gsm8k/train/01822|810|True/True/"810"|True/True/"810"|True/True/"810"|
|gsm8k/train/04239|3|True/False/"2"|False/False/"3\n\nThe number of packs of buns Alex needed to buy is 3."|True/False/"16"|
|gsm8k/train/07409|20000|True/True/"20000"|True/True/"20000"|True/True/"20000"|

## 全部费用

|用途|请求|输入token|新token含EOS|请求时长秒|
|---|---:|---:|---:|---:|
|support/H0|16|3412|792|75.472|
|Proposer_search|8|6876|34|4.070|
|support/H1|16|3534|770|74.538|
|support/C0|16|3468|792|77.693|
|support/C1|16|3412|792|78.180|
|support/C2|16|3412|792|76.844|
|support/C3|16|3412|792|75.559|
|query/H0|32|7832|2201|208.671|
|query/H1|32|8375|2471|235.061|
|query/H2|32|7944|2203|210.814|

合计输入51677，输出/root forward 11639，fed 63116；input+output−requests=fed。角色、逐token、根调用及RNG/coldKV日志核对通过。最大模型阶段5400秒包含准入/来源校验/加载/推理/收尾；请求时长和不冒充端到端或纯GPU吞吐。
H2发现费用包含H0support、全部可执行候选support及8次提议；H1support是独立人工对照成本。query各组直接部署成本见对应行，不能拿其省略搜索费用与其他组宣称等预算算法胜负。无效提议、重复候选、BASE及拒绝答案均收费。本pilot不是成本匹配的Outcome/Full/Sparse或反思搜索比较。

## 限制、失败与结论

v1 CPU数据准备误将完整语料gold_audit当已用题，导致无可选数据；没有进入CPU集成/准入/模型。v2只把该精确来源登记分开计，仍排除实际请求、预留候选及准备过的题。v1代码/失败日志保留，v2通过181项CPU控制；CPU worker加载字段明确为模拟回调。
本次模型执行/监督/收尾均COMPLETE；观察最小commit余量38.512GiB，未发生资源/CUDA故障。详细stdout/遥测/输入ID/动态draft/strict packet/gold metric/概率/RNG/计费均保存。
全部输入ID可逐token复现；解析器和gold计分不改，未截前缀或BASE回退。小样本、单seed、有限9个结构化操作配置，不能宣称自由文本RSI、Proposer学习、统计显著性或迁移。只有selected-token概率，不足以算完整策略熵或期望收益。没有任何更新或新训练权重，旧数据未覆盖。
A线工程/接口/探索效用信号分别报告，0增益或退化照实保留。B线CPU另见training_numerics_cpu_20261115_v1/REPORT.md；真实NF4约3.97%/6.04%反向失配未修复。A线成功不替代B线，B线CPU通过不证明任务有效。建议MODIFY，正式训练保持STOP；未运行未批准GPU数值检查或六小时矩阵。
