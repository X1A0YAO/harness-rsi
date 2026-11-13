"""Read-only saved-output audit and deterministic complete-log archive."""
import gzip,hashlib,json,unicodedata
from pathlib import Path
B=Path(__file__).resolve().parent
assert not (B/'AUDIT.json').exists()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
r=json.loads((B/'RESULTS.json').read_text());m=json.loads((B/'SOURCE_MANIFEST.json').read_text())
prepared=json.loads((B/'PREPARED.json').read_text())
assert (B/'exit_code').read_text().strip()==(B/'acquire_exit_code').read_text().strip()=='0'
for x in prepared['files']:assert sha(B/x['file'])==x['sha256']==r['source_sha256'][x['file']]
for x in m['files']:assert sha(B/'sources'/x['upstream_path'])==x['sha256']
assert sha(B/'SOURCE_MANIFEST.json')==r['source_manifest_sha256']
for n,value in r['data_outputs_sha256'].items():assert sha(B/n)==value
gold=[json.loads(x) for x in (B/'gold_audit.jsonl').read_text().splitlines()]
assert len(gold)==r['source_rows']==8792
source_rows={}
for split in ('train','test'):
    records=[json.loads(x) for x in (B/f'sources/grade_school_math/data/{split}.jsonl').read_text().splitlines()]
    assert len(records)==r['source_splits'][split]['rows']
    for i,record in enumerate(records):source_rows[f'gsm8k/{split}/{i:05d}']=record
assert len(source_rows)==len(gold)
for x in gold:
    original=source_rows[x['id']]
    norm=' '.join(unicodedata.normalize('NFKC',original['question']).split())
    assert hashlib.sha256(norm.encode()).hexdigest()==x['group_hash']
    assert hashlib.sha256(original['question'].encode()).hexdigest()==x['question_sha256']
    assert hashlib.sha256(original['answer'].encode()).hexdigest()==x['gold_answer_sha256']
    assert x['gold_parsers_agree'] is True
fixtures=[json.loads(x) for x in (B/'fixtures.jsonl').read_text().splitlines()]
assert len(fixtures)==r['fixture_cases']==r['fixtures_passed']==20
for x in fixtures:assert x['candidate']['format_valid']==x['expected_format'] and x['candidate']['numeric_correct']==x['expected_correct']
strict_only=[x['label'] for x in fixtures if x['candidate']['numeric_correct'] and not x['official_compatible_correct']]
official_only=[x['label'] for x in fixtures if x['official_compatible_correct'] and not x['candidate']['numeric_correct']]
assert len(strict_only)+len(official_only)==r['fixture_metric_disagreements']==10
allocation=json.loads((B/'CANDIDATE_SPLITS.json').read_text())
index={x['id']:x for x in gold};chosen=set()
for split,groups in allocation['splits'].items():
    for group in groups:
        assert group['group_hash'] not in chosen;chosen.add(group['group_hash'])
        for identifier in group['ids']:
            assert index[identifier]['group_hash']==group['group_hash']
            assert index[identifier]['source_split']==('test' if split in ('iid_query','transfer_query') else 'train')
assert len(chosen)==176 and r['cross_source_split_groups']==r['conflicting_gold_groups']==0
archive=B/'gold_audit.jsonl.gz'
with archive.open('xb') as out,gzip.GzipFile(fileobj=out,mode='wb',filename='',mtime=0,compresslevel=9) as z:
    z.write((B/'gold_audit.jsonl').read_bytes())
assert hashlib.sha256(gzip.decompress(archive.read_bytes())).hexdigest()==sha(B/'gold_audit.jsonl')
audit={'status':'PASS_SAVED_SEMANTIC_CANDIDATE_AUDIT','source_rows_checked':len(gold),
 'candidate_groups_checked':len(chosen),'frozen_sources_unchanged':True,
 'new_scoring_or_tokenizer_or_model_calls':0,'candidate_only_fixture_labels':strict_only,
 'official_only_fixture_labels':official_only,'archive':{'file':archive.name,'bytes':archive.stat().st_size,
 'sha256':sha(archive),'raw_sha256':sha(B/'gold_audit.jsonl')},'source_sha256':sha(Path(__file__)),
 'input_sha256':{n:sha(B/n) for n in ('RESULTS.json','PREPARED.json','SOURCE_MANIFEST.json','fixtures.jsonl','CANDIDATE_SPLITS.json')}}
with (B/'AUDIT.json').open('x') as f:json.dump(audit,f,indent=2)
assert sum(p.stat().st_size for p in B.rglob('*') if p.is_file())<16*1024**2
report=f'''# GSM8K内容答案候选：离线数据与评价审计

**数据/20项固定夹具审计通过；没有模型、tokenizer、GPU、Executor或训练。**

本项直接补内容正确性的任务定义，不是继续四状态优化器分析。GSM8K提供人工编写
的多步数学文字题及最终数值答案，可检验最终答案内容，比纯形式约束更接近这类
任务效用；它仍不是推理过程正确性、工具代理或可迁移Harness能力的充分评价。
候选任务尚未运行模型，不将本报告当真实Harness/RL结果。

## 固定来源与范围

官方仓库`openai/grade-school-math`冻结于`{m['revision']}`。
读取三份小型源码与一次branch元数据后，进行一次受限下载：五文件
{m['total_bytes']:,}字节、{m['elapsed_seconds']:.2f}秒（100秒上限），无重试；
train/test SHA均与获取前记录的官方数据校验元数据吻合。数据缓存留本地，不重复
公开原数据全文；SOURCE_MANIFEST.json给出精确URL/SHA，UPSTREAM_LICENSE保留MIT归属。

原始数据实际7473train+1319test=8792题；NFKC/空白归一化后的问题组也为8792。
没有此定义下的重复、跨官方split重叠或同题数值标签冲突。这不排除近义重复、
预训练污染或基座见过公开数据，不能称为去污染数据集。

官方答案全部可被候选最终行解析，并与官方提取值经精确数值规范化后相同；
8792个最终值都是整数。这只是检查标签方言，没有验证每道题人工解答自身无误。

## 两种指标：估计目标不同，不隐藏分歧

保留官方`dataset.py`的首次`####`正则/字符串exact-match兼容指标。仅从已hash源码
抽取两个常量和两个函数的AST执行，未import含Torch的上游模块或训练代码。

新增候选指标要求全文只有一个`####`，位于最后非空行，数值字段完整匹配整数、
有限小数或整数分数；用Fraction精确比较，无eval、浮点容差或NaN通过。格式合法率
单独报告，分母0、多marker、尾随单位/说明等按本候选合同拒绝。这不是官方成绩，
也不替换旧IFEval/toy reward。允许等值表示可能提高分数，严格格式也可能拒绝正确
的自然语言答案，因此不能把候选分数单独解释为数学能力提高。

20项事先固定的目标42夹具全部达到预期；其中10项两指标不同：

- 候选通过而官方不通过4项：42.0、84/2、+42、042，精确数值等于42。
- 官方通过而候选不通过6项：重复marker、非最终marker、42abc、42 dollars、42/0、
  4,2。前两项暴露首次匹配与最终答案的区别；42 dollars本身可表达正确答案，只是
  不符合本合同。**不把6项全部称为语义错误，也不将10/20称为模型利用率。**

原始夹具、预期与两个实际结果保留[fixtures.jsonl](fixtures.jsonl)。没有在观察后
扩展/替换夹具，也没有为审计或压缩再次调用parser。没有模型答案可计算实际成绩。

未来全部方法共用固定最终答案输出要求，仍需同时报告两种EM、格式合法率、
截断率及逐题对照。即使在双方格式都合法的题中比较数值转变，也只作描述，不能
据条件筛选给出“排除格式影响”的因果结论。数值正确不证明理由正确或非记忆。

## 候选ID及迁移边界

按问题组SHA排序，未看任何模型分数：train来源分配pilot16/train64/dev16/
transfer_support16；官方test分配iid_query32/transfer_query32，合计176组，闲置8616。
没有按题长、数值大小、难度或观察效果筛题。任务ID、来源行与hash均已固定。

这是同分布问题留出；`transfer_query`只为未来未见初始Harness改进的同分布评估预留，
**不代表已证明任务族OOD**。没有官方任务族标注可支撑本轮族隔离；真实跨任务族
迁移仍须另一预注册分布及新的运行证据。也不能把固定Harness产物泛化等同于
Proposer从support学会改进新Harness。

## 对研究方案的作用与下一门槛

保留IFEval来源、ID、分数和所有历史失败。本项是新增候选，不是因为看到某个模型
失败而换题。相同固定Executor下，独立draft/review组件、父槽位恢复与全额计费仍
适用；GSM8K的具体模板/tokenizer包络尚未检查，不能套用IFEval的839-token结果。

[强搜索与成本协议](SEARCH_PROTOCOL.md)给出Outcome/Full/Sparse与冻结Best-of-N/
反思搜索的共同信息、预算及停止规则。[零训练能力预检](PILOT_REVIEW.md)有具体
有限预算但仍NOT_READY/NOT_AUTHORIZED_TONIGHT，不构成新的GPU许可或主实验规模。
主训练预算必须依据真实能力/吞吐与合法率再审核，不捏造本地耗时或效应量。

**GO：离线内容答案与ID合同。MODIFY：GSM8K输入/生成/指标与强搜索runner仍需实现
和验证；实际能力预检后才能决定主实验。STOP：今夜模型/GPU、恢复旧训练或宣称
论文/迁移结果已完成。**

完整gold元数据日志留本地，并以[无损gzip](gold_audit.jsonl.gz)公开；原数据答案仅
保存hash，不复制进公开日志。AUDIT.json逐行核对8792来源hash、全部候选ID和
冻结文件；压缩往返SHA一致。CPU审计{r['elapsed_seconds']:.3f}秒，parser调用按
命名入口分账在RESULTS.json中，不冒充Executor奖励调用。

来源：[官方说明](https://github.com/openai/grade-school-math/blob/{m['revision']}/README.md)、
[官方提取器](https://github.com/openai/grade-school-math/blob/{m['revision']}/grade_school_math/dataset.py)、
[原论文](https://arxiv.org/abs/2110.14168)。数据/提示优化本身并非新颖性主张。
'''
with (B/'REPORT.md').open('x') as f:f.write(report)
print(json.dumps({'status':audit['status'],'rows':len(gold),'candidate_groups':len(chosen),'archive_bytes':archive.stat().st_size}))
