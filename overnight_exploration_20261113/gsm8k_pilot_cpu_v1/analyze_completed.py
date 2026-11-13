"""Independent saved-receipt recount and lossless archive; no backend execution."""
import gzip,hashlib,io,json,tarfile
from pathlib import Path
B=Path(__file__).resolve().parent
assert not (B/'AUDIT.json').exists()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()
r=json.loads((B/'RESULTS.json').read_text());prepared=json.loads((B/'PREPARED.json').read_text())
assert (B/'exit_code').read_text().strip()=='0' and r['status']=='PASS_CPU_MOCK_ORCHESTRATION_ONLY'
for x in prepared['files']:assert sha(B/x['file'])==x['sha256']==r['source_sha256'][x['file']]
assert sha(B/'PREPARED.json')==r['prepared_sha256']
cases=[];calls=0;scores=0;complete_total=0;unknown_total=0
for case in r['cases']:
    root=B/'execution'/case['case'];previous='0'*64;rows=[]
    for sequence,line in enumerate((root/'ledger.jsonl').read_text().splitlines()):
        row=json.loads(line);value=row.pop('hash')
        assert row['sequence']==sequence and row['previous']==previous and digest(row)==value
        previous=value;rows.append(row)
    assert len(rows)==case['ledger_records'] and previous==case['last_hash']
    state=rows[-1]['state'];receipts=state['receipts'];episodes=state['episodes']
    charge={'episodes':len(episodes),'calls':len(receipts),'input_tokens':0,'output_tokens':0}
    attempted=0;completed=0;unknown=0
    for receipt in receipts.values():
        charge['input_tokens']+=receipt['input_tokens']
        if receipt['status']=='complete':
            charge['output_tokens']+=receipt['measured_output'];completed+=1
        else:charge['output_tokens']+=receipt['max_output_tokens'];unknown+=1
        attempted+=receipt['status'] in ('started','complete','failed_unknown_usage')
    assert charge==state['charged']==case['resources']['charged_upper_bound_resources']
    assert attempted==case['backend_calls'] and all(charge[k]<=state['limits'][k] for k in charge)
    requests=[json.loads(x) for x in (root/'requests.jsonl').read_text().splitlines()] if (root/'requests.jsonl').exists() else []
    assert len(requests)==attempted
    requests={str(x['receipt']):x for x in requests}
    events=[json.loads(x) for x in (root/'events.jsonl').read_text().splitlines()] if (root/'events.jsonl').exists() else []
    generated={str(x['receipt']):x['result'] for x in events if x['event']=='generation_result'}
    assert len(generated)==completed
    for identifier,receipt in receipts.items():
        if receipt['status']=='complete':
            result=generated[identifier];request=requests[identifier]
            assert len(result['generated_ids'])==receipt['measured_output']
            assert len(request['input_ids'])==receipt['measured_input']==receipt['input_tokens']
            assert result['generated_ids'][-1]==256 and result['kept_ids']==result['generated_ids'][:-1]
            if receipt['role']=='proposer':assert len(result['raw_logprobs'])==len(result['generated_ids']) and sum(result['raw_logprobs'])==result['sequence_logprob']
    evaluations=[(i,x['value']) for i,x in enumerate(events) if x['event']=='evaluation']
    assert len(evaluations)==case['synthetic_scores']
    seals=[i for i,x in enumerate(events) if x['event']=='selection_sealed']
    assert all(seals and i>seals[0] for i,v in evaluations if v['phase']=='query')
    calls+=attempted;scores+=len(evaluations);complete_total+=completed;unknown_total+=unknown
    cases.append({'case':case['case'],'calls':attempted,'synthetic_scores':len(evaluations),
      'journal_records':len(rows),'complete_receipts':completed,'unknown_or_pending_receipts':unknown})
assert calls==r['mock_backend_calls']==194 and scores==r['synthetic_scoring_calls']==91
assert r['controls_passed']==len(set(r['controls']))==42
files=[{'path':p.relative_to(B).as_posix(),'bytes':p.stat().st_size,'sha256':sha(p)}
       for p in sorted((B/'execution').rglob('*')) if p.is_file()]
archive=B/'execution.tar.gz'
with archive.open('xb') as out,gzip.GzipFile(fileobj=out,mode='wb',filename='',mtime=0,compresslevel=9) as gz:
    with tarfile.open(fileobj=gz,mode='w',format=tarfile.USTAR_FORMAT) as tar:
        for row in files:
            data=(B/row['path']).read_bytes();info=tarfile.TarInfo(row['path']);info.size=len(data)
            info.mtime=0;info.uid=info.gid=0;info.mode=0o644;tar.addfile(info,io.BytesIO(data))
with tarfile.open(archive,'r:gz') as tar:
    members=tar.getmembers();assert len(members)==len(files)
    for member,row in zip(members,files):
        assert member.isfile() and member.name==row['path'] and member.size==row['bytes']
        assert hashlib.sha256(tar.extractfile(member).read()).hexdigest()==row['sha256']
manifest={'archive':archive.name,'sha256':sha(archive),'bytes':archive.stat().st_size,'files':files,
 'raw_bytes':sum(x['bytes'] for x in files),'deterministic_gzip_and_tar_metadata':True,'all_members_round_trip_hash_match':True}
with (B/'LOG_ARCHIVE_MANIFEST.json').open('x') as f:json.dump(manifest,f,indent=2)
audit={'status':'PASS_SAVED_ORCHESTRATION_TRACE_AUDIT','mock_backend_calls':calls,'synthetic_scores':scores,
 'complete_receipts':complete_total,'unknown_or_pending_receipts':unknown_total,'cases':cases,
 'new_backend_or_scoring_or_model_calls':0,'archive_sha256':manifest['sha256'],
 'source_sha256':sha(Path(__file__)),'input_sha256':{n:sha(B/n) for n in ('PREPARED.json','RESULTS.json','cpu.log','exit_code')}}
with (B/'AUDIT.json').open('x') as f:json.dump(audit,f,indent=2)
table=['| CPU夹具 | 模拟调用 | 合成评分 | 未完成/未知receipt |', '| --- | ---: | ---: | ---: |']
for x in cases:table.append(f"| {x['case']} | {x['calls']} | {x['synthetic_scores']} | {x['unknown_or_pending_receipts']} |")
report=f'''# 零训练能力预检的CPU编排实现

**一次CPU检查通过42项控制；194次模拟生成、91次合成评分，9.36秒。真实模型、
tokenizer、GPU、Executor和训练均0。没有运行GSM8K模型评测。**

本项把上一轮28episode/60请求设计落实成可审阅的编排代码，而不是再写一个训练
想法。只用手写UTF8字节codec、脚本化答案和合成标签验证控制流；真实数据仅用于
8个实际候选ID/公开question字段检查，不把脚本输出当成这些题的模型表现。

## 实现范围

`protocol.py`冻结两条父/人工指导文本、公共`#### <number>`输出合同、GSM8K候选
前4support/后4query的实际ID映射、独立槽位接口及分段模板。原题可重建，完整ID
表示与实际Qwen长度仍需下一项tokenizer检查。Proposer接收自然语言父文本、同一
支持问题前缀/父最终输出前缀及正确性bit；没有gold标签字段或query内容。父输出
可能自然等于正确值，这不算额外泄露gold解答。没有把数字token列表误当父文本提示。

`runner.py`先评价父支持轨迹，同时冻结四个不可变提议请求再调用后端；每请求
记录独立stream标签、完整实际输入与采样设置。各槽位只按自身输出判断合法，
原始生成序列/logprob与有效canonical槽位都保存。四次生成后少于两项合法则停止，
没有联合筛选、重采样或cache省下预算后的扩展。stream标签只证明调度身份，
不证明真实GPU随机流已正确恢复/隔离。

EOS在原始输出计费与Proposer序列score中保留，只在转入有效槽位/第二阶段时移除
最后一个EOS。非末尾EOS、其他控制ID、未知终止类型、长度/测量不一致均停止。
模拟logprob是预设常量，用于验证保存/求和含EOS；**不是实际模型归一化概率验证**。

复用冻结contract_v2持久账本，不改旧模块：调用前资源预留并fsync，完整输入也
先写盘，再允许后端调用。成功才以测量输出替换预留；失败未知用量仍按最大输出
收费。输入写盘失败则留reserved receipt且后端0调用。查询在选择结果成功fsync
之后才开放；task-ID权限和选中状态检查先于完整episode缓存查询。缓存不存判分，
命中仍增加逻辑episode并重新执行合成评分，未给选择/预热免费费用。

## 固定控制结果

{chr(10).join(table)}

完整流程恰好28逻辑episode/60模拟请求；query中选中候选比父更差也不会倒选。
交换query文本/标签仍保持支持选择和四个提议输入完全相同。平局优先父，重复
query命中4次缓存后只有52请求，但未多采样/补题。低合法性时12请求后停止；
少预算时第8次后端调用前拒绝。到期负控在第一次推理前拒绝。

backend/计量/控制ID三类故障均保留512输出预留，终态后重复API调用负控被拒绝，
没有新增后端调用。这些是固定CPU故障注入，**不是实验失败后重试，也不是新的
GPU尝试**。实际原长训练/优化器失败保持原终态。

独立审计不导入编排器或后端：重读全部journal，逐行核对sequence/hash，重新从
receipt导出资源守恒，再用原始请求和返回ID长度核对输入/含EOS输出/序列score。
全部194次调用、91次合成评分均对上，共{complete_total}个完成receipt、
{unknown_total}个预期故障保留receipt。没有为审计再次运行模拟后端或评分。

## 不等于真实能力预检通过

手写字节codec与Qwen分词不同，不能据此声称GSM8K输入都在2048内，也不套用旧
IFEval839上界。尚无真实backend、GPU准入/全局含加载watchdog、实际mask-normalized
序列概率、采样随机流/KV隔离、模型输出质量或吞吐结果。没有LoRA、训练或迁移。
持久账本仍是单写者快照，不宣称真实断电/并发经过验证。

下一可行离线动作是用现有Qwen tokenizer对本次GSM8K专用模板、全部候选ID及支持
反馈最大片段做一次有界CPU输入检查；之后再补实际生成后端及可核查的概率/资源
门槛。当前不提供可直接启动GPU的命令，不将模拟PASS改成今晚GPU许可。

**GO：离线编排合同。MODIFY：真实tokenizer/生成后端及准入仍缺。STOP：今夜GPU、
模型加载/训练与所有旧失败自动恢复。完整ACL目标仍未达成。**

所有执行目录原件留本地；[完整无损日志包](execution.tar.gz)保留
{len(files)}个文件，逐成员SHA与原件一致，见[manifest](LOG_ARCHIVE_MANIFEST.json)。
包中complete/query_swap等分数都是明确的CPU合成夹具。公开文件包括计划、源码、
PREPARED、RESULTS、cpu.log、exit_code与本次只读AUDIT，不上传模型/adapter/数据缓存。
'''
with (B/'REPORT.md').open('x') as f:f.write(report)
assert sum(p.stat().st_size for p in B.rglob('*') if p.is_file())<32*1024**2
print(json.dumps({'status':audit['status'],'calls':calls,'scores':scores,'archive_bytes':manifest['bytes'],'archived_files':len(files)}))
