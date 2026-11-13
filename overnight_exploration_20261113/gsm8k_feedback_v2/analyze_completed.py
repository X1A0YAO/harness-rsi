"""Saved-only recount, source audit and deterministic complete-flow archive."""
import gzip,hashlib,io,json,tarfile
from pathlib import Path
B=Path(__file__).resolve().parent
assert not (B/'AUDIT.json').exists()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()
r=json.loads((B/'RESULTS.json').read_text());prepared=json.loads((B/'PREPARED.json').read_text())
assert (B/'exit_code').read_text().strip()=='0'
for x in prepared['files']:assert sha(B/x['file'])==x['sha256']==r['source_sha256'][x['file']]
for key,value in r['old_source_anchors'].items():assert sha(B.parent/key)==value
assert r['controls_passed']==len(set(r['controls']))==53
assert len(r['bound_rows'])==32
assert all(x['payload_cap_sum']==2*64+4*(96+48)==704 and x['upper_bound']==x['fixed_tokens']+704 for x in r['bound_rows'])
assert r['actor_bound']==max(x['upper_bound'] for x in r['bound_rows'])==933
feedback=[json.loads(x) for x in (B/'feedback_progress.jsonl').read_text().splitlines()]
assert len(feedback)==r['feedback_checks']==16
assert len({x['fixture'] for x in feedback})==r['feedback_fixtures']==8
assert max(x['actor_input_tokens'] for x in feedback)==r['new_max_fixed_feedback_tokens']==627
for x in feedback:
    assert x['actor_input_tokens']<=933
    for stats in x['answer_prefix_stats']:
        assert stats['kept_tokens']+stats['UTF8_tail_trim_tokens']==stats['requested_tokens']<=48
        if x['fixture']=='raw_UTF8_cut':assert stats['UTF8_tail_trim_tokens']==3 and stats['kept_tokens']==45
        if x['fixture']=='raw_UTF8_complete':assert stats['UTF8_tail_trim_tokens']==0 and stats['kept_tokens']==48
previous='0'*64;last=None
for sequence,line in enumerate((B/'execution/ledger.jsonl').read_text().splitlines()):
    row=json.loads(line);stored=row.pop('hash')
    assert row['sequence']==sequence and row['previous']==previous and digest(row)==stored
    previous=stored;last=row['state']
assert previous==r['journal_last_hash'] and sequence+1==r['journal_records']==209
assert len(last['receipts'])==60 and len(last['episodes'])==28
charge={'episodes':28,'calls':60,'input_tokens':0,'output_tokens':0}
requests={str(x['receipt']):x for x in map(json.loads,(B/'execution/requests.jsonl').read_text().splitlines())}
events=[json.loads(x) for x in (B/'execution/events.jsonl').read_text().splitlines()]
generated={str(x['receipt']):x['result'] for x in events if x['event']=='generation_result'}
assert len(requests)==len(generated)==60
for identifier,receipt in last['receipts'].items():
    assert receipt['status']=='complete'
    charge['input_tokens']+=receipt['measured_input'];charge['output_tokens']+=receipt['measured_output']
    request=requests[identifier];result=generated[identifier]
    assert len(request['input_ids'])==receipt['input_tokens']==receipt['measured_input']
    assert len(result['generated_ids'])==receipt['measured_output']
    assert result['generated_ids'][-1]==151645 and result['kept_ids']==result['generated_ids'][:-1]
    if request['role']=='proposer':
        assert len(request['input_ids'])<=933 and len(result['raw_logprobs'])==len(result['generated_ids'])
        assert sum(result['raw_logprobs'])==result['sequence_logprob']
assert charge==last['charged']==r['resources']['charged_upper_bound_resources']
evaluations=[(i,x['value']) for i,x in enumerate(events) if x['event']=='evaluation']
assert len(evaluations)==r['counts']['synthetic_score_calls']==28
seal=next(i for i,x in enumerate(events) if x['event']=='selection_sealed')
assert all(i>seal for i,x in evaluations if x['phase']=='query')
summary=json.loads((B/'execution/summary.json').read_text());assert summary['selected']['name']=='candidate0'
files=[{'path':p.relative_to(B).as_posix(),'bytes':p.stat().st_size,'sha256':sha(p)} for p in sorted((B/'execution').rglob('*')) if p.is_file()]
archive=B/'execution.tar.gz'
with archive.open('xb') as out,gzip.GzipFile(fileobj=out,mode='wb',filename='',mtime=0,compresslevel=9) as z:
    with tarfile.open(fileobj=z,mode='w',format=tarfile.USTAR_FORMAT) as tar:
        for x in files:
            data=(B/x['path']).read_bytes();info=tarfile.TarInfo(x['path']);info.size=len(data);info.mtime=0;info.mode=0o644
            tar.addfile(info,io.BytesIO(data))
with tarfile.open(archive,'r:gz') as tar:
    members=tar.getmembers();assert len(members)==len(files)
    for member,x in zip(members,files):assert member.name==x['path'] and hashlib.sha256(tar.extractfile(member).read()).hexdigest()==x['sha256']
manifest={'archive':archive.name,'bytes':archive.stat().st_size,'sha256':sha(archive),'all_member_hashes_match':True,'files':files}
with (B/'LOG_ARCHIVE_MANIFEST.json').open('x') as f:json.dump(manifest,f,indent=2)
table=[]
for label in dict.fromkeys(x['fixture'] for x in feedback):
    group=[x for x in feedback if x['fixture']==label]
    table.append({'fixture':label,'old_v1_tokens':group[0]['prior_v1_actor_tokens'],
     'v2_max_tokens':max(x['actor_input_tokens'] for x in group),'UTF8_trim_each_support':group[0]['answer_prefix_stats'][0]['UTF8_tail_trim_tokens']})
audit={'status':'PASS_SAVED_V2_BOUND_AND_FLOW_AUDIT','feedback_table':table,'actor_bound':933,
 'layout_fixed_token_max':max(x['fixed_tokens'] for x in r['bound_rows']),'payload_cap_sum':704,
 'raw_mock_calls':60,'synthetic_scores':28,'logical_episodes':28,'charged_resources':charge,
 'old_source_hashes_unchanged':True,'new_tokenizer_backend_scoring_calls':0,
 'source_sha256':sha(Path(__file__)),'input_sha256':{n:sha(B/n) for n in ('RESULTS.json','PREPARED.json','feedback_progress.jsonl','cpu.log','exit_code')},
 'archive_sha256':manifest['sha256']}
with (B/'AUDIT.json').open('x') as f:json.dump(audit,f,indent=2)
lines=['| 反馈夹具 | v1完整输入token | v2最大输入token | 每条支持反馈UTF8尾部移除ID |', '| --- | ---: | ---: | ---: |']
for x in table:lines.append('| '+x['fixture']+' | '+str(x['old_v1_tokens'] if x['old_v1_tokens'] is not None else '未运行')+' | '+str(x['v2_max_tokens'])+' | '+str(x['UTF8_trim_each_support'])+' |')
report=f'''# 父反馈v2：可加token预算与UTF8边界修正

**一次CPU修正验证通过53项控制。Proposer保守输入上界933<2048；旧换行/tab案例
从3503降至627token。没有模型权重、实际生成、GPU或训练。**

这项单独计数的离线修正针对已保存的v1序列化边界；v1代码、超长记录及未覆盖
Unicode控制完整保留，没有重跑v1、放宽上限、改变旧reward或恢复长训练。
一次tokenizer加载及固定检查共{r['elapsed_seconds']:.2f}秒，峰值RSS约
{r['peak_RSS_KiB']/1024:.2f}MiB；worker/launcher exit0，无重试。

## 修正与边界证明

父指导、问题和父回答作为原始token ID片段插入实际chat模板，JSON只作不可变
元数据/hash存储，不再把反馈转义串重新分词。父槽位各<=64、四个问题各<=96、
四条父回答各<=48，总payload上限704。当前四个固定support ID、两个目标槽位、
四项正确性bit全部16组合形成32种固定布局，实际最大固定开销229。

因此每个接受的上下文都有`输入长度=固定片段长度+payload长度之和<=229+704=933`。
与只测试几个ASCII例子不同，这个长度界来自片段拼接与独立长度检查，不依赖父
输出的字符压缩/JSON转义比。它只适用于本次冻结模板、tokenizer和支持ID布局，
换模板/支持组/codec后仍须重新计数，不能外推为所有真实Harness的界。

共享父/support上下文在新子组件采样之前已固定，独立槽位请求/stream身份保留。
确定性父反馈截断不读取任一新槽位，所以不需要按联合长度拒绝并重采样子组件。
这说明设计的条件数据依赖；并未验证实际GPU RNG独立性或模型序列score。

v2也把Proposer系统提示明确为“改进可复用指导”，而非沿用Executor的“解题”角色。
Executor方法、父/人工指导、候选任务ID、mask身份与28episode/60请求预算未变。
这不是只去JSON的单因素学习消融，输入计数变化不能全部归给一个提示修改。

## 所有固定反馈结果，不只展示节省

{chr(10).join(lines)}

![固定反馈输入比较](feedback_comparison.png)

v2并非对所有案例更省token：ASCII/引号等可比v1更长，因为保留了片段ID而非重新
压缩，系统/表示也改变。这里解决明确预算，不证明更快、更高质量或学习更好。
六个v1有效夹具直接读取原始IDs与已存计数，没有为比较再次执行旧诊断。

## UTF8控制补齐

不另选一个更容易通过的字符：仍使用🙂，将它的UTF8四字节映射到实际ByteLevel
单字节词表ID`{r['raw_UTF8_byte_IDs']}`，并验证完整解码相同。它们是合法但非默认
合并的token序列；不是Qwen输出频率估计，也没有推断基座会自然生成它们。

45个ASCII ID+四字节IDs的合法完整串，在48-token前缀处截断三字节。v2按原ID
边界从尾部移除3个不完整ID，保留45；44ASCII+四字节恰好48则全部保留。非法
完整UTF8与含EOS的父反馈按预注册负控拒绝，不对错误输入继续采样。
原始完整串到prefix的正常上限截断与额外UTF8尾部移除分账，metadata保存两者。
这些控制证明所测边界及实现规则，不证明保留的信息对模型质量没有影响。

## 一次完整模拟编排

同一真实tokenizer、手写非基准问题、脚本化父tab反馈/候选/答案，完成28逻辑
episode、60模拟生成、28合成评分。旧持久账本和原始EOS/score接口直接复用；
四提议请求仍共享固定上下文、stream标签不同、没有额外采样。即使选中候选在
合成query中更差，也不重选。**这些分数不是GSM8K模型成绩或真实Harness结果。**

原始参数/权重没有加载，实际模型forward/backward/训练更新/付费API均0。
模拟logprob是预设常数，只检查记录/包含EOS的求和，不能当mask-normalized真实
概率正确性证据。输入ID表示也不保证与canonical全文分词的模型行为等价。

独立审计不导入tokenizer/后端：复核32布局算式、全部反馈行和UTF8计数，重导出
209条journal的hash链及60receipt费用，核对含EOS原始输出与28评分，并验证选择
持久化先于query。完整四文件工作流日志无损归档，逐成员SHA与原件一致。

## 下一步与尚缺证据

**GO：离线反馈输入合同。MODIFY：真实后端/mask概率、RNG/KV、host准入及全局
watchdog仍需实现/验证。STOP：今夜模型/GPU、训练与所有旧失败自动恢复。**

未来真实运行还应直接持久化完整shared/截断metadata，而不仅记录旧Engine中的
上下文hash；当前原始父输出和源代码可重建，但不应把可重建当作完整运行期
可观测性。当前没有真实模型吞吐、任务收益、训练必要性或Proposer迁移证据。
大规模主实验仍需用户审核，不用这项修正重置GPU预算或缩小ACL长期目标。

[计划](PLAN.md)、[v2实现](feedback.py)、[原始结果](RESULTS.json)、
[逐反馈](feedback_progress.jsonl)、[审计](AUDIT.json)、
[完整模拟日志](execution.tar.gz)、[成员hash](LOG_ARCHIVE_MANIFEST.json)。
'''
with (B/'REPORT.md').open('x') as f:f.write(report)
assert sum(p.stat().st_size for p in B.rglob('*') if p.is_file())<16*1024**2
print(json.dumps({'status':audit['status'],'actor_bound':933,'mock_calls':60,'archive_bytes':manifest['bytes']}))
