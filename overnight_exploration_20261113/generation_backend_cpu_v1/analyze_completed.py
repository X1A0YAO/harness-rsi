"""Read saved traces with scalar math; no Torch/provider/decoder execution."""
import base64,gzip,hashlib,io,json,math,tarfile
from pathlib import Path
B=Path(__file__).resolve().parent
assert not (B/'AUDIT.json').exists()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
r=json.loads((B/'RESULTS.json').read_text());prepared=json.loads((B/'PREPARED.json').read_text())
assert (B/'exit_code').read_text().strip()=='0' and r['status']=='PASS_CPU_SCRIPTED_LOGITS_BACKEND_ONLY'
assert r['controls_passed']==len(set(r['controls']))==60
for x in prepared['files']:assert sha(B/x['file'])==x['sha256']==r['source_sha256'][x['file']]
for key,value in r['dependency_anchors'].items():assert sha(B.parent/key)==value
starts=ends=tokens=failures=0;trace_errors=[];traces=[]
for path in sorted((B/'execution').rglob('trace.jsonl')):
    rows=[json.loads(x) for x in path.read_text().splitlines()]
    local_tokens={};begin={};complete={}
    for row in rows:
        if row['event']=='begin':
            starts+=1;begin[row['receipt']]=row
            assert row['cold_cache'] is True and row['CUDA_rng_before'] is None and row['CUDA_rng_state_base64'] is None
            assert hashlib.sha256(base64.b64decode(row['CPU_rng_state_base64'])).hexdigest()==row['CPU_rng_before']
            if row['local_rng_state_base64'] is not None:assert hashlib.sha256(base64.b64decode(row['local_rng_state_base64'])).hexdigest()==row['local_rng_before']
        elif row['event']=='token':
            tokens+=1;local_tokens.setdefault(row['receipt'],[]).append(row)
            assert row['token_id'] not in (3,4,5) and row['logprob']<=0
            if path.parent.name=='stream_replay' and begin[row['receipt']]['role']=='proposer':
                values=[0,math.log(2),-20] if row['step']<3 else [-20,-20,0]
                expected=values[row['token_id']]-math.log(sum(math.exp(x) for x in values))
                trace_errors.append(abs(row['logprob']-expected))
        elif row['event']=='end':
            ends+=1;complete[row['receipt']]=row;initial=begin[row['receipt']];items=local_tokens[row['receipt']]
            assert row['generated_tokens']==row['model_forward_calls']==len(items)
            assert row['processed_input_tokens']==initial['prompt_tokens']+len(items)-1
            assert row['CPU_rng_after']==initial['CPU_rng_before'] and row['CUDA_rng_after'] is None
            if initial['role']=='proposer':assert row['sequence_logprob']==sum(x['logprob'] for x in items)
            if row['finish_reason']=='eos':assert items[-1]['token_id']==2
        elif row['event']=='failure':failures+=1;assert row['terminal'] is True
        elif row['event']=='shared_context':
            assert row['sha256']==digest(row['context'])
            assert all('answer_prefix_stats' in x and 'question_prefix_stats' in x for x in row['context']['feedback'])
        else:raise AssertionError('Unknown trace event')
    if path.parent.name=='stream_replay':
        assert [x['token_id'] for x in local_tokens[0]]==[x['token_id'] for x in local_tokens[3]]
        assert begin[0]['local_rng_before']==begin[3]['local_rng_before']
        assert complete[0]['local_rng_after']==complete[3]['local_rng_after']
    traces.append({'path':path.relative_to(B).as_posix(),'events':len(rows),'sha256':sha(path)})
assert max(trace_errors)<5e-7
attempts=sum(x['scripted_forward_attempts'] for x in r['cases']);assert attempts==r['scripted_callable_forward_attempts']==20
assert sum(len(x['call_records']) for x in r['cases'])==20
for case in r['cases']:
    for step in case['call_records']:
        assert step['cache_after']==step['cache_before']+step['input_len']
        assert step['positions']==list(range(step['cache_before'],step['cache_after']))
        assert step['attention_len']==step['cache_after']
        assert step['cold']==(step['cache_before']==0)
ledger=B/'execution/nonfinite_in_Engine/engine/ledger.jsonl';previous='0'*64
for i,line in enumerate(ledger.read_text().splitlines()):
    row=json.loads(line);value=row.pop('hash')
    assert row['sequence']==i and row['previous']==previous and digest(row)==value
    previous=value;last=row['state']
assert last['receipts']['0']['status']=='failed_unknown_usage' and last['charged']['output_tokens']==512
files=[{'path':p.relative_to(B).as_posix(),'bytes':p.stat().st_size,'sha256':sha(p)} for p in sorted((B/'execution').rglob('*')) if p.is_file()]
archive=B/'execution.tar.gz'
with archive.open('xb') as out,gzip.GzipFile(fileobj=out,mode='wb',filename='',mtime=0,compresslevel=9) as z:
    with tarfile.open(fileobj=z,mode='w',format=tarfile.USTAR_FORMAT) as tar:
        for x in files:
            info=tarfile.TarInfo(x['path']);data=(B/x['path']).read_bytes();info.size=len(data);info.mtime=0;info.mode=0o644
            tar.addfile(info,io.BytesIO(data))
with tarfile.open(archive,'r:gz') as tar:
    members=tar.getmembers();assert len(members)==len(files)
    for member,x in zip(members,files):assert member.name==x['path'] and hashlib.sha256(tar.extractfile(member).read()).hexdigest()==x['sha256']
manifest={'archive':archive.name,'bytes':archive.stat().st_size,'sha256':sha(archive),'all_member_hashes_match':True,'files':files}
with (B/'LOG_ARCHIVE_MANIFEST.json').open('x') as f:json.dump(manifest,f,indent=2)
audit={'status':'PASS_SAVED_CPU_BACKEND_TRACE_AUDIT','trace_files':traces,'begun_requests':starts,
 'completed_requests':ends,'recorded_token_events':tokens,'failure_events':failures,'scripted_forward_attempts':20,
 'scalar_trace_logprob_max_error':max(trace_errors),'failed_Engine_reservation':512,
 'Torch_tokenizer_backend_reloads':0,'source_sha256':sha(Path(__file__)),
 'input_sha256':{n:sha(B/n) for n in ('RESULTS.json','PREPARED.json','SOURCE_CONTRACT.json','cpu.log','exit_code')},
 'archive_sha256':manifest['sha256']}
with (B/'AUDIT.json').open('x') as f:json.dump(audit,f,indent=2)
table=['| CPU夹具 | 接受请求 | 脚本callable调用 | 终态拒绝后续请求 |','| --- | ---: | ---: | --- |']
for case in r['cases']:table.append(f"| {case['case']} | {case['accepted_requests']} | {case['scripted_forward_attempts']} | {'是' if case['terminal'] else '无需停止'} |")
report=f'''# 生成后端核心：CPU概率、KV与日志验证

**一次CPU验证通过60项控制；20次参数为空的脚本callable调用。没有语言模型/
tokenizer加载、CUDA初始化、实际模型forward、backward或训练。**

本项把实际生成所需的手动采样循环和Qwen兼容forward桥接写成代码，不使用
HF generate的隐含默认参数。仍不提供加载模型/启动GPU的入口；没有调用付费API。
执行{r['elapsed_seconds']:.2f}秒，峰值RSS约{r['peak_RSS_KiB']/1024:.2f}MiB，低于预注册
1536MiB；8GiB仅为动态库映射的虚拟地址空间上限。worker/launcher均exit0，无重试。

## 已具体化的实现

- `TorchProvider`只接受外部已加载、eval且全部参数冻结、无adapter的callable。
  本地Qwen3源码确认支持cache_position/position_ids及logits_to_keep=1，避免prefill
  对全部输入位置投影整词表；源码SHA与4.57.1版本已固定，没有执行Qwen。
- 每请求past=None开始，首步完整prompt、后续单token，显式all-one attention mask
  与连续位置；只取最后一步logits。请求结束/失败均释放本后端持有的past引用。
  不在角色间复用KV，不调用全局empty_cache。CPU弱引用检查不能证明真实CUDA
  allocator或模型内部没有保留内存。
- logits先转float32，屏蔽固定ID后用同一logsumexp分布打分/采样。Proposer为
  temperature1/top_p1/top_k0及独立Generator，Executor masked greedy；原始EOS
  包含在计费和动作序列score中。没有长度平均logprob或遗漏终止选择。
- 通过stream身份派生固定seed；请求内fork Torch全局RNG，记录CPU/可用CUDA及局部
  RNG状态/哈希，结束校验全局状态恢复。CPU测试实际只走CPU分支，不证明CUDA
  RNG或Qwen数值可重现。设备必须明确，CUDA分支不在本轮启用。
- 输入/策略/任务ID/上限与预期不符时在callable前拒绝；非有限允许logits、写盘
  或缓存长度错误毒化后端，拒绝继续。deadline只在步骤间检查，不能中断挂死
  kernel；全流程含加载的外部watchdog仍缺，不能把它当硬时限完整实现。

## 数学与固定控制

以六维CPU logits检查三个允许项权重1/2/3，另三项虽占主导也被屏蔽。float32
logprob与标量float64参考的最大观察差{r['max_scalar_reference_logprob_error']:.3g}，
低于预注册5e-7；BF16输入按其已舍入实际值比对，不假装恢复原始理想logits。
这是小词表固定数值检查，不是151936维Qwen分布或所有kernel的误差上界。

{chr(10).join(table)}

EOS首步只用一次callable；长度停止没有多算一步。采样流A在插入另一流/greedy
请求后重放，生成ID与logprob相同，局部RNG起止哈希一致。脚本callable故意消耗
全局torch.rand，fork仍恢复CPU状态。请求均从冷KV开始，位置/mask/cached长度吻合。
无参数fixture不属于预训练模型，20次调用不能写成20次真实模型诊断。

固定策略/权限负控、过期deadline均在forward前拒绝。NaN后的Engine集成负控
保留512输出token预留，status=failed_unknown_usage；终态API拒绝不再执行callable。
请求/逐token日志失败也停止，不凭已知部分用量退款。这些都是一次CPU测试内的
预注册故障注入，不是重跑旧失败或增加实际模型尝试。

## 完整日志与仍缺的真实验证

新增`LoggedFeedbackRenderer`在新子提议前将完整shared上下文及截断stats持久化，
不再只保留hash；写入失败不返回可供采样的context。它另存包装器，不改反馈v2。
后端保存请求开始、逐token、结束/失败、局部与全局RNG状态及计数；日志fsync
本身有开销，未来端到端成本应包含它，不用CPU耗时预测GPU吞吐。

只读审计没有导入Torch：核对所存RNG状态hash、采样流重放、选中token标量概率、
KV长度/位置以及失败账本，未再次调用任何后端。{len(files)}个完整日志成员以
无损gzip/tar保留，逐成员SHA通过。磁盘完全不可写或断电仍可能留下部分日志，
外层持久预留用于保守记账，不声称真实断电恢复/并发已经验证。

**GO：CPU生成核心与日志合同。MODIFY：还缺真实Qwen/QLoRA的logprob、KV、GPU RNG/
显存/吞吐验证，以及宿主准入、一次加载、owned进程watchdog和明确GPU预算。**
**STOP：今夜模型/GPU/训练，所有原失败自动恢复。**

当前没有真实GSM8K/IFEval模型分数、RL/多seed结果或迁移；完整ACL目标仍未达成。
下一步仅准备这些准入/加载/监督代码与可审核预算，不自动启用真实后端或扩大规模。

[计划](PLAN.md)、[后端](decoder.py)、[共享日志包装器](logging_feedback.py)、
[来源接口SHA](SOURCE_CONTRACT.json)、[CPU结果](RESULTS.json)、[独立审计](AUDIT.json)、
[完整日志包](execution.tar.gz)、[成员hash](LOG_ARCHIVE_MANIFEST.json)、[原始stdout](cpu.log)。
'''
with (B/'REPORT.md').open('x') as f:f.write(report)
assert sum(p.stat().st_size for p in B.rglob('*') if p.is_file())<16*1024**2
print(json.dumps({'status':audit['status'],'scripted_forward_attempts':20,'archive_bytes':manifest['bytes'],'completed_requests':ends}))
