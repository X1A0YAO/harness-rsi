"""Audit saved accounting traces; never reruns mock or real execution."""
import collections,gzip,hashlib,json
from pathlib import Path
B=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(name,x):
    with (B/name).open('x',encoding='utf-8') as f:json.dump(x,f,indent=2)
r=json.loads((B/'RESULTS.json').read_text());assert r['status']=='PASS_CPU_STAGE_CACHE_CONTRACT'
assert (B/'exit_code').read_text().strip()=='0'
for n,h in r['source_sha256'].items():assert sha(B/n)==h
for n,h in r['data_sha256'].items():assert sha(B/n)==h
calls=collections.Counter();stages=collections.Counter();call_lines=0
for line in (B/'mock_calls.jsonl').open():
    x=json.loads(line);calls[x['trial']]+=1;stages[x['trial'],x['stage']]+=1;call_lines+=1
rows=[json.loads(x) for x in (B/'trials.jsonl').read_text().splitlines()]
assert len(rows)==r['trials']==1152 and call_lines==r['mock_backend_calls']==16002
refs={}
for x in rows:
    assert x['actual_mock_calls']==calls[x['trial']]
    assert x['draft_calls']==stages[x['trial'],'draft'] and x['review_calls']==stages[x['trial'],'review']
    warm=(1 if x['nonce_design']=='shared' else 4) if x['prewarm_charged'] else 0
    assert x['logical_episodes']==4*{'O':1,'F':3,'S':2}[x['method']]+warm
    assert x['charged_prewarm_episodes']==warm and x['charged_prewarm_mock_calls']==2*warm
    sig=(x['scenario'],x['nonce_design'],x['prewarm_charged'],x['method'],tuple(x['selected_components'] or []))
    if x['cache_policy']=='none':refs[sig]=x['outcome_hash']
    else:assert x['outcome_hash']==refs[sig]
assert sum(x['logical_episodes'] for x in rows)==r['logical_episodes']==10656
archives=[]
for name in ('mock_calls.jsonl','trials.jsonl'):
    p=B/(name+'.gz')
    with p.open('xb') as raw:
        with gzip.GzipFile(fileobj=raw,mode='wb',filename='',mtime=0,compresslevel=9) as dst:dst.write((B/name).read_bytes())
    assert hashlib.sha256(gzip.decompress(p.read_bytes())).hexdigest()==sha(B/name)
    archives.append({'archive':p.name,'bytes':p.stat().st_size,'sha256':sha(p),
                     'uncompressed':name,'uncompressed_sha256':sha(B/name)})
A=r['aggregates']
def get(nonce,policy,method,scenario='distinct',warm=False):
    return next(x for x in A if (x['nonce_design'],x['cache_policy'],x['method'],x['scenario'],x['prewarm_charged'])==(nonce,policy,method,scenario,warm))
sensitivity=[]
for ratio in (.5,1.,2.,4.):
    for nonce in ('shared','paired_per_parent'):
        costs={m:get(nonce,'stage_semantic',m)['mean_draft_calls']+ratio*get(nonce,'stage_semantic',m)['mean_review_calls'] for m in ('O','F','S')}
        sensitivity.append({'review_to_draft_unit_cost':ratio,'nonce_design':nonce,'hypothetical_costs':costs,
           'Full_to_Outcome_variance_ratio_threshold':costs['O']/costs['F'],
           'Sparse_to_Outcome_variance_ratio_threshold':costs['O']/costs['S'],
           'Full_to_Sparse_variance_ratio_threshold':costs['S']/costs['F']})
write('COST_SENSITIVITY.json',{'status':'ANALYTIC_SCENARIOS_NOT_MEASURED_LATENCY','rows':sensitivity,
 'assumptions':'Fixed policy, unbiased raw independent-group estimators; criterion v*C only. Not clipped/AdamW learning, reward validity or transfer.'})
audit={'status':'PASS_SAVED_TRACE_ACCOUNTING','trials_checked':len(rows),'mock_call_lines_checked':call_lines,
 'logical_episodes_checked':10656,'all_cache_outputs_equal_no_cache':True,'prewarm_fully_charged':True,
 'archives':archives,'source_sha256':sha(Path(__file__)),
 'input_sha256':{'RESULTS.json':sha(B/'RESULTS.json')},'real_Executor_or_verifier_calls':0,
 'hypothetical_sensitivity_not_runtime_evidence':True}
write('AUDIT.json',audit)
L=['# 反事实成本取决于执行图与缓存：CPU合同审计', '',
'**通过：1152个固定组合、16,002次模拟后端调用，缓存前后输出逐组一致。没有模型、GPU、判分器或训练。**', '',
'本次用哈希纯函数模拟draft→review两阶段Executor，只验证键、权限、依赖图和计数。原模型、reward、训练参数及历史预算未改动。耗时约'+f"{r['elapsed_seconds']:.2f}"+'秒；没有测真实token、吞吐、延迟或学习效果。', '',
'## 旧原型的具体计费问题', '',
'contract_v1的整episode键包含使用phase，导致相同task/Harness/nonce在train与counterfactual用途下重复计算。新语义键将权限检查留在查缓存之前：真实task ID仍受冻结registry限制，query不能伪装训练。用途不进入相同生成输入的身份；task/split/content、Executor/adapter/tokenizer/解码、nonce与workflow仍保留。', '',
'阶段缓存只存原始生成串，不缓存判分。整episode键保留verifier revision；判分方案变化后不得复用旧judgment。这里没有真实模型，metadata中的adapter-disabled检查不等于已验证实际模型隔离。', '',
'## 固定设计与结果', '',
'4个四提议组（互异/no-op/重复/混合）×2种nonce设计×4种缓存×2种冷/预热条件；每格O/F各1组，S穷举16种独立均匀删除选择，共1152 trials。每trial用新cache，预热parent费用向每种方法计入。预先注册的无缓存输出是每种缓存的对应参照，全部10656个逻辑episode保持可核对。', '',
'以下主表是互异提议、冷cache、同task，计数单位为一次模拟生成；S为16选择配置的精确条件均值。', '',
'| 缓存/nonce | Outcome | Full | Sparse |', '| --- | ---: | ---: | ---: |']
for label,nonce,policy in [('无复用','shared','none'),('阶段复用，每parent配对nonce','paired_per_parent','stage_semantic'),('阶段复用，共同固定nonce','shared','stage_semantic')]:
    L.append('| '+label+' | '+' | '.join(f"{get(nonce,policy,m)['mean_mock_calls']:.4f}" for m in ('O','F','S'))+' |')
L+=['', '逻辑评价条件数依旧为O4/F12/S8；完整episode缓存对互异提议没有命中，只有按真实依赖图复用draft才省调用。不能把逻辑条件数当实际生成次数。', '',
'共同nonce下，4个事实draft各一次；Full删除draft时四条CF共享同一个parent draft，再各自review；删除review时事实draft可复用。所以O=2G，F=4G+1。Sparse每个parent只新增一个review，额外parent draft只在至少一次选中draft组件时需要，故期望C_S=3G+1−(1−rho_d)^G。G4/rho_d=.5给出12.9375。', '',
'每parent不同nonce时，parent draft不能跨parent共享，Full=5G，Sparse期望=3G+G*rho_d。改变nonce设计可能改变奖励噪声相关性，不能为了省调用共用随机数后仍沿用独立噪声方差公式。上述共享计数仅适用于输入/随机数完全匹配的纯函数或已验证确定性执行。', '',
'## 重复与预热不能藏掉', '',
'共同nonce且全no-op时，旧phase键让O/F/S分别花2/4/4次模拟调用；语义episode键则均为2。输出完全一样，区别来自计费身份。高缓存命中也可能只是提议重复/no-op，没有有用改进，不能单独当成学习效率。', '',
'共同nonce的互异组，先预热完整parent并计费后，阶段缓存O/F/S总调用为'+ '/'.join(f"{get('shared','stage_semantic',m,warm=True)['mean_mock_calls']:.4f}" for m in ('O','F','S'))+'。预热parent花的2次没有删掉；只报告“预热后增量”会掩盖这笔成本。全部重复/混合/两nonce/冷暖结果保留在RESULTS.json，未挑选有利案例。', '',
'## 与“额外归因值不值成本”的联系', '',
'令draft和review单次成本为c_d、c_r。共同nonce、互异组下，C_O=G(c_d+c_r)，C_F=(G+1)c_d+3G*c_r，E[C_S]=(G+1−(1−rho_d)^G)c_d+2G*c_r。真实review常有不同上下文长度，不能用调用节省百分比直接宣称墙钟节省。c_r/c_d的0.5/1/2/4仅是已存计数的透明解析情景，见COST_SENSITIVITY.json。', '',
'在固定策略、无偏原始估计器、独立分组平均及可加成本等条件下，理想预算误差系数为v*C；Full比Outcome更划算要求v_F/v_O<C_O/C_F。两阶段单位成本相同且共同nonce时门槛是8/17≈0.4706，而非无复用假定的1/3；每parent配对nonce时是8/20=0.4。**当前没有测这项真实任务的v，不能据门槛宣布Full获胜。**', '',
'若随机数跨组共享、策略在更新、估计有偏，或经过norm clip/AdamW，不能未经验证直接套用v*C预测训练收益。上一轮checker边界也说明proxy reward的无偏低方差不等于任务效用更好。不同因果问题保持分开。', '',
'## 对协议的要求', '',
'- 各方法使用同一缓存政策和权限；先验定义冷缓存/预热的计费，并将逻辑查询、真实生成、命中、token、时间分别记录。',
'- 固定Executor的真正身份与完整tokenized输入必须在模型探针中核实；若draft prompt包含review槽位、KV携带错误adapter状态或采样非确定，当前复用假设不能直接搬用。',
'- 记录独特提议/no-op覆盖和真实收益，避免把重复产生的廉价调用误当方法信息优势。',
'- 不用本次模拟成本重算旧toy训练排名；旧协议没有运行这个两阶段Executor。这里不是新信用算法或性能/迁移证据。', '',
'**建议GO：离线计费合同。MODIFY：以实际边际成本冻结未来公平预算与variance情景。STOP：今夜GPU、自动重试旧训练或把模拟复用称为模型加速。**', '',
'完整原始日志保留本地，并以无损gzip公开：[mock调用](mock_calls.jsonl.gz)、[1152trial](trials.jsonl.gz)。AUDIT.json核对每trial调用/stage计数、全部输出hash、预热费用及压缩前后SHA；日志没有删减。该hash模拟不提供模型输出质量证据。']
with (B/'REPORT.md').open('x',encoding='utf-8') as f:f.write('\n'.join(L)+'\n')
assert sum(p.stat().st_size for p in B.iterdir() if p.is_file())<32*1024**2
print(json.dumps({'status':audit['status'],'trials':len(rows),'mock_calls':call_lines,'archives':archives},indent=2))
