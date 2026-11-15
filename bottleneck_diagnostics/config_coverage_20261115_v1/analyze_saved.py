"""Recount saved grid; verify prompts, costs and traces; no new model/scoring."""
import base64,csv,hashlib,json,math,time
from collections import Counter
from cover_common import B,ROOT,PREVIOUS,CAPS,CONFIGS,read,sha,dump,digest,verify,setup
def main():
    impl=verify();exit_info=read(B/'REAL_EXIT.json');controller=read(B/'real_supervision/controller_summary.json');worker=read(B/'real_execution/worker_summary.json')
    if exit_info['status']!='COMPLETE' or controller['status']!='COMPLETE':raise RuntimeError('Incomplete model attempt; retain failure and report partial')
    flow=read(B/'real_execution/flow/summary.json');schedule=read(B/'SCHEDULE.json');data=read(B/'DATA.json');rows=flow['responses'];queries=flow['requests'];pipes=flow['pipelines'];frozen=read(B/'PREPARED_TEMPLATES.json')
    if len(rows)!=72 or len(queries)!=72 or len(pipes)!=36 or worker['CPU_task_scores']!=36 or worker['high_level_requests']!=72:raise RuntimeError('4x9 accounting')
    if flow['schedule_sha256']!=digest(schedule) or read(B/'real_execution/flow/schedule_before_inference.json')!=schedule:raise RuntimeError('Schedule seal')
    if worker['model_loads']!=1 or worker['tokenizer_loads']!=1 or any(worker[k] for k in ('Proposer_requests','backwards','updates','paid_API_calls','cache_hits')):raise RuntimeError('Zero-update scope')
    if sum(len(q['input_ids']) for q in queries)!=worker['input_tokens'] or sum(len(r['result']['generated_ids']) for r in rows)!=worker['output_tokens']:raise RuntimeError('Token sums')
    if worker['root_forward_attempts']!=worker['output_tokens'] or worker['root_fed_tokens']!=worker['input_tokens']+worker['output_tokens']-72:raise RuntimeError('Root conservation')
    if worker['input_tokens']>147456 or worker['output_tokens']>20736 or worker['root_fed_tokens']>168192 or exit_info['global_elapsed_seconds']>2700:raise RuntimeError('Caps')
    setup();from utility_prompts import executor_ids
    from probe_common import digest as ledger_digest
    previous_hash='0'*64;ledger_ops=Counter()
    for index,line in enumerate((B/'real_execution/flow/ledger.jsonl').open()):
        record=json.loads(line);saved_hash=record.pop('hash');value=record['value'];ledger_ops[record['operation']]+=1
        if record['sequence']!=index or record['previous']!=previous_hash or ledger_digest(record)!=saved_hash:raise RuntimeError('Write-ahead ledger hash chain')
        receipt=value['receipt']
        if record['operation']=='reserve_before_backend' and value['request_sha256']!=digest(queries[receipt]):raise RuntimeError('Request ledger digest')
        if record['operation']=='complete' and (value['output_tokens']!=len(rows[receipt]['result']['generated_ids']) or value['result_sha256']!=ledger_digest(rows[receipt]['result'])):raise RuntimeError('Result ledger digest')
        previous_hash=saved_hash
    if ledger_ops!={'reserve_before_backend':72,'complete':72}:raise RuntimeError('Ledger operation count')
    token_ids={};begins={};ends={};events=Counter();root_fed=0
    for line in (B/'real_execution/backend_trace.jsonl').open():
        e=json.loads(line);events[e['event']]+=1
        if e['event']=='begin':begins[e['receipt']]=e
        elif e['event']=='end':ends[e['receipt']]=e
        elif e['event']=='root_forward_attempt':root_fed+=e['input_tokens']
        elif e['event']=='token':
            if not math.isfinite(e['logprob']) or e['logprob']>0:raise RuntimeError('Nonfinite probability')
            token_ids.setdefault(e['receipt'],[]).append(e['token_id'])
    if len(begins)!=72 or len(ends)!=72 or events['failure'] or events['root_forward_attempt']!=events['token'] or events['token']!=worker['output_tokens'] or root_fed!=worker['root_fed_tokens']:raise RuntimeError('Trace counts')
    for q,r in zip(queries,rows):
        i=q['receipt'];start=begins[i];end=ends[i]
        if q['role']!='executor' or q['stream_id'] is not None or q['phase']!='initial' or len(q['input_ids'])>2048:raise RuntimeError('Role/input scope')
        if token_ids[i]!=r['result']['generated_ids'] or start['prompt_sha256']!=digest(q['input_ids']):raise RuntimeError('Trace exact IDs')
        if not start['cold_cache'] or start['CPU_rng_before']!=end['CPU_rng_after'] or start['CUDA_rng_before']!=end['CUDA_rng_after']:raise RuntimeError('Cold/RNG restoration')
        for role in ('CPU','CUDA'):
            if hashlib.sha256(base64.b64decode(start[role+'_rng_state_base64'])).hexdigest()!=start[role+'_rng_before']:raise RuntimeError('Saved RNG bytes')
    matrix=[[[0]*3 for _ in range(3)] for _ in range(4)];strict=[[[0]*3 for _ in range(3)] for _ in range(4)];details=[];costs={c['id']:{'requests':0,'input_tokens':0,'output_tokens':0,'request_wall_seconds':0.0,'correct':0,'strict':0,'EOS':0,'length':0} for c in CONFIGS}
    for p,s in zip(pipes,schedule):
        if {k:p[k] for k in ('pipeline','task_id','task_block','configuration')}!=s:raise RuntimeError('Pipeline scheduling')
        c=p['configuration'];block=p['task_block'];r=p['review'];packet=r['answer_interface'];metric=r['metric']
        matrix[block][c['d']][c['r']]=int(metric['numeric_correct']);strict[block][c['d']][c['r']]=int(packet['accepted'])
        for stage in ('draft','review'):
            row=p[stage];q=queries[row['receipt']];ids=executor_ids(frozen,p['task_id'],c['operations'],stage,() if stage=='draft' else p['draft']['result']['kept_ids'])
            if ids!=q['input_ids']:raise RuntimeError('Full dynamic prompt identity')
            v=costs[c['id']];v['requests']+=1;v['input_tokens']+=len(ids);v['output_tokens']+=len(row['result']['generated_ids']);v['request_wall_seconds']+=row['finished_unix']-row['started_unix'];v[row['result']['finish_reason']=='eos' and 'EOS' or 'length']+=1
        costs[c['id']]['correct']+=int(metric['numeric_correct']);costs[c['id']]['strict']+=int(packet['accepted'])
        details.append({'task_id':p['task_id'],'task_block':block,'config':c['id'],'d':c['d'],'r':c['r'],'strict':packet['accepted'],'correct':metric['numeric_correct'],
          'reason':packet['reason'],'raw_review':r['result']['text'],'prediction':metric['prediction'],'draft_receipt':p['draft']['receipt'],'review_receipt':r['receipt']})
    from coverage_math import analyze
    maths=analyze(matrix);format_maths=analyze(strict)
    # Repeated upstream computations were paid for, not cached; these are controls only.
    upstream=[]
    for block in range(4):
        for d in range(3):
            group=[p for p in pipes if p['task_block']==block and p['configuration']['d']==d]
            upstream.append({'task_block':block,'d':d,'receipts':[p['draft']['receipt'] for p in group],
              'same_input_ids':len({digest(queries[p['draft']['receipt']]['input_ids']) for p in group})==1,
              'exact_generated_ids':len({digest(p['draft']['result']['generated_ids']) for p in group})==1})
    previous=read(PREVIOUS/'real_execution/flow/summary.json')['pipelines'];replicas=[]
    for row in data['support']:
        key=row['id'];old_phase='initial' if row['previous_partition']=='support' else 'query'
        for config,oldcfg in [('D0R0','H0'),('D1R2','H1'),('D0R1','C0' if old_phase=='initial' else 'H2')]:
            old=next(p for p in previous if p['task_id']==key and p['phase']==old_phase and p['config']==oldcfg)
            new=next(p for p in pipes if p['task_id']==key and p['configuration']['id']==config)
            replicas.append({'task_id':key,'config':config,'previous_config':oldcfg,
              'draft_generated_IDs_equal':new['draft']['result']['generated_ids']==old['draft']['result']['generated_ids'],
              'review_generated_IDs_equal':new['review']['result']['generated_ids']==old['review']['result']['generated_ids']})
    samples=[read(B/'real_supervision/admission.json'),read(B/'real_supervision/final_memory.json')]
    samples.extend(json.loads(s)['snapshot'] for s in (B/'real_supervision/telemetry.jsonl').read_text().splitlines())
    result={'status':'PASS_SAVED_COMPLETE_GRID_AUDIT','task_ids':[r['id'] for r in data['support']],'matrix':matrix,'strict_matrix':strict,'mathematics':maths,
      'strict_interactions':format_maths['mean_interactions'],'costs':costs,'per_task':details,'paid_duplicate_draft_controls':upstream,'previous_run_replications':replicas,
      'all_duplicate_drafts_exact':all(x['same_input_ids'] and x['exact_generated_ids'] for x in upstream),
      'all_previous_replications_exact':all(x['draft_generated_IDs_equal'] and x['review_generated_IDs_equal'] for x in replicas),
      'worker':worker,'exit':exit_info,'controller':controller,'min_observed_headroom_GiB':min(s['headroom_gib'] for s in samples),'host_samples':len(samples),
      'trace_event_counts':dict(events),'post_run_model_tokenizer_task_scoring':0,'B_GPU_check_executed':False,'formal_training_started':False,
      'write_ahead_ledger_hash_chain_verified':True,'ledger_operations':dict(ledger_ops),
      'interpretation':'Four already-seen development tasks; hindsight configuration oracle, not learned or deployable transfer result'}
    dump(B/'ANALYSIS.json',result)
    with (B/'GRID_RESULTS.csv').open('x',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(details[0]));w.writeheader();w.writerows(details)
    lines=['# 4道开发题×9配置：零更新覆盖诊断','',f"执行COMPLETE：36条全新draft+review pipeline、72 Executor、0 Proposer，1基座加载、{worker['output_tokens']}新token、{exit_info['global_elapsed_seconds']:.3f}秒，0反向/更新/付费API/模型重试。",'',
      '## 协议与数据','',
      '用户明确批准本轮72请求/一次加载/45分钟。新目录独立scope，旧数据/失败/权重不覆盖；CPU168项控制、10新Python语法通过，223来源pin，CPU模拟不是Qwen执行。',
      '从原24道已经见过的题按SHA256(UTF8题ID)升序固定4题，不依答案筛选。全部是已见开发数据，不是独立最终测试或任务族OOD；原support/query标签仅记录历史来源。',
      '同一Qwen3-1.7B/NF4双量化/BF16/SDPA/eval、冻结无adapter。Executor沿用greedy、coldKV，沿用原512token draft与64token数值fewshot review、严格整段VALUE和gold计分。没有额外采样流；确切初始CPU/CUDA RNG已保存并逐请求恢复，不把登记seed标签当额外随机实验。', '',
      '## 全网格：正确/严格（每格4题）','', '|Draft操作|Review BASE|Review RECOMPUTE|Review UNITS|', '|---|---:|---:|---:|']
    for d,name in enumerate(('BASE','QUANTITIES','EQUATION')):
        lines.append('|'+name+'|'+'|'.join(f"{costs[f'D{d}R{r}']['correct']}/4；{costs[f'D{d}R{r}']['strict']}/4" for r in range(3))+'|')
    lines += ['',f"H0均值{maths['H0_mean']:.2f}；当前H2均值{maths['H2_mean']:.2f}。事后最佳固定配置{maths['best_fixed_configuration']}={maths['best_fixed_mean']:.2f}（平局编号最小），逐题oracle={maths['per_task_oracle_mean']:.2f}。", 
      f"相对H0：最佳固定+{maths['best_fixed_gain_vs_H0']:.2f}，逐题oracle+{maths['oracle_gain_vs_H0']:.2f}。9配置正确总数范围差{maths['count_range']}，全部同分={maths['all_counts_equal']}。",'',
      'oracle和最佳配置都使用已见开发题gold，仅为事后上限，不是可部署策略收益、无偏最终选择或训练成功。4题不足以进行方法显著性/模型能力上限判断。', '',
      '## 逐题完整结果','', '|题ID|历史来源|D0R0|D0R1|D0R2|D1R0|D1R1|D1R2|D2R0|D2R1|D2R2|', '|---|---|---|---|---|---|---|---|---|---|---|']
    for row in data['support']:
        key=row['id'];group=[next(x for x in details if x['task_id']==key and x['config']==c['id']) for c in CONFIGS]
        lines.append('|'+key+'|'+row['previous_partition']+'|'+'|'.join(('✓' if x['correct'] else ('错' if x['strict'] else '格式拒绝'))+': '+json.dumps(x['raw_review'],ensure_ascii=False).replace('|','\\|') for x in group)+'|')
    lines += ['', '原题及record/source SHA见DATA.json/DATA_SOURCE.json；逐条strict拒绝原因、raw、prediction及请求receipt见GRID_RESULTS.csv/ANALYSIS.json。非法输出仍计0，不截数字或回退。', '',
      '## 条件效应与交互','',
      'r_t(d,r)为严格数值正确的二值奖励；draft效应=r_t(d,r)−r_t(0,r)，review效应=r_t(d,r)−r_t(d,0)。交互I_t(d,r)=r_t(d,r)−r_t(d,0)−r_t(0,r)+r_t(0,0)，非基线d/r各2值。逐题64项效应/交互保存在mathematics.effects；以下为4题平均。', '',
      '|组合|正确奖励交互|strict合规交互|','|---|---:|---:|']
    for c,value in maths['mean_interactions'].items():lines.append(f"|{c}|{value:.2f}|{format_maths['mean_interactions'][c]:.2f}|")
    lines += ['', '正/负交互只描述这个冻结模型、固定提示与4题的非加性，不等于组件信用梯度、估计器无偏性或方差，也不证明S-CLOO优于整体反馈。', '',
      '## 候选覆盖与H2事后差距','',
      f"原候选独特池D0R0/D0R1在本4题的事后最佳均值{maths['best_old_candidate_pool_mean']:.2f}。coverage_gap={maths['coverage_gap']:.2f}，within_pool_H2_gap={maths['within_old_pool_H2_gap']:.2f}，合计={maths['total_hindsight_H2_gap']:.2f}=best_grid−H2。", 
      '前者是原提议池未覆盖的配置上限差，后者是原池内H2相对事后最佳的差；不是重新运行原支持选择器，也不是最终测试排序损失。不能用新4题gold重选H2后冒充原算法。', '',
      '## 全部费用','', '|配置|Executor请求|输入token|新token含EOS|请求时长秒|', '|---|---:|---:|---:|---:|']
    for c in CONFIGS:
        v=costs[c['id']];lines.append(f"|{c['id']}|{v['requests']}|{v['input_tokens']}|{v['output_tokens']}|{v['request_wall_seconds']:.3f}|")
    lines += ['',f"合计输入{worker['input_tokens']}、输出/root forward {worker['output_tokens']}、fed {worker['root_fed_tokens']}；input+output−72=fed，逐token与根调用守恒。所有36个draft都重新生成，包括相同上游；没有免费复用旧draft/cache。端到端{exit_info['global_elapsed_seconds']:.3f}秒含准入/校验/加载/推理/收尾，不当纯GPU吞吐。", 
      f"重复上游12组输入/生成ID全部一致={result['all_duplicate_drafts_exact']}；与旧记录12个可比配置的两阶段生成ID全部一致={result['all_previous_replications_exact']}。若不一致保留结果并限定解释，不丢样或重试。", 
      f"新鲜内存准入≥12GiB；监督与收尾{len(samples)}个样本最低{result['min_observed_headroom_GiB']:.3f}GiB。worker/controller COMPLETE，后续postflight与归档另核验。source/model设备和版本日志保留；加载后reset的GPU峰值不等于加载瞬态峰值。", '',
      '## 结论边界','',
      'GO仅限本次覆盖诊断的工程执行；是否有配置收益依据上表与单独解读。总体MODIFY，正式训练及B线GPU仍STOP/待审。',
      '若固定或逐题上限更高，可设计另批独立任务验证/修改经验搜集；若配置同分或上限无收益，应先审查当前任务/动作空间，不证明模型能力不足。局部交互只提供进一步信用研究动机，不能预设S-CLOO、SFT、DPO或RL更好。',
      '本轮没有新训练权重、Proposer学习、独立迁移、policy熵或策略期望收益、实际优化梯度/方差结果；不把selected-token日志当完整词表分布。旧约3.97%/6.04%NF4反向失配保持，B线GPU数值检查未执行。不得利用剩余预算补题、补配置、重试或启动训练。']
    (B/'REPORT.md').open('x',encoding='utf-8').write('\n'.join(lines)+'\n')
    print({'status':result['status'],'correct_counts':maths['correct_counts'],'strict_counts':{c:v['strict'] for c,v in costs.items()},
      'best_fixed':maths['best_fixed_configuration'],'best_mean':maths['best_fixed_mean'],'oracle':maths['per_task_oracle_mean'],
      'coverage_gap':maths['coverage_gap'],'within_pool_H2_gap':maths['within_old_pool_H2_gap'],'interactions':maths['mean_interactions']},flush=True)
if __name__=='__main__':main()
