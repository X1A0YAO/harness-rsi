"""Post-run recount, no new inference, tokenizer, reward scoring or updates."""
import json,math,time,hashlib
from collections import Counter
from utility_common import B,ROOT,CAPS,H0,H1,read,sha,dump,digest,verify
def cell(pipes):
    return {'pipelines':len(pipes),'strict':sum(p['review']['answer_interface']['accepted'] for p in pipes),'correct':sum(p['review']['metric']['numeric_correct'] for p in pipes)}
def main():
    verify();exit_info=read(B/'REAL_EXIT.json');controller=read(B/'real_supervision/controller_summary.json');worker=read(B/'real_execution/worker_summary.json')
    if exit_info['status']!='COMPLETE' or controller['status']!='COMPLETE':raise RuntimeError('Incomplete run; report missing data instead')
    flow=read(B/'real_execution/flow/summary.json');rows=flow['responses'];queries=flow['requests'];pipelines=flow['pipelines'];data=read(B/'DATA.json');selection=flow['selection'];candidates=flow['candidates']
    n=len(rows);valid=[c for c in candidates if c['valid']];expected=2*(48+8*len(valid)+(16 if valid else 0))+8
    if len(queries)!=n or worker['high_level_requests']!=n or n!=expected or n>200:raise RuntimeError('Request conservation')
    if sum(len(q['input_ids']) for q in queries)!=worker['input_tokens'] or sum(len(r['result']['generated_ids']) for r in rows)!=worker['output_tokens']:raise RuntimeError('Token sums')
    if worker['root_forward_attempts']!=worker['output_tokens'] or worker['input_tokens']+worker['output_tokens']-n!=worker['root_fed_tokens']:raise RuntimeError('Root conservation')
    if worker['model_loads']!=1 or any(worker[k] for k in ('updates','backwards','paid_API_calls')):raise RuntimeError('No-training scope')
    if max(len(q['input_ids']) for q in queries)>2048 or worker['output_tokens']>55808 or worker['root_fed_tokens']>465408 or exit_info['global_elapsed_seconds']>5400:raise RuntimeError('Budget')
    support=[x['id'] for x in data['support']];query_ids=[x['id'] for x in data['query']];q_by_receipt={q['receipt']:q for q in queries}
    from utility_prompts import executor_ids
    frozen=read(B/'PREPARED_TEMPLATES.json')
    for p in pipelines:
        for stage in ('draft','review'):
            row=p[stage];q=q_by_receipt[row['receipt']]
            expected_ids=executor_ids(frozen,p['task_id'],p['operations'],stage,() if stage=='draft' else p['draft']['result']['kept_ids'])
            if expected_ids!=q['input_ids']:raise RuntimeError('Exact dynamic prompt identity')
        if p['phase']=='query' and p['draft']['receipt']<selection['next_receipt']:raise RuntimeError('Query before seal')
    actors=[q for q in queries if q['role']=='proposer']
    if len(actors)!=8 or len({q['stream_id'] for q in actors})!=8 or any(q['task_ids']!=support or q['phase']!='initial' for q in actors):raise RuntimeError('Actor isolation')
    for slot in ('draft_instruction','review_instruction'):
        if len({digest(q['input_ids']) for q in actors if q['metadata']['slot']==slot})!=1:raise RuntimeError('Candidate information drift')
    trace_counts=Counter();begin={};end={};root_fed=0;token_counts=Counter()
    for line in (B/'real_execution/backend_trace.jsonl').open():
        e=json.loads(line);event=e['event'];trace_counts[event]+=1
        if event=='begin':begin[e['receipt']]=e
        elif event=='end':end[e['receipt']]=e
        elif event=='token':
            if not math.isfinite(e['logprob']) or e['logprob']>0:raise RuntimeError('Nonfinite logprob')
            token_counts[e['receipt']]+=1
        elif event=='root_forward_attempt':root_fed+=e['input_tokens']
    if trace_counts['root_forward_attempt']!=trace_counts['token'] or trace_counts['token']!=worker['output_tokens'] or root_fed!=worker['root_fed_tokens']:raise RuntimeError('Trace conservation')
    if len(begin)!=n or len(end)!=n or trace_counts['failure']:raise RuntimeError('Trace complete')
    for r in rows:
        i=r['receipt']
        if token_counts[i]!=len(r['result']['generated_ids']) or not begin[i]['cold_cache'] or begin[i]['CPU_rng_before']!=end[i]['CPU_rng_after'] or begin[i]['CUDA_rng_before']!=end[i]['CUDA_rng_after']:raise RuntimeError('RNG/cache/token identity')
    support_cells={c:cell([p for p in pipelines if p['phase']=='initial' and p['config']==c]) for c in ['H0','H1']+[c['id'] for c in valid]}
    query_cells={c:cell([p for p in pipelines if p['phase']=='query' and p['config']==c]) for c in ('H0','H1','H2') if c!='H2' or valid}
    observed_scores={c['id']:support_cells[c['id']]['correct'] for c in valid}
    selected=min(valid,key=lambda c:(-observed_scores[c['id']],c['index']))['id'] if valid else None
    if selection['selected']!=selected or selection['support_correct_counts']!=observed_scores:raise RuntimeError('Support-only selection')
    pairs={};query_table=[]
    for c in query_cells:
        if c=='H0':continue
        rescue=regress=0
        for key in query_ids:
            a=next(p for p in pipelines if p['phase']=='query' and p['config']=='H0' and p['task_id']==key)
            b=next(p for p in pipelines if p['phase']=='query' and p['config']==c and p['task_id']==key)
            rescue+=not a['review']['metric']['numeric_correct'] and b['review']['metric']['numeric_correct']
            regress+=a['review']['metric']['numeric_correct'] and not b['review']['metric']['numeric_correct']
        pairs[c]={'rescues':rescue,'regressions':regress,'net':rescue-regress}
    for key in query_ids:
        row={'task_id':key,'gold':read(B/'GOLD.json')[key]}
        for c in query_cells:
            p=next(p for p in pipelines if p['phase']=='query' and p['config']==c and p['task_id']==key);r=p['review']
            row[c]={'strict':r['answer_interface']['accepted'],'correct':r['metric']['numeric_correct'],'raw':r['result']['text'],'prediction':r['metric']['prediction'],'draft_receipt':p['draft']['receipt'],'review_receipt':r['receipt']}
        query_table.append(row)
    cost={}
    for q,r in zip(queries,rows):
        label='Proposer_search' if q['role']=='proposer' else ('support/' if q['phase']=='initial' else 'query/')+q['metadata']['config']
        v=cost.setdefault(label,{'requests':0,'input_tokens':0,'output_tokens':0,'request_wall_seconds':0.0,'draft_requests':0,'review_requests':0})
        v['requests']+=1;v['input_tokens']+=len(q['input_ids']);v['output_tokens']+=len(r['result']['generated_ids']);v['request_wall_seconds']+=r['finished_unix']-r['started_unix']
        if q['role']=='executor':v[q['metadata']['stage']+'_requests']+=1
    samples=[read(B/'real_supervision/admission.json'),read(B/'real_supervision/final_memory.json')]
    samples.extend(json.loads(s)['snapshot'] for s in (B/'real_supervision/telemetry.jsonl').read_text().splitlines())
    screen=all(v['strict']>=14 and v['pipelines']==16 for v in query_cells.values()) and any(c['nonBASE'] for c in candidates)
    signal='H2' in pairs and pairs['H2']['net']>=2 and pairs['H2']['regressions']<=1
    result={'status':'PASS_SAVED_UTILITY_AUDIT','support':support_cells,'query':query_cells,'paired_query':pairs,'query_per_task':query_table,'candidates':candidates,
      'selection':selection,'costs':cost,'interface_screen_pass':screen,'exploratory_H2_signal':signal,'worker':worker,'exit':exit_info,'controller':controller,
      'min_observed_headroom_GiB':min(s['headroom_gib'] for s in samples),'host_samples':len(samples),'trace_event_counts':dict(trace_counts),
      'exact_dynamic_prompt_IDs_verified':True,'post_run_model_tokenizer_task_scoring':0,'query_now_development_evidence_not_final_test':True,'recommendation':'MODIFY; formal training STOP'}
    dump(B/'ANALYSIS.json',result)
    lines=['# A线：独立新题上的冻结模型效用验证','',f"执行COMPLETE；{len(pipelines)}条完整pipeline、{n}请求（8 Proposer，{worker['Executor_requests']} Executor）、{worker['output_tokens']}新token、{exit_info['global_elapsed_seconds']:.3f}秒。1基座加载、0反向/更新/付费API/模型重试。",'',
      '## 冻结设计与数据','',
      '同一Qwen3-1.7B、seed42、NF4/BF16/SDPA/eval，无adapter；Executor greedy冷KV，Proposer原采样政策及8个独立流。全部pipeline重新生成draft+review，包括重复及BASE候选，没有免费复用draft或cache。',
      '8support与16query全部来自固定版本GSM8K train；排除历史登记177个题ID、对应归一化重复和官方test同归一化问题。问题长度过滤与hash排序先于分数。完整选择与扫描证据见DATA_SOURCE.json/EXCLUSION_AUDIT.json。只称项目记录范围内新题，不声称预训练未见、语义完全去重或任务族OOD。',
      'H0=BASE/BASE；H1=QUANTITIES/UNITS，预先冻结。H2仅以H0support反馈提出4个双槽操作ID候选并在support择优；平局固定最小编号。query在selection.json落盘后才调用/评分，全部query条件披露；不按query重选。这16道query今后只作开发证据。', '',
      '## 候选及support选择','', '|候选|完整合法|非全BASE|draft/review|support正确/8|', '|---|---:|---:|---|---:|']
    for c in candidates:lines.append(f"|{c['id']}|{c['valid']}|{c['nonBASE']}|{str(c['operations'])}|{support_cells[c['id']]['correct'] if c['valid'] else '不可执行'}|")
    lines += ['',f"所选H2：{selected}。非法候选不执行、不回退；重复/BASE不补采样；即使不优于H0也评价合法所选配置。",'',
      '## 格式与任务效用分开','', '|配置|support严格/8|support正确/8|query严格/16|query正确/16|救回/回归/净增益|', '|---|---:|---:|---:|---:|---|']
    for c in query_cells:
        s=support_cells[selected if c=='H2' else c];q=query_cells[c];pair=pairs.get(c)
        lines.append(f"|{c}|{s['strict']}/8|{s['correct']}/8|{q['strict']}/16|{q['correct']}/16|{pair if pair else '参考'}|")
    lines += ['',f"前瞻接口筛查（可执行配置query各≥14/16 strict且至少1完整合法非BASE候选）：{screen}。H2净救回≥2且回归≤1探索信号：{signal}。两个标准均不是显著性或训练准入。",'',
      '## Query逐题结果','', '|题ID|gold|H0 strict/correct/raw|H1 strict/correct/raw|H2 strict/correct/raw|', '|---|---|---|---|---|']
    for r in query_table:
        vals=[]
        for c in ('H0','H1','H2'):
            v=r.get(c);vals.append('未执行' if v is None else str(v['strict'])+'/'+str(v['correct'])+'/'+json.dumps(v['raw'],ensure_ascii=False).replace('|','\\|'))
        lines.append('|'+r['task_id']+'|'+r['gold']+'|'+'|'.join(vals)+'|')
    lines += ['', '## 全部费用','', '|用途|请求|输入token|新token含EOS|请求时长秒|', '|---|---:|---:|---:|---:|']
    for label,v in cost.items():lines.append(f"|{label}|{v['requests']}|{v['input_tokens']}|{v['output_tokens']}|{v['request_wall_seconds']:.3f}|")
    lines += ['',f"合计输入{worker['input_tokens']}，输出/root forward {worker['output_tokens']}，fed {worker['root_fed_tokens']}；input+output−requests=fed。角色、逐token、根调用及RNG/coldKV日志核对通过。最大模型阶段5400秒包含准入/来源校验/加载/推理/收尾；请求时长和不冒充端到端或纯GPU吞吐。", 
      'H2发现费用包含H0support、全部可执行候选support及8次提议；H1support是独立人工对照成本。query各组直接部署成本见对应行，不能拿其省略搜索费用与其他组宣称等预算算法胜负。无效提议、重复候选、BASE及拒绝答案均收费。本pilot不是成本匹配的Outcome/Full/Sparse或反思搜索比较。', '',
      '## 限制、失败与结论','',
      'v1 CPU数据准备误将完整语料gold_audit当已用题，导致无可选数据；没有进入CPU集成/准入/模型。v2只把该精确来源登记分开计，仍排除实际请求、预留候选及准备过的题。v1代码/失败日志保留，v2通过181项CPU控制；CPU worker加载字段明确为模拟回调。',
      f"本次模型执行/监督/收尾均COMPLETE；观察最小commit余量{result['min_observed_headroom_GiB']:.3f}GiB，未发生资源/CUDA故障。详细stdout/遥测/输入ID/动态draft/strict packet/gold metric/概率/RNG/计费均保存。", 
      '全部输入ID可逐token复现；解析器和gold计分不改，未截前缀或BASE回退。小样本、单seed、有限9个结构化操作配置，不能宣称自由文本RSI、Proposer学习、统计显著性或迁移。只有selected-token概率，不足以算完整策略熵或期望收益。没有任何更新或新训练权重，旧数据未覆盖。',
      'A线工程/接口/探索效用信号分别报告，0增益或退化照实保留。B线CPU另见training_numerics_cpu_20261115_v1/REPORT.md；真实NF4约3.97%/6.04%反向失配未修复。A线成功不替代B线，B线CPU通过不证明任务有效。建议MODIFY，正式训练保持STOP；未运行未批准GPU数值检查或六小时矩阵。']
    (B/'REPORT.md').open('x',encoding='utf-8').write('\n'.join(lines)+'\n')
    print({'status':result['status'],'support':support_cells,'query':query_cells,'pairs':pairs,'interface_screen':screen,'exploratory_signal':signal,'output_tokens':worker['output_tokens']},flush=True)
if __name__=='__main__':main()
