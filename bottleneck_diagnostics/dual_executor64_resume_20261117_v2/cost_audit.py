"""Read-only per-condition cost, including failed GLM attempts and missing usage."""
from collections import defaultdict
import csv,json
from fm_common import B,read,save,sha
from summarize import records
def main():
    out=B/'real_execution';dest=B/'final_summary';assert (out/'RUN_STATUS.json').exists();old=B.parent/'dual_executor64_20261117_v1/real_execution';events=records(old/'EVENTS.jsonl')+records(out/'EVENTS.jsonl');pipelines=records(out/'RESTORED_PIPELINES.jsonl')+records(out/'PIPELINES.jsonl');calls=records(old/'GLM_RESULTS.jsonl')+records(out/'GLM_RESULTS.jsonl');begins={r['pipeline']:r for r in events if r['type']=='PIPELINE_BEGIN'}
    groups=defaultdict(lambda:dict(complete_pipelines=0,stage_attempts=0,usage_known=0,input_tokens=0,output_tokens=0,reasoning_tokens=0,cached_input_tokens=0,observed_stage_seconds=0.))
    for r in pipelines:
        key=(r['phase'],r['executor'],r['label']);g=groups[key];g['complete_pipelines']+=1
        if r['executor']=='qwen':
            for stage in ('draft','review'):
                v=r[stage]['local'];q=read(B.parent/r['origin_run']/'qwen_execution'/f'request_{v["receipt"]:03d}.json');g['usage_known']+=1;g['input_tokens']+=len(q['input_ids']);g['output_tokens']+=len(v['generated_ids']);g['observed_stage_seconds']+=v['seconds']
    for e in events:
        if e['type']=='GLM_ATTEMPT':
            p=begins[e['pipeline']];groups[p['phase'],'glm',p['label']]['stage_attempts']+=1
        elif e['type']=='QWEN_RPC' and e['cmd']=='execute':
            p=begins[e['args']['pipeline']];groups[p['phase'],'qwen',p['label']]['stage_attempts']+=1
    for r in calls:
        p=begins[r['pipeline']];g=groups[p['phase'],'glm',p['label']];v=r['value'];response=(v.get('result') or {}).get('response') or {};u=response.get('metadata',{}).get('usage');g['observed_stage_seconds']+=(v.get('elapsed_ms') or 0)/1000
        if isinstance(u,dict):
            g['usage_known']+=1;g['input_tokens']+=u.get('input_tokens',0) or 0;g['output_tokens']+=u.get('output_tokens',0) or 0;g['reasoning_tokens']+=(u.get('output_tokens_details') or {}).get('reasoning_tokens',0) or 0;g['cached_input_tokens']+=(u.get('input_tokens_details') or {}).get('cached_tokens',0) or 0
    for g in groups.values():g['attempts_without_token_usage']=g['stage_attempts']-g['usage_known']
    worker=read(out/'QWEN_FINISH.json') if (out/'QWEN_FINISH.json').exists() else read(B/'qwen_execution/EXIT_COUNTERS.json') if (B/'qwen_execution/EXIT_COUNTERS.json').exists() else None
    result={'per_condition':{str(k):v for k,v in groups.items()},'Qwen_runtime':worker,'run_status':read(out/'RUN_STATUS.json'),'monetary_cost':None,'source_sha256':sha(B/'cost_audit.py'),'caveat':'Qwen token counts here cover completed executor stages; root counters also include Proposer scoring and attempts. GLM missing usage is unknown, not free. Stage latency includes wrapper/IO/network, not model-only compute; token budgets differ across models.'}
    save(dest/'COST_AUDIT.json',result)
    with (dest/'PER_CONDITION_COST.csv').open('x') as f:
        w=csv.writer(f);fields=list(next(iter(groups.values()))) if groups else [];w.writerow(['phase','executor','condition']+fields)
        for k,v in sorted(groups.items()):w.writerow(list(k)+[v[x] for x in fields])
    with (dest/'EXPERIMENT_RLOO_REPORT.md').open('a',encoding='utf8') as f:
        f.write('\n\n## 分条件开销\n\nPER_CONDITION_COST.csv与COST_AUDIT.json按阶段、Executor、条件列出所有尝试、已完成stage的输入/输出token、GLM推理/缓存token和观测耗时。网络失败usage缺失是未知费用；Qwen失败途中部分生成也不能当作完整输出总数。运行counter另外记录根forward/输入量、Proposer评分、反向与更新；不是精确FLOPs。两种Harness实际生成长度可能不同，相同pipeline次数不等于相同token/时间开销。货币cost未知，不编造价格。\n')
    print(json.dumps({'groups':len(groups),'unknown_usage_attempts':sum(v['attempts_without_token_usage'] for v in groups.values())}))
if __name__=='__main__':main()
