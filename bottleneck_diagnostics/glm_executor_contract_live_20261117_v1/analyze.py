"""CPU scoring only. No model imports or network. Do not alter historical scores."""
import argparse,ast,hashlib,importlib.util,json,math
from pathlib import Path
B=Path(__file__).resolve().parent;ROOT=B.parents[1]
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def lines(p):return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []
def save(p,v):
    with p.open('x',encoding='utf8') as f:json.dump(v,f,indent=2,ensure_ascii=False)
def wilson(k,n):
    if not n:return None
    z=1.959963984540054;p=k/n;d=1+z*z/n
    a=(p+z*z/(2*n))/d;b=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return [max(0,a-b),min(1,a+b)]
spec=importlib.util.spec_from_file_location('preserved_contract',ROOT/'bottleneck_diagnostics/output_semantics_contract_v1/contracts.py')
c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)
def analyze(out):
    plan=read(out/'RUN_PLAN.json');run=read(out/'RUN_STATUS.json');responses=lines(out/'RESPONSES.jsonl');events=lines(out/'EVENTS.jsonl');rows=[]
    requests=[r for r in events if r['type']=='REQUEST']
    assert len(requests)==run['calls']<=16
    assert len({r['index'] for r in responses})==len(responses)
    for r in responses:
        if r['stage']!='review':continue
        s=r['result'];valid=s['status']=='completed' and s.get('response',{}).get('contract_version')=='glm-responses-final-message-v1' and s['response']['state']=='completed' and s['answer']==s['response']['answer']
        row={'task_id':r['task_id'],'harness':r['harness'],'response_contract_valid':valid,'strict_valid':None,'correct':None}
        if valid:
            task=next(t for t in plan['tasks'] if t['id']==r['task_id'])
            packet=c.answer_value(s['response']['answer'],role='EXECUTOR_VALUE')
            metric=c._metric.score(packet['rendered'] if packet['accepted'] else '',c._metric.parse_number(task['gold']))
            row.update(final_answer=s['response']['answer'],strict_valid=packet['accepted'],correct=bool(metric['numeric_correct']),packet=packet,metric=metric)
        rows.append(row)
    stats={}
    for h in plan['conditions']:
        rs=[r for r in rows if r['harness']==h and r['response_contract_valid']];k=sum(r['correct'] for r in rs)
        stats[h]={'correct':k,'strict_valid':sum(r['strict_valid'] for r in rs),'completed_reviews':len(rs),'planned_tasks':len(plan['tasks']),'missing_reviews':len(plan['tasks'])-len(rs),'success_rate':k/len(rs) if rs else None,'Wilson_95_interval_descriptive':wilson(k,len(rs))}
    paired=[]
    for t in plan['tasks']:
        x=next((r for r in rows if r['task_id']==t['id'] and r['harness']=='BASE_BASE' and r['response_contract_valid']),None)
        y=next((r for r in rows if r['task_id']==t['id'] and r['harness']=='QUANTITIES_BASE' and r['response_contract_valid']),None)
        if x and y:paired.append({'task_id':t['id'],'BASE_correct':int(x['correct']),'QUANTITIES_correct':int(y['correct']),'BASE_final':x['final_answer'],'QUANTITIES_final':y['final_answer'],'rescue':int(not x['correct'] and y['correct']),'regression':int(x['correct'] and not y['correct'])})
    usage=[r['result']['response']['metadata']['usage'] for r in responses if r['result'].get('response') and isinstance(r['result']['response'].get('metadata',{}).get('usage'),dict)]
    totals={k:sum(u.get(k,0) or 0 for u in usage) for k in ('input_tokens','output_tokens','total_tokens')}
    ncomplete=sum(r['result']['status']=='completed' for r in responses)
    reason_count=sum(bool(r['result'].get('response',{}).get('reasoning')) for r in responses if r['result'].get('response'))
    rescued=sum(r['rescue'] for r in paired);regressed=sum(r['regression'] for r in paired);nd=rescued+regressed
    pval=min(1,2*sum(math.comb(nd,k) for k in range(min(rescued,regressed)+1))/2**nd) if paired else None
    result={'status':run['status'],'API_calls':run['API_calls'],'recorded_responses':len(responses),'completed_responses':ncomplete,'completed_pipelines':sum(r['response_contract_valid'] for r in rows),'planned_pipelines':8,'updates':0,'local_model_loads':0,'retry_count':0,'conditions':stats,'paired_tasks':len(paired),'paired':paired,'rescues':rescued,'regressions':regressed,'paired_net_change':(rescued-regressed)/len(paired) if paired else None,'exact_McNemar_p_descriptive':pval,'reviews':rows,'usage':totals,'responses_with_usage':len(usage),'usage_missing_for_attempts':run['calls']-len(usage),'responses_with_separate_reasoning':reason_count,'seconds':run['seconds'],'cleanup_confirmed':run['cleanup_confirmed'],'interface_acceptance':run['status']=='COMPLETE' and ncomplete==16 and len(responses)==16,'monetary_cost':None,'limitations':['Four previously used development tasks; no independent generalization or population significance claim','One service realization per task and condition; Executor variance not estimable','No controlled service decoding seed or temperature; model alias not frozen weight revision','Research reviewer system and textual roles;4096 output budget; not cost-matched to Qwen','Final-only draft also changes review input compared with old mixed extraction; cannot attribute cross-run changes solely to final review extraction','No random patch, new Proposer sample, RLOO or GRPO training comparison in this interface validation']}
    save(out/'RESULTS.json',result);return result
def main():
    p=argparse.ArgumentParser();p.add_argument('--cpu',action='store_true');a=p.parse_args()
    if a.cpu:
        values={n:analyze(B/('cpu_'+n)) for n in ('success','incomplete','network','wrong_format')}
        for h in ('BASE_BASE','QUANTITIES_BASE'):
            assert values['success']['conditions'][h]['correct']==1
            assert values['success']['conditions'][h]['strict_valid']==4
            assert values['wrong_format']['conditions'][h]['correct']==0
            assert values['wrong_format']['conditions'][h]['strict_valid']==0
        assert values['incomplete']['paired_tasks']==values['network']['paired_tasks']==0
        assert all(v['API_calls']==0 for v in values.values())
        assert c.answer_value('Simple. 45.\n45',role='EXECUTOR_VALUE')['accepted'] is False
        for f in B.glob('*.py'):ast.parse(f.read_text(),filename=str(f))
        save(B/'CPU_SCORE_RESULTS.json',{'status':'PASS','all_fixtures_scored':True,'transport_missing_not_zero':True,'format_failure_not_correct':True,'unchanged_strict_rejects_mixed_text':True,'API_calls':0})
        print('PASS CPU scoring; missing responses remain missing; format failures score0; no API')
    else:
        r=analyze(B);print(json.dumps({k:r[k] for k in ('status','API_calls','conditions','usage','interface_acceptance','cleanup_confirmed')}))
if __name__=='__main__':main()
