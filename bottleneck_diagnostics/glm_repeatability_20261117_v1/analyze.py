"""CPU-only repetition analysis. Four tasks remain four tasks, not twelve."""
import argparse,ast,importlib.util,json,math
from pathlib import Path
B=Path(__file__).resolve().parent;ROOT=B.parents[1]
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def rows(p):return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []
def save(p,v):
    with p.open('x',encoding='utf8') as f:json.dump(v,f,indent=2,ensure_ascii=False)
def mean(xs):return sum(xs)/len(xs) if xs else None
def variance(xs):return sum((x-mean(xs))**2 for x in xs)/(len(xs)-1) if len(xs)>1 else None
def wilson(k,n):
    if not n:return None
    z=1.959963984540054;p=k/n;d=1+z*z/n
    a=(p+z*z/(2*n))/d;b=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return [max(0,a-b),min(1,a+b)]
spec=importlib.util.spec_from_file_location('preserved_contract',ROOT/'bottleneck_diagnostics/output_semantics_contract_v1/contracts.py')
c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)
def analyze(out):
    p=read(out/'RUN_PLAN.json');s=read(out/'RUN_STATUS.json');responses=rows(out/'RESPONSES.jsonl');events=rows(out/'EVENTS.jsonl');results=[]
    requests=[e for e in events if e['type']=='REQUEST'];assert len(requests)==s['calls']<=48
    assert len({r['index'] for r in responses})==len(responses)
    for r in responses:
        if r['stage']!='review':continue
        value=r['result'];response=value.get('response') or {}
        valid=value['status']=='completed' and response.get('contract_version')=='glm-responses-final-message-v1' and response.get('state')=='completed' and value['answer']==response['answer']
        x={'task_id':r['task_id'],'harness':r['harness'],'repeat':r['repeat'],'pair_index':r['pair_index'],'response_contract_valid':valid,'strict_valid':None,'correct':None}
        if valid:
            t=next(t for t in p['tasks'] if t['id']==r['task_id']);packet=c.answer_value(response['answer'],role='EXECUTOR_VALUE')
            metric=c._metric.score(packet['rendered'] if packet['accepted'] else '',c._metric.parse_number(t['gold']))
            x.update(final_answer=response['answer'],strict_valid=packet['accepted'],correct=int(bool(metric['numeric_correct'])),packet=packet,metric=metric)
        results.append(x)
    def group(rs):
        xs=[x['correct'] for x in rs if x['response_contract_valid']]
        return {'correct':sum(xs),'completed_reviews':len(xs),'success_rate':mean(xs),'sample_variance_ddof1':variance(xs),'strict_valid':sum(bool(x['strict_valid']) for x in rs),'correct_sequence':xs,'final_sequence':[x.get('final_answer') for x in rs if x['response_contract_valid']],'repeat_indices':[x['repeat'] for x in rs if x['response_contract_valid']],'Wilson_95_descriptive':wilson(sum(xs),len(xs))}
    bytask=[];paired=[]
    for task in p['tasks']:
        conditions={h:group([r for r in results if r['task_id']==task['id'] and r['harness']==h]) for h in p['conditions']}
        for pair in p['schedule']:
            if pair['task_id']!=task['id']:continue
            rs={r['harness']:r for r in results if r['pair_index']==pair['pair_index'] and r['response_contract_valid']}
            if len(rs)==2:
                b=rs['BASE_BASE']['correct'];q=rs['QUANTITIES_BASE']['correct']
                paired.append({**pair,'BASE_correct':b,'QUANTITIES_correct':q,'difference':q-b,'rescue':int(q>b),'regression':int(q<b)})
        differences=[r['difference'] for r in paired if r['task_id']==task['id']]
        bytask.append({'task_id':task['id'],'gold':task['gold'],'conditions':conditions,'paired_differences':differences,'mean_paired_difference':mean(differences),'sample_variance_paired_difference_ddof1':variance(differences),'observed_BASE_flip':len(set(conditions['BASE_BASE']['correct_sequence']))>1,'observed_QUANTITIES_flip':len(set(conditions['QUANTITIES_BASE']['correct_sequence']))>1})
    paired.sort(key=lambda x:x['pair_index'])
    byrepeat=[{'repeat':rep,'conditions':{h:group([r for r in results if r['repeat']==rep and r['harness']==h]) for h in p['conditions']},'rescue':sum(r['rescue'] for r in paired if r['repeat']==rep),'regression':sum(r['regression'] for r in paired if r['repeat']==rep)} for rep in range(1,4)]
    conditions={h:{**group([r for r in results if r['harness']==h]),'planned_reviews':12,'missing_reviews':12-sum(r['harness']==h and r['response_contract_valid'] for r in results)} for h in p['conditions']}
    # Across-task pooled Wilson intervals are deliberately omitted; repetitions are not new tasks.
    for v in conditions.values():v.pop('Wilson_95_descriptive')
    usage=[(r['result'].get('response') or {}).get('metadata',{}).get('usage') for r in responses];usage=[u for u in usage if isinstance(u,dict)]
    tokens={k:sum(u.get(k,0) or 0 for u in usage) for k in ('input_tokens','output_tokens','total_tokens')}
    r={'status':s['status'],'API_calls':s['API_calls'],'recorded_responses':len(responses),'completed_responses':sum(x['result']['status']=='completed' for x in responses),'completed_pipelines':sum(x['response_contract_valid'] for x in results),'planned_pipelines':24,'unique_tasks':4,'planned_repetitions_per_condition_task':3,'conditions':conditions,'by_task':bytask,'by_repeat':byrepeat,'paired':paired,'complete_pairs':len(paired),'rescues':sum(x['rescue'] for x in paired),'regressions':sum(x['regression'] for x in paired),'pooled_paired_difference_descriptive':mean([x['difference'] for x in paired]),'tasks_with_all3_rescues':[x['task_id'] for x in bytask if x['paired_differences']==[1,1,1]],'usage':tokens,'reasoning_tokens':sum((u.get('output_tokens_details') or {}).get('reasoning_tokens',0) or 0 for u in usage),'cached_input_tokens':sum((u.get('input_tokens_details') or {}).get('cached_tokens',0) or 0 for u in usage),'usage_missing_for_attempts':s['calls']-len(usage),'seconds':s['seconds'],'cleanup_confirmed':s['cleanup_confirmed'],'updates':0,'local_model_loads':0,'retry_count':0,'monetary_cost':None,'reviews':results,'independence_caveat':'Fresh sessions; service decoding RNG/seed/temperature not controlled, independence not verified.3 repeats and4 old tasks cannot support population efficacy or policy-learning claims.'}
    save(out/'RESULTS.json',r);return r
def main():
    p=argparse.ArgumentParser();p.add_argument('--cpu',action='store_true');args=p.parse_args()
    if args.cpu:
        a={n:analyze(B/('cpu_'+n)) for n in ('success','incomplete','network','wrong_format')}
        for h in ('BASE_BASE','QUANTITIES_BASE'):
            assert a['success']['conditions'][h]['correct']==3
            assert a['success']['conditions'][h]['strict_valid']==12
            assert a['wrong_format']['conditions'][h]['correct']==0
            assert a['wrong_format']['conditions'][h]['strict_valid']==0
        assert a['incomplete']['complete_pairs']==a['network']['complete_pairs']==0
        assert all(v['API_calls']==0 for v in a.values())
        assert math.isclose(variance([1,0,1]),1/3) and variance([1,1,1])==0 and variance([1]) is None
        assert not c.answer_value('Simple. 45.\n45',role='EXECUTOR_VALUE')['accepted']
        for f in B.glob('*.py'):ast.parse(f.read_text(),filename=str(f))
        save(B/'CPU_SCORE_RESULTS.json',{'status':'PASS','repeats_preserved':True,'sample_variance_ddof1_checked':True,'missing_is_not_zero':True,'wrong_format_stays_wrong':True,'API_calls':0})
        print('PASS repeat-aware CPU scoring; sample variance; strict rejection; missing not zero;0API')
    else:
        a=analyze(B);print(json.dumps({k:a[k] for k in ('status','API_calls','conditions','rescues','regressions','usage','cleanup_confirmed')}))
if __name__=='__main__':main()
