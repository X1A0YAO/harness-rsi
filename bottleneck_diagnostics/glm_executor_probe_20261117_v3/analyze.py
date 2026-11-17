"""CPU-only final-review scoring with unchanged original strict interface."""
import hashlib,importlib.util,json,math
from pathlib import Path
B=Path(__file__).resolve().parent;ROOT=B.parents[1]
def read(p):return json.loads(p.read_text())
def save(n,v):
    with (B/n).open('x') as f:json.dump(v,f,indent=2)
def main():
    spec=importlib.util.spec_from_file_location('contracts',ROOT/'bottleneck_diagnostics/output_semantics_contract_v1/contracts.py')
    c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)
    plan=read(B/'RUN_PLAN.json');status=read(B/'RUN_STATUS.json');tasks=plan['tasks'];rows=[]
    for t in tasks:
        for h in plan['conditions']:
            p=B/(t['id'].split('/')[-1]+'_'+h+'_review_result.json')
            if not p.exists():continue
            r=read(p)['result']
            if r['status']!='completed':continue
            packet=c.answer_value(r['answer'],role='EXECUTOR_VALUE')
            metric=c._metric.score(packet['rendered'] if packet['accepted'] else '',c._metric.parse_number(t['gold']))
            rows.append({'task_id':t['id'],'harness':h,'review_raw':r['answer'],'strict':packet['accepted'],'correct':bool(metric['numeric_correct']),'packet':packet,'metric':metric})
    paired=[]
    for t in tasks:
        a=[r for r in rows if r['task_id']==t['id'] and r['harness']=='BASE_BASE'];b=[r for r in rows if r['task_id']==t['id'] and r['harness']=='QUANTITIES_BASE']
        if a and b:paired.append({'task_id':t['id'],'BASE_correct':int(a[0]['correct']),'QUANTITIES_correct':int(b[0]['correct']),'rescue':not a[0]['correct'] and b[0]['correct'],'regression':a[0]['correct'] and not b[0]['correct']})
    transport=[json.loads(x) for x in (B/'transport_trace.jsonl').read_text().splitlines()]
    gate=read(B/'authenticated_probe.json');assert len(gate)==3
    assert len(transport)==16 and all(r['model']=='glm-5.3' and r['http_status']==200 for r in transport)
    assert status['calls']==16 and status['status']=='COMPLETE'
    totals={name:sum(r.get('usage',{}).get(name,0) for r in transport) for name in ('input_tokens','output_tokens','total_tokens')}
    gt=sum(r['usage']['total_tokens'] for r in gate)
    result={'status':'COMPLETE','completed_pipelines':len(rows),'sample_tasks':len(paired),'task_requests':16,'network_gate_requests':3,'retry_count':0,'updates':0,'Proposer_new_inference':0,'paired':paired,'rescues':sum(r['rescue'] for r in paired),'regressions':sum(r['regression'] for r in paired),'conditions':{h:{'correct':sum(r['correct'] for r in rows if r['harness']==h),'strict':sum(r['strict'] for r in rows if r['harness']==h),'N':sum(r['harness']==h for r in rows)} for h in plan['conditions']},'reviews':rows,'task_usage':totals,'gate_total_tokens':gt,'all_observed_usage_tokens':totals['total_tokens']+gt,'formal_wall_seconds':status['seconds'],'paired_uncertainty':'Four old development tasks, no repeated stochastic experiments; no population efficacy claim. Discordant-pair McNemar p=1 if none; observed zero difference is not equivalence.','source_hashes':{p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in [B/'RUN_PLAN.json',B/'run_probe.mjs',B/'traced_server.mjs',ROOT/'bottleneck_diagnostics/output_semantics_contract_v1/contracts.py']}}
    save('RESULTS.json',result);print(json.dumps({k:result[k] for k in ('status','conditions','rescues','regressions','task_usage','gate_total_tokens','all_observed_usage_tokens')}))
if __name__=='__main__':main()
