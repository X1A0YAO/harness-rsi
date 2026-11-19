"""Record per-candidate evidence and calculate the union of distinct rescued questions."""
from collections import Counter
from statistics import mean
import sys

from compare_final import HERE,BOOT,verified_artifact
from audit_execution import check_slot
from audit_paths import worker_source
from common import read,dump,sha


def audit():
    receipt=read(HERE/'EXIT.json')
    if receipt['exit_code'] or not receipt['model_process_exited']:
        raise RuntimeError('GLM evaluation incomplete')
    execution=HERE/'execution'
    result=read(execution/'RESULTS.json')['families']
    partial=HERE/'cpu_replay'
    partial.mkdir()
    worker=partial/'worker.py'
    worker.write_text(worker_source(),encoding='utf-8')
    baseline=read(BOOT/'train/RESULTS.json')
    data=read(BOOT/'FINAL_DATA.json')
    rows={}
    for family in result.values():
        for r in family['candidates']:
            record=check_slot(r,'train',data,baseline['seed'],execution,BOOT/'train',partial,worker,('score',))
            if r['status'] in ('transport_error','http_error'):
                record['response_and_protocol']['present']=False
                record['earliest_failure']='transport'
            rows[r['key']]=record
    dump(HERE/'AUDIT.json',{'slots':rows,'additional_model_requests':0})


def summary():
    result=read(HERE/'execution/RESULTS.json')
    baseline=read(BOOT/'train/RESULTS.json')
    verified_artifact(BOOT,['TRAIN_AUDIT.json','TRAIN_REVIEW.json'])
    actual=read(HERE/'AUDIT.json')['slots']
    labels=read(HERE/'MECHANISMS.json')
    if labels['audit_sha256']!=sha(HERE/'AUDIT.json'):
        raise RuntimeError('Mechanism labels not bound to execution traces')
    prior=read(BOOT/'TRAIN_AUDIT.json')['slots']
    reviews=read(BOOT/'TRAIN_REVIEW.json')['slots']
    seed=baseline['seed']
    seed_count={f:{'correct_ids':[r['task_key'] for r in val['rows'] if r['score']==1],
                   'full_credit':val['perfect'],'questions':len(val['rows']),'mean':val['mean']}
                for f,val in seed.items()}
    arms={}
    for arm,families in dict(baseline['arms'],glm=result['families']).items():
        a={}
        for f,table in families.items():
            union=set()
            rows=[]
            for item in table['candidates']:
                key=item['key']
                mark=(actual if arm=='glm' else prior)[key]
                label=(labels['slots'] if arm=='glm' else reviews)[key]
                items=item.get('score',{}).get('rows',[])
                rescued=[]
                for base,patch in zip(seed[f]['rows'],items,strict=True) if items else ():
                    if base['solver_seed']!=patch['solver_seed'] or base['item']!=patch['item']:
                        raise RuntimeError('Mismatched independent seed or index')
                    if base['score']<1==patch['score']:
                        rescued.append(base['task_key'])
                union.update(rescued)
                rows.append({'key':key,'apply_status':item['status'],'truncated':item['truncated'],
                    'first_failure':mark['earliest_failure'],'mechanism':label['mechanism'],
                    'real_task_count':len(items),'correct':sum(x['score']==1 for x in items) if items else None,
                    'scores':[x['score'] for x in items],'statuses':[x['status'] for x in items],
                    'rescued_ids':rescued,'execution_failures':sum(x['status']!='ok' for x in items)})
            a[f]={'sampled':len(rows),'entered_execution':sum(r['real_task_count']>0 for r in rows),
                  'actual_new_calculation':sum(r['mechanism']=='active_calculation' for r in rows),
                  'task_prompt_only':sum(r['mechanism'] in ('active_solve','active_request') for r in rows),
                  'unique_rescued_ids':sorted(union),'unique_rescues':len(union),'candidates':rows,
                  'official_mean':table['metrics']['mean_official'],
                  'zero_failure_mean':table['metrics']['mean_zero_failure']}
        arms[arm]={'families':a,'total_unique_rescues':sum(x['unique_rescues'] for x in a.values()),
                   'macro':mean(x['official_mean'] for x in a.values()),
                   'macro_zero_failure':mean(x['zero_failure_mean'] for x in a.values())}
    replies=read(HERE/'GLM_RESPONSES.json')['slots']
    usage=[r['usage'] for r in replies if r.get('usage')]
    payload={'seed':seed_count,'arms':arms,'local_telemetry':result['telemetry'],
        'transport_status':dict(Counter(r['status'] for r in replies)),
        'provider_usage':{k:sum(u.get(k,0) for u in usage) for k in ('input_tokens','output_tokens','total_tokens')},
        'requests_with_usage':len(usage)}
    dump(HERE/'SUMMARY.json',payload)
    print(payload,flush=True)


if __name__=='__main__':
    {'audit':audit,'summary':summary}[sys.argv[1]]()
