"""Audit outputs by fixed family, branch, and paired Solver seed."""
from collections import Counter
from statistics import mean

from feedback_run import HERE, A_EXEC, FIXED, OLD
from common import dump, read, digest

EXEC = HERE/'execution'
SPLITS = ('dev','heldout')


def trial(execution,row):
    task = read(execution/'tasks'/(row['task_key']+'.json'))
    calls = [e for e in task['events'] if e['kind']=='solver']
    generations = [read(execution/(e['generation_key']+'_generation.json'))
                   for e in calls if 'generation_key' in e]
    if len(generations) != row['solver_calls']:
        raise RuntimeError('Solver calls differ from grading trace')
    return task, calls, generations


def paired(base, item, execution):
    old, old_calls, old_gens = trial(A_EXEC,base)
    new, new_calls, new_gens = trial(execution,item)
    if (old['public_input']['question']!=new['public_input']['question'] or
            base['solver_seed']!=item['solver_seed']):
        raise RuntimeError('New comparison is not paired')
    surfaces = lambda gs:[(r['seed'],r['prompt_ids'],r['sampling']) for r in gs]
    messages = lambda calls:[e['messages'] for e in calls if 'generation_key' in e]
    tokens = lambda gs:[r['completion_ids'] for r in gs]
    changed_messages = messages(old_calls)!=messages(new_calls)
    return {'task_key':item['task_key'],'solver_seed':item['solver_seed'],'item':item['item'],
            'seed_score':base['score'],'score':item['score'],'delta':item['score']-base['score'],
            'score_status':item['status'],'error':item.get('error'),'scorer_input':item.get('scorer_input'),
            'requested_calls':len(new_calls),'actual_calls':len(new_gens),
            'solver_messages_changed':changed_messages,
            'effective_model_inputs_changed':surfaces(old_gens)!=surfaces(new_gens),
            'completion_tokens_changed':tokens(old_gens)!=tokens(new_gens)}


def tally(pairs):
    return {'actual_trials':len(pairs),'improvements':sum(x['delta']>0 for x in pairs),
            'regressions':sum(x['delta']<0 for x in pairs),'ties':sum(x['delta']==0 for x in pairs),
            'rescued_full_credit':sum(x['seed_score']<1==x['score'] for x in pairs),
            'lost_full_credit':sum(x['score']<1==x['seed_score'] for x in pairs)}


def arm_metrics(family_record, baseline, execution, path_audit, arm):
    candidates=[]
    for i,x in enumerate(family_record['candidates']):
        code = x['code']
        row={'key':x['key'],'application_status':x['status'],'explicit_noop':x['explicit_noop'],
             'raw_ast_changed':x['ast_changed'],'truncated':x['truncated'],'manifest':x['manifest'],
             'source_sha256':digest(code) if code is not None else None,'pairs':{}}
        row['replay']={k:v['status'] for k,v in path_audit[f'{arm}/{x["key"]}'].items()}
        for s in SPLITS:
            if s in x:
                row['pairs'][s]=[paired(base,item,execution) for base,item in
                                 zip(baseline['seed_'+s]['rows'],x[s]['rows'],strict=True)]
        candidates.append(row)
    return {'metrics':family_record['metrics'],'candidates':candidates,
            'actual_pair_tally':{s:tally([item for c in candidates for item in c['pairs'].get(s,[])])
                                 for s in SPLITS}}


def main():
    current=read(EXEC/'RESULTS.json')
    prior=read(A_EXEC/'RESULTS.json')['families']
    end=read(HERE/'EXIT.json')
    if current['status']!='COMPLETE' or end['exit_code']!=0 or not end['model_process_exited']:
        raise RuntimeError('Incomplete runtime')
    prompts=read(HERE/'PROMPTS.json')
    path_audit=read(HERE/'PATH_AUDIT_v2.json')['traces']
    counts=current['telemetry']['counts']
    solvers=[read(p) for p in sorted(EXEC.glob('solver_*_generation.json'))]
    proposers=[read(p) for p in sorted(EXEC.glob('B_*_generation.json'))]
    if (len(solvers)!=counts['solver_requests'] or len(proposers)!=counts['proposer_requests'] or
        counts['new_tokens']!=sum(len(r['completion_ids']) for r in solvers+proposers) or len(proposers)!=6 or
        counts['model_loads']!=1 or any(counts[k] for k in ('external_api_calls','updates','backwards')) or
        len(list((EXEC/'tasks').glob('*.json')))!=counts['task_executions']):
        raise RuntimeError('Live telemetry does not match output artifacts')
    for g in proposers:
        d=prompts[g['key'][2:]]
        if g['seed']!=d['seed'] or g['messages']!=d['B'] or digest(g['prompt_ids'])!=d['B_input_ids_sha256']:
            raise RuntimeError('Observed B prompt is not the frozen intervention')
    results={}
    for family,a in prior.items():
        b=current['B'][family]
        a_info=arm_metrics(a,a,A_EXEC,path_audit,'A')
        b_info=arm_metrics(b,a,EXEC,path_audit,'B')
        slots=[]
        for i,(aa,bb) in enumerate(zip(a_info['candidates'],b_info['candidates'],strict=True)):
            details=prompts[aa['key']]
            record={'proposer_seed':details['seed'],'branch':details['branch'],
                    'A':aa['key'],'B':bb['key'],'split':{}}
            for s in SPLITS:
                x,y=a['metrics'][s]['slots'][i],b['metrics'][s]['slots'][i]
                record['split'][s]={'A_official':x['official'],'B_official':y['official'],
                    'B_minus_A':y['official']-x['official'],
                    'A_actual':x['raw'],'B_actual':y['raw'],
                    'B_minus_A_zero_failure':y['zero_failure']-x['zero_failure'],
                    'A_failed_to_apply':x['failed'],'B_failed_to_apply':y['failed']}
            slots.append(record)
        results[family]={'A':a_info,'B':b_info,'paired_branches':slots}
    totals={}
    for arm in ('A','B'):
        holdout=[z[arm]['metrics']['heldout'] for z in results.values()]
        totals[arm]={'heldout_macro':{k:mean(m[k] for m in holdout) for k in
              ('seed','mean_official','mean_zero_failure','best_official_oracle')},
              'heldout_actual':tally([t for x in results.values() for c in x[arm]['candidates']
                                        for t in c['pairs'].get('heldout',[])])}
    generation={}
    for name,rows in [('solver',solvers),('proposer',proposers)]:
        generation[name]={'requests':len(rows),'input_tokens':sum(len(r['prompt_ids']) for r in rows),
                          'new_tokens':sum(len(r['completion_ids']) for r in rows),
                          'capped':sum(r['truncated'] for r in rows)}
    result={'status':'COMPLETE','A_slots_reused':6,'B_new_slots':6,'families':results,
            'aggregate':totals,'trace_audit_counts':dict(Counter(v['status'] for q in path_audit.values() for v in q.values())),
            'wall_seconds':end['elapsed_seconds'],'generation':generation,'telemetry':current['telemetry']}
    dump(HERE/'SUMMARY.json',result)
    for family,rows in results.items():
        print(family, [v['split']['heldout'] for v in rows['paired_branches']])
    print(totals)
    print(result['trace_audit_counts'],generation,result['wall_seconds'])


if __name__=='__main__':
    main()
