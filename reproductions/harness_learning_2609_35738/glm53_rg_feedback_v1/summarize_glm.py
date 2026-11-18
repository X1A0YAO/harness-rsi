"""Paired task summary and zero-model replay of every available candidate path."""
from collections import Counter
from difflib import unified_diff
from statistics import mean

from study import HERE, REFERENCE
from feedback_run import A_EXEC, verified_artifact
from audit_paths import trace_task, worker_source
from summarize import paired, tally
from common import dump, read
from run import PARENT

EXEC = HERE/'execution'
SPLITS = ('dev','heldout')


def assess_paths(generated):
    out=HERE/'cpu_path_replay'
    out.mkdir()
    worker=out/'worker.py'
    worker.write_text(worker_source(),encoding='utf-8')
    records={}
    parent=PARENT.read_text().splitlines(keepends=True)
    with (HERE/'PATCHES.diff').open('x',encoding='utf-8',newline='\n') as diffs:
        for family,data in generated.items():
            for candidate in data['candidates']:
                key=candidate['key']
                records[key]={}
                if candidate['code'] is not None:
                    diffs.writelines(unified_diff(parent,candidate['code'].splitlines(keepends=True),
                        fromfile=family+'/Seed',tofile=key))
                for split in SPLITS:
                    for item in candidate.get(split,{}).get('rows',[]):
                        task=item['task_key']
                        result=trace_task(worker,candidate['code'],EXEC/'tasks'/(task+'.json'),out)
                        dump(out/(task+'.json'),result)
                        records[key][task]={k:result[k] for k in
                          ('status','executed_lines','dynamic_string_line_counts') if k in result}
    dump(HERE/'PATH_AUDIT.json',{'traces':records,'additional_model_requests':0})
    return records


def costs(responses,telemetry):
    def total(field):
        valid=[r['usage'][field] for r in responses if isinstance((r.get('usage') or {}).get(field),int)]
        return {'value':sum(valid),'slots_with_accounting':len(valid)}
    calls=[read(p) for p in sorted(EXEC.glob('solver_*_generation.json'))]
    if len(calls)!=telemetry['counts']['solver_requests'] or len(list((EXEC/'tasks').glob('*.json')))!=telemetry['counts']['task_executions']:
        raise RuntimeError('Local call records differ from run telemetry')
    out=sum(len(r['completion_ids']) for r in calls)
    if out!=telemetry['counts']['new_tokens']:
        raise RuntimeError('Local generation logs differ from GPU counters')
    return {'glm_requests':len(responses),'glm_input_tokens':total('input_tokens'),
        'glm_output_tokens':total('output_tokens'),'glm_total_tokens':total('total_tokens'),
        'glm_reasoning_tokens':sum((r.get('usage') or {}).get('output_tokens_details',{}).get('reasoning_tokens',0) or 0
                                  for r in responses),
        'glm_status_counts':dict(Counter(r['status'] for r in responses)),
        'local_solver_calls':len(calls),'local_solver_input_tokens':sum(len(r['prompt_ids']) for r in calls),
        'local_solver_output_tokens':out,'local_solver_capped_calls':sum(r['truncated'] for r in calls)}


def main():
    run=read(EXEC/'RESULTS.json')
    end=read(HERE/'EXIT.json')
    if run['status']!='COMPLETE' or end['exit_code']!=0 or not end['model_process_exited']:
        raise RuntimeError('Evaluation did not finish')
    verified_artifact(REFERENCE,['SUMMARY.json','MECHANISM_ASSESSMENT.json'])
    ref=read(REFERENCE/'SUMMARY.json')
    seed=read(A_EXEC/'RESULTS.json')['families']
    responses=read(HERE/'GLM_RESPONSES.json')['slots']
    telemetry=run['telemetry']
    if any(telemetry['counts'][k] for k in ('updates','external_api_calls','backwards','proposer_requests')):
        raise RuntimeError('Unexpected model-level work in local Solver phase')
    paths=assess_paths(run['GLM'])
    families={}
    for family,row in run['GLM'].items():
        qwen=ref['families'][family]['B']
        subjects=[]
        for i,c in enumerate(row['candidates']):
            details={s:[paired(a,b,EXEC) for a,b in zip(seed[family]['seed_'+s]['rows'],c[s]['rows'],strict=True)]
                     for s in SPLITS if s in c}
            slots=[row['metrics'][s]['slots'][i] for s in SPLITS]
            comp=[qwen['metrics'][s]['slots'][i] for s in SPLITS]
            subjects.append({'key':c['key'],'branch':c['branch'],'qwen_branch_seed':c['reference_qwen_seed'],
                'status':c['status'],'transport_status':c['transport_status'],'explicit_noop':c['explicit_noop'],
                'truncated':c['truncated'],'ast_changed':c['ast_changed'],'manifest':c['manifest'],
                'pairs':details,'paths':paths[c['key']],
                'paired_branch_scores':{s:{'glm':g['official'],'qwen_B':q['official'],
                    'GLM_minus_Qwen_B':g['official']-q['official'],
                    'GLM_minus_Qwen_B_zero_failure':g['zero_failure']-q['zero_failure']}
                    for s,g,q in zip(SPLITS,slots,comp,strict=True)}})
        v=row['metrics']['heldout']
        w=qwen['metrics']['heldout']
        families[family]={'GLM_metrics':row['metrics'],'Qwen_B_metrics':qwen['metrics'],
            'GLM_minus_Seed':v['mean_official']-v['seed'],'GLM_minus_Qwen_B':v['mean_official']-w['mean_official'],
            'GLM_minus_Seed_zero_failure':v['mean_zero_failure']-v['seed'],
            'GLM_minus_Qwen_B_zero_failure':v['mean_zero_failure']-w['mean_zero_failure'],
            'candidates':subjects,'actual_tally':{s:tally([x for c in subjects for x in c['pairs'].get(s,[])])
                                                    for s in SPLITS}}
    metrics={'GLM':mean(f['GLM_metrics']['heldout']['mean_official'] for f in families.values()),
        'GLM_zero_failure':mean(f['GLM_metrics']['heldout']['mean_zero_failure'] for f in families.values()),
        'Qwen_B':mean(f['Qwen_B_metrics']['heldout']['mean_official'] for f in families.values()),
        'Seed':mean(f['GLM_metrics']['heldout']['seed'] for f in families.values())}
    for k in ('Seed','Qwen_B'):
        metrics['GLM_minus_'+k]=metrics['GLM']-metrics[k]
        metrics['GLM_minus_'+k+'_zero_failure']=metrics['GLM_zero_failure']-metrics[k]
    summary={'status':'COMPLETE','families':families,'heldout_macro':metrics,'costs':costs(responses,telemetry),
             'local_wall_seconds':end['elapsed_seconds'],'telemetry':telemetry}
    dump(HERE/'SUMMARY.json',summary)
    print('Macro',metrics,flush=True)
    for f,x in families.items():
        print(f,x['GLM_metrics']['heldout']['mean_official'],x['actual_tally']['heldout'],
              [(c['key'],c['status'],c['transport_status']) for c in x['candidates']],flush=True)
    print('Costs',summary['costs'],flush=True)


if __name__=='__main__':
    main()
