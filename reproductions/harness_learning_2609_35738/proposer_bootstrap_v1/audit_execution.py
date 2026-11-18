"""Trace executed task code and connect each candidate's generation, patch and answer."""
import ast
import re
import sys

from experiment_bootstrap import HERE
from audit_paths import worker_source,trace_task
from common import dump,read,digest,sha


def messages(log):
    return [e['messages'] for e in log['events'] if e['kind']=='solver' and 'generation_key' in e]


def state(code,score,seed,out,seed_dir,replay,worker):
    found=read(out/'tasks'/(score['task_key']+'.json'))
    baseline=read(seed_dir/'tasks'/(seed['task_key']+'.json'))
    if found['public_input']['question']!=baseline['public_input']['question'] or score['solver_seed']!=seed['solver_seed']:
        raise RuntimeError('Audit pairing changed')
    if found['public_input']['code_sha256']!=digest(code):
        raise RuntimeError('Runtime candidate bytes differ')
    recorded=trace_task(worker,code,out/'tasks'/(score['task_key']+'.json'),replay)
    dump(replay/(score['task_key']+'.json'),recorded)
    return {'task':score['task_key'],'seed_score':seed['score'],'candidate_score':score['score'],
            'solver_seed':score['solver_seed'],'solver_calls':score['solver_calls'],
            'baseline_calls':seed['solver_calls'],'new_solver_messages':messages(found)!=messages(baseline),
            'grade_status':score['status'],'grader_input':score['scorer_input'],
            'trace_status':recorded['status'],'line_hits':recorded.get('executed_lines',{}),
            'dynamic_line_hits':recorded.get('dynamic_string_line_counts',{})}


def source_hits(code,questions):
    if code is None:
        return []
    bounds={int(n) for text in questions for n in re.findall(r'\b\d{2,}\b',text)}
    suspicious=[]
    try:
        source=ast.parse(code)
    except SyntaxError:
        return []
    for node in ast.walk(source):
        if not isinstance(node,ast.Constant):
            continue
        v=node.value
        if ((type(v) is int and v in bounds) or
            (isinstance(v,str) and len(v)>=24 and any(v in q or q in v for q in questions))):
            suspicious.append({'line':node.lineno,'literal':v})
    return suspicious


def check_slot(row,stage,data,seed,out,seed_dir,replay,worker,splits):
    f=row['family']
    generation_present=(row.get('supervised_text') is not None if stage=='screen' else True)
    parsed=row['status'] in ('ok','patch_err','static_reject','contract_reject')
    applied=row['status']=='ok' and not row['explicit_noop']
    scores={}
    trace={}
    if not generation_present or not parsed:
        earliest='generation_protocol'
    elif not applied:
        earliest='apply_patch'
    else:
        for split in splits:
            baseline=seed[f][split] if stage=='screen' else seed[f]
            trace[split]=[state(row['code'],r,b,out,seed_dir,replay,worker)
                           for r,b in zip(row[split]['rows'],baseline['rows'],strict=True)]
            scores[split]={'success':row[split]['perfect'],'n':len(trace[split]),'mean':row[split]['mean'],
                 'rescue':sum(x['seed_score']<1==x['candidate_score'] for x in trace[split]),
                 'regression':sum(x['candidate_score']<1==x['seed_score'] for x in trace[split])}
        if any(x['grade_status'] not in ('ok','grader_type_error') for seq in trace.values() for x in seq):
            earliest='execution'
        elif any(x['success']!=x['n'] for x in scores.values()):
            earliest='answer'
        else:
            earliest=None
    public=[e['question'] for p in data[f].values() for e in p['entries']]
    return {'key':row['key'],'family':f,'source_sha256':digest(row['code']),
            'response_and_protocol':{'present':generation_present,'parsed':parsed,'status':row['status'],
                                     'truncated':row['truncated'],'errors':row.get('parse_errors',[])},
            'patch':{'applied':applied,'noop':row['explicit_noop'],'changed_ast':row['ast_changed']},
            'earliest_failure':earliest,'tasks':trace,'answers':scores,
            'task_literal_candidates_for_review':source_hits(row['code'],public)}


def main(stage):
    exit=read(HERE/(stage.upper()+'_EXIT.json'))
    if exit['exit_code']!=0 or not exit['model_process_exited']:
        raise RuntimeError('Cannot audit incomplete stage')
    out=HERE/stage
    result=read(out/'RESULTS.json')
    replay=HERE/('audit_'+stage)
    replay.mkdir()
    worker=replay/'worker.py'
    worker.write_text(worker_source(),encoding='utf-8')
    splits=('screen','repeat') if stage=='screen' else ('score',)
    data_path={'screen':'TRAIN_DATA.json','few':'FEW_DATA.json','train':'FINAL_DATA.json'}[stage]
    data=read(HERE/data_path)
    seed_dir=HERE/'teacher' if stage=='screen' else out
    slots={}
    arm_metrics={}
    arms={'teacher':result['families']} if stage=='screen' else result['arms']
    for arm,families in arms.items():
        family_records={}
        for f,block in families.items():
            assessments=[check_slot(row,stage,data,result['seed'],out,seed_dir,replay,worker,splits)
                         for row in block['candidates']]
            slots.update({r['key']:r for r in assessments})
            family_records[f]={'sampled':len(assessments),'applied':sum(r['patch']['applied'] for r in assessments),
                 'metrics':block['metrics'],'slots':[r['key'] for r in assessments]}
        arm_metrics[arm]=family_records
    dump(HERE/(stage.upper()+'_AUDIT.json'),{'slots':slots,'arms':arm_metrics,
        'results_sha256':sha(out/'RESULTS.json'),'additional_model_requests':0})
    print(stage,[(arm,[(f,x['sampled'],x['applied']) for f,x in rows.items()]) for arm,rows in arm_metrics.items()],
          flush=True)


if __name__=='__main__':
    main(sys.argv[1])
