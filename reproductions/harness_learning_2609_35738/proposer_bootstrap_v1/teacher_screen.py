"""Freeze teacher outputs and screen them on two paired Solver-seed assignments."""
import json
import sys

from experiment_bootstrap import (HERE,FAMILIES,get_lock,configure,history,load_engine,evaluation,
                                  candidate,split_summary)
from common import dump,read,sha,digest
from semantic_audit import normalized


def seal(parent,lock):
    ready=read(HERE/'TEACHER_EXIT.json')
    report=read(HERE/'teacher/RESULTS.json')
    if ready['exit_code']!=0 or not ready['model_process_exited'] or report['requests_sha256']!=sha(HERE/'REQUESTS.json'):
        raise RuntimeError('Teacher baseline is incomplete')
    if read(HERE/'WIRE_CPU_CHECKS.json')['status']!='PASS':
        raise RuntimeError('Missing wire CPU receipt')
    requests=read(HERE/'REQUESTS.json')
    log=[json.loads(x) for x in (HERE/'WIRE.jsonl').read_text().splitlines()]
    response=read(HERE/'GLM_RESPONSES.json')
    if response['model']!='glm-5.3' or response['requested']!=lock['glm_requests'] or len(requests)!=lock['glm_requests']:
        raise RuntimeError('Teacher request budget/identity changed')
    cap=lock['glm_output_tokens_per_call']
    rows={f:[] for f in FAMILIES}
    for r,w,g in zip(requests,log,response['slots'],strict=True):
        key=r['key']
        if w['key']!=key or g['key']!=key or w['outbound']!={
            'model':'glm-5.3','input':r['messages'],'max_output_tokens':cap,
            'temperature':.6,'top_p':.95,'stream':False} or digest(r['messages'])!=r['messages_sha256']:
            raise RuntimeError('Teacher wire changed')
        if g.get('http_status')==200 and not g.get('tls_authorized'):
            raise RuntimeError('Teacher TLS not verified')
        text=g.get('text')
        truncated=bool(g.get('truncated'))
        if g['status'] in ('completed','capped_with_text') and isinstance(text,str):
            actual=candidate(r['family'],parent,{'key':key,'text':text,'truncated':truncated})
        else:
            actual={'key':key,'family':r['family'],'status':g['status'],'code':None,'manifest':None,
                    'explicit_noop':False,'truncated':truncated,'ast_changed':False,'parse_errors':[]}
        actual.update(transport_status=g['status'],branch=r['branch'],supervised_text=text,
                      supervised_prompt=r['messages'],target_sha256=digest(text))
        rows[r['family']].append(actual)
        print(key,g['status'],actual['status'],flush=True)
    dump(HERE/'TEACHER_SEAL.json',{'slots':rows,'inputs':{name:sha(HERE/name) for name in
          ('REQUESTS.json','GLM_RESPONSES.json','WIRE.jsonl','teacher/RESULTS.json','collect_teacher.mjs')}})


def run_screen(cfg,lock,out,parent):
    data=read(HERE/'TRAIN_DATA.json')
    frozen=read(HERE/'TEACHER_SEAL.json')
    for name,want in frozen['inputs'].items():
        if sha(HERE/name)!=want:
            raise RuntimeError('Sealed teacher artifact changed: '+name)
    rows=frozen['slots']
    seed=read(HERE/'teacher/RESULTS.json')['seed']
    engine=None
    if any(c['status']=='ok' and not c['explicit_noop'] for q in rows.values() for c in q):
        engine=load_engine(cfg,lock,out,'screen')
        for f,slots in rows.items():
            for row in slots:
                if row['status']=='ok' and not row['explicit_noop']:
                    for split in ('screen','repeat'):
                        row[split]=evaluation(row['code'],f,split,row['key'],data,engine,out)
                        print(row['key'],split,row[split]['mean'],flush=True)
    summary={f:{'candidates':slots,'metrics':{s:split_summary(seed[f][s],slots,s)
                    for s in ('screen','repeat')}} for f,slots in rows.items()}
    return {'families':summary,'seed':seed,'telemetry':engine.final() if engine else {'counts':{}}}


def select(lock):
    """Apply frozen selection rules to the independently executed mechanism review."""
    score=read(HERE/'screen/RESULTS.json')
    audit=read(HERE/'SCREEN_AUDIT.json')
    labels=read(HERE/'SCREEN_REVIEW.json')
    if labels['audit_sha256']!=sha(HERE/'SCREEN_AUDIT.json'):
        raise RuntimeError('Review does not bind to the task executions')
    engine_gate=read(HERE/'SCREEN_EXIT.json')
    if engine_gate['exit_code']!=0 or not engine_gate['model_process_exited']:
        raise RuntimeError('Screen did not complete')
    results=[]
    selected=[]
    groups={}
    seen=set()
    for family,data in score['families'].items():
        eligible_for_reward=[]
        for row in data['candidates']:
            key=row['key']
            info=labels['slots'][key]
            mark=audit['slots'][key]
            if info['source_sha256']!=digest(row['code']) or mark['source_sha256']!=info['source_sha256']:
                raise RuntimeError('Mechanism review source differs')
            outcome={'key':key,'family':family,'stage':mark['earliest_failure'],'accepted':False,'reason':None}
            exec_ok=all(row.get(s,{}).get('runtime_ok') for s in ('screen','repeat'))
            observed=info['mechanism']=='active_solve' and all(
                any(r['trace_status']=='MATCH' for r in mark['tasks'].get(s,[])) for s in ('screen','repeat'))
            proper=row['status']=='ok' and not row['explicit_noop'] and exec_ok and not info['hardcoded']
            if proper:
                eligible_for_reward.append({'key':key,'active_solve':observed,
                     'code_sha256':digest(normalized(row['code'])),
                     'score':[row[s]['mean'] for s in ('screen','repeat')]})
            if row['transport_status']!='completed' or row['truncated']:
                outcome['reason']='incomplete_teacher_response'
            elif not proper:
                outcome['reason']='invalid_runtime_or_task_specific'
            elif not observed:
                outcome['reason']='no_verified_new_solving'
            else:
                outcome['deltas']=[row[s]['mean']-score['seed'][family][s]['mean'] for s in ('screen','repeat')]
                no_regression=all(c['score']>=b['score'] for s in ('screen','repeat') for c,b in
                     zip(row[s]['rows'],score['seed'][family][s]['rows'],strict=True))
                if min(outcome['deltas'])<=0 or not no_regression:
                    outcome['reason']='benefit_gate_not_met'
                else:
                    source=digest(normalized(row['code']))
                    if source in seen:
                        outcome['reason']='duplicate_patch'
                    else:
                        seen.add(source)
                        outcome['accepted']=True
                        selected.append({'key':key,'family':family,'messages':row['supervised_prompt'],
                            'assistant':row['supervised_text'],'target_sha256':row['target_sha256']})
            results.append(outcome)
        varied=False
        if len(eligible_for_reward)==2:
            a,b=eligible_for_reward
            d=[v-w for v,w in zip(a['score'],b['score'])]
            varied=(a['code_sha256']!=b['code_sha256'] and (a['active_solve'] or b['active_solve'])
                    and d[0]*d[1]>0)
        groups[family]={'all_slot_metrics':data['metrics'],'valid_clean_runnable':eligible_for_reward,
            'stable_nonzero_raw_score_order_on_both_assignments':varied}
    dump(HERE/'SELECTION.json',{'selected':selected,'screen':results,'reward_groups':groups,
          'screen_results_sha256':sha(HERE/'screen/RESULTS.json'),'review_sha256':sha(HERE/'SCREEN_REVIEW.json'),
          'forwards_allowed':len(selected)*lock['SFT']['epochs']})
    print('Screened',len(results),'accepted',len(selected),flush=True)


if __name__=='__main__':
    configure()
    _,_,parent,_,_,_=history.inputs()
    lock=get_lock('screen')
    {'seal':lambda:seal(parent,lock),'select':lambda:select(lock)}[sys.argv[1]]()
