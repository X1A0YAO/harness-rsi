"""Verify previous archives, freeze GLM slots, and run the fixed local Solver."""
import argparse
import ast
import json
from pathlib import Path
import subprocess
import sys
import traceback

HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parent/'qwen4b_rg_feedback_ab_v1'
sys.path.insert(0,str(REFERENCE))
from feedback_run import (FAMILIES, UP, PREVIOUS, configure, verified_inputs, verified_artifact,
                          evaluation, GPU, split_summary)
from common import dump, read, sha, digest
from run import candidate


def inputs():
    cfg,data,parent,seed,identity=verified_inputs()
    verified_artifact(REFERENCE, ['PROMPTS.json','CPU_GATE.json','execution/SEALED_BEFORE_SCORING.json',
                                  'execution/RESULTS.json','execution/MODEL_IDENTITY.json','SUMMARY.json'])
    gate=read(REFERENCE/'CPU_GATE.json')
    if gate['status']!='PASS' or gate['prompts_sha256']!=sha(REFERENCE/'PROMPTS.json'):
        raise RuntimeError('B prompts differ from the published CPU receipt')
    old=read(REFERENCE/'execution/RESULTS.json')
    if old['status']!='COMPLETE' or read(REFERENCE/'execution/MODEL_IDENTITY.json')!=identity:
        raise RuntimeError('B model identity does not match fixed Solver')
    ref=old['B']
    for family, item in ref.items():
        for split in ('dev','heldout'):
            if item['metrics'][split]!=split_summary(seed[family]['seed_'+split],item['candidates'],split):
                raise RuntimeError('B slot scores differ from recorded comparison')
    cfg['caps'].update(proposer_requests=0,task_executions=24,solver_requests=48,new_tokens=12288)
    return cfg,data,parent,seed,ref,identity


def prepare(cfg,data):
    for file in HERE.glob('*.py'):
        ast.parse(file.read_text(),filename=str(file))
    check=subprocess.run([sys.executable,str(UP/'scripts/checks/verify_grader_tree.py'),
        '--rg-root',str(PREVIOUS/'vendor/reasoning-gym')],capture_output=True,text=True,timeout=30)
    with (HERE/'OFFICIAL_GRADER_CHECK.log').open('x') as log:
        log.write(check.stdout+check.stderr)
    tree=subprocess.check_output(['git','-C',str(UP),'rev-parse','HEAD'],text=True).strip()
    dirty=subprocess.check_output(['git','-C',str(UP),'-c','core.autocrlf=true',
                                    '-c','core.filemode=false','status','--porcelain','--untracked-files=no'],text=True)
    if check.returncode or cfg['grader_sha16'] not in check.stdout or tree!=cfg['upstream_commit'] or dirty.strip():
        raise RuntimeError('Pinned official evaluation identity not verified')
    requests=[]
    for key,slot in read(REFERENCE/'PROMPTS.json').items():
        name='execution/B_'+key+'_generation.json'
        verified_artifact(REFERENCE,[name])
        sampled=read(REFERENCE/name)
        if (sampled['messages']!=slot['B'] or slot['B_sha256']!=digest(slot['B']) or
                sampled['seed']!=slot['seed'] or sampled['sampling']!=cfg['sampling_defaults']['proposer']):
            raise RuntimeError('B proposal does not use the frozen reference prompt')
        for e in data[slot['family']]['heldout']['entries']:
            if any(e['question'] in m['content'] for m in slot['B']):
                raise RuntimeError('Independent question found in the Proposer request')
        requests.append({'key':key,'family':slot['family'],'branch':slot['branch'],
                         'reference_qwen_seed':slot['seed'],'messages':slot['B'],
                         'messages_sha256':slot['B_sha256'],'reference_prompt_tokens':len(sampled['prompt_ids']),
                         'reference_generated_tokens':len(sampled['completion_ids'])})
    if [r['family'] for r in requests]!=[f for f in FAMILIES for _ in range(3)]:
        raise RuntimeError('Unexpected reference order')
    sample={'status':'capped_or_incomplete_without_text','usage':{'output_tokens':1024},
            'provider_envelope':{'model':'glm-5.3','status':'incomplete','output':[
              {'type':'reasoning','content':[{'text':'never use this'}]},
              {'type':'message','role':'assistant','status':'incomplete',
               'content':[{'type':'output_text','text':'prefix exactly'}]}]}}
    assert reply_text(sample)==('capped_with_text_inferred','prefix exactly',True)
    assert reply_text(dict(sample,usage={'output_tokens':1023}))[1] is None
    assert reply_text(dict(sample,provider_envelope=dict(sample['provider_envelope'],output=[])))[1] is None
    assert reply_text(dict(sample,provider_envelope=dict(sample['provider_envelope'],
                      incomplete_details={'reason':'content_filter'})))[1] is None
    dump(HERE/'REQUESTS.json',requests)
    sources=('collect.mjs','study.py','launch.py','PLAN.md')
    dump(HERE/'CPU_GATE.json',{'status':'PASS','matched_wire_prompt_slots':6,'grader_sha16':cfg['grader_sha16'],
        'requests_sha256':sha(HERE/'REQUESTS.json'),'source_sha256':{n:sha(HERE/n) for n in sources},
        'reference_summary_sha256':sha(REFERENCE/'SUMMARY.json'),'solver_caps':cfg['caps'],
        'glm_requests_cap':6,'glm_output_tokens_cap_per_request':1024,'updates':0,
        'raw_incomplete_assistant_prefix_policy_checked':True})
    print('CPU PASS: six exact archived B prompts, fixed Solver and official grader.',flush=True)


def check_cpu(cfg):
    gate=read(HERE/'CPU_GATE.json')
    if (gate['status']!='PASS' or gate['solver_caps']!=cfg['caps'] or
            gate['requests_sha256']!=sha(HERE/'REQUESTS.json') or
            gate['reference_summary_sha256']!=sha(REFERENCE/'SUMMARY.json') or
            any(sha(HERE/p)!=want for p,want in gate['source_sha256'].items()) or
            read(HERE/'WIRE_CPU_CHECKS.json')['status']!='PASS'):
        raise RuntimeError('CPU gate stale or transport check missing')


def reply_text(response):
    status=response['status']
    text=response.get('text')
    truncated=bool(response.get('truncated'))
    if status in ('completed','capped_with_text') or status!='capped_or_incomplete_without_text':
        return status,text,truncated
    doc=response.get('provider_envelope') or {}
    reasons=(doc.get('finish_reason'),(doc.get('incomplete_details') or {}).get('reason'))
    # Some gateway responses omit the stop reason even after using the entire output
    # budget. Treat the unique assistant message as a capped prefix; do not repair it.
    if (doc.get('model')!='glm-5.3' or doc.get('status')!='incomplete' or doc.get('error')
            or (response.get('usage') or {}).get('output_tokens')!=1024
            or any(r not in (None,'length','max_tokens','max_output_tokens') for r in reasons)):
        return status,text,truncated
    output=doc.get('output') or []
    messages=[m for m in output if m.get('type')=='message']
    if len(messages)!=1 or any(m.get('type') not in ('message','reasoning') for m in output):
        return status,text,truncated
    m=messages[0]
    content=m.get('content') or []
    if (m.get('role')!='assistant' or m.get('phase') not in (None,'final','final_answer')
            or m.get('status') not in ('incomplete','completed') or not content
            or any(c.get('type')!='output_text' or not isinstance(c.get('text'),str) for c in content)):
        return status,text,truncated
    raw=''.join(c['text'] for c in content)
    return ('capped_with_text_inferred',raw,True) if raw.strip() else (status,text,truncated)


def seal(cfg,parent):
    check_cpu(cfg)
    response=read(HERE/'GLM_RESPONSES.json')
    requests=read(HERE/'REQUESTS.json')
    wire=[json.loads(line) for line in (HERE/'WIRE.jsonl').read_text().splitlines()]
    if response['model']!='glm-5.3' or response['requested']!=6 or len(wire)!=6:
        raise RuntimeError('Invalid model or run envelope')
    rows={f:[] for f in FAMILIES}
    for req, sent, result in zip(requests,wire,response['slots'],strict=True):
        key=req['key']
        if sent['key']!=key or result['key']!=key or sent['outbound']!={
                'model':'glm-5.3','input':req['messages'],'max_output_tokens':1024,
                'temperature':.6,'top_p':.95,'stream':False}:
            raise RuntimeError('Transport did not forward exact messages/settings')
        if result.get('http_status')==200 and not result.get('tls_authorized'):
            raise RuntimeError('TLS authorization missing')
        response_status, text, truncated=reply_text(result)
        gen={'key':'GLM_'+key,'text':text,'truncated':truncated}
        if response_status in ('completed','capped_with_text','capped_with_text_inferred') and isinstance(text,str):
            row=candidate(req['family'],parent,gen)
        else:
            row={'key':gen['key'],'family':req['family'],'status':response_status,'code':None,
                 'manifest':None,'parse_errors':[],'explicit_noop':False,'truncated':gen['truncated'],
                 'ast_changed':False}
        row.update(branch=req['branch'],reference_qwen_seed=req['reference_qwen_seed'],
                   transport_status=result['status'],response_status=response_status,response_trace_key=key,
                   sampled_text_sha256=digest(gen['text']) if gen['text'] is not None else None)
        rows[req['family']].append(row)
        print(f'{row["key"]} transport={row["transport_status"]}, applied={row["status"]}',flush=True)
    dump(HERE/'SEALED_BEFORE_SCORING.json',{'slots':rows,'responses_sha256':sha(HERE/'GLM_RESPONSES.json'),
         'wire_sha256':sha(HERE/'WIRE.jsonl'),'requests_sha256':sha(HERE/'REQUESTS.json')})


def gpu(cfg,data,seed,identity):
    check_cpu(cfg)
    frozen=read(HERE/'SEALED_BEFORE_SCORING.json')
    for field,file in [('responses_sha256','GLM_RESPONSES.json'),('wire_sha256','WIRE.jsonl'),
                       ('requests_sha256','REQUESTS.json')]:
        if sha(HERE/file)!=frozen[field]:
            raise RuntimeError('Evidence differs from sealed proposals')
    rows=frozen['slots']
    out=HERE/'execution'
    out.mkdir()
    engine=None
    try:
        if any(r['status']=='ok' and not r['explicit_noop'] for group in rows.values() for r in group):
            engine=GPU(out,cfg)
            if read(out/'MODEL_IDENTITY.json')!=identity:
                raise RuntimeError('Live Solver identity changed')
            for split in ('dev','heldout'):
                for family, slots in rows.items():
                    for row in slots:
                        if row['status']=='ok' and not row['explicit_noop']:
                            row[split]=evaluation(row['code'],family,split,row['key'],data,engine,out)
                            print(f'{row["key"]} {split}={row[split]["mean"]:.3f}',flush=True)
        report={family:{'candidates':slots,'metrics':{s:split_summary(
                seed[family]['seed_'+s],slots,s) for s in ('dev','heldout')}} for family,slots in rows.items()}
        telemetry=engine.final() if engine else {'counts':{k:0 for k in ('model_loads','solver_requests','task_executions',
                       'proposer_requests','new_tokens','external_api_calls','updates','backwards')}}
        dump(out/'RESULTS.json',{'status':'COMPLETE','GLM':report,'telemetry':telemetry})
    except Exception:
        dump(out/'FAILURE.json',{'traceback':traceback.format_exc(),'counts':engine.count if engine else None})
        raise


def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=('cpu','seal','gpu'))
    stage=p.parse_args().stage
    configure()
    cfg,data,parent,seed,ref,identity=inputs()
    if stage=='cpu':
        prepare(cfg,data)
    elif stage=='seal':
        seal(cfg,parent)
    else:
        gpu(cfg,data,seed,identity)


if __name__=='__main__':
    main()
