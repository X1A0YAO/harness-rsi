"""Compare GLM with archived frozen Base/SFT using the exact final split."""
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
BOOT = HERE.parent/'proposer_bootstrap_v1'
sys.path.insert(0,str(BOOT))
from experiment_bootstrap import (history, FAMILIES, UP, PREVIOUS, configure, verified_artifact,
                                  evaluation, GPU, split_summary, candidate)
from common import read, dump, sha, digest

CAPS = {'model_loads':1,'wall_seconds':1500,'proposer_requests':0,'task_executions':8,
        'solver_requests':16,'new_tokens':4096,'updates':0,'backwards':0,'external_api_calls':0}


def setup():
    configure()
    cfg,_,parent,_,_,identity=history.inputs()
    refs=['FINAL_DATA.json','FROZEN.json','train/RESULTS.json','train/MODEL_IDENTITY.json',
          'train/TRAINING_SEALED.json','TRAIN_REVIEW.json','TRAIN_AUDIT.json',
          'TRAIN_EXIT.json']
    verified_artifact(BOOT,refs)
    data=read(BOOT/'FINAL_DATA.json')
    baseline=read(BOOT/'train/RESULTS.json')
    stamp=read(BOOT/'TRAIN_EXIT.json')
    if (stamp['exit_code'] or not stamp['model_process_exited'] or
        read(BOOT/'train/MODEL_IDENTITY.json')!=identity or
        read(BOOT/'train/TRAINING_SEALED.json')['score_data_sha256']!=sha(BOOT/'FINAL_DATA.json')):
        raise RuntimeError('Archived final evaluation identity differs')
    cfg['caps'].update(CAPS)
    return cfg,data,parent,baseline,identity


def prepare(cfg,data,parent,baseline):
    grader=subprocess.run([sys.executable,str(UP/'scripts/checks/verify_grader_tree.py'),
        '--rg-root',str(PREVIOUS/'vendor/reasoning-gym')],capture_output=True,text=True,timeout=30)
    (HERE/'OFFICIAL_GRADER_CHECK.log').write_text(grader.stdout+grader.stderr)
    if grader.returncode or cfg['grader_sha16'] not in grader.stdout:
        raise RuntimeError('Grader identity failed')
    slots=[]
    for f in FAMILIES:
        for i in (1,2):
            tail=f'{f}_{i}_generation.json'
            names=[f'train/{arm}_{tail}' for arm in ('base','sft')]
            verified_artifact(BOOT,names)
            a,b=(read(BOOT/n) for n in names)
            if any(a[k]!=b[k] for k in ('messages','seed','sampling','prompt_ids')):
                raise RuntimeError('Base/SFT inputs differ')
            if a['sampling']!=cfg['sampling_defaults']['proposer'] or parent not in a['messages'][1]['content']:
                raise RuntimeError('Prior prompt/sample defaults changed')
            text='\n'.join(m['content'] for m in a['messages'])
            if 'Worked examples of complete edits' in text or any(
                e['question'] in text for family in data.values() for e in family['score']['entries']):
                raise RuntimeError('Final item or few-shot examples present')
            for e,r in zip(data[f]['feedback']['entries'],baseline['feedback'][f]['rows'],strict=True):
                if e['question'] not in text or r['answer'] not in text:
                    raise RuntimeError('Archived feedback not in prompt')
            slots.append({'key':f'{f}_{i}','family':f,'branch':i,'qwen_seed':a['seed'],
                          'messages':a['messages'],'messages_sha256':digest(a['messages'])})
    dump(HERE/'REQUESTS.json',slots)
    dump(HERE/'CPU_GATE.json',{'status':'PASS','requests_sha256':sha(HERE/'REQUESTS.json'),
        'data_sha256':sha(BOOT/'FINAL_DATA.json'),'matched_prompt_pairs':4,'caps':CAPS,
        'sources':{n:sha(HERE/n) for n in ('collect.mjs','launch.py','compare_final.py')}})
    print('CPU PASS: four exact pairs, fixed grader, independent items excluded.',flush=True)


def gate():
    g=read(HERE/'CPU_GATE.json')
    if (g['status']!='PASS' or g['requests_sha256']!=sha(HERE/'REQUESTS.json') or g['caps']!=CAPS
       or g['data_sha256']!=sha(BOOT/'FINAL_DATA.json') or read(HERE/'WIRE_CPU_CHECKS.json')['status']!='PASS'
       or any(sha(HERE/n)!=s for n,s in g['sources'].items())):
        raise RuntimeError('CPU gate does not match live inputs')


def seal(parent):
    gate()
    replies=read(HERE/'GLM_RESPONSES.json')
    wire=[json.loads(x) for x in (HERE/'WIRE.jsonl').read_text().splitlines()]
    if replies['model']!='glm-5.3' or replies['requested']!=4:
        raise RuntimeError('Unexpected GLM budget/model')
    roster={f:[] for f in FAMILIES}
    for slot,request,result in zip(read(HERE/'REQUESTS.json'),wire,replies['slots'],strict=True):
        if slot['key']!=request['key'] or slot['key']!=result['key'] or request['outbound']!={
            'model':'glm-5.3','input':slot['messages'],'max_output_tokens':1024,
            'temperature':.6,'top_p':.95,'stream':False}:
            raise RuntimeError('Request mismatch')
        if result.get('http_status')==200 and not result.get('tls_authorized'):
            raise RuntimeError('TLS validation failed')
        status,text,truncated=history.reply_text(result)
        key='glm_'+slot['key']
        if isinstance(text,str) and status in ('completed','capped_with_text','capped_with_text_inferred'):
            row=candidate(slot['family'],parent,{'key':key,'text':text,'truncated':truncated})
        else:
            row={'key':key,'family':slot['family'],'code':None,'status':status,'explicit_noop':False,
                 'manifest':None,'parse_errors':[],'truncated':truncated,'ast_changed':False}
        row.update(branch=slot['branch'],qwen_seed=slot['qwen_seed'],response_status=status,
                   response_text_sha256=digest(text),transport=result['status'])
        roster[slot['family']].append(row)
        print(key,status,row['status'],row['parse_errors'],flush=True)
    dump(HERE/'SEALED_BEFORE_SCORING.json',{'slots':roster,'hashes':{n:sha(HERE/n)
        for n in ('REQUESTS.json','GLM_RESPONSES.json','WIRE.jsonl')}})


def gpu(cfg,data,baseline,identity):
    gate()
    sealed=read(HERE/'SEALED_BEFORE_SCORING.json')
    if any(sha(HERE/n)!=s for n,s in sealed['hashes'].items()):
        raise RuntimeError('Proposals changed after sealing')
    roster=sealed['slots']
    out=HERE/'execution'
    out.mkdir()
    engine=None
    if any(r['status']=='ok' and not r['explicit_noop'] for rows in roster.values() for r in rows):
        engine=GPU(out,cfg)
        if read(out/'MODEL_IDENTITY.json')!=identity:
            raise RuntimeError('Live Solver is not the frozen reference')
        for f,rows in roster.items():
            for row in rows:
                if row['status']=='ok' and not row['explicit_noop']:
                    row['score']=evaluation(row['code'],f,'score',row['key'],data,engine,out)
                    print(row['key'],'scores',[x['score'] for x in row['score']['rows']],flush=True)
    report={f:{'candidates':rows,'metrics':split_summary(baseline['seed'][f],rows,'score')} for f,rows in roster.items()}
    dump(out/'RESULTS.json',{'families':report,'telemetry':engine.final() if engine else
        {'counts':{'model_loads':0,'solver_requests':0,'task_executions':0,'updates':0}}})


if __name__=='__main__':
    cfg,data,parent,baseline,identity=setup()
    action=sys.argv[1]
    if action=='cpu':
        prepare(cfg,data,parent,baseline)
    elif action=='seal':
        seal(parent)
    elif action=='gpu':
        gpu(cfg,data,baseline,identity)
    else:
        raise ValueError(action)
