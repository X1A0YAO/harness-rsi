"""Frozen split preparation and stage-specific Reasoning Gym execution."""
import ast
import json
import sys
import subprocess
import traceback
from pathlib import Path

HERE=Path(__file__).resolve().parent
PAPER=HERE.parent
PRIOR_GLM=PAPER/'glm53_rg_feedback_v1'
sys.path.insert(0,str(PRIOR_GLM))
import study as history
from feedback_run import (FAMILIES, configure, verified_artifact, evaluation, GPU, sampling_for, split_summary,
                          FIXED, UP, PREVIOUS)
from common import dump, read, sha, digest
from run import PARENT, candidate

PARTS={'few':('feedback','score'),'train':('feedback','screen'),'final':('feedback','score')}
BUDGETS={
 'few':{'wall_seconds':1500,'task_executions':24,'solver_requests':40,'proposer_requests':8,'new_tokens':18432},
 'teacher':{'wall_seconds':600,'task_executions':12,'solver_requests':12,'proposer_requests':0,'new_tokens':3072},
 'screen':{'wall_seconds':900,'task_executions':16,'solver_requests':32,'proposer_requests':0,'new_tokens':8192},
 'train':{'wall_seconds':2100,'task_executions':24,'solver_requests':40,'proposer_requests':8,'new_tokens':18432,
          'teacher_forwards':16,'updates':16,'backwards':16},
}
SEEDS={'few':{'maze':[4301,4302],'count_primes':[4311,4312]},
       'teacher':{'maze':[None,None],'count_primes':[None,None]},
       'final':{'maze':[4401,4402],'count_primes':[4411,4412]}}


def questions(node):
    if isinstance(node,dict):
        if isinstance(node.get('question'),str):
            yield node['question']
        for value in node.values():
            yield from questions(value)
    elif isinstance(node,list):
        for value in node:
            yield from questions(value)


def message(family, parent, report, entries, index):
    from harness_evolve.evolve import StructuredProposer
    lines=['Public execution feedback on the Seed harness (dev split).',
           f'Full-credit answers: {report["perfect"]}/{len(entries)}.']
    for i,(r,e) in enumerate(zip(report['rows'],entries,strict=True),1):
        lines.append(f'### Dev item {i}\nQuestion:\n{e["question"]}\n'
                     f'Seed Solver output:\n{r["answer"]}\nPatched grader score: {r["score"]}')
    system,user=StructuredProposer._propose_prompts(None,True,'\n\n'.join(lines),'H001',
             {'score_primary':report['mean']},family,
             {'size':len(entries),'thinking':False,'eval_k':1,'scoring_mode':'raw'},parent,index,2)
    return [{'role':'system','content':system},{'role':'user','content':user}]


def demos():
    verified_artifact(PRIOR_GLM,['GLM_RESPONSES.json','SEALED_BEFORE_SCORING.json','execution/RESULTS.json','PATH_AUDIT.json'])
    result=read(PRIOR_GLM/'execution/RESULTS.json')['GLM']['count_primes']['candidates']
    replies=read(PRIOR_GLM/'GLM_RESPONSES.json')['slots']
    selected=[]
    for i in (2,3):
        row=result[i-1]
        reply=replies[3+i-1]
        if row['status']!='ok' or any(row[s]['perfect']!=2 for s in ('dev','heldout')):
            raise RuntimeError('Prior GLM example no longer verified')
        if reply['status']!='completed' or digest(reply['text'])!=row['sampled_text_sha256']:
            raise RuntimeError('Prior demo reply hash mismatch')
        selected.append({'slot':row['key'],'family':'count_primes','text':reply['text']})
    return selected


def with_demos(target, examples):
    header=('Worked examples of complete edits for count_primes. These are separate alternative patches '
            'to the same Seed Harness shown in the target. Read the target task and public feedback below.\n\n')
    examples_text='\n\n'.join(f'<worked_example index="{i}">\n{e["text"]}\n</worked_example>'
                              for i,e in enumerate(examples,1))
    return [target[0].copy(),dict(target[1],content=header+examples_text+'\n\n'+target[1]['content'])]


def prepare(cfg,identity):
    import reasoning_gym
    for path in HERE.glob('*.py'):
        ast.parse(path.read_text(),filename=str(path))
    check=subprocess.run([sys.executable,str(UP/'scripts/checks/verify_grader_tree.py'),'--rg-root',
         str(PREVIOUS/'vendor/reasoning-gym')],capture_output=True,text=True,timeout=30)
    (HERE/'OFFICIAL_GRADER_CHECK.log').write_text(check.stdout+check.stderr)
    tree=subprocess.check_output(['git','-C',str(UP),'rev-parse','HEAD'],text=True).strip()
    dirty=subprocess.check_output(['git','-C',str(UP),'-c','core.autocrlf=true','-c','core.filemode=false',
                                    'status','--porcelain','--untracked-files=no'],text=True)
    if tree!=cfg['upstream_commit'] or dirty.strip() or check.returncode or cfg['grader_sha16'] not in check.stdout:
        raise RuntimeError('Pinned official code/grader unavailable')
    old=sorted(p for p in PAPER.glob('*/*DATA.json') if p.parent!=HERE)
    seen={q for path in old for q in questions(read(path))}
    counts={}
    declined=[]
    for phase_index,(phase,names) in enumerate(PARTS.items()):
        data={}
        for f,family in enumerate(FAMILIES):
            data[family]={}
            for p,part in enumerate(names):
                start=20261119001+1000*phase_index+100*f+20*p
                for offset in range(16):
                    sid=start+100000*offset
                    dataset=reasoning_gym.create_dataset(family,seed=sid,size=2)
                    entries=json.loads(json.dumps([dataset[i] for i in range(2)],allow_nan=False))
                    proposed={e['question'] for e in entries}
                    if len(proposed)==2 and proposed.isdisjoint(seen):
                        break
                    declined.append({'phase':phase,'family':family,'split':part,'seed':sid})
                else:
                    raise RuntimeError('Pre-inference overlap scan exhausted')
                seen.update(proposed)
                seed=600000+10000*phase_index+1000*f+100*p
                data[family][part]={'seed':sid,'entries':entries,'solver_seeds':[seed,seed+20]}
                if part=='screen':
                    data[family]['repeat']={'seed':sid,'entries':entries,'solver_seeds':[seed+300,seed+320]}
        dump(HERE/(phase.upper()+'_DATA.json'),data)
        counts[phase]=8
    dump(HERE/'DEMOS.json',demos())
    locks=['PLAN.md','launch.py','experiment_bootstrap.py','FEW_DATA.json','TRAIN_DATA.json','FINAL_DATA.json','DEMOS.json']
    dump(HERE/'FROZEN.json',{'status':'PASS','data_counts':counts,'archived_data_lists_checked':len(old),
          'prescore_overlap_seed_rejections':declined,
          'budgets':BUDGETS,'seeds':SEEDS,'identity':identity,
          'sha256':{n:sha(HERE/n) for n in locks},'glm_requests':4,'glm_output_tokens_per_call':1536,
          'SFT':{'epochs':4,'lr':.0001,'r':8,'alpha':16,'max_completion_tokens':1536,'max_updates':16}})
    print('CPU freeze PASS: 24 new questions; 2 validated examples; all stage budgets locked.',flush=True)


def get_lock(stage):
    lock=read(HERE/'FROZEN.json')
    for name,want in lock['sha256'].items():
        if sha(HERE/name)!=want:
            raise RuntimeError('Frozen input changed: '+name)
    if stage not in lock['budgets']:
        raise RuntimeError('Unknown stage')
    return lock


def load_engine(cfg,lock,out,stage,engine_class=GPU):
    cfg['caps'].update(lock['budgets'][stage])
    model=engine_class(out,cfg)
    if read(out/'MODEL_IDENTITY.json')!=lock['identity']:
        raise RuntimeError('Base model/quant artifacts differ from previous Solver')
    return model


def sample_arms(engine,out,data,base_feedback,parent,arms,examples,proposal_seeds,score_seed=None):
    all_rows={a:{f:[] for f in FAMILIES} for a in arms}
    for family, seeds in proposal_seeds.items():
        for i,seed in enumerate(seeds,1):
            base=message(family,parent,base_feedback[family],data[family]['feedback']['entries'],i)
            for arm in arms:
                messages=with_demos(base,examples) if arm=='few_shot' else base
                if arm=='few_shot' and not messages[1]['content'].endswith(base[1]['content']):
                    raise RuntimeError('Few-shot target section was altered')
                tokens=lambda x:engine.tokenizer.apply_chat_template(x,tokenize=True,add_generation_prompt=True,
                               enable_thinking=False)
                full=engine.tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,
                                                           enable_thinking=False)
                if (base[1]['content'] not in full or parent not in full or
                    (arm=='few_shot' and any(e['text'] not in full for e in examples))):
                    raise RuntimeError('Submitted input lost source, feedback or demo')
                for e in data[family]['score']['entries']:
                    if e['question'] in full:
                        raise RuntimeError('Score question exposed to Proposer')
                tag=f'{arm}_{family}_{i}'
                if hasattr(engine,'arm'):
                    engine.arm=arm
                gen=engine.generate(messages,'proposer',seed,tag,sampling_for('proposer',{}))
                if gen['prompt_ids']!=tokens(messages):
                    raise RuntimeError('Rendered proposer input changed')
                row=candidate(family,parent,gen)
                row.update(proposer_seed=seed,branch=i,tokenized_source_and_feedback_verified=True,
                           input_tokens=len(gen['prompt_ids']),additional_demo_tokens=len(gen['prompt_ids'])-len(tokens(base)),
                           new_tokens=len(gen['completion_ids']))
                all_rows[arm][family].append(row)
                dump(out/(tag+'_candidate.json'),row)
                print(tag,row['status'],row['new_tokens'],flush=True)
    dump(out/'SEALED_BEFORE_SCORE.json',all_rows)
    if score_seed is None:
        score_seed={f:evaluate_seed(parent,f,'score',data,engine,out) for f in FAMILIES}
    for arm, families in all_rows.items():
        for family, rows in families.items():
            for row in rows:
                if row['status']=='ok' and not row['explicit_noop']:
                    row['score']=evaluation(row['code'],family,'score',row['key'],data,engine,out)
                    print(row['key'],'score',row['score']['mean'],flush=True)
    summary={a:{f:{'candidates':r,'metrics':split_summary(score_seed[f],r,'score')}
                for f,r in arows.items()} for a,arows in all_rows.items()}
    return {'arms':summary,'seed':score_seed,'feedback':base_feedback}


def evaluate_seed(parent,family,split,data,engine,out):
    x=evaluation(parent,family,split,'seed',data,engine,out)
    if not x['runtime_ok'] or any(r['solver_calls']!=1 for r in x['rows']):
        raise RuntimeError('Seed evaluation failed')
    return x


def run_few(cfg,lock,out,parent):
    engine=load_engine(cfg,lock,out,'few')
    data=read(HERE/'FEW_DATA.json')
    base={f:evaluate_seed(parent,f,'feedback',data,engine,out) for f in FAMILIES}
    result=sample_arms(engine,out,data,base,parent,('base','few_shot'),read(HERE/'DEMOS.json'),
                        lock['seeds']['few'])
    result['telemetry']=engine.final()
    return result


def prepare_teacher(cfg,lock,out,parent):
    engine=load_engine(cfg,lock,out,'teacher')
    data=read(HERE/'TRAIN_DATA.json')
    baselines={f:{s:evaluate_seed(parent,f,s,data,engine,out) for s in ('feedback','screen','repeat')} for f in FAMILIES}
    planned=[]
    for f in FAMILIES:
        for i in (1,2):
            prompt=message(f,parent,baselines[f]['feedback'],data[f]['feedback']['entries'],i)
            if any(e['question'] in prompt[1]['content'] for e in data[f]['screen']['entries']):
                raise RuntimeError('Screen question got into the teacher request')
            planned.append({'key':f'teacher_{f}_{i}','family':f,'branch':i,'messages':prompt,
                            'messages_sha256':digest(prompt)})
    dump(HERE/'REQUESTS.json',planned)
    return {'seed':baselines,'requests_sha256':sha(HERE/'REQUESTS.json'),'telemetry':engine.final()}


def main():
    stage=sys.argv[1]
    configure()
    cfg,_,parent,_,_,identity=history.inputs()
    if stage=='cpu':
        prepare(cfg,identity)
        return
    lock=get_lock(stage)
    out=HERE/stage
    out.mkdir()
    try:
        if stage=='few':
            result=run_few(cfg,lock,out,parent)
        elif stage=='teacher':
            result=prepare_teacher(cfg,lock,out,parent)
        elif stage=='screen':
            from teacher_screen import run_screen
            result=run_screen(cfg,lock,out,parent)
        else:
            from supervised import train_and_evaluate
            result=train_and_evaluate(cfg,lock,out,parent)
        dump(out/'RESULTS.json',result)
    except Exception:
        dump(out/'FAILURE.json',{'traceback':traceback.format_exc()})
        raise


if __name__=='__main__':
    main()
