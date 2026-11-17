"""Frozen small paired experiment; source-code interventions, no menu actions."""
import ast,dataclasses,math,os,time
from common import B,UP,dump,append,read,digest
from executor import evaluate

def realise(text,parent):
    from he_rl.proposer_io import parse_proposal
    from he_rl.reward.validity import static_check
    parsed=parse_proposal(text,parent,edit_parser={'strip_think':False,'dedup_blocks':False})
    status=parsed.status;detail=''
    if status=='ok':
        valid,status,detail=static_check(parsed.candidate_code,parent_code=parent)
    return parsed,status,detail

def messages(family,parent,feedback,entries):
    from he_rl.proposer_io import build_revision_messages
    public=[{'id':f'{family}_feedback_{i}','question':e['question'],'execution':r} for i,(e,r) in enumerate(zip(entries,feedback['per_item']))]
    evidence='Public execution feedback on separate support questions:\n\n'+'\n\n'.join(
        f'### {r["id"]}\nQuestion:\n{r["question"]}\nSolver output:\n{r["execution"].get("answer", "")}\nGrader score: {r["execution"].get("score",0)}' for r in public)
    return build_revision_messages(task_family=family,task_config={'size':2,'seed':2026111701,'thinking':False,'eval_k':1,'scoring_mode':'raw'},
        parent_code=parent,parent_score=feedback['solver_score'],evidence=evidence)

def candidate(engine,prompt,parent,family,entries,out,key,seed):
    from he_rl.reward.episode import ladder_reward
    generation=engine.generate(prompt,'proposer',seed,key)
    parsed,status,detail=realise(generation['text'],parent)
    report={'status':status,'solver_score':0.,'n_total':0,'n_err':0,'per_item':[]}
    if status=='ok':report=evaluate(parsed.candidate_code,family,entries,engine,out,key,2026111703)
    reward=ladder_reward(report['status'],report['solver_score'],n_total=report['n_total'],n_err=report['n_err'])
    row={'key':key,'family':family,'status':report['status'],'reward':reward,'solver_score':report['solver_score'],
         'manifest':parsed.manifest,'explicit_noop':parsed.explicit_noop,'n_blocks':parsed.n_blocks,
         'parse_errors':parsed.errors,'static_detail':detail,'evaluation':report,'truncated':generation['truncated'],
         'code':parsed.candidate_code,'generation_file':key+'_generation.json'}
    row['program_ast_changed']=bool(status=='ok' and parsed.candidate_code is not None and ast.dump(ast.parse(parsed.candidate_code))!=ast.dump(ast.parse(parent)))
    dump(out/(key+'_candidate.json'),row)
    if parsed.candidate_code is not None:(out/(key+'_candidate.py')).write_text(parsed.candidate_code)
    return row,generation

def gradient_gate(engine,rows,method,out):
    import torch
    from objectives import advantages
    from train_group import teacher_logps
    a=advantages([r.reward for r in rows],method)
    if not torch.count_nonzero(a):return {'status':'NOT_RUN_ZERO_ADVANTAGE'}
    index=int((a!=0).nonzero()[0]);row=rows[index];vectors=[]
    before=engine.adapter_sha()
    for repeat in range(2):
        engine.model.zero_grad(set_to_none=True)
        with engine.roles.use('proposer',grad=True):
            engine.add('teacher_forwards');lp=teacher_logps(engine.model,row)
            old=torch.tensor(row.old_logps,device=lp.device)
            error=float((lp.detach()-old).abs().max())
            if error>5e-3:raise RuntimeError('Gradient gate behavior probability mismatch')
            if method=='grpo':
                ratio=(lp-old).clamp(-20,20).exp()
                terms=torch.maximum(-a[index]*ratio,-a[index]*ratio.clamp(.8,1.2))
                if a[index]<0:terms=torch.minimum(-a[index]*torch.full_like(terms,3.),terms)
                value=terms.sum()/sum(len(r.completion_ids) for r in rows)
            else:value=-a[index]*lp.sum()/len(rows)
            engine.add('backwards');value.backward()
            v=torch.cat([p.grad.detach().flatten().float().cpu() for p in engine.params])
            if not torch.isfinite(v).all() or float(v.double().norm())<=0:raise RuntimeError('Gradient gate finite/nonzero failure')
            vectors.append(v)
    diff=float((vectors[0]-vectors[1]).double().norm()/vectors[0].double().norm());cos=float(torch.nn.functional.cosine_similarity(vectors[0].double(),vectors[1].double(),dim=0))
    if diff>1e-3 or cos<.999999 or engine.adapter_sha()!=before:raise RuntimeError('Gradient repeatability gate failure')
    engine.model.zero_grad(set_to_none=True)
    torch.save(vectors,out/'real_reward_gate_gradients.pt')
    return {'status':'PASS','method':method,'candidate_index':index,'relative_L2':diff,'cosine':cos,'max_behavior_logp_error':error,'optimizer_updates':0}

def run(engine,out):
    from train_group import Rollout,GroupTrainer
    from fixed_tools import MAZE,COUNT_PRIMES
    cfg=read(B/'CONFIG.json');os.environ.update(cfg['prompt_environment']);data=read(B/'DATA.json')
    parent=(UP/'harness_evolve/seeds/reasoning_gym_baseline.py').read_text()
    feedback={};baselines={};initial=[];prompts={};fixed={};repeats={}
    for family in ('maze','count_primes'):
        feedback[family]=evaluate(parent,family,data[family]['feedback']['entries'],engine,out,'feedback_'+family,2026111701)
        baselines[family]=evaluate(parent,family,data[family]['heldout']['entries'],engine,out,'seed_heldout_'+family,2026111703)
        prompts[family]=messages(family,parent,feedback[family],data[family]['feedback']['entries'])
        # No hidden heldout scores in prompts or training-cache creation.
        dump(out/('prompt_'+family+'.json'),prompts[family])
        fixed[family]=evaluate(MAZE if family=='maze' else COUNT_PRIMES,family,data[family]['heldout']['entries'],engine,out,'fixed_tool_'+family,2026111703)
        repeats[family]=evaluate(parent,family,data[family]['heldout']['entries'],engine,out,'seed_repeat_'+family,2026112703)
        for i in range(2):
            row,_=candidate(engine,prompts[family],parent,family,data[family]['heldout']['entries'],out,f'untrained_{family}_{i}',4200+i)
            initial.append(row)
    result={'kind':'ADAPTED_PILOT_NOT_ORIGINAL_REPRODUCTION','seed_baseline':baselines,'fixed_tool':fixed,'seed_repeat':repeats,
            'untrained':initial,'training':{},'trained_evaluation':{},'two_step':'NOT_RUN: matched one/two-step comparison needs >=8 further task executions; reserve is <=4 after planned controls.'}
    if not any(r['status']=='ok' and not r['explicit_noop'] and r['program_ast_changed'] for r in initial):
        result['stop']='NO_REAL_GENERATED_RUNNABLE_NONNOOP_PATCH';dump(out/'RESULTS.json',result);return result
    group_snapshots={};gate_done=False
    for method in ('grpo','rloo'):
        engine.reset();before=engine.adapter_sha();rows=[];candidates=[]
        for i in range(4):
            row,generation=candidate(engine,prompts['maze'],parent,'maze',data['maze']['train_reward']['entries'],out,f'{method}_train_{i}',4242+i)
            item=Rollout(generation['prompt_ids'],generation['completion_ids'],generation['supports'],generation['old_logps'],row['reward'],before,generation['truncated'],policy_context_sha256=engine.context_sha).seal()
            rows.append(item);candidates.append(row)
        dump(out/(method+'_ROLLOUT_CACHE.json'),[dataclasses.asdict(x) for x in rows])
        # Same initial policy, prompt and paired random seeds MUST produce the same candidates/rewards.
        paired=[{'completion_ids':r.completion_ids,'reward':r.reward,'parameter_sha256':r.parameter_sha256} for r in rows]
        group_snapshots[method]=paired
        if method=='rloo' and paired!=group_snapshots['grpo']:raise RuntimeError('Paired initial group mismatch')
        if not gate_done and any(r.reward!=rows[0].reward for r in rows):
            dump(out/'REAL_GRADIENT_GATE.json',gradient_gate(engine,rows,method,out));gate_done=True
        opt=engine.optimizer()
        def before_update():
            engine.guard()
            if engine.count['updates']>=2:raise RuntimeError('Global optimizer budget exhausted')
        trainer=GroupTrainer(engine.model,engine.roles,opt,context_sha=engine.context_sha,hooks={
            'teacher':lambda:engine.add('teacher_forwards'),'backward':lambda:engine.add('backwards'),
            'before_update':before_update,'update':lambda:engine.add('updates')})
        summary=trainer.update(rows,method);summary['candidates']=candidates
        result['training'][method]=summary
        engine.torch.save({'adapter':[p.detach().cpu().clone() for p in engine.params],'optimizer':opt.state_dict(),'summary':summary},out/(method+'_terminal_adapter_optimizer.pt'))
        dump(out/(method+'_TRAINING.json'),summary)
        if not summary['updated']:
            result['trained_evaluation'][method]={'status':'NOT_RUN_ZERO_UPDATES','adapter_equal_initial':engine.adapter_sha()==before}
            continue
        # Fixed number of independent proposals; no oracle selection of best heldout candidate.
        result['trained_evaluation'][method]=[]
        for family in ('maze','count_primes'):
            for i in range(2):
                row,_=candidate(engine,prompts[family],parent,family,data[family]['heldout']['entries'],out,f'{method}_eval_{family}_{i}',4200+i)
                result['trained_evaluation'][method].append(row)
    if not engine.count['updates']:result['stop']='ALL_TRAINING_GROUPS_ZERO_ADVANTAGE_NO_LEARNING'
    dump(out/'RESULTS.json',result)
    return result
