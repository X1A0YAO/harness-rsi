"""Independent code subprocess and parent-side original grader/reward."""
import json,os,selectors,signal,subprocess,time
from common import B,PY,dump,append,digest

def execute(code,question,engine,seed,out,key,timeout=120):
    if hasattr(engine,'task'):engine.task(key)
    out.mkdir(parents=True,exist_ok=True)
    env={k:os.environ[k] for k in ('PATH','LANG','LC_ALL') if k in os.environ}
    env.update(CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONHASHSEED='0',
               HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    started=time.monotonic();events=[];sel=selectors.DefaultSelector()
    with (out/(key+'.stderr')).open('x') as err:
        p=subprocess.Popen([str(PY),str(B/'harness_child.py')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
            stderr=err,text=True,bufsize=1,env=env,start_new_session=True)
        try:
            p.stdin.write(json.dumps({'code':code,'question':question,'timeout_s':timeout})+'\n');p.stdin.flush()
            sel.register(p.stdout,selectors.EVENT_READ)
            result=None
            while time.monotonic()-started<timeout+5:
                engine.guard()
                if not sel.select(min(1.,timeout+5-(time.monotonic()-started))):continue
                line=p.stdout.readline()
                if not line:break
                if not line.startswith('@RPC@'):raise RuntimeError('Malformed executor RPC')
                event=json.loads(line[5:]);events.append(event)
                if event['kind']=='solver':
                    text=engine.solver(event['messages'],event['kwargs'],seed+len(events)-1,key)
                    p.stdin.write(json.dumps({'content':text})+'\n');p.stdin.flush()
                elif event['kind']=='result':result=event;break
                else:raise RuntimeError('Unknown executor RPC kind')
            if result is None:result={'kind':'result','status':'runtime_err','error':'child timeout/EOF','calls':sum(x['kind']=='solver' for x in events)}
            if p.poll() is None:
                try:p.wait(timeout=2)
                except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGTERM);p.wait(timeout=2)
            result.update(elapsed_s=time.monotonic()-started,child_returncode=p.returncode)
            dump(out/(key+'.json'),{'public_input':{'code_sha256':digest(code),'question':question},'events':events,'verdict':result})
            return result
        finally:
            sel.close()
            if p.poll() is None:
                os.killpg(p.pid,signal.SIGKILL);p.wait(timeout=2)

def evaluate(code,family,entries,engine,out,key,seed):
    import reasoning_gym
    from reasoning_gym.utils import extract_answer
    dataset=reasoning_gym.create_dataset(family,size=2,seed=2026111701)
    scores=[];records=[];errors=0;load_error=False
    for i,entry in enumerate(entries):
        result=execute(code,entry['question'],engine,seed+1000*i,out,f'{key}_{i}')
        if result['status']!='ok':
            score=0.;errors+=1;load_error|=result['status']=='load_err'
            text='';rg_answer=None
        else:
            text=result['result'].get('answer','')
            if not isinstance(text,str):text=''
            rg_answer=extract_answer(text)
            score=float(dataset.score_answer(answer=rg_answer if rg_answer is not None else text,entry=entry))
            if not 0<=score<=1:raise RuntimeError('Invalid grader range')
        scores.append(score);records.append({'index':i,'score':score,'tagged':rg_answer is not None,'answer':text,'execution_status':result['status']})
    status='load_err' if load_error and errors==len(entries) else ('all_failed' if errors==len(entries) else 'ok')
    report={'status':status,'solver_score':sum(scores)/len(scores),'n_err':errors,'n_total':len(scores),
            'successes':sum(s==1 for s in scores),'per_item':records,'family':family,'key':key}
    dump(out/(key+'_scores.json'),report)
    return report
