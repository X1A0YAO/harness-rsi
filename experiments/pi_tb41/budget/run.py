from bridge import *
import fcntl,uuid
P=Path(os.environ["PI_RSI_FROZEN_ARCHIVE"])
h0=read(D.parents[2]/"local/pi/tb41/H0.json")
h=digest(h0)
def put(path,v):
    with path.open('x') as fp:fp.write(dump(v)+'\n')
def emit(event,**v):
    s=dump(dict(timestamp=time.time(),event=event,**v))
    with (D/'ledger.jsonl').open('a') as f:f.write(s+'\n')
    print(s,flush=True)
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def plan():
    need(read(P/"complete.json")["committed"]==10 and read(D/"stability/pass.json")['complete']==8,"prerequisite")
    need(h==digest(read(P/'r000/retained.json')) and (P/'delivery.sha256').exists(),"H0")
    old=read(P/'r001/plan.json')
    qs=list(dict.fromkeys(old['A']['tasks']+old['B']['tasks']))
    assert len(qs)==6
    arms=[8,16,32];schedule=[];tasks={};images=read(P/'images.json')
    for i,q in enumerate(qs):
        j=read(P/f'receipts/r001/feedback-{q}-{h[:20]}/job.json')
        need(h==j["source"] and j["seed"]==seed(42,2,'feedback',q),'identity')
        record=read(P/'resources.json')['tasks'][q]
        task=Path(os.environ['TB41_ROOT'])/q
        for ref in images[q]:
            tag,identity=ref.split('@')
            need(subprocess.check_output(['docker','image','inspect',tag,'--format','{{.Id}}'],text=True).strip()==identity,"wrong image "+tag)
        tasks[q]=dict(seed=j['seed'],images=images[q],multi=record['multi_container'],task_toml=sha(task/'task.toml'),instruction=sha(task/'instruction.md'))
        for k in arms[i%3:]+arms[:i%3]:schedule.append([q,k])
    assert sum(k for q,k in schedule)==336 and len(set(tuple(x) for x in schedule))==18
    return dict(id=D.name,source=h,revision=read(P/'config.json')['harness']['revision'],model="glm-5.4",solver="frozen",trainable=False,tasks=tasks,schedule=schedule,pi_sha=sha(HOME/"probe/pi-runtime.tar"),files={f:sha(D/f) for f in ['gateway.mjs','probe.py','bridge.py','hook.mjs','listen.mjs','offline.yaml','internal.yaml','preflight.json','run.py']},limits=dict(total=18,calls=336,per_trajectory_tokens=32768,per_call=8192,total_output=589824,per_trajectory_seconds=3100),selection="both groups from earliest scheduled r001 with stable dedup; cyclic Latin order across tasks",criteria="binary official score on fresh runs; compare complete common rows; no imputation; no ambiguous retries. Stop comparison for any loss of gateway stability.")
def one(contract,q,k):
    folder=D/'receipts'/q/f'calls{k}'
    if (folder/'receipt.json').exists():
        r=read(folder/'receipt.json')
        need(r['task']==q and r['cap']==k and r['source']==h and r['seed']==contract['tasks'][q]['seed'],'cache identity')
        return
    folder.mkdir(parents=True,exist_ok=False)
    j=dict(task=q,source=h,files=h0,seed=contract['tasks'][q]['seed'],pi_revision=contract['revision'],solver=dict(snapshot="glm-5.4",calls=k,tokens=32768,timeout=3200))
    put(folder/'job.json',j)
    (folder/'agent-loop.js').write_text(h0[TARGET])
    run="h0-budget-"+uuid.uuid4().hex[:16]
    out=HOME/'budget-h0-jobs'
    env=dict(os.environ,PI_JOB=str(folder),PYTHONPATH=str(D)+":"+str(D.parents[2]))
    task=Path(os.environ["TB41_ROOT"])/q
    need(sha(task/'task.toml')==contract['tasks'][q]['task_toml'] and sha(task/'instruction.md')==contract['tasks'][q]['instruction'],"task drift")
    cmd=['harbor','run','--path',str(task),'--agent','bridge:Live','--env','docker','-n','1','--max-retries','0','--job-name',run,'--jobs-dir',str(out),'--extra-docker-compose',str(D/('internal.yaml' if contract['tasks'][q]['multi'] else 'offline.yaml'))]
    put(folder/'harbor.json',dict(run=run,cmd=cmd,archive=str(out/run)))
    emit("dispatch",q=q,k=k,seed=j['seed'],run=run)
    t=time.time()
    with (folder/'harbor.log').open("wb") as f:
        proc=subprocess.run(cmd,cwd=HOME,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=3100)
    trial,=(out/run).glob('*/result.json')
    record=read(trial)
    g=dict(exception=(record.get("exception_info") or {}).get("exception_type"),reward_valid=record.get("reward_valid"),verifier=record["verifier_result"],mode=record["verifier_environment_mode"],seconds=time.time()-t,code=proc.returncode)
    put(folder/'grade.json',g)
    need(not any(read(f).get('error') for f in folder.glob('transport*.json')) and len(list(folder.glob('call*.json')))==len(list(folder.glob('usage*.json'))),"gateway incomplete")
    need(g['mode']=='separate' and g['reward_valid'] and not g['exception'] and proc.returncode==0,"verifier")
    a=read(folder/'agent.json')
    need(a['loaded'] and a["status"]=="scored" and a['source_sha']==sha(folder/'agent-loop.js') and 0<a["calls"]<=k and a['tokens']<=32768,'unverified H0')
    need(a['calls']==len(list(folder.glob('usage*.json'))),"usage mismatch")
    score=g["verifier"]["rewards"]["reward"]
    need(score in (0,1),"score")
    r=dict(task=q,cap=k,source=h,seed=j["seed"],score=int(score),calls=a['calls'],generated=a['tokens'],inputs=a['input_tokens'],seconds=g['seconds'],hit_calls=a['calls']==k,hit_tokens=a['tokens']==32768,blocked_next=a['exhausted'])
    put(folder/'receipt.json',r);emit('graded',**r)
def main():
    with (D/'lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        c=plan()
        if not (D/'contract.json').exists():put(D/'contract.json',c)
        need(c==read(D/'contract.json'),'sealed parameters')
        if (D/'complete.json').exists():return
        emit("verified",contract=sha(D/'contract.json'))
        for q,k in c['schedule']:one(c,q,k)
        put(D/'complete.json',dict(count=18,updates=0));emit('complete',runs=18)
if __name__=='__main__':main()
