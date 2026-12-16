import os,sys,json,time,fcntl,shutil,subprocess,gc,hashlib
from pathlib import Path
from collections import Counter
from pi_rsi.config import *
from pi_rsi.backend import ENGINEER,Judge
from pi_rsi.local import QwenPolicy
from pi_rsi.runner import run_round,verify,seal,diff,apply_edits
from pi_rsi.selection import Pool
D=Path(__file__).resolve().parent
cfg=load(D/'config.json')
contract=read(D/'contract.json')
plans=read(D/'plans.json')
images=read(D/'images.json')
data=tasks_from(read(cfg.tasks),cfg,full_development=True)
need(digest(plans)==contract['plan_hash'] and digest(images)==contract['images_hash'] and not cfg.hidden_scoring and not cfg.engineer.trainable,'contract mismatch')
def log(event,**kw):
    line=dump(dict(event=event,stamp=time.time(),**kw))
    with (D/'ledger.jsonl').open('a') as f:
        f.write(line+'\n');f.flush();os.fsync(f.fileno())
    print(line,flush=True)
def taskdir(i,phase,q,key):
    return D/'receipts'/f'r{i:03}'/(phase+'-'+q+'-'+key[:20])
def require_images(q):
    start=time.time()
    for img in images[q]:
        notified=False
        while subprocess.run(['docker','image','inspect',img],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode:
            if not notified:log("waiting",q=q,image=img);notified=True
            need(time.time()-start<7200,'image unavailable '+q)
            with (D/'fetch.lock').open("a") as f:
                try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:pass
                else:raise RuntimeError("image fetch halted: "+q)
            time.sleep(20)
class Paired(Judge):
    def __init__(self,i):
        super().__init__(cfg); self.i=i; self.missing={};self.child_missing={}
    def run(self,source,task,random_seed):
        i=self.i;q=task.id;h=digest(source)
        phases=[x for x in ('feedback','check') if random_seed==seed(42,i+1,x,q)]
        need(len(phases)==1,"unpaired")
        phase=phases[0];folder=taskdir(i,phase,q,h)
        job=dict(round=i,phase=phase,files=source,seed=random_seed,task=q,source=h,pi_revision=cfg.harness.revision,solver={k:v for k,v in vars(cfg.solver).items() if k!='command'})
        if folder.exists():
            need(read(folder/'job.json')==job,"cache mismatch")
            if not (folder/'receipt.json').exists():
                from missing import reconcile
                answer=reconcile(folder,job)
                (self.missing if h==digest(read(D/f'r{i-1:03}'/'retained.json')) else self.child_missing)[q]=answer
                log("infra_missing",reason=answer.get("reason","transport"),i=i,q=q,calls=answer["calls"],tokens=answer["tokens"],reserved=answer["reserved_tokens"])
                return answer
        else:
            require_images(q)
            need(shutil.disk_usage(D).free>38*2**30,'disk margin')
            log('dispatch',i=i,phase=phase,q=q,seed=random_seed,source=h)
            r=subprocess.run(cfg.solver.command,input=dump(job),capture_output=True,text=True,env=dict(os.environ,PYTHONPATH=os.getcwd()),timeout=cfg.solver.timeout)
            if r.returncode:
                log('blocked',i=i,q=q,code=r.returncode)
                if phase=="feedback" and (folder/"grade.json").exists():
                    from missing import reconcile
                    answer=reconcile(folder,job)
                    (self.missing if h==digest(read(D/f'r{i-1:03}'/'retained.json')) else self.child_missing)[q]=answer
                    log("infra_missing",reason=answer.get("reason","transport"),i=i,q=q,calls=answer["calls"],tokens=answer["tokens"],reserved=answer["reserved_tokens"])
                    return answer
                raise RuntimeError(r.stderr[-700:])
            result=json.loads(r.stdout)
            need(result==read(folder/'receipt.json'),"unverified receipt")
            log("graded",i=i,phase=phase,source=h,q=q,status=result['status'],ok=result.get('ok'),tokens=result["tokens"],calls=result['calls'])
        r=read(folder/'receipt.json')
        need(r['source']==h and r["seed"]==random_seed and r['task']==q and r['solver']==cfg.solver.snapshot and r["tokens"]<=8192 and r["calls"]<=8,"cache identity")
        return r
def fit(request,policy):
    import copy
    for limit,hist in [(160,10000),(80,10000),(40,400),(20,120),(0,40)]:
        x=copy.deepcopy(request)
        for row in x['feedback']:
            for e in row["trace"]:e["excerpt"]=e["excerpt"][:limit]
        for row in x['history']:
            for k in ("topic","change"):row[k]=row[k][:hist]
        try:n=len(policy._prompt(ENGINEER,x))
        except ValueError as e:
            if "prompt has" not in str(e):raise
            continue
        return x,dict(excerpt=limit,history_chars=hist,tokens=n)
    raise ValueError("input would exceed 16384")
def resource():
    cmd='powershell.exe -NoProfile -NonInteractive -Command'.split()+['$m=Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory; [math]::Round(($m.CommitLimit-$m.CommittedBytes)/1GB,2)']
    for attempt in range(30):
        free=float(subprocess.check_output(cmd,text=True).strip())
        gpu=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
        log('memory',commitGiB=free,gpuMiB=gpu)
        if free>=12 and gpu>=6500:return
        time.sleep(30)
    raise RuntimeError("resource check")
class Frozen:
    model=None
    def __init__(self,i,source):
        self.i=i;self.parent=source
    def propose(self,request,key):
        i=self.i
        need(request["source"]==self.parent,"wrong parent")
        slot=next(b+str(j+1) for b in "AB" for j in range(4) if seed(42,i+1,b,j,"generate")==key)
        path=D/'samples'/f'r{i:03}'/slot
        if path.exists():
            need(read(path/'original.json')==request and (path/'reply.json').exists(),"incomplete generation, do not retry")
            reply=read(path/'reply.json');need(reply['seed']==key,"seed mismatch")
        else:
            if self.model is None:
                resource()
                log('loading',i=i)
                self.model=QwenPolicy(cfg)
                need(not self.model.optim and not any(t.requires_grad for t in self.model.net.parameters()),"unfrozen")
            actual,fitlog=fit(request,self.model)
            need(len(list((D/'samples').glob('r*/*/original.json')))<80,"samples")
            path.mkdir(parents=True)
            save(path/'original.json',request);save(path/'prompt.json',actual)
            save(path/'projection.json',fitlog)
            log('sample',i=i,slot=slot,seed=key,**fitlog)
            start=time.time()
            reply=self.model.propose(actual,key)
            save(path/'reply.json',reply)
            log('sampled',i=i,slot=slot,inputs=len(reply['prompt_ids']),outputs=len(reply['response_ids']),truncated=reply['truncated'],seconds=time.time()-start)
        for m in ['strict','normalized']:
            if (path/(m+'.json')).exists():continue
            a={}
            try:
                child,_=apply_edits(self.parent,reply,audit=a,mode=m)
                if m=="normalized":
                    if not (path/'source.json').exists():save(path/'source.json',child)
                    (path/'source.diff').write_text(diff(self.parent,child))
            except ValueError:pass
            save(path/(m+'.json'),a)
        if slot=='B4' and self.model:
            import torch
            self.model=None;gc.collect();torch.cuda.empty_cache()
        return reply
def advance(i):
    old=D/f'r{i-1:03}';folder=D/f'r{i:03}'
    verify(old)
    h=read(old/'retained.json');state=read(old/'state.json')
    if folder.is_dir():
        verify(folder);r=read(folder/'round.json')
        need(r['parent']==digest(h) and r['round']==i+1 and r['retained']==digest(read(folder/'retained.json')),'broken chain')
        return
    plan=plans[str(i)]['plan'];judge=Paired(i)
    log('start',i=i,seed_round=i+1,plan=plan,parent=digest(h),pool=len(state['cards']))
    for q in dict.fromkeys(plan['A']['tasks']+plan['B']['tasks']):
        r=judge.run(h,data[q],seed(42,i+1,'feedback',q))
        if q not in judge.missing:need(r['status']=='scored' and r['loaded'] and r['calls']>0,"parent failed "+q)
    pending=D/f'r{i:03}.pending'
    if pending.exists():pending.rename(D/(pending.name+'.'+str(time.time_ns())))
    pending.mkdir()
    step=run_round
    from round_adapter import run_round as step
    program,r=step(cfg,i+1,data,h,Frozen(i,h),judge,state,pending,development_plan=plan)
    need(not r['engineer']['updated'] and len(r['candidates'])==8 and r['parent']==digest(h) and r["retained"]==digest(program),"round failure")
    need(r['tasks']<=(50 if i==1 else 62),"task limit")
    save(pending/'state.json',state);save(pending/'round.json',r)
    seal(pending);verify(pending);pending.rename(folder)
    log("commit",i=i,source=r['retained'],selected=r['selected'],parent=r['parent_correct'],coverage=len(state["used"]),pool=len(state['cards']))
def main():
    from pi_rsi.runner import manifest
    with (D/'run.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        need(read(D/'tests.json')['ok'] and manifest(cfg,data,read(D/'r000/retained.json'),"LIVE")==contract['parameters'],'unverified config')
        for i in range(1,11):advance(i)
        if not (D/'complete.json').exists():save(D/'complete.json',dict(committed=10,updates=0,final=digest(read(D/'r010/retained.json'))))
        log("done",rounds=10,training=False)
if __name__=="__main__":main()
