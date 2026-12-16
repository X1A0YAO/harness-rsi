from bridge import *
import sys,uuid
def execute(job):
    cfg=read(D/"config.json")
    q=job["task"];h=job['source']
    need(job["solver"]=={k:v for k,v in cfg['solver'].items() if k!="command"} and
         job["pi_revision"]==cfg['harness']['revision'] and digest(job["files"])==h and list(job["files"])==[TARGET],"identity")
    i=job["round"]
    phase=job["phase"]
    need(1<=i<=10 and phase in ("feedback","check"),"bad round or phase")
    plan=read(D/"plans.json")[str(i)]["plan"]
    if phase=="feedback":
        need(q in plan["A"]["tasks"]+plan["B"]["tasks"],"unassigned task")
    else:
        from pi_rsi.selection import Pool
        state=read(D/f"r{i-1:03}"/"state.json")
        need(q in Pool(load(D/"config.json"),state["cards"]).draw(i+1),"not in pool")
    need(job["seed"]==seed(42,i+1,phase,q),"unpaired")
    root=D/"receipts"/f"r{i:03}"
    root.mkdir(exist_ok=True,parents=True)
    folder=root/(phase+"-"+q+"-"+h[:20])
    if folder.exists():
        need(read(folder/'job.json')==job,"key conflict")
        return read(folder/"receipt.json")
    need(len(list(root.glob(phase+"-*/job.json")))<(50 if phase=="feedback" else 12),"round budget")
    folder.mkdir()
    save(folder/"job.json",job)
    (folder/"agent-loop.js").write_text(job["files"][TARGET])
    run="tb41-"+uuid.uuid4().hex[:16]
    out=HOME/"recursive10-jobs"
    env=dict(os.environ,PI_JOB=str(folder),PYTHONPATH=str(D)+":"+str(D.parents[2]))
    cmd=['harbor','run','--path',os.environ['TB41_ROOT']+'/'+q,'--agent','bridge:Live','--env','docker','-n','1','--max-retries','0','--job-name',run,'--jobs-dir',str(out),'--extra-docker-compose',str(D/('internal.yaml' if read(D/'resources.json')['tasks'][q]['multi_container'] else 'offline.yaml'))]
    if q in ("batched-eval-parity","lake-temp-glm"):
        cmd[cmd.index("--env")+1]="airgap:Airgap"
        cmd=cmd[:cmd.index("--extra-docker-compose")]
    save(folder/"harbor.json",dict(run=run,cmd=cmd,archive=str(out/run)))
    t=time.time()
    with (folder/'harbor.log').open("wb") as f:
        proc=subprocess.run(cmd,cwd=HOME,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=3100)
    trial,=(out/run).glob('*/result.json')
    record=read(trial)
    save(folder/"grade.json",dict(exception=(record.get("exception_info") or {}).get("exception_type"),reward_valid=record.get("reward_valid"),verifier=record["verifier_result"],mode=record["verifier_environment_mode"],seconds=time.time()-t,code=proc.returncode))
    need(proc.returncode==0 and not record.get('exception_info') and record.get("reward_valid") is not False,"Harbor failure")
    result=read(folder/"agent.json")
    if result["status"]=="scored":
        score=record["verifier_result"]["rewards"]["reward"]
        need(score in (0,1),"nonbinary")
        result["ok"]=int(score)
        # Only public tool events, never verifier files or private test output.
        result["trace"]=[dict(role=x["role"],name=x["name"],excerpt=dump(x["content"])[:160]) for x in result["trace"] if x["role"] in ("assistant","toolResult")][-6:]
    save(folder/"receipt.json",result)
    return result
if __name__=="__main__":print(dump(execute(json.load(sys.stdin))))
