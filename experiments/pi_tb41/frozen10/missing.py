from pi_rsi.config import *
def reconcile(folder,job):
    grade=read(folder/'grade.json')
    need(grade['exception'] in ('RuntimeError','RewardFileNotFoundError','VerifierTimeoutError') and grade["mode"]=="separate" and job["phase"]=="feedback","unknown failure")
    n=len(list(folder.glob('call*.json')))
    if (folder/"agent.json").exists() and grade["verifier"] is None:
        a=read(folder/"agent.json")
        trial,=Path(read(folder/"harbor.json")["archive"]).glob("*/result.json")
        error=read(trial)["exception_info"]["exception_message"]
        kind=grade['exception']
        if kind=='RuntimeError':
            need("failed to Lchown" in error and "subordinate IDs" in error and "__verifier" in error,"unclassified verifier failure")
            kind="rootless UID range for verifier"
        else:
            need(not grade["reward_valid"],"ambiguous grade")
        need(a['source']==digest(job['files']) and a['seed']==job['seed'] and a['loaded'] and a['status']=='scored' and a['tokens']<=8192 and a['calls']==n<=8,"agent identity")
        need(all(read(folder/f"transport{i}.json")["code"]==0 for i in range(1,n+1)),"unconfirmed use")
        trace=[dict(role=x["role"],name=x["name"],excerpt=dump(x["content"])[:160]) for x in a["trace"] if x["role"] in ("assistant","toolResult")][-5:]
        trace.append(dict(role="infrastructure",name=None,excerpt=("Official grader environment unavailable. Correctness unknown." if kind.startswith("rootless") else "Official grade unavailable. Correctness unknown.")))
        r=dict(a,status="infrastructure_missing",reason=kind,ok=None,trace=trace,unknown_calls=0,reserved_tokens=a['tokens'])
        out=folder/"missing.json"
        if not out.exists():save(out,r)
        need(read(out)==r,"invalid missing record")
        return r
    need(1<=n<=8 and read(folder/f'transport{n}.json')["code"] in (23,24) and not (folder/f"reply{n}.sse").exists(),"not transport")
    req=read(folder/f'call{n}.json')
    meter=read(folder/f'meter{n}-502.json')
    need(req["model"]=="glm-5.4" and req["seed"]==seed(job["seed"],n)%2**31 and req["max_tokens"]+meter["tokens"]<=8192,"unknown allocation")
    need(read(folder/"job.json")==job and meter["source"]==digest(job["files"]),"source")
    trace=[]
    for x in req["messages"]:
        if x["role"] in ("assistant","tool"):
            trace.append(dict(role=x["role"],name=x.get("name"),excerpt=dump(x.get("tool_calls") or x.get("content"))[:160]))
    trace=trace[-5:]+[dict(role='infrastructure',name=None,excerpt='Solver transport interrupted. Official correctness unknown.')]
    r=dict(meter,status="infrastructure_missing",ok=None,trace=trace,unknown_calls=1,reserved_tokens=meter['tokens']+req['max_tokens'])
    out=folder/"missing.json"
    if not out.exists():save(out,r)
    need(read(out)==r,"invalid missing record")
    return r
