from pi_rsi.config import *
from pi_rsi.runner import verify,manifest
from pi_rsi import mentor
from collections import Counter
import os,sys,subprocess,tomllib,yaml
D=Path(__file__).resolve().parent
old=D.parent/'pi-tb41-zero1-v1'
root=Path(os.environ["TB41_ROOT"])
def schedule(data,counts,idx,blocked):
    eligible={q:t.text for q,t in data.items() if q not in blocked}
    levels=sorted(set(counts[q] for q in eligible))
    # Both arms use the same population. Include least-used questions first.
    lowest={q:v for q,v in eligible.items() if counts[q]==levels[0]}
    if len(lowest)>=5:
        plan=mentor.select(cfg,idx,lowest,{},None,[],None,None)
    else:
        plan=dict(action=None,decision="fresh")
        for b in 'AB':
            center=rng(42,idx,b,"fresh").choice(sorted(lowest))
            ids=[center]
            for count in levels:
                pool={q:v for q,v in eligible.items() if counts[q]==count and q!=center}
                ids.extend(q for q,_ in mentor.nearest(eligible[center],pool,5-len(ids)))
                if len(ids)==5:break
            plan[b]=dict(center=center,origin="fresh",tasks=ids)
        plan["overlap"]=sorted(set(plan["A"]["tasks"])&set(plan["B"]["tasks"]))
    return plan
if __name__=="__main__":
    verify(old/"live/r001")
    parent=read(old/"live/r001/retained.json");state=read(old/"live/r001/state.json")
    assert digest(parent)==read(old/"live/complete.json")['final']
    start=D/'r000';start.mkdir()
    from pi_rsi.runner import seal
    save(start/"retained.json",parent);save(start/"state.json",state);seal(start)
    config=read(old/'config.json');config.update(tasks=str(D/'split.json'),rounds=10)
    config['solver']['command'][1]=str(D/'worker.py')
    save(D/"config.json",config);cfg=load(D/"config.json")
    inv=read("local/pi/tb41/inventory.json")
    rows=[];infra={};blocked={};imgs={}
    runtime=json.loads(subprocess.check_output(['docker','info','--format','{{json .Runtimes}}']))
    mem=int(Path('/proc/meminfo').read_text().split()[1])//1024
    for r in inv['tasks']:
        q=r['name'];path=root/q
        t=tomllib.loads((path/'task.toml').read_text())
        rows.append(dict(id=q,text=(path/'instruction.md').read_text(),group=r['sha256'],split='public'))
        a=t["environment"];v=t["verifier"]["environment"]
        assert t["verifier"]["environment_mode"]=="separate"
        imgs[q]=[a["docker_image"],v["docker_image"]]
        info=dict(r,verifier_memory=v.get("memory_mb"),network="none")
        if r['multi_container']:
            services=yaml.safe_load((path/'environment/docker-compose.yaml').read_text())["services"]
            info.update(network="internal",services=list(services))
            for name,svc in services.items():
                if name!='main':
                    im=svc.get("image","")
                    if '@sha256:' not in im:blocked[q]='unpinned service image'
                    else:imgs[q].append(im)
                if svc.get('privileged') or svc.get("ports") or svc.get("network_mode")=='host':
                    blocked[q]='incompatible host exposure'
        if max(a["memory_mb"],v.get('memory_mb',0))>mem:blocked[q]='declared memory exceeds WSL physical capacity'
        if r['gpus'] and 'nvidia' not in runtime:blocked[q]='no NVIDIA Docker runtime and insufficient WSL memory'
        if q=='atrx-vep-crispr':blocked[q]='scope restriction on target design, not infrastructure'
        infra[q]=info
    save(D/'split.json',rows);data=tasks_from(rows,cfg,full_development=True)
    save(D/'resources.json',dict(runtime=list(runtime),memoryMiB=mem,tasks=infra,blocked=blocked))
    save(D/'images.json',imgs)
    counts=Counter(state["used"]);plans={}
    for i in range(1,11):
        a=schedule(data,counts,i+1,blocked)
        tasks=set(a['A']['tasks']+a['B']['tasks'])
        counts.update(tasks)
        plans[str(i)]=dict(plan=a,seed_round=i+1,coverage=len(counts))
        print(i,len(tasks),len(counts),a['A']['center'],a['B']['center'])
    save(D/"plans.json",plans)
    assert not state['cards']
    save(D/'contract.json',dict(id=D.name,approved=True,mode='full_development',previous=old.name,previous_receipt=digest(read(old/'live/r001/receipt.json')),first_global_round=2,last_global_round=11,updates=0,seed=42,
        catalog=inv['release_hash'],blocked=blocked,limits=cfg.upper_bound(),total_calls=608*8,total_solver_tokens=608*8192,total_engineer_tokens=80*4096,
        parameters=manifest(cfg,data,parent,"LIVE"),plan_hash=digest(plans),images_hash=digest(imgs),
        rule='L1 both fresh on fewest prior distinct-round exposures, same-round overlap allowed. Prior 7 actual feedback questions counted. Explicit resource exclusions before candidate generation. All development, no audit. New feedback seeds every round; separate check seeds. No optional experiments.',
        recovery='One lock. Reuse exact signed task receipts and saved completions only. No resampling on failure. Do not substitute tasks after scheduling. Stop for unresolved missing grade or indeterminate usage.',
        prompt='Same full source, public task text, last 6 public trace excerpts of 160 chars, history up to 5. When over 16384 reduce trace excerpt then history text deterministically. Never trim source or silently drop questions.'))
    print('blocked',blocked)

