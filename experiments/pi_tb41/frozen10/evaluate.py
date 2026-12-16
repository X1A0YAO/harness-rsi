"""Read-only audit of observed executions. Excludes pilot costs and hidden grader contents."""
import json,csv,sys,math,hashlib
from pathlib import Path
from collections import Counter
from pi_rsi.config import *
from pi_rsi.runner import verify
D=Path(__file__).resolve().parent
def evaluate():
    money=Counter();episodes={};blocked=[];rounds=[];pairs=[];slots=[];coverage=set()
    for folder in sorted((D/"receipts").glob("r*/*")):
        if not (folder/'job.json').exists():continue
        j=read(folder/'job.json');i=j["round"]
        key=i,j['phase'],j['task'],j["source"]
        assert key not in episodes and digest(j["files"])==key[-1] and seed(42,i+1,j["phase"],j["task"])==j["seed"]
        calls=list(folder.glob("call*.json"))
        money["calls"]+=len(calls);money["tasks"]+=1
        t=u=0
        assert len(calls)<=8
        for n in range(1,len(calls)+1):
            req=read(folder/f'call{n}.json')
            assert req['seed']==seed(j['seed'],n)%2**31 and req["model"]=="glm-5.4" and req["max_tokens"]<=8192-t
            f=folder/f'reply{n}.sse'
            if not f.exists():money["unknown_usage"]+=1;continue
            events=[json.loads(x[5:]) for x in f.read_bytes().splitlines() if x.startswith(b'data:') and x[5:].strip() not in (b'',b'[DONE]')]
            assert {e.get("model") for e in events if e.get("model")}=={"glm-5.4"}
            usage=next((e['usage'] for e in reversed(events) if e.get('usage')),None)
            if not usage:money['unknown_usage']+=1;continue
            t+=usage["completion_tokens"];u+=usage["prompt_tokens"]
        money["output_tokens"]+=t;money["input_tokens"]+=u
        if not (folder/'receipt.json').exists():
            if (folder/"missing.json").exists():
                r=read(folder/"missing.json")
                money['unknown_reserve']+=r['reserved_tokens']-t
                money["missing"]+=1
                blocked.append(dict(i=i,q=j["task"],status=r.get("reason","transport_missing"),charged=r['reserved_tokens'],known=t,calls=len(calls)))
            else:blocked.append(dict(i=i,q=j['task'],path=str(folder.relative_to(D)),calls=len(calls),tokens=t))
            continue
        y=read(folder/'receipt.json')
        assert y["source"]==key[-1] and y['seed']==j['seed'] and y["tokens"]==t<=8192 and y["input_tokens"]==u and y["calls"]==len(calls)
        g=read(folder/('regraded.json' if (folder/'regraded.json').exists() else 'grade.json'))
        assert g['mode']=='separate' and g["reward_valid"] and g["exception"] is None
        money["harbor_seconds"]+=g["seconds"]
        if y["status"]=="scored":
            assert y["loaded"] and hashlib.sha256((folder/'agent-loop.js').read_bytes()).hexdigest()==y['source_sha'] and y["ok"]==g["verifier"]["rewards"]["reward"]
            if j['phase']=='feedback':coverage.add(j['task'])
        episodes[key]=y
    for f in D.glob('samples/r*/*/original.json'):
        money['samples']+=1
        if not (f.parent/'reply.json').exists():continue
        r=read(f.parent/'reply.json')
        money['engineer_in']+=len(r["prompt_ids"]);money['engineer_out']+=len(r["response_ids"])
        assert len(r["response_ids"])<=4096 and len(r["prompt_ids"])<=16384
    assert money['tasks']<=608 and money["calls"]<=4864 and money["samples"]<=80
    for i in range(1,11):
        p=D/f'r{i:03}'
        if not p.exists():break
        verify(p)
        r=read(p/'round.json');plan=read(p/'plan.json')
        assert plan==read(D/'plans.json')[str(i)]["plan"]
        h=digest(read(D/f'r{i-1:03}'/'retained.json'))
        assert h==r["parent"] and digest(read(p/"retained.json"))==r["retained"]
        assert not r['engineer']['updated']
        rows=[];table=read(p/"scores.json")
        for c in r["candidates"]:
            slot=c["key"];b=slot[0];folder=D/"samples"/f'r{i:03}'/slot
            o=read(folder/"normalized.json");rep=read(folder/"reply.json")
            assert rep==read(p/f"{slot}.json") and rep["seed"]==seed(42,i+1,b,int(slot[1])-1,"generate")
            assert digest(read(folder/'prompt.json')['source'])==h
            wins=[];loss=[];correct=0;tested=0;loads=0;changed=[]
            for q in plan[b]['tasks']:
                if q in r.get("missing_feedback",[]):
                    pairs.append(dict(i=i,slot=slot,task=q,parent=None,child=None,matched_seed=seed(42,i+1,"feedback",q),source=c['source']))
                    continue
                y=episodes[i,'feedback',q,h]
                v=episodes.get((i,'feedback',q,c['source']))
                score=v.get('ok') if v else None
                if v and c['source']!=h:loads+=int(v.get("loaded",False))
                if score!=None:
                    tested+=1;correct+=score
                    if score>y["ok"]:wins.append(q)
                    if score<y["ok"]:loss.append(q)
                    if v["behavior"]!=y['behavior']:changed.append(q)
                pairs.append(dict(i=i,slot=slot,task=q,parent=y['ok'],child=score,matched_seed=y['seed'],source=c['source']))
            if not c["error"]:
                assert (tested==5 or c["source"]==h) and wins==c["rescued"] and loss==c["regressed"] and bool(changed)==c["changed"]
                assert (len(wins)-len(loss))/5==c["delta"] and (len(wins)-.5*len(loss))/5==c["reward"]
            elif c['error']=='infrastructure_missing':
                assert c["reward"] is None and c["delta"] is None and tested<5 and wins==c["rescued"] and loss==c["regressed"]
            else:assert c["reward"]==-1
            rows.append(dict(**c,i=i,tested=tested,correct=correct if tested else None,loaded=loads,parsed=o["parsed"],modified=o["changed"],truncated=rep["truncated"]))
        assert len(rows)==8
        for row in rows:
            others=[c['reward'] for c in rows if c['key'][0]==row['key'][0] and c['key']!=row['key']]
            if None in others or row['reward'] is None:
                assert row['advantage'] is None
                continue
            assert math.isclose(row['advantage'],row['reward']-.5*math.fsum(others)/3,abs_tol=1e-10)
        selected=next((x for x in rows if x['key']==r['selected']),None)
        assert r["retained"]==(selected['source'] if selected else h)
        slots.extend(rows)
        rounds.append(dict(i=i,overlap=len(plan['overlap']),before=sum(y['ok'] for y in table['parent'].values()),n=len(table["parent"]),parent=h,retained=r["retained"],winner=r['selected'],reason=r["reason"],parsed=sum(x['parsed'] for x in rows),modified=sum(x['modified'] for x in rows),loaded=sum(bool(x['loaded']) for x in rows),changed=sum(x['changed'] for x in rows),positive=sum((x['delta'] or 0)>0 for x in rows),nonzero=sum(bool(x['advantage']) for x in rows),rescues=sorted(set(q for x in rows for q in x['rescued'])),regressions=sorted(set(q for x in rows for q in x['regressed'])),checks=r["check_correct"],pool=r['cards']))
    return dict(rounds=rounds,slots=slots,pairs=pairs,costs=dict(money),coverage=sorted(coverage),unfinished=blocked)
if __name__=='__main__':
    a=evaluate()
    print(dump({k:v for k,v in a.items() if k not in ('pairs','slots','rounds','coverage')}))
    print(len(a['coverage']),len(a['rounds']))
    if len(sys.argv)>1:
        dest=D/sys.argv[1];dest.mkdir()
        save(dest/'audit.json',a)
        for key in ('rounds','slots','pairs'):
            if a[key]:
                with (dest/(key+'.csv')).open('x',encoding="utf-8-sig") as f:
                    w=csv.DictWriter(f,list(a[key][0]));w.writeheader();w.writerows(a[key])

