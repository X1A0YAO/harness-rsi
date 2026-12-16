"""Analyze the sealed observed rows only. No access to the verifier filesystem."""
from pathlib import Path
import json,csv,sys,hashlib,collections
from pi_rsi.config import *
D=Path(__file__).resolve().parent
out=D/sys.argv[1]
a=read(out/"audit.json");n=len(a['rounds']);s=a['slots']
plans=read(D/'plans.json')
ev=[json.loads(l) for l in (D/'ledger.jsonl').read_text().splitlines()]
stats=collections.Counter()
physical=[];ab=[];notes=[];xs=[]
def export(name,rows):
    with (out/name).open('x',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
for i in range(1,n+1):
    folder=D/f"r{i:03}";h=digest(read(folder/'parent.json'))
    r=read(folder/'round.json')
    allrows=[x for x in s if x["i"]==i]
    assert len(allrows)==8
    assert not r['check_ids'] and not r["cards"]
    reps=[]
    for b in "AB":
        rows=[x for x in allrows if x['key'][0]==b]
        for x in rows:
            path=D/f"samples/r{i:03}"/x['key']
            raw=read(path/"strict.json")
            if raw['parsed']:stats['strict']+=1
            if x["modified"] and not raw["changed"]:stats['recovered']+=1
            if raw['changed']:stats['strict_change']+=1
            if x["source"]==h:stats['noop']+=1
            if x["error"] and "unknown file" in x["error"]:stats['path']+=1
            if x["source"] and x["source"]!=h and x['delta']!=None:assert x["tested"]==5
        these=[x for x in rows if x["changed"] and x["delta"]!=None and x["delta"]>=0 and not x['error']]
        if these:reps.append(max(these,key=lambda x:(x["delta"],seed(42,i+1,"branch",x["key"]))))
        values=[x["reward"] for x in rows];advs=[x["advantage"] for x in rows]
        known=None not in values
        ab.append(dict(round=i,group=b,tasks=plans[str(i)]['plan'][b]['tasks'],rewards=values,advantages=advs,defined=known,nonzero=sum(x!=0 for x in advs) if known else None,range=max(values)-min(values) if known else None,nonzero_from_solve=any(x.get('delta') not in [0,None] for x in rows)))
    chosen=max(reps,key=lambda x:(x['delta'],seed(42,i+1,"inherit",x["key"]))) if reps else None
    assert r['selected']==(chosen['key'] if chosen else None)
    for folder in sorted((D/f"receipts/r{i:03}").iterdir()):
        job=read(folder/'job.json');q=job['task'];src=job['source']
        result=read(folder/('receipt.json' if (folder/'receipt.json').exists() else 'missing.json'))
        grade=read(folder/('regraded.json' if (folder/'regraded.json').exists() else 'grade.json'))
        calls=result["calls"]
        reserve=unconfirmed=nohttp=answered=0
        finish=[]
        for k in range(1,calls+1):
            v=read(folder/f"transport{k}.json")
            if v['code']==0:
                answered+=1
                if k==calls:
                    finish=[c["finish_reason"] for line in (folder/f"reply{k}.sse").read_bytes().splitlines() if line.startswith(b'data:') and b'"finish_reason"' in line for c in json.loads(line[5:]).get('choices',[]) if c.get('finish_reason')]
            elif v['code']==24 or (v['code']==23 and 'pre-HTTP 4' in v["err"] and 'after handshake' not in v['err']):
                nohttp+=1
            else:
                unconfirmed+=1;reserve+=read(folder/f'call{k}.json')['max_tokens']
        assert answered+unconfirmed+nohttp==calls
        base=src==h
        reason='' if result["status"]=='scored' else (result.get("reason") or ("unknown after transport" if unconfirmed else "before HTTP" if nohttp else result["status"]))
        physical.append(dict(i=i,q=q,is_parent=base,source=src,ok=result.get('ok'),status=result['status'],calls=calls,answered=answered,before_http=nohttp,unknown=unconfirmed,inputs=result["input_tokens"],outputs=result["tokens"],max_extra=reserve,finish=','.join(finish),reason=reason,seconds=grade['seconds'],record=str(folder.relative_to(D))))
    pick=[y for y in physical if y['i']==i]
    passed=[y for y in pick if y['ok']!=None and y['is_parent']]
    observed=[y for y in pick if y['ok']!=None and not y['is_parent']]
    assert len(passed)==a['rounds'][i-1]['n']
    xs.append(dict(i=i,parent_score=sum(y['ok'] for y in passed),parent_n=len(passed),planned_n=len(set(r['reward_ids']['A']+r['reward_ids']['B'])),children=sum(y["ok"] for y in observed),child_n=len(observed),parse=sum(x['parsed'] for x in allrows),changed_source=sum(x['modified'] for x in allrows),complete=sum(x['modified'] and x["delta"]!=None for x in allrows),winner=r['selected'],calls=sum(y['calls'] for y in pick),solver_out=sum(y['outputs'] for y in pick),engineer_out=r["policy_output_tokens"],known_groups=sum(x['defined'] for x in ab[-2:]),nonzero=sum(x['nonzero'] or 0 for x in ab[-2:])))
    if chosen:
        for q in r['reward_ids'][chosen['key'][0]]:
            p,c=[next(y for y in pick if y['q']==q and y['source']==v) for v in (h,chosen['source'])]
            pc=[read(D/y['record']/'call1.json') for y in (p,c)]
            notes.append(dict(i=i,key=chosen['key'],q=q,same_first_payload=pc[0]==pc[1],parent_score=p['ok'],after=c['ok'],p_calls=p['calls'],c_calls=c['calls'],p_tokens=p['outputs'],c_tokens=c['outputs']))
export("tasks.csv",physical);export("summary.csv",xs);export("groups.csv",ab)
if notes:export("chosen.csv",notes)
cat=read(D/'resources.json')
used={y["q"] for y in physical if y['is_parent']}
measured={y['q'] for y in physical if y["is_parent"] and y["ok"]!=None}
first=set(read(D/'r000/state.json')['used'])
decs=[]
for q,t in sorted(cat['tasks'].items()):
    f=[y for y in physical if y["is_parent"] and y['q']==q]
    decs.append(dict(task=q,prior=q in first,attempted=len(f),scored=sum(y["ok"]!=None for y in f),missing=sum(y['ok']==None for y in f),constraint=cat['blocked'].get(q,""),issues=[y['reason'] for y in f if y['reason']]))
export("coverage.csv",decs)
stats.update(strict_denominator=len(s),valid_program=sum(x["modified"] and x["loaded"]>0 for x in s),syntax=sum(x['error']=='invalid_program' for x in s),truncated=sum(x['truncated'] for x in s),incomplete=sum(x["error"]=="infrastructure_missing" for x in s),rejected=sum(x['source']==None for x in s),changed=sum(x["changed"] for x in s),deltas=sum(x["modified"] and x["delta"]!=None for x in s),n_physical=len(physical),n_parent=sum(x['is_parent'] for x in physical),distinct_parent=len(used),new=len(used-first),distinct_scored=len(measured),including_prior=len(used|first),including_prior_scored=len(measured|first),scored_children=len({x['q'] for x in physical if not x['is_parent'] and x['ok']!=None}),complete_q=len({p['task'] for p in a['pairs'] if any(x["i"]==p["i"] and x["key"]==p["slot"] and x['modified'] and x['delta']!=None for x in s)}),handshakes=sum(x["before_http"] for x in physical),uncertain=sum(x["unknown"] for x in physical),uncertain_tokens=sum(x["max_extra"] for x in physical),returned=sum(x['answered'] for x in physical),defined_groups=sum(x['defined'] for x in ab),diverse_groups=sum(bool(x['range']) for x in ab),nonzero_groups=sum(bool(x["nonzero"]) for x in ab),same_first=sum(x['same_first_payload'] for x in notes),num_first=len(notes),projected=sum(read(f)["excerpt"]!=160 for f in D.glob('samples/r*/*/projection.json')))
print(dict(stats))
for par in (True,False):
    subset=[x for x in physical if x['is_parent']==par]
    counted=[x for x in subset if x['ok']!=None]
    print('parent',par,len(subset),sum(x['ok'] for x in counted),len(counted),collections.Counter(y['reason'] for y in subset),sum(x["outputs"]==8192 for x in counted),sum(x['calls']==8 for x in counted),sum(x['calls']==8 or x['outputs']==8192 for x in counted))
save(out/'metrics.json',dict(stats=stats,roles=physical,rounds=xs))

