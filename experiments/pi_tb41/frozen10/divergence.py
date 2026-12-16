"""Offline localization of first observed divergence. Only agent-side API messages and public tool data. Not a causal test."""
from pathlib import Path
import json,csv,sys,collections
D=Path(__file__).resolve().parent
out=D/sys.argv[1]
def read(p):return json.loads(p.read_bytes())
def load(p,k):
    req=read(p/f"call{k}.json")
    for m in req["messages"]:
        m.pop("tool_call_id",None)
        for t in m.get("tool_calls") or []:t.pop("id",None)
    tools=collections.defaultdict(lambda:["",""])
    content=[];fin=[]
    for l in (p/f"reply{k}.sse").read_bytes().splitlines():
        if not l.startswith(b'data:') or l[5:].strip() in (b'',b'[DONE]'):continue
        for c in json.loads(l[5:]).get("choices",[]):
            if c.get("finish_reason"):fin.append(c["finish_reason"])
            d=c.get("delta") or {}
            content.append(d.get("content") or "")
            for x in d.get("tool_calls") or []:
                f=x.get("function") or {}
                a=tools[x.get("index",0)]
                a[0]+=f.get("name") or ""
                a[1]+=f.get("arguments") or ""
    return req,(dict(tools),''.join(content),fin)
def first(p,v):
    a,b=[x['calls'] for x in (p,v)]
    for k in range(1,min(a,b)+1):
        (u,f),(w,g)=[load(D/x["record"],k) for x in (p,v)]
        if u!=w:
            diff=sorted(key for key in set(u)|set(w) if u.get(key)!=w.get(key))
            return k,'request:'+','.join(diff)
        if f!=g:
            return k,'response:'+','.join(n for n,i,j in zip(('tool','text','finish'),f,g) if i!=j)
    return min(a,b)+1,('length' if a!=b else 'no_difference_in_checked_fields')
x=read(out/"metrics.json");a=read(out/"audit.json")
p={(r['i'],r['q']):r for r in x['roles'] if r['is_parent'] and r['ok']!=None}
rows=[]
for r in x['roles']:
    if r["is_parent"] or r["ok"]==None:continue
    base=p[r["i"],r['q']]
    selected=a['rounds'][r['i']-1]['winner']
    srcs=[s['key'] for s in a["slots"] if s["i"]==r['i'] and s['source']==r['source'] and r['q'] in read(D/f'r{r["i"]:03}/plan.json')[s['key'][0]]['tasks']]
    k,d=first(base,r)
    rows.append(dict(i=r['i'],q=r['q'],slots=srcs,source=r['source'],inherited=selected in srcs,first=k,reason=d,raw_first_request_equal=read(D/base['record']/'call1.json')==read(D/r['record']/'call1.json'),parent=base["record"],child=r['record']))
with (out/'first-difference.csv').open("x",encoding="utf-8-sig") as f:
    w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
for cond in (False,True):
    subset=[r for r in rows if r['inherited'] or not cond]
    print(cond,len(subset),sum(r["raw_first_request_equal"] for r in subset),collections.Counter(r["reason"] for r in subset),collections.Counter(r["first"] for r in subset))
