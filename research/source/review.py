import json,hashlib,csv,math,collections
from pathlib import Path
D=Path(__file__).resolve().parent;O=D/'execution';B=D.parent/'dbbench-net5-v1/execution'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def lines(p):
 with p.open(encoding='utf-8-sig') as f:
  for l in f:yield json.loads(l)
def sha(p):return hashlib.sha256(p.read_text(encoding='utf8').encode()).hexdigest()
def metrics(z):
 return dict(n=len(z),parent=sum(a for a,b in z),child=sum(b for a,b in z),rescue=sum(b>a for a,b in z),regression=sum(b<a for a,b in z))
def fmt(x):return '/'.join(map(str,x))
def audit(P):
 best=0;k=None;R=[]
 for i,p in enumerate(P):
  ok=p['loaded'];net=0
  for z in p['pairs']:
   a=z['parent'];b=z['child']
   if b:
    assert a['seed']==b['seed'] and a['task']==b['task']==z['task'] and b['source']==p['source']
    ok=ok and b['status'] in ('submitted','no valid final answer')
   else:ok=False
   diff=(b['score'] if b else 0)-a['score'];assert diff==z['delta'];net+=diff
  assert ok==p['clean'] and p['reward']==net/4;R.append(net/4)
  if ok and net>best:k=i;best=net
 return k,R
C=D.parent/'dbbench-engineer20-v1-common/execution'
def probe():
 d=C/'common';ans={}
 for arm in ('initial','trained'):
  x=read(d/arm/'RESULT.json');P=x['arms'];k,R=audit(P);assert k==x['chosen']
  def union(which):
   return {str(v):sorted({z['task'] for p in P for z in p[which] if z['child'] and z['delta']==v}) for v in (1,-1)}
  def score(q):return metrics([(z['parent']['score'],z['child']['score']) for z in q if z['child']])
  ans[arm]=dict(chosen=k,rewards=R,loaded=sum(p['loaded'] for p in P),clean=sum(p['clean'] for p in P),changed=sum(p['changed'] for p in P),positive=sum(p['clean'] and p['reward']>0 for p in P),selection_union=union('pairs'),confirmation_union=union('confirmation'),confirmation_by_slot=[score(p['confirmation']) for p in P],final=score(x['final']))
 return ans
def main():
 rs=list(lines(O/'ROUNDS.jsonl'));old=list(lines(B/'ROUNDS.jsonl'));data=read(D/'SPLIT.json')
 parent=sha(D/'H0.py');version=0;updates=0;seen=set();eng=read(O/'INITIAL.json')['engineer'];solver=read(O/'INITIAL.json')['solver']
 table=['|轮|族与来源|父正确/16|四槽奖励|选槽|版本|父→保留/4|救回/回归|更新|梯度范数|权重差|历史保持|','|---|---|---|---|---|---|---|---|---|---|---|---|']
 details=[];counts=collections.Counter();rows=[];historical={}
 for r in rs:
  n=r['round'];d=O/f'r{n:02}';s=r['summary'];P=r['patches'];u=r['update'];f=s['family'];j=counts[f];counts[f]+=1
  assert read(d/'COMMITTED.json')==r and parent==sha(d/'parent.py.txt')
  assert (d/'parent.py.txt').read_text(encoding='utf8') in read(d/'ENGINEER_INPUT.json')[1]['content']
  assert [g['task'] for g in r['groups']]==[a['index'] for a in data[f]['score'][4*j:4*j+4]]
  if n<=5:assert f==old[n-1]['summary']['family']
  for g in r['groups']:assert g['task'] not in seen;seen.add(g['task'])
  k,R=audit(P);assert k==r['candidate']==read(d/'LOCK.json')['slot']
  A=[(4*x-sum(R))/3 for x in R]
  assert max(abs(a-b) for a,b in zip(A,u['advantage']))<1e-8
  assert u['before']==eng and u['updated']==(u['delta']>0 and u['after']!=eng)
  assert not u['updated'] or (any(A) and u['gradient_norm']>0)
  assert all(t['max_abs']<=.02 for t in u['parity'])
  eng=u['after'];updates+=u['updated'];assert read(d/'checkpoint/IDENTITY.json')==dict(solver=solver,engineer=eng)
  before=version;a=sum(g['scores'][0] for g in r['groups']);w=l=[]
  if k!=None:
   version+=1;parent=sha(d/f'E{k}'/'source.py.txt');w=P[k]['rescue'];l=P[k]['loss']
   for z in P[k]['pairs']:
    if z['delta']==1:historical[z['task']]=z['child']['seed']
  assert sha(d/'retained.py.txt')==parent==read(d/'LOCK.json')['source']
  for p in P:
   for z in p['pairs']:
    b=z['child'];rows.append(dict(round=n,family=f,slot=p['slot'],chosen=k==p['slot'],task=z['task'],parent=z['parent']['score'],child=b and b['score'],status=b['status'] if b else p.get('error'),reward=p['reward'],advantage=A[p['slot']],legal=p['clean'],first=z['first'] and z['first']['index'],changed_lines=z.get('hit'),trace=b and b['key']))
  checks=r['checks'];assert all(x['result']['seed']==historical[x['task']] for x in checks)
  details.append(dict(round=n,family=f,course=s['course'],version=version,source=parent,rescue=w,loss=l,parent_correct=a,kept_correct=a+len(w)-len(l),loaded=s['loaded'],clean=sum(p['clean'] for p in P),changed=s['changed'],rewards=R,advantages=A,update=u,chosen=k,history=[(x['task'],x['score']) for x in checks],S=s['S'],cost=r['cost']))
  table.append('|'+ '|'.join(map(str,[n,f+' '+s['course'],s['success16'],R,k if k!=None else '—',f'H{before}→H{version}',f'{a}→{a+len(w)-len(l)}',fmt([len(w),len(l)]),int(u['updated']),round(u['gradient_norm'],5),round(u['delta'],6),fmt([sum(x['score'] for x in checks),len(checks)]) if checks else '—']))+'|')
 report=dict(completed=len(rs),updates=updates,versions=version,course=dict(counts),rounds=details)
 if (C/'EXIT.json').exists() and read(C/'EXIT.json')['status']=='complete':
  assert len(rs)==20;final=read(O/'FINAL.json');assert len(final)==34
  report['final']={}
  for split in ['final','new']:
   for f in ['SELECT','INSERT','UPDATE','all']:
    z=[a['versions'] for a in final if a['split']==split and f in [a['family'],'all']]
    for v in z:assert len({a['seed'] for a in v.values()})==1
    report['final'][split+'_'+f]={a+'_'+b:metrics([(v[a]['score'],v[b]['score']) for v in z]) for a,b in [('H0','round5'),('H0','round20'),('round5','round20')]}
  report['common']=probe();report['exit']=read(O/'EXIT.json');report['evaluation_exit']=read(C/'EXIT.json')
  rv=read(O/'REVISITS.json');assert {x['task'] for x in rv}==set(historical)
  report['revisits']=[(x['origin'],x['task'],x['score']) for x in rv]
  assert all(x['result']['seed']==historical[x['task']] and x['result']['source']==parent for x in rv)
 (D/'AUDIT.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf8')
 (D/'ROUNDS.md').write_text('\n'.join(table)+'\n',encoding='utf8')
 with (D/'PAIRS.csv').open('w',encoding='utf-8-sig',newline='') as h:
  w=csv.DictWriter(h,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 print(len(rs),updates,version,counts,table[-1])
if __name__=='__main__':main()
