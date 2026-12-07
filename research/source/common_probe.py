from runtime import *
from protocol import engineer,extract,first
from inherit import lock,normal
import difflib
def probe(out,m,states,plan,H1,play,paired):
 d=out/'common';d.mkdir();f=plan['family']
 feedback=[]
 for i,slot in enumerate(plan['feedback']):
  r,t=play('common/feedback'+str(i),slot,f,H1,seed(42,'commonFeedback',i))
  feedback.append(dict(origin='shared public',**public_trace(public(plan['_task'](slot),f),r,t)))
 msgs=engineer(H1,feedback);msgs[1]['content']+='\nShared history: this inherited program presents quoted schema identifiers. No further history.'
 save_json(d/'INPUT.json',msgs)
 arms={};sources={}
 for name,state in states.items():
  folder=d/name;folder.mkdir();m.select(state);P=[];programs={}
  for k in range(4):
   p=folder/f'E{k}';p.mkdir();a=m.sample(msgs,seed(42,'common',k),f'common/{name}/E{k}','engineer',2048)
   (p/'raw.txt').write_text(a['text'])
   z=dict(slot=k,loaded=False,truncated=a['truncated'],tokens=len(a['completion_ids']))
   try:
    src,diag,no=extract(a,H1);programs[k]=src;z.update(source=sha(src),diagnosis=diag)
    (p/'source.py.txt').write_text(src)
    (p/'change.diff').write_text(''.join(difflib.unified_diff(H1.splitlines(True),src.splitlines(True))))
   except ValueError as ex:z['error']=str(ex)
   P.append(z)
  arms[name]=P;sources[name]=programs
 save_json(d/'SEALED.json',arms)
 chosen={}
 for name,P in arms.items():
  programs=sources[name]
  for z in P:
   k=z['slot']
   if k in programs:
    try:load(programs[k]);z['loaded']=True
    except Invalid as ex:z['error']=str(ex)
   pairs=[]
   for i,slot in enumerate(plan['score']):
    rng=seed(42,'commonScore',i);label=f'common/{name}/E{k}/T{i}'
    if z['loaded']:q=paired(label,slot,f,H1,programs[k],rng)
    else:
     u,_=play(label+'/parent',slot,f,H1,rng);q=dict(task=slot['index'],parent=u,child=None,delta=-u['score'],first=None)
    pairs.append(q)
   z.update(pairs=pairs,clean=z['loaded'] and all(normal(q['child']) for q in pairs),reward=sum(q['delta'] for q in pairs)/4,changed=any(q['first'] for q in pairs))
  chosen[name],_=lock(d/name,H1,programs,P)
 save_json(d/'DECISIONS.json',dict(chosen=chosen,arms=arms))
 for name,P in arms.items():
  for z in P:
   z['confirmation']=[]
   if not z['loaded']:continue
   for i,slot in enumerate(plan['confirm']):
    k=z['slot'];z['confirmation'].append(paired(f'common/{name}/E{k}/C{i}',slot,f,H1,sources[name][k],seed(42,'commonConfirm',i)))
  retained=(d/name/'retained.py.txt').read_text()
  final=[paired(f'common/{name}/final{i}',slot,f,H1,retained,seed(42,'commonConfirm',i)) for i,slot in enumerate(plan['confirm'])]
  save_json(d/name/'RESULT.json',dict(chosen=chosen[name],arms=P,final=final))
