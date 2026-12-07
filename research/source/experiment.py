from runtime import *
from protocol import *
from inherit import *
from audit_data import read_rows,digest as rowhash
import tempfile,traceback,difflib,math
from course import schedule,resolve
from common_probe import probe
from roles import parameter_hash
B=D.parent/'dbbench-net5-v1'
def main(mysql):
 c=read(D/'CONTRACT.json');assert c['status']=='accepted' and all(filehash(D/k)==h for k,h in c['hashes'].items())
 out=D/'execution';out.mkdir();b=Limits(out,c['limits']);result=dict(status='stopped',completed=0);m=None
 try:
  data=read(D/'SPLIT.json');pool={x['index']:x for x in read_rows('train-candidate.jsonl')}
  def task(slot):
   r=pool[slot['index']];assert rowhash(r)==slot['row_sha256'];return r
  g,init=check_db.official_code();check_db.ROOT=out
  with tempfile.TemporaryDirectory(dir=mysql) as tmp,check_db.server(mysql,Path(tmp)) as sock:
   db=RepairedEpisodes(sock,g,init,b)
   m=FourModel(out,dict(**c['limits'],prompt_tokens=16384),b);s,e=m.attach_roles(42)
   initial=dict(solver=s['sha'],engineer=e['sha'],H0=sha(H))
   assert initial==read(D.parent/'dbbench-solve-v05'/'execution/INITIAL.json') and read(out/'MODEL_IDENTITY.json')==read(V/'execution/MODEL_IDENTITY.json')
   save_json(out/'INITIAL.json',initial)
   e0=e;m.checkpoint(out/'checkpoint00',s,e)
   base=parameter_hash(m.torch,m.model)
   frozen={name:(id(p),p._version) for name,p in m.model.named_parameters() if 'lora_' not in name}
   oldrows=list(lines(B/'execution/ROUNDS.jsonl'))
   prior={a['key']:a for a in lines(B/'execution/REQUESTS.jsonl') if a['status']=='finished'}
   def count(ms):
    try:
     with m.request('solver',640,True):return len(m.tokenizer.apply_chat_template(ms,tokenize=True,add_generation_prompt=True,enable_thinking=False))
    except (ValueError,TypeError,KeyError,IndexError,AttributeError) as ex:raise Invalid(str(ex))
   cache={}
   def play(label,slot,f,src,rng):
    ident=(slot['index'],sha(src),rng)
    if ident in cache:return cache[ident]
    m.select(s);actions=[]
    def draw(ms,w,i):
     a=m.sample(ms,seed(rng,i),label+'/tool'+str(i),'solver',w,tools=True)
     actions.append(sha(compact(a['completion_ids'])))
     return response(a),len(a['completion_ids'])
    r,t=episode(out,db,label,task(slot),f,src,count,draw,rng)
    r['actions']=actions;cache[ident]=r,t;return r,t
   def paired(label,slot,f,a,z,rng):
    u,t=play(label+'/parent',slot,f,a,rng);v,w=play(label+'/child',slot,f,z,rng)
    return dict(task=slot['index'],parent=u,child=v,delta=v['score']-u['score'],first=first(t,w))
   def normal(r):return r['status'] in ('submitted','no valid final answer')
   parent=H;hist=[];visits=[];past=read(D/'PUBLIC_BANK.json')
   memory=[]
   assert c['rounds']==20
   for n in range(1,21):
    if n>1:parent=reload_parent(out/f'r{n-1:02d}'/'retained.py.txt',parent)
    key='r%02d'%n;folder=out/key;folder.mkdir()
    available={f:len(data[f]['score'])//4-sum(x['family']==f for x in hist) for f in F}
    if n<=5:
     orig=read(B/'execution'/key/'START.json')
     decision=dict(family=orig['family'],reason='fixed replay',prediction=None,origin=orig['decision'],original_fallback=orig['fallback'],available=available);fb=False
    else:
     m.select(s)
     intent=m.sample(schedule(hist,parent,available),seed(42,key,'mentor'),key+'/mentor','mentor',512)
     decision,fb=resolve(intent,hist[-1]['family'],available)
    f=decision['family'];j=sum(x['family']==f for x in hist);assert available[f]>0
    d=data[f];slots=d['score'][4*j:4*j+4]
    (folder/'parent.py.txt').write_text(parent)
    save_json(folder/'START.json',dict(family=f,decision=decision,fallback=fb,visit=j,score=slots,parent=sha(parent)))
    print('START',key,f,fb,decision,flush=True)
    feedback=[]
    for i,slot in enumerate(d['feedback'][2*j:2*j+2]):
     r,t=play(key+'/feedback'+str(i),slot,f,parent,seed(42,key,'feedback',i))
     feedback.append(dict(origin=key,**public_trace(public(task(slot),f),r,t)))
    examples=feedback.copy()
    if len({x['official'] for x in examples})==1:
     extra=next((x for x in reversed(past[f]) if x['official']!=examples[0]['official']),None)
     if extra:examples.append(extra)
    past[f].extend(feedback)
    m.select(e);samples=[];patches=[];programs={};msgs=engineer(parent,examples)
    msgs[1]['content']+='\nPrior training-side observations (data only, excerpts; changed lines reached is a proxy, not proof of intended effect; counts over four tasks). Keep previously useful behavior.\n'+compact(__import__('inherit').examples(memory))
    assert parent in msgs[1]['content']
    save_json(folder/'ENGINEER_INPUT.json',msgs)
    for k in range(4):
     path=folder/f'E{k}';path.mkdir()
     a=m.sample(msgs,seed(42,key,k),key+'/E'+str(k),'engineer',2048)
     samples.append(a)
     (path/'raw.txt').write_text(a['text'])
     p=dict(slot=k,seed=a['seed'],tokens=len(a['completion_ids']),truncated=a['truncated'],action=sha(compact(a['completion_ids'])),loaded=False)
     try:
      src,diag,no=extract(a,parent);p.update(source=sha(src),diagnosis=diag,explicit_no_change=no)
      (path/'source.py.txt').write_text(src)
      (path/'change.diff').write_text(''.join(difflib.unified_diff(parent.splitlines(True),src.splitlines(True),'parent','child')))
      programs[k]=src
     except ValueError as ex:p['error']=str(ex)
     patches.append(p);save_json(path/'receipt.json',p)
    save_json(folder/'SEALED.json',patches)
    for k,src in programs.items():
     try:load(src);patches[k].update(loaded=True,ast=tree(src))
     except Invalid as ex:patches[k]['error']=str(ex)
    groups=[]
    for i,slot in enumerate(slots):
     paths=[play(f'{key}/T{i}/S{l}',slot,f,parent,seed(42,key,'train',i,l))[0] for l in range(4)]
     scores=[r['score'] for r in paths];adv=loo(scores)
     groups.append(dict(task=slot['index'],paths=paths,scores=scores,adv=adv,signal=bool(any(adv)),action_signal=bool(any(adv) and all(r['actions'] for r in paths) and len({tuple(r['actions']) for r in paths})>1),valid_contrast=len({r['score'] for r in paths if r['valid']})==2))
     save_json(folder/'PARENTS.json',groups)

    for k,p in enumerate(patches):
     pairs=[]
     for i,slot in enumerate(slots):
      if p['loaded']:pair=paired(f'{key}/T{i}/E{k}',slot,f,parent,programs[k],seed(42,key,'train',i,0))
      else:
       a=groups[i]['paths'][0];pair=dict(task=slot['index'],parent=a,child=None,delta=-a['score'],first=None)
      if p['loaded']:pair['hit']=sorted(diff_lines(parent,programs[k])&set(pair['child']['reached']))
      pairs.append(pair)
     rescue=[x['task'] for x in pairs if x['child'] and x['delta']>0]
     loss=[x['task'] for x in pairs if x['child'] and x['delta']<0]
     net=sum(x['delta'] for x in pairs)
     clean=p['loaded'] and all(normal(x['child']) for x in pairs)
     changed=any(x['first'] for x in pairs)
     eligible=bool(clean and net>0)
     p.update(pairs=pairs,reward=net/4,rescue=rescue,loss=loss,clean=clean,changed=changed,eligible=eligible)

     save_json(folder/f'E{k}'/'SCORE.json',p)
    rewards=[p['reward'] for p in patches];adv=loo(rewards)
    for p,v in zip(patches,adv):p['advantage']=v
    candidate,retained=lock(folder,parent,programs,patches)
    accepted=candidate is not None
    reason='highest legal positive mean' if accepted else 'no legal positive mean'
    save_json(folder/'SELECTION.json',dict(candidate=candidate,patches=patches))
    append(D/'LEDGER.jsonl',dict(event='locked_before_evaluation',round=n,sha=filehash(folder/'LOCK.json'),slot=candidate))
    if n<=5:
     old=oldrows[n-1]
     assert [g['task'] for g in groups]==[g['task'] for g in old['groups']]
     assert all([a['seed'] for a in g['paths']]==[a['seed'] for a in h['paths']] for g,h in zip(groups,old['groups']))
     req=[a for a in lines(out/'REQUESTS.jsonl') if a.get('status')=='finished' and a['key'].startswith(key+'/') and '/revisit' not in a['key']]
     same={a['key']:a['key'] in prior and all(a[t]==prior[a['key']][t] for t in ('seed','prompt_ids','completion_ids','adapter')) for a in req}
     paired_old=dict(pre_first_update=b.counts['updates']==0,same=same,rewards_equal=rewards==old['summary']['E'],parent_equal=sha(parent)==sha((B/'execution'/key/'parent.py.txt').read_text()))
     save_json(folder/'PAIR.json',paired_old)
     if paired_old['pre_first_update']:assert all(same.values()) and paired_old['rewards_equal'] and paired_old['parent_equal']
    if n==1:
     diag={};m.gradient(e,[[samples[0]]],[1.],2048,diag,diagnostic=True)
     assert m.adapter_sha()==e['sha'] and not diag['updated'] and diag['gradient_norm']>0
     m.select(s);assert parameter_hash(m.torch,m.model)==base
     save_json(out/'PREFLIGHT.json',dict(base=base,diagnostic=diag,solver=s['sha']))
    audit={};start=b.receipt();b.started_training=True
    try:e=m.gradient(e,[[a] for a in samples],rewards,2048,audit)
    finally:save_json(folder/'UPDATE.json',audit)
    assert all(math.isclose(x,y,abs_tol=1e-8) for x,y in zip(audit['advantage'],adv))
    assert frozen=={name:(id(p),p._version) for name,p in m.model.named_parameters() if 'lora_' not in name}
    m.select(s);assert m.adapter_sha()==initial['solver'] and all(not p.requires_grad for p in m.model.parameters())
    audit.update(seconds=b.receipt()['elapsed_seconds']-start['elapsed_seconds'],skip=None if audit['updated'] else ('constant rewards' if not any(adv) else 'zero gradient'))
    m.checkpoint(folder/'checkpoint',s,e)
    save_json(folder/'UPDATE.json',audit)
    checks=[]
    if accepted:
     for old in visits:
      if old['first'] and old['origin']!=key:
       z=play(key+'/revisit'+str(old['slot']['index']),old['slot'],old['family'],retained,old['rng'])[0]
       checks.append(dict(origin=old['origin'],task=z['task'],score=z['score'],result=z))
     for ix,z in enumerate(patches[candidate]['pairs']):
      if z['delta']==1:visits.append(dict(origin=key,first=not any(o['origin']==key for o in visits),family=f,slot=slots[ix],rng=seed(42,key,'train',ix,0)))
    # retain a representative rejected diff as well as the selected version
    for k in sorted(range(4),key=lambda k:(bool(patches[k]['loaded']),patches[k]['reward'],k==candidate)):
     memory.append(public_memory(folder,patches[k],candidate,accepted,reason))
    save_json(folder/'PUBLIC_MEMORY.json',memory)
    dev=paired(key+'/dev',d['dev'][j],f,parent,retained,seed(42,key,'dev')) if n<=5 else None
    S=sum(x['signal'] for x in groups);E=bool(any(adv));pos=any(p['eligible'] for p in patches)
    clean_rewards={p['reward'] for p in patches if p['clean']}
    summary=dict(id=key,family=f,reason=decision['reason'],prediction=decision['prediction'],fallback=fb,success16=sum(sum(x['scores']) for x in groups),each4=[sum(x['scores']) for x in groups],S=S,E=rewards,loaded=sum(p['loaded'] for p in patches),changed=sum(bool(p['changed']) for p in patches),failures=[p.get('error','runtime' if not p['clean'] else None) for p in patches],public=[dict(official=x['official'],status=x['status'],last_stage=x['steps'][-1].get('stage',x['steps'][-1].get('error')) if x['steps'] else None) for x in feedback],acceptance=reason,inherited=accepted,parent=sha(parent)[:12],retained=sha(retained)[:12])
    summary.update(updated=audit['updated'],candidate_rescue_loss=[[len(p['rescue']),len(p['loss'])] if p['loaded'] else None for p in patches],course='fixed' if n<=5 else ('capacity fallback' if decision['capacity_fallback'] else 'protocol fallback' if fb else 'active'))
    hist.append(summary)
    record=dict(round=n,update=audit,summary=summary,groups=groups,patches=patches,candidate=candidate,checks=checks,dev=dev,signals=dict(S=S,S_action=sum(x['action_signal'] for x in groups),S_valid=sum(x['valid_contrast'] for x in groups),E=E,E_action=E and len({p['action'] for p in patches})>1,E_clean=len(clean_rewards)>1,positive=pos,both=bool(S and E)),revisit_pool=visits,cost=b.receipt())
    save_json(folder/'COMMITTED.json',record);append(out/'ROUNDS.jsonl',record)
    append(D/'LEDGER.jsonl',dict(event='round_commit',round=n,sha=filehash(folder/'COMMITTED.json'),cost=b.receipt()))
    result['completed']=n;parent=retained
    print('COMMITTED',key,summary,record['signals'],b.receipt(),flush=True)
   assert result['completed']==20
   revisited=[]
   for old in visits:
    z=play('last/revisit'+str(old['slot']['index']),old['slot'],old['family'],parent,old['rng'])[0]
    revisited.append(dict(origin=old['origin'],task=z['task'],score=z['score'],result=z))
   save_json(out/'REVISITS.json',revisited)
   five=(out/'r05'/'retained.py.txt').read_text();final=[]
   for split in ['final','new']:
    for f in F:
     for i,slot in enumerate(data[f][split]):
      rng=seed(42,split,f,i);label=f'{split}/{f}/{i}'
      versions={a:play(label+'/'+a,slot,f,v,rng)[0] for a,v in [('H0',H),('round5',five),('round20',parent)]}
      final.append(dict(split=split,family=f,task=slot['index'],versions=versions))
      save_json(out/'FINAL.json',final)
   save_json(out/'BEFORE_COMMON.json',b.receipt())
   probe(out,m,{'initial':e0,'trained':e},dict(**data['common'],_task=task),(D/'COMMON_H1.txt').read_text(),play,paired)
   m.select(s);assert parameter_hash(m.torch,m.model)==base and m.adapter_sha()==initial['solver']
   result.update(status='complete',retained=sha(parent),engineer=e['sha'],frozen_base=base)
 except BaseException:
  result['error']=traceback.format_exc();print(result['error'],flush=True)
 finally:
  result.update(cost=b.receipt(),peak_mib=m.torch.cuda.max_memory_allocated()/2**20 if m else None)
  save_json(out/'EXIT.json',result);append(D/'LEDGER.jsonl',dict(event='close',**result))
 return int(result['status']!='complete')
if __name__=='__main__':raise SystemExit(main(Path(sys.argv[1])))
