import difflib,hashlib
def normal(r):return r['status'] in ('submitted','no valid final answer')
def choose(patches):
 valid=[p for p in patches if p['clean'] and p['reward']>0]
 return max(valid,key=lambda p:(p['reward'],-p['slot']))['slot'] if valid else None
def lock(folder,parent,programs,patches):
 import json
 k=choose(patches);s=parent if k is None else programs[k]
 with (folder/'retained.py.txt').open('x',encoding='utf8') as f:f.write(s)
 with (folder/'LOCK.json').open('x') as f:json.dump(dict(slot=k,source=hashlib.sha256(s.encode()).hexdigest(),scores=[(x['clean'],x['reward']) for x in patches]),f)
 return k,reload_parent(folder/'retained.py.txt',s)
def reload_parent(file,expected):
 s=file.read_text(encoding='utf8')
 if s!=expected:raise RuntimeError('retained source mismatch')
 return s
def diff_lines(a,b):
 return {i+1 for op,_,__,lo,hi in difflib.SequenceMatcher(None,a.splitlines(),b.splitlines(),autojunk=False).get_opcodes() if op!='equal' for i in range(lo,hi)}
def public_memory(folder,p,chosen,accepted,reason):
 selected=p['slot']==chosen
 path=folder/f"E{p['slot']}"
 diff=(path/'change.diff').read_text() if (path/'change.diff').exists() else ''
 return dict(round=folder.name,slot=p['slot'],inherited=selected and accepted,decision=reason if selected else ('lower rank' if p['eligible'] else 'ineligible'),delivery=p.get('error','')[:90],hypothesis=p.get('diagnosis','')[:240],diff_excerpt=diff[diff.find('@@'):][:440] if diff else '',changed_line_reached_on=sum(bool(z.get('hit')) for z in p['pairs']) if p['loaded'] else None,behavior_changed_on=sum(bool(z['first']) for z in p['pairs']) if p['loaded'] else None,rescues=len(p['rescue']) if p['loaded'] else None,regressions=len(p['loss']) if p['loaded'] else None,net=p['reward'])
def examples(memory):
 result=[]
 for flag in [True,False]:
  m=[x for x in memory if x['inherited']==flag]
  if m:result.append(m[-1])
 return result
