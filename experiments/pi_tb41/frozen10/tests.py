from controller import *
from pi_rsi.fixtures import Script
from pi_rsi.runner import manifest
import tempfile,register
register.cfg=cfg
assert contract['parameters']==manifest(cfg,data,read(D/'r000/retained.json'),"LIVE")
try:tasks_from(read(D/"split.json"),cfg)
except ValueError as e:assert "audit" in str(e)
else:raise RuntimeError("split leak")
blocked=read(D/'resources.json')["blocked"]
counts=Counter(read(D/"r000/state.json")['used'])
class Fake:
    def run(self,source,task,random_seed):
        return dict(status="scored",ok=int("1" in source["fixture.txt"]),calls=0,tokens=0,behavior=digest(source),trace=[])
def replay(root,restore_at):
    parent={"fixture.txt":"bits=0000"}
    state=dict(cards={},used=[],history=[],mlp=None,pending=[])
    selected=[]
    for i in range(1,11):
        if i==restore_at:
            old=root/str(i-1);verify(old)
            parent=read(old/"retained.json");state=read(old/"state.json")
        p=root/str(i);p.mkdir()
        old=digest(parent)
        parent,r=run_round(cfg,i+1,data,parent,Script(),Fake(),state,p,development_plan=plans[str(i)]['plan'])
        assert digest(read(p/"parent.json"))==old and r["parent"]==old
        assert r['engineer']['updated']==False and len(r['candidates'])==8
        save(p/"state.json",state);seal(p)
        selected.append((r['retained'],r['selected'],r["check_ids"]))
    assert selected[0][1] and selected[1][2] and selected[0][0]!=digest({"fixture.txt":"bits=0000"})
    return selected
for i in range(1,11):
    expected=register.schedule(data,counts,i+1,blocked)
    assert plans[str(i)]["plan"]==expected
    assert all(len(set(expected[b]['tasks']))==5 for b in 'AB')
    counts.update(set(expected['A']['tasks']+expected['B']['tasks']))
assert set(counts)==set(data)-set(blocked)
assert len({taskdir(i,ph,q,h) for i in range(1,11) for ph in ['feedback','check'] for q in data for h in ('a','b')})==2640
with tempfile.TemporaryDirectory() as a,tempfile.TemporaryDirectory() as b:
    assert replay(Path(a),None)==replay(Path(b),3)
with (D/'test.lock').open("a") as x,(D/'test.lock').open('a') as y:
    fcntl.flock(x,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:fcntl.flock(y,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:pass
    else:raise RuntimeError("no mutex")
save(D/"tests.json",dict(ok=True,offline=True,coverage=len(counts),checks=['recompute plans','strict split default','cache keys','lock','synthetic inheritance','P2 recheck','10 rounds with and without restart']))

