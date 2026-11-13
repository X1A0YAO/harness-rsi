"""CPU integration boundaries on fixture calls and frozen public task IDs."""
import json,sys
from pathlib import Path
from unittest.mock import patch
from journal import Registry,JournalLedger,read_journal,digest,Harness
B=Path(__file__).resolve().parent;OUT=B/'test_artifacts';OUT.mkdir(exist_ok=False)
registry=Registry(B.parent/'ifeval_metadata_v1/CANDIDATE_SPLITS.json')
ids={s:next(k for k,v in registry.mapping.items() if v==s) for s in set(registry.mapping.values())}
checks=[]
def reject(error,fn):
    try:fn()
    except error:return
    raise AssertionError('Expected fail-closed rejection missing')
parent=Harness('Follow the request.','Review and correct your answer.')
context={'phase':'train','split':'train','support_task_ids':[ids['train']],'feedback':'training support only'}
requests=registry.requests(parent,context,0,42)
assert all(type(x) is bytes for x in requests)
a,b=map(json.loads,requests);assert a['shared_context_hash']==b['shared_context_hash'] and a['stream_id']!=b['stream_id']
context['feedback']='changed caller object';assert json.loads(requests[0])['context']['feedback']=='training support only'
reject(PermissionError,lambda:registry.requests(parent,{**context,'support_task_ids':[ids['ood_query']]},0,42))
reject(PermissionError,lambda:registry.requests(parent,{**context,'support_task_ids':[ids['iid_query']]},0,42))
checks.append('Actual query IDs rejected despite spoofed train label; immutable paired request bytes')
j=JournalLedger(OUT/'two_pass.jsonl',registry,episodes=3,calls=2,input_tokens=20,output_tokens=20)
e=j.episode(task_id=ids['pilot'],phase='initial',key='fixture')
for stage in ('draft','review'):
    r=j.reserve_executor(e,stage,input_tokens=5,max_output_tokens=7)
    before_start=read_journal(j.path,registry)
    assert before_start['state']['receipts'][str(r)]['status']=='reserved'
    assert before_start['state']['charged']['output_tokens']>=7
    j.start(r);j.complete(r,input_tokens=5,output_tokens=3)
warm=j.episode(task_id=ids['pilot'],phase='initial',key='fixture',cache_hit=True)
recovered=read_journal(j.path,registry)
assert recovered['state']['charged']=={'calls':2,'episodes':2,'input_tokens':10,'output_tokens':6}
assert recovered['state']['episodes'][str(warm)]['cache_hit']
first=json.loads(j.path.read_text().splitlines()[0]);assert first['state']['episodes']=={} and first['state']['receipts']=={}
reject(FileExistsError,lambda:JournalLedger(j.path,registry,episodes=1,calls=1,input_tokens=1,output_tokens=1))
checks.append('Fsync-backed reservation visible before mock start; two-pass/cache totals and old snapshots conserved; duplicate writer denied')
p=JournalLedger(OUT/'pending.jsonl',registry,episodes=1,calls=2,input_tokens=10,output_tokens=10)
r=p.reserve_proposer(task_ids=[ids['train']],phase='train',input_tokens=3,max_output_tokens=5);p.start(r)
pending=read_journal(p.path,registry)
assert pending['mode']=='READ_ONLY_NO_CALL_RESUMPTION' and pending['state']['charged']['output_tokens']==5
assert pending['pending_or_failed_receipts']==['0']
p.fail(r,'synthetic unknown usage');failed=read_journal(p.path,registry)
assert failed['state']['charged']['output_tokens']==5 and failed['state']['receipts']['0']['status']=='failed_unknown_usage'
reject(PermissionError,lambda:p.reserve_proposer(task_ids=[ids['ood_query']],phase='train',input_tokens=1,max_output_tokens=1))
checks.append('Pending/failed read-only recovery retains worst-case resources and never restarts inference')
bad=OUT/'torn.jsonl';bad.write_bytes(j.path.read_bytes()+b'{')
reject(ValueError,lambda:read_journal(bad,registry))
bad=OUT/'tampered.jsonl';rows=j.path.read_text().splitlines();obj=json.loads(rows[-1]);obj['state']['charged']['output_tokens']+=1
rows[-1]=json.dumps(obj);bad.write_text('\n'.join(rows)+'\n')
reject(ValueError,lambda:read_journal(bad,registry))
obj.pop('hash');obj['hash']=digest(obj);rows[-1]=json.dumps(obj);bad=OUT/'rehashed_bad_budget.jsonl';bad.write_text('\n'.join(rows)+'\n')
reject(ValueError,lambda:read_journal(bad,registry))
checks.append('Torn/hash-tampered journals rejected; recomputed hash cannot hide receipt-budget mismatch')
f=JournalLedger(OUT/'fsync_failure.jsonl',registry,episodes=1,calls=1,input_tokens=5,output_tokens=5)
with patch('journal.os.fsync',side_effect=OSError('synthetic persistence failure')):
    reject(OSError,lambda:f.reserve_proposer(task_ids=[ids['train']],phase='train',input_tokens=2,max_output_tokens=5))
assert f.poisoned and f.core.charged['output_tokens']==5
reject(RuntimeError,lambda:f.start(0))
checks.append('Injected fsync failure poisons writer and blocks calls while retaining reservation')
bulk=JournalLedger(OUT/'twelve_receipts.jsonl',registry,episodes=0,calls=12,input_tokens=12,output_tokens=12)
for _ in range(12):
    r=bulk.reserve_proposer(task_ids=[ids['train']],phase='train',input_tokens=1,max_output_tokens=1)
    bulk.start(r);bulk.complete(r,input_tokens=1,output_tokens=1)
back=read_journal(bulk.path,registry)
assert back['state']['charged']['calls']==12 and len(back['state']['receipts'])==12
checks.append('Canonical receipt-key hashing remains valid beyond single-digit IDs')
assert 'torch' not in sys.modules and 'transformers' not in sys.modules
import hashlib
result={'status':'PASS_CPU_JOURNAL_CONTRACT_ONLY','checks':checks,'registry_sha256':registry.sha256,
 'two_pass_and_cache':recovered,'pending_recovery':pending,'failed_recovery':failed,
 'counts':{'fixture_reference_receipts':len(j.core.receipts)+len(p.core.receipts)+len(f.core.receipts)+len(bulk.core.receipts),
   'model_or_verifier_calls':0,'GPU_calls':0,'training_updates':0,'paid_API_calls':0},
 'source_sha256':{n:hashlib.sha256((B/n).read_bytes()).hexdigest() for n in ('PLAN.md','journal.py','test_journal.py')},
 'artifact_sha256':{x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in OUT.iterdir()},
 'limitations':'Single-process fixture persistence only, not actual power-loss, concurrency, model/tokenizer/adapter isolation, semantic leakage protection or a production experiment runner.'}
with (B/'RESULTS.json').open('x') as file:json.dump(result,file,indent=2)
print(json.dumps({k:result[k] for k in ('status','checks','counts','limitations')},indent=2))
