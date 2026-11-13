"""Meaningful boundary tests on handwritten fixtures, not task/model evaluation."""
import hashlib,json,sys
from pathlib import Path
from core import Harness,Ledger,SLOTS,sampling_request,cache_key
B=Path(__file__).resolve().parent;checks=[]
assert not (B/'RESULTS.json').exists()
def reject(exc,fn):
    try:fn()
    except exc:return
    raise AssertionError('Expected rejection did not occur')
p=Harness('Read the request.','Check your answer against the request.')
for a in ('new draft A','new draft B','new draft C'):
    for b in ('review A','review B','review C'):
        h=p.edit(dict(zip(SLOTS,(a,b))))
        assert h.without(p,SLOTS[0])==p.edit({SLOTS[1]:b})
        assert h.without(p,SLOTS[1])==p.edit({SLOTS[0]:a})
checks.append('9 combinations: own-slot restoration invariant; other edit retained')
reject(ValueError,lambda:p.edit({'max_new_tokens':9999}))
reject(ValueError,lambda:p.edit({SLOTS[0]:''}));reject(ValueError,lambda:p.edit({SLOTS[0]:'x\0y'}))
checks.append('Runtime-control and invalid-text edits denied')
context={'phase':'train','split':'train','support_task_ids':['t1'],'feedback':'prior support only'}
a=sampling_request(p,context,SLOTS[0],0,42);b=sampling_request(p,context,SLOTS[1],0,42)
assert a['shared_context_hash']==b['shared_context_hash'] and a['stream_id']!=b['stream_id']
reject(PermissionError,lambda:sampling_request(p,{**context,'phase':'query','split':'ood_query'},SLOTS[0],0,42))
reject(ValueError,lambda:sampling_request(p,{**context,'sampled_other_edit':'leak'},SLOTS[0],0,42))
checks.append('Closed independent-request metadata; query feedback denied (not a sampling proof)')
identity={'base_revision':'rev','quantization':'NF4','tokenizer_revision':'tok','decoding':{'seed':0},'adapter_state':'disabled'}
args=dict(harness=p,task_id='t1',task_hash='task-bytes',split='dev',phase='selection',executor=identity,verifier_revision='checker')
key=cache_key(**args)
for k,v in [('base_revision','rev2'),('quantization','other'),('tokenizer_revision','tok2'),('decoding',{'seed':1})]:
    assert cache_key(**{**args,'executor':{**identity,k:v}})!=key
assert cache_key(**{**args,'verifier_revision':'checker2'})!=key
assert cache_key(**{**args,'task_hash':'other-bytes'})!=key
reject(ValueError,lambda:cache_key(**{**args,'executor':{**identity,'adapter_state':'actor'}}))
reject(PermissionError,lambda:cache_key(**{**args,'split':'ood_query'}))
checks.append('Cache identity covers Executor/task/checker; actor adapter and query selection denied')
l=Ledger(episodes=3,calls=2,input_tokens=20,output_tokens=12)
e=l.episode(phase='initial',split='pilot',key=key)
r=l.reserve(role='executor',phase='initial',split='pilot',input_tokens=5,max_output_tokens=6,episode=e,stage='draft')
assert l.summary()['call_attempts']==0
reject(ValueError,lambda:l.reserve(role='executor',phase='initial',split='pilot',input_tokens=5,max_output_tokens=6,episode=e,stage='review'))
l.start(r);l.complete(r,input_tokens=5,output_tokens=3)
assert not l.episodes[e]['complete'] and l.charged['output_tokens']==3
s=l.reserve(role='executor',phase='initial',split='pilot',input_tokens=5,max_output_tokens=6,episode=e,stage='review')
l.start(s);l.complete(s,input_tokens=5,output_tokens=4)
assert l.episodes[e]['complete'] and l.charged['output_tokens']==7
reject(ValueError,lambda:l.complete(s,input_tokens=5,output_tokens=4))
reject(RuntimeError,lambda:l.reserve(role='proposer',phase='initial',split='pilot',input_tokens=1,max_output_tokens=1))
assert l.summary()['call_attempts']==2 and l.summary()['completed_measured_calls']==2
checks.append('Two measured stages required; unused output released; duplicate/exhausted call blocked before start')
warm=l.episode(phase='initial',split='pilot',key=key,cache_hit=True)
assert l.summary()['cache_hits']==1 and l.charged['episodes']==2 and l.summary()['call_attempts']==2
reject(ValueError,lambda:l.reserve(role='executor',phase='initial',split='pilot',input_tokens=1,max_output_tokens=1,episode=warm,stage='draft'))
checks.append('Warm cache still charges logical episode and cannot generate hidden calls')
f=Ledger(episodes=1,calls=1,input_tokens=4,output_tokens=5)
x=f.reserve(role='proposer',phase='train',split='train',input_tokens=4,max_output_tokens=5)
f.start(x);f.fail(x,'synthetic failure')
assert f.charged['calls']==1 and f.charged['output_tokens']==5 and f.summary()['failed_unknown_usage_calls']==1
reject(ValueError,lambda:f.start(x));reject(ValueError,lambda:f.complete(x,input_tokens=4,output_tokens=0))
checks.append('Failure consumes full reservation; cannot recycle receipt or claim zero usage')
o=Ledger(episodes=1,calls=1,input_tokens=4,output_tokens=5)
x=o.reserve(role='proposer',phase='train',split='train',input_tokens=4,max_output_tokens=5);o.start(x)
reject(ValueError,lambda:o.complete(x,input_tokens=4,output_tokens=6))
assert o.charged['output_tokens']==5 and o.receipts[x]['status']=='started'
reject(PermissionError,lambda:o.episode(phase='train',split='ood_query',key='leak'))
reject(ValueError,lambda:Ledger(episodes=True,calls=1,input_tokens=1,output_tokens=1))
checks.append('Over-limit measurement keeps reservation; query leakage and Boolean budgets rejected')
assert 'torch' not in sys.modules and 'transformers' not in sys.modules
result={'status':'PASS_CPU_CONTRACT_ONLY','checks':checks,'completed_mock_episode':l.summary(),
 'failed_mock_call':f.summary(),'counts':{'models':0,'model_forwards':0,'GPU_calls':0,'training_updates':0,'paid_API_calls':0},
 'limitations':'Handwritten fixtures only; not actual sampling independence, tokenization, adapter isolation, IFEval verifier or real model behavior.',
 'source_sha256':{n:hashlib.sha256((B/n).read_bytes()).hexdigest() for n in ('core.py','test_contract.py','PLAN.md')}}
with (B/'RESULTS.json').open('x') as f:json.dump(result,f,indent=2)
print(json.dumps(result,indent=2))
