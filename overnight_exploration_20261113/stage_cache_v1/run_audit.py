"""Finite deterministic accounting matrix, not real task or reward evaluation."""
import copy,hashlib,itertools,json,sys,time
from pathlib import Path
from cache import Graph,Registry,Harness,fingerprint
B=Path(__file__).resolve().parent;START=time.monotonic()
assert not (B/'RESULTS.json').exists()
registry=Registry(B.parent/'ifeval_metadata_v1/CANDIDATE_SPLITS.json')
task=next(k for k,s in registry.mapping.items() if s=='train')
query=next(k for k,s in registry.mapping.items() if s=='iid_query')
parent=Harness('parent draft','parent review')
identity={'base_revision':'MOCK_NO_MODEL','quantization':'MOCK_NO_WEIGHTS','tokenizer_revision':'MOCK_TEXT',
          'decoding':{'policy':'deterministic_given_nonce'},'adapter_state':'disabled'}
unique=[Harness('draft '+str(i),'review '+str(i)) for i in range(4)]
scenarios={'distinct':unique,'noop':[parent]*4,'repeated':[unique[0]]*4,
 'mixed':[unique[0],Harness(parent.draft_instruction,'review 1'),Harness('draft 2',parent.review_instruction),parent]}
patterns=list(itertools.product((0,1),repeat=4));global_counter=[0];trials=[];reference={};checks=[]
def reject(exc,fn):
    try:fn()
    except exc:return
    raise AssertionError('Expected identity/access denial')
with (B/'mock_calls.jsonl').open('x') as trace,(B/'trials.jsonl').open('x') as log:
    for scenario,proposals in scenarios.items():
        for nonce_design in ('shared','paired_per_parent'):
            nonces=['shared-0']*4 if nonce_design=='shared' else ['parent-'+str(i) for i in range(4)]
            for warm in (False,True):
                for policy in Graph.POLICIES:  # no-cache reference is always first
                    for method,chosen in [('O',None),('F',None)]+[('S',x) for x in patterns]:
                        assert time.monotonic()-START<65
                        trial=len(trials);graph=Graph(policy,registry,task,copy.deepcopy(identity),trace,trial,global_counter)
                        outputs=[]
                        if warm:
                            for nonce in dict.fromkeys(nonces):outputs.append(graph.evaluate(parent,'train',nonce))
                        warm_calls=graph.calls;warm_episodes=graph.logical
                        for h,nonce in zip(proposals,nonces):outputs.append(graph.evaluate(h,'train',nonce))
                        if method!='O':
                            for i,(h,nonce) in enumerate(zip(proposals,nonces)):
                                for j in ((0,1) if method=='F' else (chosen[i],)):
                                    outputs.append(graph.evaluate(h.without(parent,('draft_instruction','review_instruction')[j]),'counterfactual',nonce))
                        sig=(scenario,nonce_design,warm,method,chosen)
                        value=fingerprint(outputs)
                        if policy=='none':reference[sig]=value
                        else:assert reference[sig]==value,'Cache changed generated outputs'
                        row={'trial':trial,'scenario':scenario,'nonce_design':nonce_design,'prewarm_charged':warm,
                          'cache_policy':policy,'method':method,'selected_components':chosen,
                          'logical_episodes':graph.logical,'naive_two_pass_call_equivalent':2*graph.logical,
                          'actual_mock_calls':graph.calls,'charged_prewarm_mock_calls':warm_calls,'charged_prewarm_episodes':warm_episodes,
                          'draft_calls':graph.stage_counts['draft'],'review_calls':graph.stage_counts['review'],
                          'episode_cache_hits':graph.episode_hits,'stage_cache_hits':graph.stage_hits,'outcome_hash':value}
                        trials.append(row);log.write(json.dumps(row)+'\n');log.flush();trace.flush()
    assert len(trials)==1152 and sum(x['logical_episodes'] for x in trials)<=18432
    # Identity and pre-lookup authorization controls use no additional backend calls.
    control=Graph('stage_semantic',registry,task,copy.deepcopy(identity),trace,'controls',global_counter)
    p=control.payload('draft',unique[0],'n0',None,'train')
    assert p==control.payload('draft',Harness(unique[0].draft_instruction,'other review'),'n0',None,'train')
    for key,value in [('base_revision','OTHER'),('tokenizer_revision','OTHER'),('quantization','OTHER'),('decoding',{'policy':'other'})]:
        other=copy.deepcopy(identity);other[key]=value
        c=Graph('stage_semantic',registry,task,other,trace,'controls',global_counter)
        assert fingerprint(c.payload('draft',unique[0],'n0',None,'train'))!=fingerprint(p)
    assert fingerprint(control.payload('draft',unique[0],'n1',None,'train'))!=fingerprint(p)
    control.task_text+=' changed';assert fingerprint(control.payload('draft',unique[0],'n0',None,'train'))!=fingerprint(p)
    c=Graph('stage_semantic',registry,query,copy.deepcopy(identity),trace,'controls',global_counter)
    reject(PermissionError,lambda:c.evaluate(unique[0],'train','n0'))
    reject(PermissionError,lambda:control.evaluate(unique[0],'query','n0'))
    reject(ValueError,lambda:Graph('stage_semantic',registry,task,{**identity,'adapter_state':'actor'},trace,'controls',global_counter))
    assert control.calls==c.calls==0
    checks.extend(['All cached outputs match no-cache counterparts','Task-ID access checked before lookup',
      'Nonce/Executor/tokenizer/precision/decoding/task changes invalidate stage identity',
      'Draft identity excludes only downstream review instruction','Actor-enabled Executor metadata rejected'])
aggregates=[]
for scenario in scenarios:
    for nonce in ('shared','paired_per_parent'):
        for warm in (False,True):
            for policy in Graph.POLICIES:
                for method in ('O','F','S'):
                    rows=[r for r in trials if (r['scenario'],r['nonce_design'],r['prewarm_charged'],r['cache_policy'],r['method'])==(scenario,nonce,warm,policy,method)]
                    assert len(rows)==(16 if method=='S' else 1)
                    mean=lambda k:sum(x[k] for x in rows)/len(rows)
                    aggregates.append({'scenario':scenario,'nonce_design':nonce,'prewarm_charged':warm,'cache_policy':policy,'method':method,
                      'mean_mock_calls':mean('actual_mock_calls'),'min_mock_calls':min(x['actual_mock_calls'] for x in rows),
                      'max_mock_calls':max(x['actual_mock_calls'] for x in rows),'logical_episodes':mean('logical_episodes'),
                      'mean_prewarm_calls':mean('charged_prewarm_mock_calls'),'mean_draft_calls':mean('draft_calls'),'mean_review_calls':mean('review_calls')})
def get(nonce,policy,method,scenario='distinct',warm=False):
    return next(r['mean_mock_calls'] for r in aggregates if (r['nonce_design'],r['cache_policy'],r['method'],r['scenario'],r['prewarm_charged'])==(nonce,policy,method,scenario,warm))
for nonce,expected in [('shared',[8,17,12.9375]),('paired_per_parent',[8,20,14])]:
    assert [get(nonce,'stage_semantic',m) for m in ('O','F','S')]==expected
    assert [get(nonce,'none',m) for m in ('O','F','S')]==[8,24,16]
assert get('shared','episode_phase','F','noop')==4 and get('shared','episode_semantic','F','noop')==2
assert 'torch' not in sys.modules and 'transformers' not in sys.modules
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
result={'status':'PASS_CPU_STAGE_CACHE_CONTRACT','trials':len(trials),'mock_backend_calls':global_counter[0],
 'logical_episodes':sum(r['logical_episodes'] for r in trials),'checks':checks,'aggregates':aggregates,
 'fixture_task_id':task,'task_text_is_handwritten_mock':True,'registry_sha256':registry.sha256,
 'counts':{'real_Executor_calls':0,'verifier_calls':0,'LLM_calls':0,'GPU_calls':0,'training_updates':0,'paid_API_calls':0},
 'source_sha256':{n:sha(B/n) for n in ('cache.py','run_audit.py','PLAN.md')},
 'data_sha256':{n:sha(B/n) for n in ('mock_calls.jsonl','trials.jsonl')},'elapsed_seconds':time.monotonic()-START,
 'limits':'Deterministic mock function only; no actual latency/token savings, reward/gradient variance, learning advantage or transfer.'}
with (B/'RESULTS.json').open('x') as f:json.dump(result,f,indent=2)
print(json.dumps({k:result[k] for k in ('status','trials','mock_backend_calls','logical_episodes','checks','counts','elapsed_seconds')},indent=2))
