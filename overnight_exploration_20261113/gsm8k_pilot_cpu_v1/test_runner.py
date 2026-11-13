"""Fixed CPU controls. Scripted text/scores are NOT GSM8K model results."""
import datetime,hashlib,json,math,socket,sys,time
from pathlib import Path
START=time.monotonic();B=Path(__file__).resolve().parent
assert not (B/'RESULTS.json').exists()
assert datetime.datetime.now(datetime.timezone.utc)<datetime.datetime(2026,11,14,tzinfo=datetime.timezone.utc)
def no_network(*args,**kwargs):raise RuntimeError('CPU mock run forbids networking')
socket.socket.connect=no_network;socket.getaddrinfo=no_network
from protocol import Registry,Catalog,Renderer,SLOTS,CAPS,read_journal,sha,C,digest
from runner import Engine
sys.path.insert(0,str(C));from score import score,parse_number

class Codec:
    """UTF8 bytes only: deliberately NOT a Qwen tokenizer or length measurement."""
    identity='HANDWRITTEN_MOCK_BYTE_CODEC';eos_id=256;special_ids={256,257}
    special_text=('<|im_end|>','<|im_start|>')
    def encode(self,text):return tuple(text.encode())
    def decode(self,ids):return bytes(ids).decode(errors='replace')
    def valid_id(self,value):return 0<=value<=257
    def chat(self,system,body):return 'system:\n'+system+'\nuser:\n'+body+'\nassistant:\n'

registry=Registry();codec=Codec();renderer=Renderer(codec)
class FixtureCatalog:
    kind='HANDWRITTEN_MOCK_NOT_BENCHMARK'
    def __init__(self,swapped=False):self.swapped=swapped;self.scores=0
    def public_task(self,key,phase):
        registry.split(key,phase)
        label='support' if key in registry.support else ('changed_query' if self.swapped else 'query')
        return {'id':key,'question':'MOCK public '+label+' question '+key.rsplit('/',1)[-1]}
    def score(self,key,response,phase):
        registry.split(key,phase);self.scores+=1
        target='42' if key in registry.support else ('44' if self.swapped else '43')
        return score(response,parse_number(target))

GLOBAL_CALLS=[0];BACKENDS=[];controls=[];cases=[]
class Backend:
    kind='SCRIPTED_MOCK_NO_MODEL'
    def __init__(self,mode='normal'):
        self.mode=mode;self.calls=0;self.requests=[];BACKENDS.append(self)
    def generate(self,payload):
        assert isinstance(payload,bytes)
        GLOBAL_CALLS[0]+=1;self.calls+=1
        assert GLOBAL_CALLS[0]<=256 and time.monotonic()-START<110
        request=json.loads(payload);self.requests.append(request)
        if self.mode=='backend_fail':raise RuntimeError('SCRIPTED backend failure after start')
        if request['role']=='proposer':
            if self.mode=='low_validity':text=''
            else:text='Candidate'+str(request['metadata']['candidate'])+' '+request['metadata']['slot']+'.'
        else:
            name=request['metadata']['harness']
            if self.mode=='flat':value=42
            elif request['phase']=='query':value=43 if name in ('parent','manual') else 42
            else:value=42 if name=='candidate0' else 41
            text=('MOCK calculation.\n' if request['metadata'] and request['receipt']%2==0 else '')+'#### '+str(value)
        ids=tuple(codec.encode(text))+(codec.eos_id,)
        if self.mode=='control':ids=(257,codec.eos_id)
        return {'generated_ids':ids,'finish_reason':'eos',
          'input_tokens':len(request['input_ids'])+(self.mode=='usage_mismatch'),
          'logprobs':[-.125]*len(ids) if request['role']=='proposer' else []}

def check(name,value):
    assert value,name
    controls.append(name)
def engine(name,mode='normal',swapped=False,limits=None,writer=None):
    return Engine(B/'execution'/name,registry,FixtureCatalog(swapped),codec,renderer,Backend(mode),limits,writer)
def saved(e):
    proof=read_journal(e.out/'ledger.jsonl',registry)
    check(e.out.name+'_receipt_conservation',proof['state']['charged']==e.ledger.core.charged)
    cases.append({'case':e.out.name,'backend_calls':e.backend.calls,'synthetic_scores':e.catalog.scores,
      'ledger_records':proof['records'],'pending_or_failed':len(proof['pending_or_failed_receipts']),
      'resources':e.ledger.core.summary(),'last_hash':proof['last_hash']})
    return proof
def reject(exc,fn,label):
    try:fn()
    except exc:return
    raise AssertionError(label)

# Actual source is consulted only for question-only catalog/ID identity checks.
actual=Catalog(registry)
check('real_catalog_public_fields_only',all(set(actual.public_task(k,'initial' if k in registry.support else 'query'))=={'id','question'} for k in registry.support+registry.query))
check('pilot_groups_disjoint',not set(registry.support).intersection(registry.query))
reject(PermissionError,lambda:registry.split(registry.query[0],'initial'),'Query forged as support')
check('actual_query_cannot_serve_support',True)

first=engine('complete');result=first.run();proof=saved(first)
check('complete_exact_logical_budget',result['resources']['completed_episodes']==28 and first.backend.calls==60)
check('support_selects_candidate0',result['selected']['name']=='candidate0')
check('worse_query_does_not_reselect',all(not x['metric']['numeric_correct'] for x in result['query']['selected']) and all(x['metric']['numeric_correct'] for x in result['query']['parent']))
actors=[x for x in first.backend.requests if x['role']=='proposer']
check('four_unique_random_stream_labels',len({x['stream_id'] for x in actors})==4)
check('shared_parent_context_independent_of_children',len({x['metadata']['shared_context_hash'] for x in actors})==1 and
 all(set(x['task_ids'])==set(registry.support) for x in actors) and
 all('MOCK public query' not in codec.decode(x['input_ids']) and 'Candidate0' not in codec.decode(x['input_ids']) for x in actors))
check('natural_language_parent_not_ID_lists',all('Solve the problem and give the final number.' in codec.decode(x['input_ids']) for x in actors))
check('terminal_in_score_and_cost',all(len(x['original']['generated_ids'])==len(x['original']['kept_ids'])+1 and
 x['original']['sequence_logprob']==-.125*len(x['original']['generated_ids']) for x in result['sampling']))
events=[json.loads(x) for x in (first.out/'events.jsonl').read_text().splitlines()]
seal=next(i for i,x in enumerate(events) if x['event']=='selection_sealed')
check('selection_persisted_before_query',all(i>seal for i,x in enumerate(events) if x['event']=='evaluation' and x['value']['phase']=='query'))

swapped=engine('query_swap',swapped=True);changed=swapped.run();saved(swapped)
check('query_swap_preserves_selection_and_actor_inputs',changed['selected']==result['selected'] and
 [x for x in swapped.backend.requests if x['role']=='proposer']==actors)

tied=engine('ties_and_cache',mode='flat');tie=tied.run();saved(tied)
check('fixed_tie_parent_priority',tie['selected']['name']=='parent')
check('duplicate_query_cache_not_extra_budget',tie['resources']['completed_episodes']==28 and tied.backend.calls==52 and tie['resources']['cache_hits']==4)

early=engine('query_denial')
query_task=early.catalog.public_task(registry.query[0],'query')
query_key=digest({'task':query_task,'split':'iid_query','harness':renderer.parent.identity,'executor':early.executor_identity})
early.cache[query_key]={'kept_ids':list(codec.encode('#### 43')),'text':'#### 43'}
reject(PermissionError,lambda:early.evaluate(registry.query[0],renderer.parent,'parent','query'),'Premature query')
check('query_denied_before_cache_or_backend',early.backend.calls==0 and early.ledger.core.charged['episodes']==0);saved(early)
bad_feedback=[dict(x) for x in result['support']['parent']];bad_feedback[0]['task_id']=registry.query[0]
reject(PermissionError,lambda:renderer.shared(registry,FixtureCatalog(),bad_feedback),'Query feedback forged')
check('query_ID_cannot_enter_actor_feedback',True)

low=engine('low_validity',mode='low_validity')
reject(RuntimeError,low.run,'Expected validity stop');saved(low)
check('invalid_slots_no_resampling_or_query',low.stopped and low.backend.calls==12 and low.catalog.scores==4)

for mode in ('backend_fail','usage_mismatch','control'):
    failed=engine(mode,mode=mode)
    reject((RuntimeError,ValueError),failed.run,'Expected call failure')
    state=saved(failed)['state']
    check(mode+'_retains_full_reservation',failed.backend.calls==1 and state['charged']['output_tokens']==512 and
      state['receipts']['0']['status']=='failed_unknown_usage' and failed.stopped)
    reject(RuntimeError,failed.run,'Terminal run cannot resume')
    check(mode+'_second_run_no_backend',failed.backend.calls==1)

small=engine('insufficient_budget',limits={**CAPS,'calls':7})
reject(RuntimeError,small.run,'Expected budget stop');saved(small)
check('budget_prevents_eighth_backend_call',small.backend.calls==7 and small.stopped and small.ledger.core.charged['calls']==7)

def bad_writer(row):raise OSError('SCRIPTED request persistence failure before start')
write_failed=engine('request_write_failure',writer=bad_writer)
reject(OSError,write_failed.run,'Expected persistence stop');state=saved(write_failed)['state']
check('request_write_failure_no_backend',write_failed.backend.calls==0 and state['receipts']['0']['status']=='reserved' and
 state['charged']['output_tokens']==512 and write_failed.stopped)

expired=engine('expired_deadline');expired.started=time.monotonic()-1801
reject(RuntimeError,expired.run,'Expected global deadline stop');saved(expired)
check('expired_deadline_prevents_all_inference',expired.stopped and expired.backend.calls==0 and expired.ledger.core.charged['calls']==0)

check('no_model_or_tokenizer_frameworks',not {'torch','transformers','tokenizers','tensorflow','flax'}.intersection(sys.modules))
check('mock_calls_cap',GLOBAL_CALLS[0]<=256)
check('synthetic_score_cap',sum(x['synthetic_scores'] for x in cases)<=128)
prepared=json.loads((B/'PREPARED.json').read_text())
check('frozen_sources_unchanged',all(sha(B/x['file'])==x['sha256'] for x in prepared['files']))
check('artifact_cap',sum(p.stat().st_size for p in B.rglob('*') if p.is_file())<32*1024**2)
summary={'status':'PASS_CPU_MOCK_ORCHESTRATION_ONLY','controls_passed':len(controls),'controls':controls,'cases':cases,
 'mock_backend_calls':GLOBAL_CALLS[0],'synthetic_scoring_calls':sum(x['synthetic_scores'] for x in cases),
 'actual_source_public_questions_checked':8,'counts':{'model_loads':0,'tokenizer_loads':0,'real_Executor_calls':0,'GPU_calls':0,'updates':0,'paid_API_calls':0},
 'elapsed_seconds':time.monotonic()-START,'prepared_sha256':sha(B/'PREPARED.json'),
 'source_sha256':{x['file']:x['sha256'] for x in prepared['files']},
 'limitations':'Mock byte codec and scripted answers only; no Qwen length, mask/logprob, RNG/KV, model behavior, real task quality, training or transfer evidence.'}
with (B/'RESULTS.json').open('x') as f:json.dump(summary,f,indent=2)
print(json.dumps({k:v for k,v in summary.items() if k not in ('cases','controls')},indent=2))
