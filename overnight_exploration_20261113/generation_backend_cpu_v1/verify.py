"""CPU tensors and parameter-free scripted callable only; no language model."""
import base64,datetime,gc,hashlib,json,math,os,resource,socket,sys,time,types,weakref
from pathlib import Path
B=Path(__file__).resolve().parent;ROOT=B.parent.parent;START=time.monotonic()
assert not (B/'RESULTS.json').exists()
assert datetime.datetime.now(datetime.timezone.utc)<datetime.datetime(2026,11,14,tzinfo=datetime.timezone.utc)
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
resource.setrlimit(resource.RLIMIT_AS,(8*1024**3,8*1024**3))
def deny(*args,**kwargs):raise RuntimeError('CPU backend verification forbids network/CUDA')
socket.socket.connect=deny;socket.getaddrinfo=deny;socket.create_connection=deny
def open_audit(event,args):
    if event=='open' and isinstance(args[0],(str,bytes)) and os.fsdecode(args[0]).lower().endswith(('.bin','.pt','.pth','.safetensors')):
        raise RuntimeError('Weight/checkpoint read forbidden')
sys.addaudithook(open_audit)
contract=json.loads((B/'SOURCE_CONTRACT.json').read_text())
for row in contract['files'].values():assert hashlib.sha256((ROOT/row['path']).read_bytes()).hexdigest()==row['sha256']
import torch
assert torch.__version__==contract['torch_version'] and not torch.cuda.is_initialized()
torch.cuda._lazy_init=deny;torch.set_num_threads(1);torch.set_num_interop_threads(1)
from decoder import Backend,TorchProvider,Trace,masked_log_probs,digest,state_hash
old=B.parent/'gsm8k_pilot_cpu_v1';feedback=B.parent/'gsm8k_feedback_v2'
anchors={}
for folder,names in [(old,('protocol.py','runner.py')),(feedback,('feedback.py',))]:
    proof=json.loads((folder/'RESULTS.json').read_text())
    for name in names:
        value=hashlib.sha256((folder/name).read_bytes()).hexdigest();assert value==proof['source_sha256'][name]
        anchors[str((folder/name).relative_to(B.parent))]=value
sys.path.insert(0,str(old));from protocol import Registry,Harness,read_journal,freeze
from runner import Engine
sys.path.insert(0,str(feedback));from logging_feedback import LoggedFeedbackRenderer
registry=Registry();controls=[];cases=[];ALL=[];FORWARDS=[0]
def check(name,value):
    assert value,name
    controls.append(name)
def reject(exc,fn,label):
    try:fn()
    except exc:check(label,True);return
    raise AssertionError(label)

original=torch.tensor([0,math.log(2),math.log(3),100,200,300],dtype=torch.float64)
lp,masked=masked_log_probs(original,(3,4,5));reference=[math.log(x/6) for x in (1,2,3)]
mask_error=max(abs(float(lp[i])-reference[i]) for i in range(3))
check('float32_mask_logprob_reference',mask_error<5e-7)
check('suppressed_logits_have_zero_mass',torch.isneginf(lp[3:]).all().item())
check('normalization_sums_one',abs(float(lp.exp().sum())-1)<5e-7)
check('normalization_does_not_mutate_input',original.tolist()==[0,math.log(2),math.log(3),100,200,300])
bf16=original.to(torch.bfloat16);blp,_=masked_log_probs(bf16,(3,4,5))
bvalues=[float(x) for x in bf16[:3]];normal=math.log(sum(math.exp(x) for x in bvalues))
check('BF16_uses_rounded_input_not_ideal_values',max(abs(float(blp[i])-(bvalues[i]-normal)) for i in range(3))<5e-7)
reject(ValueError,lambda:masked_log_probs(original,tuple(range(6))),'empty_allowed_distribution_rejected')

class Cache:
    def __init__(self,tokens,prompt_len):self.tokens=tuple(tokens);self.prompt_len=prompt_len
    def get_seq_length(self):return len(self.tokens)
class CallableFixture:
    """Not nn.Module: no parameters, weights, learned functions or model loading."""
    training=False;config=types.SimpleNamespace(vocab_size=6)
    def __init__(self,mode):self.mode=mode;self.records=[];self.refs=[];ALL.append(self)
    def parameters(self):return iter(())
    def __call__(self,**kw):
        FORWARDS[0]+=1;assert FORWARDS[0]<=128 and time.monotonic()-START<170
        assert kw['input_ids'].device.type=='cpu' and kw['input_ids'].numel()<=2048
        assert kw['use_cache'] is True and kw['logits_to_keep']==1 and kw['return_dict'] is True
        ids=kw['input_ids'][0].tolist();past=kw['past_key_values']
        before=0 if past is None else past.get_seq_length();prompt=len(ids) if past is None else past.prompt_len
        tokens=(() if past is None else past.tokens)+tuple(ids)
        assert kw['attention_mask'].tolist()==[[1]*len(tokens)]
        assert kw['cache_position'].tolist()==list(range(before,len(tokens)))
        assert kw['position_ids'].tolist()==[list(range(before,len(tokens)))]
        self.records.append({'input_len':len(ids),'cache_before':before,'cache_after':len(tokens),
          'cold':past is None,'positions':kw['cache_position'].tolist(),'attention_len':kw['attention_mask'].shape[1]})
        torch.rand(1,device='cpu')  # Deliberate global-state consumption; outer fork must restore it.
        step=len(tokens)-prompt
        if self.mode=='eos':values=[-2,-1,4,100,200,300]
        elif self.mode=='length':values=[4,0,-2,100,200,300]
        elif self.mode=='nan':values=[math.nan,0,1,100,200,300]
        else:values=[0,math.log(2),-20,100,200,300] if step<3 else [-20,-20,0,100,200,300]
        cache=Cache(tokens,prompt);self.refs.append(weakref.ref(cache))
        return types.SimpleNamespace(logits=torch.tensor([[values]],dtype=torch.float32,device='cpu'),past_key_values=cache)
class CpuBackend(Backend):kind='TORCH_CPU_SCRIPTED_LOGITS_NO_LANGUAGE_MODEL'
def make(name,mode='sample',writer=None,deadline=None):
    call=CallableFixture(mode);provider=TorchProvider(call,'cpu','PARAMETER_FREE_CPU_FIXTURE_'+mode)
    sink=Trace(B/'execution'/name/'trace.jsonl') if writer is None else writer
    backend=CpuBackend(provider,registry,2,(3,4,5),range(5),sink,time.monotonic()+150 if deadline is None else deadline)
    return backend,call
def request(role='executor',receipt=0,stream='A',cap=8):
    actor=role=='proposer'
    return {'receipt':receipt,'role':role,'phase':'initial','task_ids':list(registry.support) if actor else [registry.support[0]],
      'input_ids':[0,1],'max_new_tokens':cap,'metadata':{'fixture':True},'stream_id':digest(['stream',stream]) if actor else None,
      'policy':{'sample':actor,'temperature':1,'top_p':1,'top_k':0,'eos_id':2,'suppress_ids':[3,4,5]}}
def run(backend,q):return backend.generate(json.dumps(q,sort_keys=True,separators=(',',':')).encode())
def record(name,backend,call):
    gc.collect();check(name+'_cache_references_released',all(ref() is None for ref in call.refs))
    cases.append({'case':name,'accepted_requests':backend.calls,'scripted_forward_attempts':backend.provider.forward_attempts,
      'call_records':call.records,'terminal':backend.stopped})

global_before=state_hash(torch.get_rng_state())
eos,call=make('first_eos','eos');result=run(eos,request(cap=5))
check('greedy_ignores_dominant_suppressed_logits',result['generated_ids']==[2] and result['finish_reason']=='eos')
check('first_EOS_still_costs_one_forward_token',result['model_forward_calls']==1 and result['processed_input_tokens']==2)
record('first_eos',eos,call)
length,call=make('length_stop','length');result=run(length,request(cap=3))
check('length_stop_no_extra_forward',result['generated_ids']==[0,0,0] and result['finish_reason']=='length' and result['model_forward_calls']==3)
check('KV_decode_inputs_positions_masks',[x['input_len'] for x in call.records]==[2,1,1] and [x['positions'] for x in call.records]==[[0,1],[2],[3]])
record('length_stop',length,call)
sampled,call=make('stream_replay','sample')
a=run(sampled,request('proposer',0,'A'));greedy=run(sampled,request('executor',1,cap=2));b=run(sampled,request('proposer',2,'B'));again=run(sampled,request('proposer',3,'A'))
check('stream_A_replayed_after_other_stream_and_role',a['generated_ids']==again['generated_ids'] and a['logprobs']==again['logprobs'])
check('sampled_sequence_keeps_EOS_logprob',a['generated_ids'][-1]==2 and len(a['logprobs'])==len(a['generated_ids']))
score_errors=[]
for result in (a,b,again):
    for i,(token,actual) in enumerate(zip(result['generated_ids'],result['logprobs'])):
        vals=[0,float(torch.tensor(math.log(2),dtype=torch.float32)),-20] if i<3 else [-20,-20,0]
        norm=math.log(sum(math.exp(x) for x in vals));score_errors.append(abs(actual-(vals[token]-norm)))
check('sampled_chosen_scores_match_masked_conditionals',max(score_errors)<5e-7)
check('all_requests_start_cold',sum(x['cold'] for x in call.records)==4)
check('global_Torch_state_unchanged_across_calls',state_hash(torch.get_rng_state())==global_before)
record('stream_replay',sampled,call)

for label,mutate in [
 ('wrong_top_k',lambda q:q['policy'].update(top_k=50)),
 ('actor_query',lambda q:q.update(phase='query',task_ids=list(registry.query))),
 ('wrong_EOS',lambda q:q['policy'].update(eos_id=1)),
 ('actor_cap65',lambda q:q.update(max_new_tokens=65)),
 ('padding_input_ID',lambda q:q.update(input_ids=[5]))]:
    backend,call=make(label);q=request('proposer');mutate(q)
    reject((ValueError,PermissionError),lambda:run(backend,q),label+'_before_forward')
    check(label+'_zero_callable_invocations',backend.provider.forward_attempts==0 and backend.stopped)
    reject(RuntimeError,lambda:run(backend,request()),label+'_terminal_API_refusal')
    record(label,backend,call)

expired,call=make('expired',deadline=time.monotonic()-1)
reject(RuntimeError,lambda:run(expired,request()),'expired_deadline_refused');record('expired',expired,call)
check('deadline_zero_callable_invocations',expired.provider.forward_attempts==0)

class TinyCodec:
    identity='CPU_FIXTURE_SIX_LOGITS';eos_id=2;special_ids={2,3,4,5}
class DummyRenderer:
    parent=Harness((0,),(1,))
    def executor(self,*args):return (0,1)
class PublicFixture:
    def public_task(self,key,phase):registry.split(key,phase);return {'id':key,'question':'MOCK no benchmark content'}
    def score(self,*args):raise AssertionError('Scoring must not be reached')
nan,call=make('nonfinite_in_Engine','nan')
engine=Engine(B/'execution/nonfinite_in_Engine/engine',registry,PublicFixture(),TinyCodec(),DummyRenderer(),nan)
reject(ValueError,lambda:engine.evaluate(registry.support[0],DummyRenderer.parent,'parent','initial'),'nonfinite_stops_generation')
journal=read_journal(engine.out/'ledger.jsonl',registry)
check('nonfinite_keeps512_unknown_output_reservation',journal['state']['charged']['output_tokens']==512 and journal['state']['receipts']['0']['status']=='failed_unknown_usage')
reject(RuntimeError,lambda:run(nan,request()),'nonfinite_backend_terminal_API_refusal')
record('nonfinite_in_Engine',nan,call)

for label,event in [('trace_begin_failure','begin'),('trace_step_failure','token')]:
    base=Trace(B/'execution'/label/'trace.jsonl')
    def writer(value,event=event,base=base):
        if value['event']==event:raise OSError('SCRIPTED trace persistence failure')
        base(value)
    backend,call=make(label,'length',writer)
    reject(OSError,lambda:run(backend,request()),label+'_stops')
    check(label+'_correct_forward_count',backend.provider.forward_attempts==(0 if event=='begin' else 1) and backend.stopped)
    record(label,backend,call)

class ByteCodec:
    eos_id=256;special_ids={256,257};special_text=('<|im_end|>','<|im_start|>')
    def encode(self,text):return tuple(text.encode())
    def decode(self,ids):return bytes(ids).decode(errors='replace')
    def valid_id(self,value):return 0<=value<=257
codec=ByteCodec();context_trace=Trace(B/'execution/shared_context/trace.jsonl')
logged=LoggedFeedbackRenderer(codec,registry,context_trace)
observations=[{'task_id':key,'final_ids':[120]*3,'metric':{'numeric_correct':False}} for key in registry.support]
raw=logged.shared(registry,PublicFixture(),observations)
saved=json.loads((B/'execution/shared_context/trace.jsonl').read_text())
check('complete_shared_context_hash_and_trim_metadata_persisted',saved['sha256']==hashlib.sha256(raw).hexdigest() and all('answer_prefix_stats' in x and 'question_prefix_stats' in x for x in saved['context']['feedback']))
def fail_shared(value):raise OSError('SCRIPTED shared metadata persistence failure')
reject(OSError,lambda:LoggedFeedbackRenderer(codec,registry,fail_shared).shared(registry,PublicFixture(),observations),'shared_write_failure_before_sampling')

check('CUDA_never_initialized',not torch.cuda.is_initialized())
check('no_tokenizer_or_language_model_library_imports',not {'transformers','tokenizers'}.intersection(sys.modules))
check('all_scripted_forward_attempts_within_cap',FORWARDS[0]==sum(c['scripted_forward_attempts'] for c in cases)<=128)
check('source_and_dependency_anchors_unchanged',all(hashlib.sha256((B.parent/key).read_bytes()).hexdigest()==value for key,value in anchors.items()))
prepared=json.loads((B/'PREPARED.json').read_text())
check('new_frozen_sources_unchanged',all(hashlib.sha256((B/x['file']).read_bytes()).hexdigest()==x['sha256'] for x in prepared['files']))
peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
check('peak_RSS_under1536MiB',peak<=1536*1024)
check('artifact_budget',sum(p.stat().st_size for p in B.rglob('*') if p.is_file())<16*1024**2)
result={'status':'PASS_CPU_SCRIPTED_LOGITS_BACKEND_ONLY','controls_passed':len(controls),'controls':controls,'cases':cases,
 'scripted_callable_forward_attempts':FORWARDS[0],'max_scalar_reference_logprob_error':max([mask_error,*score_errors]),
 'global_CPU_rng_preserved':state_hash(torch.get_rng_state())==global_before,'CUDA_initialized':torch.cuda.is_initialized(),
 'counts':{'CPU_torch_imports':1,'language_model_loads':0,'tokenizer_loads':0,'actual_model_forwards':0,'GPU_calls':0,'backwards':0,'updates':0,'real_Executor_calls':0,'paid_API_calls':0},
 'dependency_anchors':anchors,'source_contract_sha256':hashlib.sha256((B/'SOURCE_CONTRACT.json').read_bytes()).hexdigest(),
 'prepared_sha256':hashlib.sha256((B/'PREPARED.json').read_bytes()).hexdigest(),
 'source_sha256':{x['file']:x['sha256'] for x in prepared['files']},'torch_version':torch.__version__,
 'elapsed_seconds':time.monotonic()-START,'peak_RSS_KiB':peak,
 'limits':'Parameter-free CPU callable fixtures only. No Qwen/QLoRA/CUDA numerical, RNG/KV/memory, latency, task quality, learning or transfer validation.'}
with (B/'RESULTS.json').open('x') as f:json.dump(result,f,indent=2)
print(json.dumps({k:v for k,v in result.items() if k not in ('cases','controls')},indent=2))
