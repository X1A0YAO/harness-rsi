"""CPU worker/ledger integration with Rust tokenizer and injected raw responses."""
import builtins,os,sys,time,traceback,types
from fractions import Fraction
from interface_common import B,DESIGN,ROOT,setup,verify,read,dump,digest,prepared
START=time.monotonic();CONTROLS=[];ORIGINAL_IMPORT=builtins.__import__
def guarded(name,*args,**kw):
    if name.split('.')[0] in ('torch','transformers','peft','bitsandbytes','accelerate','safetensors'):raise RuntimeError('Model imports forbidden in CPU integration')
    return ORIGINAL_IMPORT(name,*args,**kw)
builtins.__import__=guarded
def audit(event,args):
    if event=='open' and isinstance(args[0],(str,bytes)) and os.fsdecode(args[0]).lower().endswith(('.bin','.pt','.pth','.safetensors')):raise RuntimeError('CPU weight reads forbidden')
    if event in ('subprocess.Popen','socket.connect','socket.getaddrinfo'):raise RuntimeError('No subprocess/GPU CLI/network in CPU integration')
sys.addaudithook(audit)
def check(name,ok):
    if not ok:raise AssertionError(name)
    CONTROLS.append(name)
def main():
    design,impl=verify();setup();check('CUDA_hidden',os.environ.get('CUDA_VISIBLE_DEVICES')=='')
    import importlib.metadata
    check('tokenizers_version',importlib.metadata.version('tokenizers')=='0.22.2')
    from tokenizers import Tokenizer
    from interface_common import sha
    asset=design['model']['native_path']+'/tokenizer.json'
    check('tokenizer_SHA',sha(asset)=='aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4')
    tok=Tokenizer.from_file(asset)
    frozen=read(DESIGN/'PENDING_REQUESTS.json')
    class Codec:
        eos_id=frozen[0]['policy']['eos_id'];special_ids=set(frozen[0]['policy']['suppress_ids'])|{eos_id}
        valid_ids=set(tok.get_vocab().values())
        special_text=tuple(v['content'] for v in read(design['model']['native_path']+'/tokenizer_config.json')['added_tokens_decoder'].values())
        def encode(self,text):return tuple(tok.encode(text,add_special_tokens=False).ids)
        def decode(self,ids):return tok.decode(list(ids),skip_special_tokens=False)
        def valid_id(self,value):return value in self.valid_ids
    codec=Codec();planned,diffs,full=prepared(codec,tok)
    check('exact_frozen_16_prompts',planned==frozen and len(planned)==16)
    check('input_budget',sum(len(q['input_ids']) for q in planned)==6746 and max(len(q['input_ids']) for q in planned)==603)
    check('same64cap',all(q['max_new_tokens']==64 for q in planned))
    for i in range(8,16,2):check('paired_stream_'+str(i),planned[i]['stream_id']==planned[i+1]['stream_id'])
    out=B/'cpu_execution';out.mkdir(exist_ok=False);dump(out/'prepared_requests.json',planned);dump(out/'prompt_contracts.json',diffs)
    from interface_worker import execute_flow
    from bottleneck_diagnostics.output_semantics_contract_v1.contracts import _metric,CATALOGUE
    class Catalogue:
        calls=0
        def score(self,key,text,phase):self.calls+=1;return _metric.score(text,Fraction(42))
    targets={1:'42',3:'#### 42',5:'NaN',7:'43',8:'The final answer is 7680.',9:'DRAFT_QUANTITIES',
      10:'Recompute arithmetic from the original values.',11:'REVIEW_UNITS',12:'The replacement instruction is: "Preserve the format."',
      13:'DRAFT_MAGIC',14:'',15:'DRAFT_EQUATION'}
    class Backend:
        calls=0
        def __init__(self,fail=None):self.fail=fail
        def generate(self,raw):
            import json
            q=json.loads(raw);self.calls+=1
            if self.calls==self.fail:raise RuntimeError('Injected technical failure')
            text='#### 42' if q['receipt']<8 and q['receipt']%2==0 else targets[q['receipt']]
            ids=list(codec.encode(text))+[codec.eos_id]
            return {'generated_ids':ids,'input_tokens':len(q['input_ids']),'finish_reason':'eos',
              'logprobs':[-.125]*len(ids) if q['role']=='proposer' else []}
    backend=Backend();catalog=Catalogue();before=digest(planned[8:]);result=execute_flow(planned,full,backend,codec,catalog,out/'flow',START+120)
    r=result['responses'];check('16_requests_eight_task_scores',backend.calls==16 and catalog.calls==8)
    check('immutable_B',before==digest(planned[8:])==result['prepared_B_sha256_before_and_after'])
    check('full1024_reserved',result['ledger']['reserved_output_tokens']==1024)
    check('valid_value_serialized',r[1]['answer_interface']['accepted'] and r[1]['scoring_text']=='#### 42' and r[1]['metric']['numeric_correct'])
    check('invalid_legacy_payload_no_default_answer',not r[3]['answer_interface']['accepted'] and r[3]['scoring_text'] is None and not r[3]['metric']['numeric_correct'])
    check('NaN_text_is_measured_rejection_not_retry',not r[5]['answer_interface']['accepted'] and backend.calls==16)
    check('valid_numeric_wrong_answer_stays_wrong',r[7]['answer_interface']['accepted'] and not r[7]['metric']['numeric_correct'])
    check('good_opcode_rendered_exactly',r[9]['operation_interface']['rendered_instruction']==CATALOGUE['DRAFT_QUANTITIES'][1])
    check('unknown_opcode_no_BASE_fallback',not r[13]['operation_interface']['accepted'] and r[13]['operation_interface']['rendered_instruction'] is None)
    check('wrong_slot_ID_no_fallback',not r[15]['operation_interface']['accepted'] and r[15]['operation_interface']['reason']=='WRONG_SLOT')
    check('empty_proposal_kept',r[14]['triage']['route']=='REJECT' and len(r)==16)
    check('CANDIDATE_never_execution_permission',r[10]['triage']['route']=='CANDIDATE' and not r[10]['triage']['quality_certified'] and r[10]['candidate_executed'] is False)
    check('no_candidates_executed',result['candidate_executions']==0)
    failed=Backend(fail=3)
    try:execute_flow(planned,full,failed,codec,Catalogue(),out/'fault_case',START+120)
    except RuntimeError:pass
    else:raise AssertionError('Failure ignored')
    partial=read(out/'fault_case/terminal_failure.json')
    check('stop_no_retry_partial_ledger',failed.calls==3 and partial['completed_requests']==2 and partial['next_requests_not_started']==13)
    from probe_engine import validate
    bad={'generated_ids':[codec.eos_id],'input_tokens':len(planned[8]['input_ids']),'finish_reason':'eos','logprobs':[float('nan')]}
    try:validate(bad,planned[8],codec)
    except ValueError:CONTROLS.append('nonfinite_probability_is_technical_failure')
    else:raise AssertionError('Nonfinite probability accepted')
    from interface_runtime import StrictCounted
    class Base:
        config=types.SimpleNamespace(vocab_size=10);training=False;calls=0
        def parameters(self):return iter(())
        def __call__(self,**kw):self.calls+=1;return 'FAKE'
    base=Base();count=StrictCounted(base,lambda v:None,START+120)
    check('counter_one_fake_forward',count(input_ids=types.SimpleNamespace(shape=(1,1)))=='FAKE' and count.attempts==1 and count.fed==1)
    for attribute,value in [('attempts',1024),('fed',33776)]:
        count.attempts=0;count.fed=0;setattr(count,attribute,value);old_calls=base.calls
        try:count(input_ids=types.SimpleNamespace(shape=(1,1)))
        except RuntimeError:pass
        else:raise AssertionError('Strict root cap ignored')
        check('root_cap_'+attribute,base.calls==old_calls)
    from interface_common import authority
    try:authority(B/'NO_SCOPE.json',B/'AUTHORIZATION_PENDING.json')
    except PermissionError:CONTROLS.append('default_denied_before_heavy_import')
    else:raise AssertionError('Default authorisation passed')
    from closeout import finalize
    dump(out/'worker_fixture.json',{'status':'CPU_FLOW_COMPLETE','source_scope_sha256':digest(impl)})
    def no_host(**kw):raise AssertionError('CPU host query forbidden')
    final=finalize(supervisor={'status':'WORKER_EXITED_OK','cleanup':{'confirmed_no_live_owned':True}},
      worker_path=out/'worker_fixture.json',expected_status='CPU_FLOW_COMPLETE',scope_sha256=digest(impl),mode='CPU_FIXTURE',
      deadline=START+120,directories=(out,),artifact_limit=67108864,summary_path=out/'controller_fixture.json',snapshot_path=out/'NO_MEMORY.json',host_query=no_host)
    check('repaired_closeout_no_host',final['status']=='COMPLETE' and final['final_host_query_attempts']==0)
    check('source_unchanged',digest(verify()[1])==digest(impl))
    check('no_model_stack_imports',not any(x in sys.modules for x in ('torch','transformers','peft','bitsandbytes','accelerate','safetensors')))
    dump(B/'CPU_RESULTS.json',{'status':'PASS_CPU_INTEGRATION','controls':len(CONTROLS),'control_names':CONTROLS,
      'elapsed_seconds':time.monotonic()-START,'implementation_sha256':digest(impl),'tokenizer_loads':1,
      'tokenizer_backend':'tokenizers0.22.2 Rust only','model_loads':0,'model_forward_calls':0,'fake_counter_callbacks':base.calls,
      'GPU_calls':0,'real_host_queries':0,'paid_API_calls':0,'updates':0,'backwards':0,'fixture_requests':16,
      'fixture_task_scores':8,'fault_injection_backend_calls':failed.calls,'fixture_results_not_GSM8K_performance':True,'prompt_max_tokens':603,'input_tokens':6746,
      'fixtures_cover_invalid_values_unknown_wrong_slot_IDs_no_fallback_no_retry':True})
    print({'status':'PASS_CPU_INTEGRATION','controls':len(CONTROLS),'elapsed_seconds':time.monotonic()-START,'model_loads':0,'GPU_calls':0},flush=True)
if __name__=='__main__':
    try:main()
    except BaseException as exc:
        dump(B/'CPU_FAILURE.json',{'status':'STOP_NO_RETRY_CPU_INTEGRATION','error':repr(exc),'traceback':traceback.format_exc(),
          'controls_passed':CONTROLS,'elapsed_seconds':time.monotonic()-START});raise
