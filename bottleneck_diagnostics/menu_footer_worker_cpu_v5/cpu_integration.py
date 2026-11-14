"""All-Proposer CPU integration: one Rust tokenizer, no model imports or weights."""
import builtins,os,sys,time,traceback,collections,types
from factor_common import B,ROOT,DESIGN,REUSE,setup,verify,read,sha,dump,digest,prepared
START=time.monotonic();CONTROLS=[];ORIGINAL_IMPORT=builtins.__import__
def guarded(name,*args,**kw):
    if name.split('.')[0] in ('torch','transformers','peft','bitsandbytes','safetensors','accelerate'):raise RuntimeError('No model imports in CPU suite')
    return ORIGINAL_IMPORT(name,*args,**kw)
builtins.__import__=guarded
def audit(event,args):
    if event=='open' and isinstance(args[0],(str,bytes)) and os.fsdecode(args[0]).lower().endswith(('.bin','.pt','.pth','.safetensors')):raise RuntimeError('CPU weight read forbidden')
    if event in ('subprocess.Popen','socket.connect','socket.getaddrinfo'):raise RuntimeError('No subprocess/GPU CLI/network')
sys.addaudithook(audit)
def check(name,ok):
    if not ok:raise AssertionError(name)
    CONTROLS.append(name)
def main():
    design,impl=verify();setup()
    check('syntax_gate_before_CPU',read(B/'SYNTAX_RESULTS.json')['status']=='PASS_ALL_NEW_AND_ACTIVE_DEPENDENCY_PYTHON' and sha(B/'SYNTAX_RESULTS.json')==impl['syntax_results_sha256'])
    check('CUDA_hidden',os.environ.get('CUDA_VISIBLE_DEVICES')=='')
    import importlib.metadata
    check('tokenizer_version',importlib.metadata.version('tokenizers')=='0.22.2')
    asset=design['model']['native_path']+'/tokenizer.json'
    check('tokenizer_SHA',sha(asset)=='aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4')
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(asset);frozen=read(DESIGN/'PENDING_REQUESTS.json')
    class Codec:
        eos_id=frozen[0]['policy']['eos_id'];special_ids=set(frozen[0]['policy']['suppress_ids'])|{eos_id}
        valid_ids=set(tok.get_vocab().values())
        special_text=tuple(v['content'] for v in read(design['model']['native_path']+'/tokenizer_config.json')['added_tokens_decoder'].values())
        def encode(self,s):return tuple(tok.encode(s,add_special_tokens=False).ids)
        def decode(self,ids):return tok.decode(list(ids),skip_special_tokens=False)
        def valid_id(self,x):return x in self.valid_ids
    codec=Codec();planned,proofs,full=prepared(codec,tok,B/'input_identity')
    identity=read(B/'input_identity/DIFFERENCES.json')
    check('all_16_token_ids_and_fields_exact',len(identity['per_request'])==16 and all(x['token_ids_exact'] and x['all_request_fields_exact'] for x in identity['per_request']))
    check('only_tuple_list_proof_representation_changed',len(identity['raw_proofs_differences'])>0 and all(x['kind']=='TYPE' and x['actual_type']=='tuple' and x['expected_type']=='list' for x in identity['raw_proofs_differences']))
    check('normalized_zero_differences',identity['normalized_requests_differences']==identity['normalized_proofs_differences']==[])
    from consistency import compare_and_save,normalize
    import copy
    mutations=[]
    def token(q,p):q[0]['input_ids'][0]+=1
    def order(q,p):p[0]['condition_order'][0],p[0]['condition_order'][1]=p[0]['condition_order'][1],p[0]['condition_order'][0]
    def meaning(q,p):p[0]['catalogue_items_unchanged'][0][1]+=' '
    def scalar(q,p):q[0]['receipt']=False
    for name,mutate in [('one_token_changed',token),('condition_order_changed',order),('meaning_whitespace_changed',meaning),('bool_is_not_integer',scalar)]:
        q=copy.deepcopy(planned);p=normalize(proofs);mutate(q,p)
        destination=B/'negative_diffs'/name;destination.parent.mkdir(exist_ok=True)
        try:compare_and_save(q,p,frozen,read(DESIGN/'PENDING_PROMPT_DIFFS.json'),destination)
        except RuntimeError:pass
        else:raise AssertionError('Content mutation accepted: '+name)
        evidence=read(destination/'DIFFERENCES.json')
        check('reject_'+name,evidence['status']=='MISMATCH_STOP' and evidence['first_normalized_difference'] is not None)
        mutations.append({'name':name,'first_difference':evidence['first_normalized_difference']})
    dump(B/'MUTATION_RESULTS.json',{'all_four_rejected':True,'cases':mutations,'not_model_results':True})
    check('exact_16_frozen_requests',planned==frozen and len(planned)==16)
    check('all_proposer_same64cap',all(q['role']=='proposer' and q['max_new_tokens']==64 for q in planned))
    check('input_cost',sum(len(q['input_ids']) for q in planned)==9704 and max(len(q['input_ids']) for q in planned)==614)
    check('four_per_condition',collections.Counter(q['metadata']['condition'] for q in planned)=={'D0F0':4,'D1F0':4,'D0F1':4,'D1F1':4})
    old=read(REUSE/'real_execution/prepared_requests.json')
    for stream in range(4):
        block=[q for q in planned if q['metadata']['stream_block']==stream]
        check('four_matched_conditions_'+str(stream),len({q['stream_id'] for q in block})==1 and len({q['metadata']['condition'] for q in block})==4)
        baseline=next(q for q in block if q['metadata']['condition']=='D0F0')
        check('historical_baseline_ids_'+str(stream),baseline['input_ids']==old[baseline['metadata']['historical_receipt']]['input_ids'])
    for position in range(4):check('balanced_order_'+str(position),len({planned[4*s+position]['metadata']['condition'] for s in range(4)})==4)
    for q,p in zip(planned,full):
        text=p['full_prompt_text'];f=q['metadata']['footer_factor'];d=q['metadata']['display_factor']
        check('footer_'+str(q['receipt']),text.count('Return only the replacement instruction.')==(0 if f else 1) and text.count('Return only the operation ID.')==(1 if f else 0))
        check('display_'+str(q['receipt']),('OPERATION MEANINGS IN THE SAME ORDER:' in text)==bool(d))
    out=B/'cpu_execution';out.mkdir(exist_ok=False);dump(out/'prepared_requests.json',planned);dump(out/'prompt_contracts.json',proofs)
    from factor_worker import execute_flow
    from bottleneck_diagnostics.output_semantics_contract_v1.contracts import CATALOGUE
    class Backend:
        calls=0
        def __init__(self,fail=None):self.fail=fail
        def generate(self,data):
            import json
            q=json.loads(data);self.calls+=1
            if self.calls==self.fail:raise RuntimeError('Injected technical failure')
            m=q['metadata'];slot=m['slot'];condition=m['condition'];base='DRAFT_BASE' if slot=='draft_instruction' else 'REVIEW_BASE'
            good='DRAFT_EQUATION' if slot=='draft_instruction' else 'REVIEW_RECOMPUTE'
            reason='eos'
            if condition=='D0F0':text=base+': '+CATALOGUE[base][1]
            elif condition=='D1F0':text='DRAFT_MAGIC' if slot=='draft_instruction' else 'DRAFT_EQUATION'
            elif condition=='D0F1':
                text='' if m['stream_block']==0 else 'A'*64
                reason='eos' if m['stream_block']==0 else 'length'
            else:text=base if m['candidate']==1 and slot=='draft_instruction' else good
            ids=list(codec.encode(text))
            if reason=='length':
                unit=codec.encode('A');check('fixture_one_token_A_'+str(q['receipt']),len(unit)==1);ids=list(unit)*64
            else:ids.append(codec.eos_id)
            return {'generated_ids':ids,'input_tokens':len(q['input_ids']),'finish_reason':reason,'logprobs':[-.125]*len(ids)}
    backend=Backend();before=digest(planned);result=execute_flow(planned,full,backend,codec,out/'flow',START+120)
    r=result['responses']
    check('16_calls_all_payloads_retained',backend.calls==len(r)==16)
    check('zero_task_scores_candidates',result['CPU_task_scores']==result['candidate_executions']==0)
    check('all_16_inputs_immutable',before==digest(planned)==read(out/'flow/all_request_identity_audit.json')['before_and_after_sha256'])
    check('1024_reserved_no_refill',result['ledger']['reserved_output_tokens']==1024)
    bad=[x for x in r if x['metadata']['condition']=='D0F0']
    check('no_prefix_or_BASE_salvage',all(not x['operation_interface']['accepted'] and x['operation_interface']['operation'] is None and x['operation_interface']['rendered_instruction'] is None for x in bad))
    valid_base=[x for x in r if x['metadata']['condition']=='D1F1' and x['metadata']['candidate']==1 and x['metadata']['slot']=='draft_instruction']
    check('BASE_only_when_explicit_full_model_payload',len(valid_base)==1 and valid_base[0]['operation_interface']['operation']=='DRAFT_BASE')
    check('unknown_ID_and_wrong_slot_not_fallback',all(not x['operation_interface']['accepted'] for x in r if x['metadata']['condition']=='D1F0'))
    check('empty_and_length_results_do_not_retry',sum(x['result']['finish_reason']=='length' for x in r)==3 and any(x['result']['text']=='' for x in r))
    faulty=Backend(fail=3)
    try:execute_flow(planned,full,faulty,codec,out/'fault_case',START+120)
    except RuntimeError:pass
    else:raise AssertionError('Technical failure ignored')
    partial=read(out/'fault_case/terminal_failure.json')
    check('technical_stop_with_partial_receipts',faulty.calls==3 and partial['completed_requests']==2 and partial['next_requests_not_started']==13)
    expired=Backend()
    try:execute_flow(planned,full,expired,codec,out/'expired_case',START-1)
    except RuntimeError:pass
    else:raise AssertionError('Expired deadline ignored')
    check('deadline_before_callback',expired.calls==0)
    from probe_engine import validate
    bad_probability={'generated_ids':[codec.eos_id],'input_tokens':len(planned[0]['input_ids']),'finish_reason':'eos','logprobs':[float('nan')]}
    try:validate(bad_probability,planned[0],codec)
    except ValueError:CONTROLS.append('nonfinite_logprob_stops')
    else:raise AssertionError('NaN accepted')
    from interface_runtime import StrictCounted
    class Base:
        config=types.SimpleNamespace(vocab_size=10);training=False;calls=0
        def parameters(self):return iter(())
        def __call__(self,**kw):self.calls+=1;return 'FAKE'
    model=Base();counter=StrictCounted(model,lambda v:None,START+120)
    check('fake_counter_callback',counter(input_ids=types.SimpleNamespace(shape=(1,1)))=='FAKE')
    for name,value in [('attempts',1024),('fed',33776)]:
        counter.attempts=counter.fed=0;setattr(counter,name,value);n=model.calls
        try:counter(input_ids=types.SimpleNamespace(shape=(1,1)))
        except RuntimeError:pass
        else:raise AssertionError('Root cap ignored')
        check('strict_root_'+name,model.calls==n)
    import ast
    trace_source=ROOT/'overnight_exploration_20261113/generation_backend_cpu_v1/decoder.py'
    old_trace=next(n for n in ast.parse(trace_source.read_text()).body if isinstance(n,ast.ClassDef) and n.name=='Trace')
    new_trace=next(n for n in ast.parse((B/'trace_writer.py').read_text()).body if isinstance(n,ast.ClassDef) and n.name=='Trace')
    check('stdlib_Trace_class_AST_unchanged',ast.dump(old_trace)==ast.dump(new_trace))
    from trace_writer import Trace
    test_trace=out/'trace_fixture.jsonl';writer=Trace(test_trace);payload={'observed_unix':123.5,'event':'CPU_fixture','value':1}
    writer(payload)
    from factor_common import freeze
    check('Trace_durable_canonical_JSONL',test_trace.read_bytes()==freeze(payload)+b'\n')
    try:Trace(test_trace)
    except FileExistsError:CONTROLS.append('Trace_exclusive_create_preserves_existing')
    else:raise AssertionError('Trace overwrite')
    # Exercise the actual REAL worker body with runtime dependencies replaced by
    # labelled CPU stubs. No torch import, native weight read, host/GPU query.
    import factor_worker as worker
    original_runtime=sys.modules['interface_runtime'];original_authority=worker.authority
    codec.tok=types.SimpleNamespace(backend_tokenizer=tok)
    worker_cases=[]
    try:
        for name,fail_at in [('worker_success',None),('worker_technical_failure',3)]:
            stub=types.ModuleType('interface_runtime');stats={'fake_loader_callbacks':0,'fake_codec_callbacks':0}
            destination=out/name
            scope_fixture={'out':str(destination),'kind':'CPU_STUB_SCOPE_NOT_REAL_AUTHORITY'}
            worker.authority=lambda *a:(scope_fixture,design)
            stub.offline=lambda:None
            stub.fresh_host=lambda dest,filename,deadline:dump(dest/filename,{'kind':'CPU_STUB_NO_HOST_QUERY'})
            stub.verify_native=lambda *a:None
            fake_torch=types.SimpleNamespace(cuda=types.SimpleNamespace(**{k:(lambda device:0) for k in ('memory_allocated','memory_reserved','max_memory_allocated','max_memory_reserved')}))
            def fake_codec(spec):stats['fake_codec_callbacks']+=1;return fake_torch,codec
            def fake_loader(*a):stats['fake_loader_callbacks']+=1;return object()
            stub.load_codec=fake_codec;stub.load_real_model=fake_loader
            synthetic=types.SimpleNamespace(attempts=0,fed=0)
            class WorkerBackend(Backend):
                forward_calls=0
                def generate(self,data):
                    self.forward_calls+=1;synthetic.attempts+=1
                    synthetic.fed+=len(__import__('json').loads(data)['input_ids'])
                    return super().generate(data)
            worker_backend=WorkerBackend(fail=fail_at)
            stub.backend_for=lambda *a:(worker_backend,synthetic)
            sys.modules['interface_runtime']=stub
            if fail_at is None:
                check('REAL_worker_body_CPU_stub_success',worker.run('stub_scope','stub_authority',START+120)==0)
                s=read(destination/'worker_summary.json')
                check('REAL_worker_full16_accounting_CPU_stub',s['high_level_requests']==16 and s['root_forward_attempts']==16 and s['input_tokens']==9704 and s['updates']==s['backwards']==0)
            else:
                try:worker.run('stub_scope','stub_authority',START+120)
                except RuntimeError:pass
                else:raise AssertionError('REAL worker swallowed injected failure')
                check('REAL_worker_failure_receipt_and_no_retry_CPU_stub',worker_backend.calls==3 and read(destination/'worker_failure.json')['status']=='STOP_NO_RETRY' and not (destination/'worker_summary.json').exists())
            check('one_stub_loader_callback_'+name,stats['fake_loader_callbacks']==stats['fake_codec_callbacks']==1)
            dump(destination/'FIXTURE_NOTICE.json',{'kind':'CPU_STUB_NOT_MODEL_EXECUTION','nominal_model_load_and_forward_fields_in_worker_summary_are_stub_callbacks_only':True,
              'model_loads':0,'GPU_calls':0,'backend_calls':worker_backend.calls,**stats})
            worker_cases.append({'name':name,'backend_calls':worker_backend.calls,**stats})
    finally:
        sys.modules['interface_runtime']=original_runtime;worker.authority=original_authority
    dump(out/'REAL_WORKER_INTEGRATION.json',{'cases':worker_cases,'all_stubbed_not_real_model':True,'model_loads':0,'GPU_calls':0})
    from factor_common import authority
    try:authority(B/'NO_SCOPE.json',B/'AUTHORIZATION_PENDING.json')
    except PermissionError:CONTROLS.append('default_denied_before_heavy_import')
    else:raise AssertionError('Missing authorization accepted')
    from closeout import finalize
    dump(out/'worker_fixture.json',{'status':'CPU_FLOW_COMPLETE','source_scope_sha256':digest(impl)})
    def no_host(**kw):raise AssertionError('No CPU host query')
    final=finalize(supervisor={'status':'WORKER_EXITED_OK','cleanup':{'confirmed_no_live_owned':True}},
      worker_path=out/'worker_fixture.json',expected_status='CPU_FLOW_COMPLETE',scope_sha256=digest(impl),mode='CPU_FIXTURE',
      deadline=START+120,directories=(out,),artifact_limit=67108864,summary_path=out/'controller_fixture.json',snapshot_path=out/'NO_MEMORY.json',host_query=no_host)
    check('repaired_CPU_closeout',final['status']=='COMPLETE' and final['final_host_query_attempts']==0)
    check('source_unchanged',digest(verify()[1])==digest(impl))
    check('no_model_stack_imports',not any(k in sys.modules for k in ('torch','transformers','peft','bitsandbytes','accelerate','safetensors')))
    check('CPU_artifact_budget',sum(p.stat().st_size for p in B.rglob('*') if p.is_file())+1024**2<16777216)
    data={'status':'PASS_CPU_INTEGRATION','controls':len(CONTROLS),'control_names':CONTROLS,'elapsed_seconds':time.monotonic()-START,
      'implementation_sha256':digest(impl),'tokenizer_loads':1,'model_loads':0,'model_forward_calls':0,'GPU_calls':0,
      'backwards':0,'updates':0,'paid_API_calls':0,'real_host_queries':0,'fixture_backend_calls':16,
      'fault_injection_backend_calls':faulty.calls,'expired_backend_calls':expired.calls,'fake_counter_callbacks':model.calls,
      'CPU_task_scores':0,'candidate_executions':0,'fixture_outcomes_not_Qwen_results':True,
      'prompt_max_tokens':614,'input_tokens':9704,'four_conditions_four_streams_checked':True,
      'raw_proof_representation_differences':len(identity['raw_proofs_differences']),
      'normalized_request_differences':0,'normalized_proof_differences':0,'mutation_cases_rejected':4,
      'REAL_worker_stub_cases':worker_cases,'REAL_worker_body_checked':True,
      'REAL_execution_not_started':True,'old_failure_preserved':True}
    dump(B/'CPU_RESULTS.json',data);print({k:v for k,v in data.items() if k!='control_names'},flush=True)
if __name__=='__main__':
    try:main()
    except BaseException as exc:
        dump(B/'CPU_FAILURE.json',{'status':'STOP_NO_RETRY_CPU_INTEGRATION','error':repr(exc),'traceback':traceback.format_exc(),'controls_passed':CONTROLS,'elapsed_seconds':time.monotonic()-START});raise
