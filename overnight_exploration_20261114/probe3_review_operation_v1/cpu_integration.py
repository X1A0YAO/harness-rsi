"""Rust-tokenizer CPU integration, including actual worker with labelled runtime stubs."""
import builtins,copy,json,os,resource,sys,time,traceback,types
from numeric_common import B,N,ROOT,OLD,MODEL_SCOPE,RULE,read,sha,dump,digest,setup,verify,prepare
START=time.monotonic();CONTROLS=[];original_import=builtins.__import__
def guarded(name,*a,**kw):
    if name.split('.')[0] in ('torch','transformers','peft','bitsandbytes','safetensors','accelerate'):raise RuntimeError('No model imports in CPU integration')
    return original_import(name,*a,**kw)
builtins.__import__=guarded
def security(event,args):
    if event=='open' and isinstance(args[0],(str,bytes)) and os.fsdecode(args[0]).endswith(('.bin','.pt','.pth','.safetensors')):raise RuntimeError('No weight reads')
    if event in ('subprocess.Popen','socket.connect','socket.getaddrinfo'):raise RuntimeError('No subprocess/network')
sys.addaudithook(security)
def check(name,v):
    if not v:raise AssertionError(name)
    if time.monotonic()-START>118 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss>256*1024:raise RuntimeError('CPU time/RSS limit')
    CONTROLS.append(name)
def main():
    impl=verify();setup();model_spec=read(MODEL_SCOPE)['model']
    check('CUDA_hidden',os.environ.get('CUDA_VISIBLE_DEVICES')=='')
    import importlib.metadata
    check('tokenizer_version',importlib.metadata.version('tokenizers')=='0.22.2')
    asset=model_spec['native_path']+'/tokenizer.json'
    check('tokenizer_hash',sha(asset)=='aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4')
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(asset);planned,proof=prepare(tok);old=read(N/'probe2_numeric_fewshot_v1/real_execution/prepared_requests.json')
    check('eight_executor64',len(planned)==8 and all(q['role']=='executor' and q['max_new_tokens']==64 and not q['policy']['sample'] for q in planned))
    for block in range(4):
        group=[q for q in planned if q['metadata']['block']==block];base=next(q for q in group if q['metadata']['condition']=='S0')
        check('S0_exact_historical_'+str(block),base['input_ids']==old[base['metadata']['historical_receipt']]['input_ids'])
        check('paired_task_'+str(block),len({tuple(q['task_ids']) for q in group})==1)
    for q in planned:
        text=tok.decode(q['input_ids'],skip_special_tokens=False)
        check('unchanged_rule_count_'+str(q['receipt']),text.count(RULE)==2)
        check('only_two_demonstrations_'+str(q['receipt']),text.count('<|im_start|>user\n')==1+2*q['metadata']['fewshot_factor'])
        from bottleneck_diagnostics.output_semantics_contract_v1.contracts import CATALOGUE
        f=q['metadata']['review_factor']
        check('only_review_slot_change_'+str(q['receipt']),text.count(CATALOGUE['REVIEW_BASE'][1])==1-f and text.count(CATALOGUE['REVIEW_RECOMPUTE'][1])==f)
    check('proof_JSON_stable',json.loads(json.dumps(proof))==proof)
    check('input_budget',sum(len(q['input_ids']) for q in planned)<=16384 and max(len(q['input_ids']) for q in planned)<=2048)
    dump(B/'PREPARED_REQUESTS.json',planned);dump(B/'PROMPT_DIFFS.json',proof)
    class Codec:
        eos_id=planned[0]['policy']['eos_id'];special_ids=set(planned[0]['policy']['suppress_ids'])|{eos_id}
        valid_ids=set(tok.get_vocab().values())
        def encode(self,s):return tuple(tok.encode(s,add_special_tokens=False).ids)
        def decode(self,ids):return tok.decode(list(ids),skip_special_tokens=False)
        def valid_id(self,x):return x in self.valid_ids
    codec=Codec();codec.tok=types.SimpleNamespace(backend_tokenizer=tok)
    from bottleneck_diagnostics.output_semantics_contract_v1.contracts import _metric
    class Catalog:
        calls=0
        def __init__(self,*a):pass
        def score(self,key,text,phase):self.calls+=1;return _metric.score(text,_metric.parse_number('42'))
    class Backend:
        calls=0
        def __init__(self,fail=None):self.fail=fail
        def generate(self,data):
            q=json.loads(data);self.calls+=1
            if self.calls==self.fail:raise RuntimeError('Injected CPU technical failure')
            m=q['metadata'];text='Explanation #### 42' if m['condition']=='S0' else ('42','84/2','0','42 dollars')[m['block']]
            ids=list(codec.encode(text))+[codec.eos_id]
            return {'generated_ids':ids,'input_tokens':len(q['input_ids']),'finish_reason':'eos','logprobs':[]}
    from numeric_engine import execute
    out=B/'cpu_execution';out.mkdir(exist_ok=False);backend=Backend();catalog=Catalog()
    result=execute(planned,backend,codec,catalog,out/'flow',START+120)
    check('all_eight_receipts_scores',backend.calls==catalog.calls==len(result['responses'])==8)
    check('512_reserved',result['ledger']['reserved_output_tokens']==512)
    s1=[r for r in result['responses'] if r['metadata']['condition']=='S1']
    check('strict_accept_correct_wrong_and_reject',sum(r['answer_interface']['accepted'] for r in s1)==3 and sum(r['metric']['numeric_correct'] for r in s1)==2)
    check('fraction_serialized_exactly',next(r for r in s1 if r['metadata']['block']==1)['answer_interface']['rendered']=='#### 42')
    failed=Backend(fail=3)
    try:execute(planned,failed,codec,Catalog(),out/'failure',START+120)
    except RuntimeError:pass
    else:raise AssertionError('Injected failure ignored')
    check('stop_no_retry_partial',failed.calls==3 and read(out/'failure/terminal_failure.json')['completed_requests']==2)
    expired=Backend()
    try:execute(planned,expired,codec,Catalog(),out/'expired',START-1)
    except RuntimeError:pass
    else:raise AssertionError('Expired deadline accepted')
    check('expired_zero_backend',expired.calls==0)
    from numeric_runtime import Counted
    class Base:
        config=types.SimpleNamespace(vocab_size=10);training=False;calls=0
        def parameters(self):return iter(())
        def __call__(self,**kw):self.calls+=1;return 'CPU_STUB'
    base=Base();counter=Counted(base,lambda v:None,START+120)
    check('counter_one_fake',counter(input_ids=types.SimpleNamespace(shape=(1,1)))=='CPU_STUB')
    for key,value in [('attempts',512),('fed',16888)]:
        counter.attempts=counter.fed=0;setattr(counter,key,value);before=base.calls
        try:counter(input_ids=types.SimpleNamespace(shape=(1,1)))
        except RuntimeError:pass
        else:raise AssertionError('Root cap ignored')
        check('root_cap_'+key,base.calls==before)
    # Actual worker entry, with only authority/runtime/catalog replaced by CPU stubs.
    import numeric_worker as worker,numeric_runtime,protocol
    original_runtime=sys.modules['numeric_runtime'];old_auth=worker.authority;old_catalog=protocol.Catalog;worker_cases=[]
    try:
      protocol.Catalog=Catalog
      for name,failure in [('worker_success',None),('worker_failure',3)]:
        destination=out/name;stub=types.ModuleType('numeric_runtime');stats={'fake_loader_callbacks':0,'fake_codec_callbacks':0}
        worker.authority=lambda *a:({'out':str(destination)},model_spec)
        stub.offline=lambda:None;stub.fresh_host=lambda dest,file,deadline:dump(dest/file,{'kind':'CPU_STUB_NO_HOST_QUERY'});stub.verify_native=lambda *a:None
        fake_torch=types.SimpleNamespace(cuda=types.SimpleNamespace(**{k:(lambda device:0) for k in ('memory_allocated','memory_reserved','max_memory_allocated','max_memory_reserved')}))
        def fake_codec(*a):stats['fake_codec_callbacks']+=1;return fake_torch,codec
        def fake_loader(*a):stats['fake_loader_callbacks']+=1;return object()
        stub.load_codec=fake_codec;stub.load_real_model=fake_loader
        counted=types.SimpleNamespace(attempts=0,fed=0)
        class WorkerBackend(Backend):
            forward_calls=0
            def generate(self,data):
                self.forward_calls+=1;counted.attempts+=1;counted.fed+=len(json.loads(data)['input_ids'])
                return super().generate(data)
        wb=WorkerBackend(fail=failure);stub.backend_for=lambda *a:(wb,counted);sys.modules['numeric_runtime']=stub
        if failure is None:check('worker_stub_success',worker.run('fixture','fixture',START+120)==0 and read(destination/'worker_summary.json')['high_level_requests']==8)
        else:
            try:worker.run('fixture','fixture',START+120)
            except RuntimeError:pass
            else:raise AssertionError('Worker failure ignored')
            check('worker_stub_failure_no_retry',wb.calls==3 and read(destination/'worker_failure.json')['status']=='STOP_NO_RETRY')
        check('one_fake_loader_'+name,stats['fake_loader_callbacks']==stats['fake_codec_callbacks']==1)
        dump(destination/'FIXTURE_NOTICE.json',{'kind':'CPU_STUB_NOT_MODEL_EXECUTION','nominal_worker_model_forward_fields_are_fake_callbacks':True,**stats})
        worker_cases.append({'name':name,'backend_calls':wb.calls,**stats})
    finally:sys.modules['numeric_runtime']=original_runtime;worker.authority=old_auth;protocol.Catalog=old_catalog
    from numeric_common import authority
    try:authority(B/'NO_SCOPE.json',B/'AUTHORIZATION_PENDING.json')
    except PermissionError:CONTROLS.append('default_REAL_denied')
    else:raise AssertionError('Default authority accepted')
    # Budget persistence tested in an isolated fixture, never the real night state.
    import night_ledger as ledger
    real_n=ledger.N;state_hash=sha(N/'STATE.json');ledger_hash=sha(N/'RESOURCE_LEDGER.jsonl');initial_requests=read(N/'STATE.json')['extra_usage']['high_level_requests'];fixture=out/'ledger_fixture';fixture.mkdir()
    for filename in ('AUTHORIZATION.json','STATE.json','RESOURCE_LEDGER.jsonl'):(fixture/filename).write_bytes((N/filename).read_bytes())
    ledger.N=fixture;probe=fixture/'probe';probe.mkdir();caps={'wall_seconds':900,'requests':8,'new_tokens':512,'updates':0}
    try:
        ledger.reserve('CPU_FIXTURE',caps,probe)
        try:ledger.reserve('OTHER',caps,probe)
        except PermissionError:CONTROLS.append('night_concurrent_reservation_denied')
        else:raise AssertionError('Concurrent probe accepted')
        ledger.settle('CPU_FIXTURE',{'status':'CPU_COMPLETE','wall_seconds':1,'requests':2,'new_tokens':3,'updates':0},cleanup_confirmed=True)
        check('night_persistent_usage',ledger.checked_state()['extra_usage']['high_level_requests']==initial_requests+2)
        try:ledger.reserve('CPU_FIXTURE',caps,probe)
        except PermissionError:CONTROLS.append('night_duplicate_probe_denied')
        else:raise AssertionError('Duplicate probe accepted')
        corrupted=read(fixture/'STATE.json');corrupted['extra_usage']['high_level_requests']=0
        with (fixture/'STATE.json').open('w') as f:json.dump(corrupted,f)
        try:ledger.checked_state()
        except RuntimeError:CONTROLS.append('night_journal_divergence_fail_closed')
        else:raise AssertionError('Budget rollback accepted')
    finally:ledger.N=real_n
    check('real_night_state_not_mutated',sha(N/'STATE.json')==state_hash and sha(N/'RESOURCE_LEDGER.jsonl')==ledger_hash)
    check('no_model_stack_imports',not any(n in sys.modules for n in ('torch','transformers','peft','bitsandbytes','safetensors','accelerate')))
    check('sources_unchanged',digest(verify())==digest(impl))
    result={'status':'PASS_CPU_INTEGRATION','controls':len(CONTROLS),'control_names':CONTROLS,'elapsed_seconds':time.monotonic()-START,
      'implementation_sha256':digest(impl),'tokenizer_loads':1,'model_loads':0,'GPU_calls':0,'paid_API_calls':0,'updates':0,'backwards':0,
      'main_mock_calls':8,'fault_mock_calls':3,'expired_mock_calls':0,'worker_stub_cases':worker_cases,'fake_counter_callbacks':base.calls,
      'input_tokens':sum(len(q['input_ids']) for q in planned),'max_prompt_tokens':max(len(q['input_ids']) for q in planned),
      'peak_RSS_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'CPU_results_not_Qwen_performance':True,'night_REAL_budget_not_mutated':True}
    dump(B/'CPU_RESULTS.json',result);print({k:v for k,v in result.items() if k!='control_names'},flush=True)
if __name__=='__main__':
    try:main()
    except BaseException as exc:dump(B/'CPU_FAILURE.json',{'status':'STOP_CPU_PREPARATION','error':repr(exc),'traceback':traceback.format_exc(),'controls_passed':CONTROLS});raise
