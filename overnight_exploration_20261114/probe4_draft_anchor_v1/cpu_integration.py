"""No model stack: real tokenizer/dataflow, labelled fake model callbacks."""
import builtins,json,os,resource,sys,time,traceback,types
from anchor_common import B,N,ROOT,PREVIOUS,MODEL_SCOPE,Registry,read,sha,dump,digest,setup,verify,prepare
START=time.monotonic();CONTROLS=[];original_import=builtins.__import__
def guarded(name,*a,**kw):
    if name.split('.')[0] in ('torch','transformers','peft','bitsandbytes','safetensors','accelerate'):raise RuntimeError('No model imports')
    return original_import(name,*a,**kw)
builtins.__import__=guarded
def security(event,args):
    if event=='open' and isinstance(args[0],(str,bytes)) and os.fsdecode(args[0]).endswith(('.bin','.pt','.pth','.safetensors')):raise RuntimeError('No weight reads')
    if event in ('subprocess.Popen','socket.connect','socket.getaddrinfo'):raise RuntimeError('No subprocess/network')
sys.addaudithook(security)
def check(name,v):
    if not v:raise AssertionError(name)
    if time.monotonic()-START>118 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss>256*1024:raise RuntimeError('CPU time/RSS cap')
    CONTROLS.append(name)
def main():
    impl=verify();setup();spec=read(MODEL_SCOPE)['model'];registry=Registry()
    check('CUDA_hidden',os.environ.get('CUDA_VISIBLE_DEVICES')=='')
    import importlib.metadata
    check('tokenizer_version',importlib.metadata.version('tokenizers')=='0.22.2')
    asset=spec['native_path']+'/tokenizer.json'
    check('tokenizer_SHA',sha(asset)=='aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4')
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(asset)
    native=read(spec['native_path']+'/tokenizer_config.json');policy=read(PREVIOUS/'real_execution/prepared_requests.json')[0]['policy']
    class Codec:
        eos_id=policy['eos_id'];special_ids=set(policy['suppress_ids'])|{eos_id};valid_ids=set(tok.get_vocab().values())
        special_text=tuple(v['content'] for v in native['added_tokens_decoder'].values())
        def encode(self,s):return tuple(tok.encode(s,add_special_tokens=False).ids)
        def decode(self,ids):return tok.decode(list(ids),skip_special_tokens=False)
        def valid_id(self,x):return x in self.valid_ids
        def chat(self,system,body):return '<|im_start|>system\n'+system+'<|im_end|>\n<|im_start|>user\n'+body+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
    codec=Codec();codec.tok=types.SimpleNamespace(backend_tokenizer=tok)
    import protocol
    actual_catalog=protocol.Catalog(registry);a,proof,templates=prepare(codec,actual_catalog,registry)
    check('registered_disjoint_12',len(set(registry.support+registry.query))==12)
    check('8_stageA_8_templates',len(a)==len(templates)==8)
    check('phase_four_each',sum(t['phase']=='initial' for t in templates)==sum(t['phase']=='query' for t in templates)==4)
    previous=read(PREVIOUS/'real_execution/prepared_requests.json')
    for i in range(4):
        pair=[q for q in a if q['metadata']['block']==i];present=next(q for q in pair if q['metadata']['condition']=='PRESENT');empty=next(q for q in pair if q['metadata']['condition']=='EMPTY')
        check('control_exact_'+str(i),present['input_ids']==previous[present['metadata']['historical_receipt']]['input_ids'])
        check('draft_deleted_only_'+str(i),len(present['input_ids'])-len(empty['input_ids'])==proof[i]['removed_tokens'])
        check('paired_task_'+str(i),present['task_ids']==empty['task_ids'])
    for t in templates:
        check('template_envelope_'+str(t['index']),t['max_review_input_tokens']<=2048 and len(t['draft_input_ids'])<=2048)
        check('phase_permission_'+str(t['index']),registry.split(t['task_id'],t['phase']) in ('pilot','iid_query'))
    # Validate the manual no-thinking template against an actual legacy initial request.
    events=[json.loads(s) for s in (ROOT/'overnight_exploration_20261113/frozen_pilot_ready_v1/gpu_execution/flow/events.jsonl').read_text().splitlines()]
    first=next(e for e in events if e['event']=='generation_result' and e['receipt']==0)
    # Legacy request IDs are separately saved in the frozen all-request stream.
    request_events=[e for e in events if e.get('receipt')==0 and ('request' in e or 'input_ids' in e)]
    from protocol import Renderer
    old_draft=list(Renderer(codec).executor(actual_catalog.public_task(registry.historical[0],'initial'),Renderer(codec).parent,'draft'))
    source_requests=read(ROOT/'overnight_exploration_20261113/frozen_pilot_ready_v1/gpu_execution/flow/all_requests_before_inference.json') if (ROOT/'overnight_exploration_20261113/frozen_pilot_ready_v1/gpu_execution/flow/all_requests_before_inference.json').exists() else None
    check('manual_chat_literal_non_thinking',codec.chat('S','U').endswith('<|im_start|>assistant\n<think>\n\n</think>\n\n'))
    if source_requests is not None:check('legacy_draft_exact',old_draft==source_requests[0]['input_ids'])
    check('JSON_list_stable',json.loads(json.dumps([a,proof,templates]))==[a,proof,templates])
    dump(B/'PREPARED_STAGE_A.json',a);dump(B/'PROMPT_DIFFS.json',proof);dump(B/'PREPARED_TEMPLATES.json',templates)
    public={t['task_id']:actual_catalog.public_task(t['task_id'],t['phase']) for t in templates}
    from bottleneck_diagnostics.output_semantics_contract_v1.contracts import _metric
    class Catalog:
        def __init__(self,*args):self.calls=0
        def public_task(self,key,phase):registry.split(key,phase);return public[key]
        def score(self,key,text,phase):self.calls+=1;return _metric.score(text,_metric.parse_number('42'))
    class Backend:
        def __init__(self,gate=True,fail=None,out=None):self.calls=0;self.gate=gate;self.fail=fail;self.out=out
        def generate(self,data):
            q=json.loads(data);self.calls+=1
            if self.calls==self.fail:raise RuntimeError('Injected CPU failure')
            m=q['metadata']
            if q['phase']=='query' and self.out is not None:check('query_backend_after_seal_'+str(q['receipt']),(self.out/'selection.json').exists())
            if m['kind']=='historical_review' and m['condition']=='PRESENT':ids=read(PREVIOUS/f"real_execution/flow/response_{m['historical_receipt']:02d}.json")['result']['generated_ids']
            else:
                text='42'
                if m['kind']=='historical_review' and not self.gate and m['block']==2:text='41'
                if m['kind']=='new_draft':text='A fake draft, final answer 42.'
                if m['kind']=='new_review' and ((q['phase']=='initial' and m['condition']=='PRESENT') or (q['phase']=='query' and m['condition']=='EMPTY')):text='41'
                ids=list(codec.encode(text))+[codec.eos_id]
            return {'generated_ids':ids,'input_tokens':len(q['input_ids']),'finish_reason':'eos','logprobs':[]}
    from anchor_engine import execute,Ledger
    out=B/'cpu_execution';out.mkdir(exist_ok=False)
    for label,gate,expected,scores in [('gate_pass',True,32,24),('gate_fail',False,8,8)]:
        dest=out/label;backend=Backend(gate=gate,out=dest);catalog=Catalog();result=execute(a,templates,registry,backend,codec,catalog,dest,START+120)
        check(label+'_conservation',backend.calls==len(result['responses'])==expected and catalog.calls==scores)
        check(label+'_branch',result['stage_B_executed']==gate)
        check(label+'_score_count',result['CPU_task_scores']==scores)
        check(label+'_reservation',result['ledger']['reserved_output_tokens']==(5632 if gate else 512))
        if gate:
            check('support_selection_EMPTY',result['selection']['selected']=='EMPTY' and result['selection']['next_receipt']==20)
            check('query_no_reselection',read(dest/'selection.json')['selected']=='EMPTY' and read(dest/'QUERY_ACCESS_AUDIT.json')['query_model_calls']==12)
            for t in templates:
                rows=[r for r in result['requests'] if r['metadata'].get('new_index')==t['index']]
                draft=next(r for r in result['responses'] if r['metadata']['kind']=='new_draft' and r['metadata'].get('new_index')==t['index'])
                present=next(q for q in rows if q['metadata']['condition']=='PRESENT')
                check('dynamic_draft_exact_'+str(t['index']),present['input_ids']==t['review_prefix_ids']+draft['result']['kept_ids']+t['review_suffix_ids'])
    for label,fail,deadline,expected in [('failure',3,START+120,3),('expired',None,START-1,0)]:
        backend=Backend(fail=fail)
        try:execute(a,templates,registry,backend,codec,Catalog(),out/label,deadline)
        except RuntimeError:pass
        else:raise AssertionError('Failure ignored')
        check(label+'_no_retry',backend.calls==expected)
    for label,q in [('order',dict(a[0],receipt=1)),('input',dict(a[0],input_ids=[1]*65537)),('output',dict(a[0],max_new_tokens=65))]:
        ledger=Ledger(out/(label+'.jsonl'))
        try:ledger.reserve(q)
        except RuntimeError:check(label+'_reserve_denied',len(ledger.requests)==0)
        else:raise AssertionError('Ledger cap ignored')
    from anchor_runtime import Counted
    class Base:
        config=types.SimpleNamespace(vocab_size=10);training=False;calls=0
        def parameters(self):return iter(())
        def __call__(self,**kw):self.calls+=1;return 'CPU_STUB'
    base=Base();counter=Counted(base,lambda v:None,START+120)
    check('root_one_fake',counter(input_ids=types.SimpleNamespace(shape=(1,1)))=='CPU_STUB')
    for key,value in [('attempts',5632),('fed',71136)]:
        counter.attempts=counter.fed=0;setattr(counter,key,value);before=base.calls
        try:counter(input_ids=types.SimpleNamespace(shape=(1,1)))
        except RuntimeError:check('root_cap_'+key,base.calls==before)
        else:raise AssertionError('Root cap ignored')
    import anchor_worker as worker,anchor_runtime
    old_runtime=sys.modules['anchor_runtime'];old_auth=worker.authority;old_catalog=protocol.Catalog;cases=[]
    try:
        protocol.Catalog=Catalog
        for label,gate in [('worker_A_and_B',True),('worker_A_only',False)]:
            dest=out/label;stats={'fake_loaders':0,'fake_codecs':0};stub=types.ModuleType('anchor_runtime')
            worker.authority=lambda *args:({'out':str(dest)},spec)
            stub.offline=lambda:None;stub.fresh_host=lambda d,f,t:dump(d/f,{'kind':'CPU_STUB_NO_HOST_QUERY'});stub.verify_native=lambda *args:None
            fake_torch=types.SimpleNamespace(cuda=types.SimpleNamespace(**{k:(lambda device:0) for k in ('memory_allocated','memory_reserved','max_memory_allocated','max_memory_reserved')}))
            def loader(*args):stats['fake_loaders']+=1;return object()
            def load_codec(*args):stats['fake_codecs']+=1;return fake_torch,codec
            stub.load_real_model=loader;stub.load_codec=load_codec;counted=types.SimpleNamespace(attempts=0,fed=0)
            class WB(Backend):
                forward_calls=0
                def generate(self,data):self.forward_calls+=1;counted.attempts+=1;counted.fed+=len(json.loads(data)['input_ids']);return super().generate(data)
            wb=WB(gate=gate,out=dest/'flow');stub.backend_for=lambda *args:(wb,counted);sys.modules['anchor_runtime']=stub
            check(label,worker.run('fixture','fixture',START+120)==0 and read(dest/'worker_summary.json')['high_level_requests']==(32 if gate else 8))
            check(label+'_one_fake_load',stats['fake_loaders']==stats['fake_codecs']==1)
            dump(dest/'FIXTURE_NOTICE.json',{'CPU_STUB_NOT_QWEN':True,'nominal_worker_model_load_fields_are_fake_callbacks':True,**stats});cases.append({'case':label,**stats})
    finally:sys.modules['anchor_runtime']=old_runtime;worker.authority=old_auth;protocol.Catalog=old_catalog
    from anchor_common import authority
    try:authority(B/'NO_SCOPE.json',B/'AUTHORIZATION_PENDING.json')
    except PermissionError:CONTROLS.append('default_REAL_denied_before_heavy_import')
    else:raise AssertionError('Default accepted')
    import night_ledger as ledger
    real_n=ledger.N;state_hash=sha(N/'STATE.json');journal_hash=sha(N/'RESOURCE_LEDGER.jsonl');initial=read(N/'STATE.json')['extra_usage']['high_level_requests']
    fixture=out/'ledger_fixture';fixture.mkdir()
    for f in ('AUTHORIZATION.json','STATE.json','RESOURCE_LEDGER.jsonl'):(fixture/f).write_bytes((N/f).read_bytes())
    ledger.N=fixture;probe=fixture/'probe';probe.mkdir();caps={'wall_seconds':1800,'requests':32,'new_tokens':5632,'updates':0}
    try:
        ledger.reserve('CPU_FIXTURE',caps,probe)
        try:ledger.reserve('OTHER',caps,probe)
        except PermissionError:CONTROLS.append('concurrent_reservation_denied')
        else:raise AssertionError('Concurrent accepted')
        ledger.settle('CPU_FIXTURE',{'status':'CPU_COMPLETE','wall_seconds':1,'requests':2,'new_tokens':3,'updates':0},cleanup_confirmed=True)
        check('persistent_usage',ledger.checked_state()['extra_usage']['high_level_requests']==initial+2)
        corrupt=read(fixture/'STATE.json');corrupt['extra_usage']['high_level_requests']=0
        (fixture/'STATE.json').write_text(json.dumps(corrupt))
        try:ledger.checked_state()
        except RuntimeError:CONTROLS.append('state_journal_divergence_denied')
        else:raise AssertionError('Rollback accepted')
    finally:ledger.N=real_n
    check('real_budget_unchanged',sha(N/'STATE.json')==state_hash and sha(N/'RESOURCE_LEDGER.jsonl')==journal_hash)
    check('no_model_imports',not any(k in sys.modules for k in ('torch','transformers','peft','bitsandbytes','safetensors','accelerate')))
    check('source_pins_unchanged',digest(verify())==digest(impl))
    result={'status':'PASS_CPU_INTEGRATION','controls':len(CONTROLS),'control_names':CONTROLS,'implementation_sha256':digest(impl),
      'elapsed_seconds':time.monotonic()-START,'peak_RSS_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
      'tokenizer_loads':1,'model_loads':0,'GPU_calls':0,'updates':0,'backwards':0,'paid_API_calls':0,'worker_stub_cases':cases,
      'CPU_results_not_Qwen_performance':True,'night_REAL_budget_not_mutated':True}
    dump(B/'CPU_RESULTS.json',result);print({k:v for k,v in result.items() if k!='control_names'},flush=True)
if __name__=='__main__':
    try:main()
    except BaseException as exc:dump(B/'CPU_FAILURE.json',{'status':'STOP_CPU_PREPARATION','error':repr(exc),'traceback':traceback.format_exc(),'controls_passed':CONTROLS});raise
