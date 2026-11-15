"""Rust tokenization and actual engine/worker under labelled CPU-only stubs."""
import builtins,json,os,resource,sys,time,traceback,types,hashlib
from cover_common import B,ROOT,PREVIOUS,MODEL_SCOPE,CONFIGS,read,sha,dump,digest,setup,verify,Registry
START=time.monotonic();CHECKS=[];old_import=builtins.__import__
def guarded(name,*a,**kw):
    if name.split('.')[0] in ('torch','transformers','peft','bitsandbytes','safetensors','accelerate'):raise RuntimeError('Model stack forbidden in CPU checks')
    return old_import(name,*a,**kw)
builtins.__import__=guarded
def audit(event,args):
    if event=='open' and isinstance(args[0],(str,bytes)) and os.fsdecode(args[0]).endswith(('.pt','.bin','.safetensors','.pth')):raise RuntimeError('Weight reads forbidden')
    if event in ('subprocess.Popen','socket.connect','socket.getaddrinfo'):raise RuntimeError('No subprocess/network')
sys.addaudithook(audit)
def check(name,v):
    if not v:raise AssertionError(name)
    if time.monotonic()-START>118 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss>256*1024:raise RuntimeError('CPU120s/256MiB cap')
    CHECKS.append(name)
def main():
    impl=verify();setup();data=read(B/'DATA.json');schedule=read(B/'SCHEDULE.json');spec=read(MODEL_SCOPE)['model'];registry=Registry()
    original=read(PREVIOUS/'DATA.json');population=original['support']+original['query'];expected=sorted(population,key=lambda r:hashlib.sha256(r['id'].encode()).hexdigest())[:4]
    check('selection_no_scores',[r['id'] for r in data['support']]==[r['id'] for r in expected])
    check('already_seen_development',set(registry.support).issubset({r['id'] for r in population}) and not data['query'])
    check('CUDA_hidden',os.environ.get('CUDA_VISIBLE_DEVICES')=='')
    import importlib.metadata
    check('tokenizer_pin',importlib.metadata.version('tokenizers')=='0.22.2')
    asset=spec['native_path']+'/tokenizer.json';check('tokenizer_SHA',sha(asset)=='aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4')
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(asset);native=read(spec['native_path']+'/tokenizer_config.json')
    policy=read(ROOT/'bottleneck_diagnostics/menu_footer_worker_cpu_v5/real_execution/prepared_requests.json')[0]['policy']
    class Codec:
        eos_id=policy['eos_id'];special_ids=set(policy['suppress_ids'])|{eos_id};valid_ids=set(tok.get_vocab().values())
        special_text=tuple(v['content'] for v in native['added_tokens_decoder'].values())
        def encode(self,s):return tuple(tok.encode(s,add_special_tokens=False).ids)
        def decode(self,ids):return tok.decode(list(ids),skip_special_tokens=False)
        def valid_id(self,x):return x in self.valid_ids
        def chat(self,system,body):return '<|im_start|>system\n'+system+'<|im_end|>\n<|im_start|>user\n'+body+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
    codec=Codec();codec.tok=types.SimpleNamespace(backend_tokenizer=tok)
    from utility_prompts import templates,executor_ids
    from bottleneck_diagnostics.output_semantics_contract_v1.contracts import _metric,operation_id
    frozen=templates(codec,data);dump(B/'PREPARED_TEMPLATES.json',frozen);prior=read(PREVIOUS/'PREPARED_TEMPLATES.json')
    check('36_unique_scheduled_cells',len(schedule)==36 and len({(s['task_id'],s['configuration']['id']) for s in schedule})==36)
    for i,s in enumerate(schedule):check('schedule_order_'+str(i),s['pipeline']==i and s['configuration']==CONFIGS[(i%9+i//9)%9])
    for row in data['support']:
        t=frozen['tasks'][row['id']];old=prior['tasks'][row['id']]
        check('unchanged_template_'+row['id'],all(t[k]==old[k] for k in ('draft_pieces','review_pieces','max_draft_input','max_review_input')))
        for c in CONFIGS:
            check('input_envelope_'+row['id']+'_'+c['id'],len(executor_ids(frozen,row['id'],c['operations'],'draft'))<=2048 and len(executor_ids(frozen,row['id'],c['operations'],'review',[17]*512))<=2048)
    for c in CONFIGS:
        for slot,key in c['operations'].items():check('registered_'+c['id']+'_'+slot,operation_id(key,slot=slot)['accepted'])
    for key,phase in [(registry.support[0],'query'),('gsm8k/train/99999','initial')]:
        try:registry.split(key,phase)
        except PermissionError:CHECKS.append('invalid_role_ID_phase_denied')
        else:raise AssertionError('Unexpected scope permission')
    old_pool={tuple(c['operations'][s] for s in ('draft_instruction','review_instruction')) for c in read(PREVIOUS/'real_execution/flow/CANDIDATES.json') if c['valid']}
    check('old_unique_pool_grounded',old_pool=={('DRAFT_BASE','REVIEW_BASE'),('DRAFT_BASE','REVIEW_RECOMPUTE')})
    check('old_H2_grounded',read(B/'DATA_SOURCE.json')['old_H2']==CONFIGS[1]['operations'])
    fixture=[[[0 for r in range(3)] for d in range(3)] for t in range(4)]
    for d,r,ts in [(0,0,(0,)),(0,1,(0,)),(1,0,(1,)),(1,1,(0,1)),(2,2,(2,))]:
        for t in ts:fixture[t][d][r]=1
    class Catalog:
        def __init__(self,reg):self.registry=reg;self.calls=0
        def score(self,key,text,phase):self.registry.split(key,phase);self.calls+=1;return _metric.score(text,_metric.parse_number('42'))
    class Backend:
        def __init__(self,fail=None):self.calls=0;self.fail=fail
        def generate(self,raw):
            q=json.loads(raw);self.calls+=1;m=q['metadata']
            if self.calls==self.fail:raise RuntimeError('Injected CPU technical failure')
            if q['role']!='executor':raise AssertionError('Actor called')
            text='A CPU-only draft. #### 42' if m['stage']=='draft' else ('42' if fixture[m['task_block']][m['d']][m['r']] else '41')
            ids=list(codec.encode(text))+[codec.eos_id]
            return {'generated_ids':ids,'input_tokens':len(q['input_ids']),'finish_reason':'eos','logprobs':[]}
    from cover_engine import execute,Ledger
    out=B/'cpu_execution';out.mkdir(exist_ok=False);backend=Backend();catalog=Catalog(registry)
    result=execute(schedule,frozen,registry,backend,codec,catalog,out/'flow',START+120)
    check('exact72_requests_36_scores',backend.calls==len(result['requests'])==72 and catalog.calls==36 and len(result['pipelines'])==36)
    check('zero_actor_cache_updates',result['Proposer_requests']==result['cache_hits']==result['backwards']==result['updates']==0)
    check('20736_reserved_output',result['ledger']['reserved_output_tokens']==20736)
    measured=[[[0]*3 for _ in range(3)] for _ in range(4)]
    for p in result['pipelines']:
        s=p['configuration'];measured[p['task_block']][s['d']][s['r']]=int(p['review']['metric']['numeric_correct'])
        draft_ids=p['draft']['result']['kept_ids'];q=result['requests'][p['review']['receipt']]
        check('actual_draft_spliced_'+str(p['pipeline']),q['input_ids']==executor_ids(frozen,p['task_id'],s['operations'],'review',draft_ids))
    check('score_fixture_matrix_exact',measured==fixture)
    from coverage_math import analyze
    maths=analyze(measured)
    check('best_fixed_fixture',maths['best_fixed_configuration']=='D1R1' and maths['best_fixed_mean']==.5)
    check('oracle_fixture',maths['per_task_oracle_mean']==.75 and maths['H0_mean']==.25 and maths['H2_mean']==.25)
    check('gap_decomposition_fixture',maths['coverage_gap']==.25 and maths['within_old_pool_H2_gap']==0 and maths['total_hindsight_H2_gap']==.25)
    check('interaction_fixture',maths['effects'][0]['interaction'][0]['difference_in_differences']==1)
    for fill in (0,1):
        flat=analyze([[[fill]*3 for _ in range(3)] for _ in range(4)])
        check('tie_constant_'+str(fill),flat['best_fixed_configuration']=='D0R0' and flat['all_counts_equal'] and all(x==0 for x in flat['mean_interactions'].values()))
    try:analyze([[[2]*3 for _ in range(3)] for _ in range(4)])
    except ValueError:CHECKS.append('nonbinary_math_denied')
    else:raise AssertionError('Nonbinary reward accepted')
    failed=Backend(fail=3)
    try:execute(schedule,frozen,registry,failed,codec,Catalog(registry),out/'failure',START+120)
    except RuntimeError:pass
    else:raise AssertionError('Failure ignored')
    check('failure_stops_no_retry',failed.calls==3 and read(out/'failure/terminal_failure.json')['completed_requests']==2)
    expired=Backend()
    try:execute(schedule,frozen,registry,expired,codec,Catalog(registry),out/'expired',START-1)
    except RuntimeError:check('expired_zero_calls',expired.calls==0)
    else:raise AssertionError('Expired allowed')
    q=result['requests'][0]
    for label,change in [('actor',{'role':'proposer'}),('query',{'phase':'query'}),('input',{'input_ids':[17]*147457}),('output',{'max_new_tokens':513})]:
        ledger=Ledger(out/(label+'.jsonl'));mut={**q,**change}
        try:ledger.reserve(mut)
        except (RuntimeError,PermissionError):check('ledger_reject_'+label,len(ledger.requests)==0)
        else:raise AssertionError('Ledger cap ignored '+label)
    from cover_runtime import Counted
    class Base:
        config=types.SimpleNamespace(vocab_size=10);training=False;calls=0
        def parameters(self):return iter(())
        def __call__(self,**kw):self.calls+=1;return 'CPU_STUB'
    base=Base();counter=Counted(base,lambda v:None,START+120)
    check('counter_one_fake',counter(input_ids=types.SimpleNamespace(shape=(1,1)))=='CPU_STUB')
    for key,value in [('attempts',20736),('fed',168192)]:
        counter.attempts=counter.fed=0;setattr(counter,key,value);before=base.calls
        try:counter(input_ids=types.SimpleNamespace(shape=(1,1)))
        except RuntimeError:check('root_cap_'+key,base.calls==before)
        else:raise AssertionError('Root cap ignored')
    # Only the new subclass role guard is tested here; the inherited decoder is pinned.
    import cover_runtime
    previous_decoder=sys.modules.get('decoder');fake_decoder=types.ModuleType('decoder')
    class DecodeStub:
        def __init__(self,*args,**kw):self.maximum=kw['max_calls']
        def validate(self,raw):return json.loads(raw)
    fake_decoder.Backend=DecodeStub;fake_decoder.TorchProvider=lambda *args:object()
    try:
        sys.modules['decoder']=fake_decoder
        exe_backend,_=cover_runtime.backend_for(Base(),codec,registry,lambda v:None,START+120)
        check('backend72_cap',exe_backend.maximum==72)
        check('backend_executor_guard_accept',exe_backend.validate(b'{"role":"executor"}')['role']=='executor')
        try:exe_backend.validate(b'{"role":"proposer"}')
        except PermissionError:CHECKS.append('backend_actor_guard_denies')
        else:raise AssertionError('Actor backend allowed')
    finally:
        if previous_decoder is None:sys.modules.pop('decoder',None)
        else:sys.modules['decoder']=previous_decoder
    # Test the actual worker body while replacing only authority/model runtime/catalog.
    import cover_worker as worker,cover_runtime
    old_runtime=sys.modules['cover_runtime'];old_auth=worker.authority;old_catalog=worker.Catalog;stats={'fake_loader_callbacks':0,'fake_codec_callbacks':0}
    try:
        destination=out/'actual_worker';stub=types.ModuleType('cover_runtime');worker.authority=lambda *args:({'out':str(destination)},spec);worker.Catalog=Catalog
        stub.offline=lambda:None;stub.fresh_host=lambda d,f,t:dump(d/f,{'kind':'CPU_STUB_NOT_HOST_QUERY'});stub.verify_native=lambda *args:None
        fake_torch=types.SimpleNamespace(cuda=types.SimpleNamespace(**{k:(lambda device:0) for k in ('memory_allocated','memory_reserved','max_memory_allocated','max_memory_reserved')}))
        def load_codec(*args):stats['fake_codec_callbacks']+=1;return fake_torch,codec
        def load_model(*args):stats['fake_loader_callbacks']+=1;return object()
        stub.load_codec=load_codec;stub.load_real_model=load_model;counted=types.SimpleNamespace(attempts=0,fed=0)
        class WB(Backend):
            forward_calls=0
            def generate(self,raw):self.forward_calls+=1;counted.attempts+=1;counted.fed+=len(json.loads(raw)['input_ids']);return super().generate(raw)
        wb=WB();stub.backend_for=lambda *args:(wb,counted);sys.modules['cover_runtime']=stub
        check('actual_worker_stub_success',worker.run('fixture','fixture',START+120)==0 and read(destination/'worker_summary.json')['high_level_requests']==72)
        check('one_fake_loader_codec',stats['fake_loader_callbacks']==stats['fake_codec_callbacks']==1)
        dump(destination/'FIXTURE_NOTICE.json',{'CPU_STUB_NOT_QWEN':True,'worker_model_fields_are_labelled_fake_callbacks':True,**stats})
    finally:sys.modules['cover_runtime']=old_runtime;worker.authority=old_auth;worker.Catalog=old_catalog
    from cover_common import authority
    try:authority(B/'NO_SCOPE.json',B/'AUTHORIZATION_PENDING.json')
    except PermissionError:CHECKS.append('default_REAL_denied_before_heavy')
    else:raise AssertionError('Default REAL allowed')
    check('no_model_stack_imports',not any(n in sys.modules for n in ('torch','transformers','peft','bitsandbytes','safetensors','accelerate')))
    check('sources_unchanged',digest(verify())==digest(impl))
    results={'status':'PASS_CPU_INTEGRATION','controls':len(CHECKS),'control_names':CHECKS,'implementation_sha256':digest(impl),
      'elapsed_seconds':time.monotonic()-START,'peak_RSS_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'tokenizer_loads':1,'model_loads':0,
      'GPU_calls':0,'updates':0,'paid_API_calls':0,'synthetic_math':maths,'main_fake_requests':72,'fault_fake_requests':3,'expired_fake_requests':0,
      'actual_worker_fake_requests':72,'CPU_results_not_Qwen_performance':True,**stats}
    dump(B/'CPU_RESULTS.json',results);print({k:v for k,v in results.items() if k not in ('control_names','synthetic_math')},flush=True)
if __name__=='__main__':
    try:main()
    except BaseException as exc:dump(B/'CPU_FAILURE.json',{'status':'STOP_CPU_NO_RETRY','error':repr(exc),'traceback':traceback.format_exc(),'checks_passed':CHECKS});raise
