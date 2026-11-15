"""Actual engine/worker CPU fixtures. No Qwen, CUDA, network or weight reads."""
import builtins,json,os,resource,sys,time,traceback,types
from utility_common import B,ROOT,MODEL_SCOPE,H0,H1,Registry,read,sha,dump,digest,setup,verify
START=time.monotonic();CHECKS=[];old_import=builtins.__import__
def guarded(name,*a,**kw):
    if name.split('.')[0] in ('torch','transformers','peft','bitsandbytes','safetensors','accelerate'):raise RuntimeError('Model stack forbidden in CPU integration')
    return old_import(name,*a,**kw)
builtins.__import__=guarded
def audit(event,args):
    if event=='open' and isinstance(args[0],(str,bytes)) and os.fsdecode(args[0]).endswith(('.pt','.bin','.safetensors','.pth')):raise RuntimeError('Weights forbidden')
    if event in ('subprocess.Popen','socket.connect','socket.getaddrinfo'):raise RuntimeError('No subprocess/network')
sys.addaudithook(audit)
def check(name,value):
    if not value:raise AssertionError(name)
    if time.monotonic()-START>118 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss>256*1024:raise RuntimeError('120s/256MiB CPU cap')
    CHECKS.append(name)
def main():
    impl=verify();setup();data=read(B/'DATA.json');spec=read(MODEL_SCOPE)['model']
    check('CUDA_hidden',os.environ.get('CUDA_VISIBLE_DEVICES')=='')
    import importlib.metadata
    check('tokenizers_pin',importlib.metadata.version('tokenizers')=='0.22.2')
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
    from utility_prompts import templates,proposer_ids,executor_ids,feedback
    frozen=templates(codec,data);dump(B/'PREPARED_TEMPLATES.json',frozen)
    check('24_tasks',len(frozen['tasks'])==24 and len(data['support'])==8 and len(data['query'])==16)
    exclusion=read(B/'EXCLUSION_AUDIT.json');ids={r['id'] for s in ('support','query') for r in data[s]}
    check('historical_disjoint',not ids.intersection(exclusion['historical_ids']))
    check('question_unique',len({r['normalized_question_sha256'] for s in ('support','query') for r in data[s]})==24)
    check('H1_before_scores',frozen['H1']==H1 and frozen['H1']!=H0)
    for key,t in frozen['tasks'].items():
        for config in (H0,H1,{'draft_instruction':'DRAFT_EQUATION','review_instruction':'REVIEW_RECOMPUTE'}):
            check('envelope_'+key+'_'+config['review_instruction'],len(executor_ids(frozen,key,config,'draft'))<=2048 and len(executor_ids(frozen,key,config,'review',[17]*512))<=2048)
    registry=Registry()
    for key,phase in [(registry.query[0],'initial'),(registry.query[0],'query'),(registry.support[0],'query')]:
        try:registry.split(key,phase)
        except PermissionError:CHECKS.append('phase_query_preseal_denied_'+phase)
        else:raise AssertionError('Query leakage')
    from bottleneck_diagnostics.output_semantics_contract_v1.contracts import _metric,operation_id
    for text in ('DRAFT_BASE: Solve', 'DRAFT_BASE\nREVIEW_BASE','42','REVIEW_BASE'):
        check('strict_operation_reject_'+text,not operation_id(text,slot='draft_instruction')['accepted'])
    class Catalog:
        def __init__(self,registry):self.registry=registry;self.calls=0
        def score(self,key,text,phase):self.registry.split(key,phase);self.calls+=1;return _metric.score(text,_metric.parse_number('42'))
    class Backend:
        def __init__(self,mode='all_valid',fail=None,out=None):self.calls=0;self.mode=mode;self.fail=fail;self.out=out;self.actor_ids=[];self.actor_streams=[];self.query_calls=0
        def generate(self,raw):
            q=json.loads(raw);self.calls+=1
            if self.calls==self.fail:raise RuntimeError('Injected CPU backend failure')
            m=q['metadata']
            if q['phase']=='query':
                self.query_calls+=1
                if not (self.out/'selection.json').exists():raise AssertionError('Query backend before selection')
            if q['role']=='proposer':
                self.actor_ids.append(q['input_ids']);self.actor_streams.append(q['stream_id']);candidate=m['candidate'];slot=m['slot']
                ops=[H0,H1,{'draft_instruction':'DRAFT_EQUATION','review_instruction':'REVIEW_RECOMPUTE'},H1]
                text=ops[candidate][slot]
                if self.mode=='all_invalid' or (self.mode=='mixed' and candidate==2):text+=': explanation'
            elif m['stage']=='draft':text='CPU fake reasoning. #### 42'
            else:text='41' if m['config'] in ('H0','C0','C2') else '42'
            output=list(codec.encode(text))+[codec.eos_id]
            return {'generated_ids':output,'input_tokens':len(q['input_ids']),'finish_reason':'eos','logprobs':[-.1]*len(output) if q['role']=='proposer' else []}
    from utility_engine import execute,Ledger
    out=B/'cpu_execution';out.mkdir(exist_ok=False);case_counts=[]
    for mode,expected,valid,selected in [('all_valid',200,4,'C1'),('mixed',184,3,'C1'),('all_invalid',104,0,None)]:
        dest=out/mode;reg=Registry();backend=Backend(mode,out=dest);catalog=Catalog(reg)
        result=execute(data,frozen,reg,backend,codec,catalog,dest,START+120)
        check(mode+'_request_conservation',backend.calls==len(result['requests'])==expected)
        check(mode+'_valid_count',sum(c['valid'] for c in result['candidates'])==valid)
        check(mode+'_support_selection_tie',result['selection']['selected']==selected)
        check(mode+'_exact8_actor',result['Proposer_requests']==8 and len(set(backend.actor_streams))==8)
        check(mode+'_same_context_per_slot',backend.actor_ids[0]==backend.actor_ids[2]==backend.actor_ids[4]==backend.actor_ids[6] and backend.actor_ids[1]==backend.actor_ids[3]==backend.actor_ids[5]==backend.actor_ids[7])
        check(mode+'_no_query_actor',all(q['phase']=='initial' and q['task_ids']==list(reg.support) for q in result['requests'] if q['role']=='proposer'))
        check(mode+'_queries_after_selection',result['all_query_after_selection'] and backend.query_calls==(96 if valid else 64))
        check(mode+'_no_cache',result['cache_hits']==0 and len(result['pipelines'])*2==result['Executor_requests'])
        check(mode+'_scores',catalog.calls==len(result['pipelines']))
        check(mode+'_no_reselection',read(dest/'selection.json')==result['selection'])
        check(mode+'_no_default_H2',(any(p['config']=='H2' for p in result['pipelines']))==bool(valid))
        if valid:check(mode+'_duplicates_not_resampled',result['candidates'][3]['duplicate_of']==['C1'] and result['candidates'][0]['operations']==H0)
        for actor in [q for q in result['requests'] if q['role']=='proposer']:
            prompt=codec.decode(actor['input_ids']);check(mode+'_menu_footer_'+str(actor['receipt']),'ALLOWED OPERATION IDS:\n' in prompt and 'Return only the operation ID.' in prompt)
            check(mode+'_no_query_identity_'+str(actor['receipt']),not any(k in prompt for k in reg.query))
        case_counts.append({'case':mode,'fake_requests':backend.calls,'fake_task_scores':catalog.calls,'valid_candidates':valid})
    failed=Backend(fail=3,out=out/'failure')
    try:execute(data,frozen,Registry(),failed,codec,Catalog(Registry()),out/'failure',START+120)
    except RuntimeError:pass
    else:raise AssertionError('Failure ignored')
    check('failure_no_retry',failed.calls==3 and read(out/'failure/terminal_failure.json')['completed_requests']==2)
    expired=Backend(out=out/'expired')
    try:execute(data,frozen,Registry(),expired,codec,Catalog(Registry()),out/'expired',START-1)
    except RuntimeError:check('deadline_before_backend',expired.calls==0)
    else:raise AssertionError('Deadline ignored')
    from utility_runtime import Counted
    class Base:
        config=types.SimpleNamespace(vocab_size=10);training=False;calls=0
        def parameters(self):return iter(())
        def __call__(self,**kw):self.calls+=1;return 'CPU_STUB'
    base=Base();counter=Counted(base,lambda v:None,START+120)
    check('root_one_fake',counter(input_ids=types.SimpleNamespace(shape=(1,1)))=='CPU_STUB')
    for key,value in [('attempts',55808),('fed',465408)]:
        counter.attempts=counter.fed=0;setattr(counter,key,value);before=base.calls
        try:counter(input_ids=types.SimpleNamespace(shape=(1,1)))
        except RuntimeError:check('root_cap_'+key,base.calls==before)
        else:raise AssertionError('Root cap ignored')
    import utility_worker as worker,utility_runtime
    old_runtime=sys.modules['utility_runtime'];old_auth=worker.authority;old_catalog=worker.Catalog;worker_cases=[]
    try:
        worker.Catalog=Catalog
        for label,mode in [('worker_maximum','all_valid'),('worker_no_H2','all_invalid')]:
            dest=out/label;stats={'fake_loader_callbacks':0,'fake_codec_callbacks':0};stub=types.ModuleType('utility_runtime')
            worker.authority=lambda *args:({'out':str(dest)},spec);stub.offline=lambda:None;stub.fresh_host=lambda d,f,t:dump(d/f,{'kind':'CPU_STUB_NO_HOST_QUERY'});stub.verify_native=lambda *args:None
            fake_torch=types.SimpleNamespace(cuda=types.SimpleNamespace(**{k:(lambda device:0) for k in ('memory_allocated','memory_reserved','max_memory_allocated','max_memory_reserved')}))
            def loader(*args):stats['fake_loader_callbacks']+=1;return object()
            def load_codec(*args):stats['fake_codec_callbacks']+=1;return fake_torch,codec
            stub.load_real_model=loader;stub.load_codec=load_codec;counted=types.SimpleNamespace(attempts=0,fed=0)
            class WB(Backend):
                forward_calls=0
                def generate(self,data):self.forward_calls+=1;counted.attempts+=1;counted.fed+=len(json.loads(data)['input_ids']);return super().generate(data)
            wb=WB(mode,out=dest/'flow');stub.backend_for=lambda *args:(wb,counted);sys.modules['utility_runtime']=stub
            check(label+'_actual_worker',worker.run('fixture','fixture',START+120)==0)
            check(label+'_one_fake_load',stats['fake_loader_callbacks']==stats['fake_codec_callbacks']==1)
            dump(dest/'FIXTURE_NOTICE.json',{'CPU_STUB_NOT_QWEN':True,'nominal_worker_model_fields_are_fake_callbacks':True,**stats});worker_cases.append({'case':label,**stats})
    finally:sys.modules['utility_runtime']=old_runtime;worker.authority=old_auth;worker.Catalog=old_catalog
    from utility_common import authority
    try:authority(B/'NO_SCOPE.json',B/'AUTHORIZATION_PENDING.json')
    except PermissionError:CHECKS.append('default_REAL_denied')
    else:raise AssertionError('Default authority accepted')
    check('no_model_imports',not any(k in sys.modules for k in ('torch','transformers','peft','bitsandbytes','safetensors','accelerate')))
    check('source_pins_unchanged',digest(verify())==digest(impl))
    result={'status':'PASS_CPU_INTEGRATION','controls':len(CHECKS),'control_names':CHECKS,'implementation_sha256':digest(impl),
      'elapsed_seconds':time.monotonic()-START,'peak_RSS_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'model_loads':0,'GPU_calls':0,'updates':0,'paid_API_calls':0,
      'engine_stub_cases':case_counts,'worker_stub_cases':worker_cases,'CPU_results_not_Qwen_performance':True,'tokenizer_loads':1}
    dump(B/'CPU_RESULTS.json',result);print({k:v for k,v in result.items() if k!='control_names'},flush=True)
if __name__=='__main__':
    try:main()
    except BaseException as exc:dump(B/'CPU_FAILURE.json',{'status':'STOP_CPU_PREPARATION','error':repr(exc),'traceback':traceback.format_exc(),'controls_passed':CHECKS});raise
