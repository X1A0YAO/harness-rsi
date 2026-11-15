"""Rust codec, real flow/worker CPU stubs; no model imports or weight reads."""
import builtins,json,os,resource,sys,time,traceback,types
from night_common import B,ROOT,CAPS,MODEL_SCOPE,CONFIGS,read,sha,dump,digest,setup,verify,Registry
START=time.monotonic();CHECKS=[];old_import=builtins.__import__
def guarded(name,*a,**kw):
 if name.split('.')[0] in ('torch','transformers','peft','bitsandbytes','safetensors','accelerate'):raise RuntimeError('Model stack forbidden in CPU probe')
 return old_import(name,*a,**kw)
builtins.__import__=guarded
def audit(event,args):
 if event=='open' and isinstance(args[0],(str,bytes)) and os.fsdecode(args[0]).endswith(('.pt','.bin','.safetensors','.pth')):raise RuntimeError('No weight reads in CPU checks')
 if event in ('socket.connect','socket.getaddrinfo'):raise RuntimeError('No CPU network')
sys.addaudithook(audit)
def check(name,value):
 if not value:raise AssertionError(name)
 if time.monotonic()-START>118 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss>256*1024:raise RuntimeError('CPU120s/256MiB cap')
 CHECKS.append(name)
def main():
 impl=verify();setup();data=read(B/'DATA.json');schedule=read(B/'SCHEDULE.json');spec=read(MODEL_SCOPE)['model'];registry=Registry()
 check('CUDA_hidden',os.environ.get('CUDA_VISIBLE_DEVICES')=='')
 check('new_vs_all_historical_and_reserved',not set(registry.support)&set(read(B/'DATA_SOURCE.json')['historical_ids']))
 check('8x4_unique_cells',len(schedule)==32 and len({(x['task_id'],x['configuration']['id']) for x in schedule})==32)
 from tokenizers import Tokenizer
 asset=spec['native_path']+'/tokenizer.json';check('tokenizer_hash',sha(asset)=='aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4')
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
 frozen=templates(codec,data);check('templates_fixed',frozen==read(B/'PREPARED_TEMPLATES.json'))
 for i,s in enumerate(schedule):check('schedule_rotation_'+str(i),s['pipeline']==i and s['configuration']==CONFIGS[(i%4+i//4)%4])
 for row in data['support']:
  for c in CONFIGS:
   check('input_cap_'+row['id']+'_'+c['id'],len(executor_ids(frozen,row['id'],c['operations'],'draft'))<=2048 and len(executor_ids(frozen,row['id'],c['operations'],'review',[17]*512))<=2048)
 for c in CONFIGS:
  for slot,key in c['operations'].items():check('registered_'+c['id']+'_'+slot,operation_id(key,slot=slot)['accepted'])
 class Catalog:
  def __init__(self,reg):self.registry=reg;self.calls=0
  def score(self,key,text,phase):self.registry.split(key,phase);self.calls+=1;return _metric.score(text,_metric.parse_number('42'))
 class Counter:
  attempts=0;fed=0
 class Backend:
  def __init__(self,fail=None):self.calls=0;self.forward_calls=0;self.fail=fail;self.counter=Counter()
  def generate(self,raw):
   q=json.loads(raw);self.calls+=1;m=q['metadata']
   if self.calls==self.fail:raise RuntimeError('Injected CPU technical failure')
   if q['role']!='executor':raise AssertionError('Actor called')
   text='CPU fixture draft. #### 42' if m['stage']=='draft' else ('42' if m['d']==m['r'] else '41')
   ids=list(codec.encode(text))+[codec.eos_id];self.forward_calls+=len(ids);self.counter.attempts=self.forward_calls;self.counter.fed+=len(q['input_ids'])+len(ids)-1
   return {'generated_ids':ids,'input_tokens':len(q['input_ids']),'finish_reason':'eos','logprobs':[]}
 from night_engine import execute
 out=B/'cpu_execution';out.mkdir(exist_ok=False);backend=Backend();catalog=Catalog(registry)
 result=execute(schedule,frozen,registry,backend,codec,catalog,out/'flow',START+120)
 check('exact64_requests_32_scores',backend.calls==64 and catalog.calls==32 and len(result['pipelines'])==32)
 check('reserved18432_output',result['ledger']['reserved_output_tokens']==18432)
 check('no_actor_cache_backwards_updates',result['Proposer_requests']==result['cache_hits']==result['backwards']==result['updates']==0)
 for p in result['pipelines']:
  c=p['configuration'];q=result['requests'][p['review']['receipt']]
  check('draft_ids_spliced_'+str(p['pipeline']),q['input_ids']==executor_ids(frozen,p['task_id'],c['operations'],'review',p['draft']['result']['kept_ids']))
 bad=Backend(3)
 try:execute(schedule,frozen,registry,bad,codec,Catalog(registry),out/'failure',START+120)
 except RuntimeError:pass
 else:raise AssertionError('Failure ignored')
 check('failure_stops_after3_no_retry',bad.calls==3 and read(out/'failure/terminal_failure.json')['completed_requests']==2)
 expired=Backend()
 try:execute(schedule,frozen,registry,expired,codec,Catalog(registry),out/'expired',START-1)
 except RuntimeError:pass
 else:raise AssertionError('Expired deadline ignored')
 check('expired_runs0_requests',expired.calls==0)
 # Actual REAL worker function, with explicitly CPU-only loader/backend replacements.
 import night_worker,night_runtime
 callbacks=[]
 night_runtime.offline=lambda:None
 night_runtime.fresh_host=lambda path,name,deadline:dump(path/name,{'CPU_fixture':True,'headroom_gib':20})
 night_runtime.verify_native=lambda *a:None
 cuda=types.SimpleNamespace(memory_allocated=lambda n:0,memory_reserved=lambda n:0,max_memory_allocated=lambda n:0,max_memory_reserved=lambda n:0)
 night_runtime.load_codec=lambda spec:(types.SimpleNamespace(cuda=cuda),codec)
 def loader(*args):callbacks.append('CPU_mock_only');return types.SimpleNamespace(kind='CPU_FIXTURE')
 night_runtime.load_real_model=loader
 def make_backend(*args):value=Backend();return value,value.counter
 night_runtime.backend_for=make_backend;night_worker.Catalog=Catalog
 scope={'mode':'CPU_FIXTURE','out':str(out/'worker'),'caps':CAPS};dump(out/'scope.json',scope)
 rc=night_worker.run(out/'scope.json',B/'AUTHORIZATION_PENDING.json',START+120,_cpu_fixture=True)
 measured=read(out/'worker/worker_summary.json')
 check('actual_worker_CPU_stub_entry',rc==0 and measured['Executor_requests']==64 and measured['model_loads']==0 and measured['mode']=='CPU_FIXTURE' and len(callbacks)==1)
 before=len(callbacks)
 try:night_worker.run(B/'NO_SCOPE_NEEDED.json',B/'AUTHORIZATION_PENDING.json',START+120)
 except PermissionError:pass
 else:raise AssertionError('Unapproved REAL entry allowed')
 check('REAL_denied_before_model_loader',len(callbacks)==before and not (B/'real_execution').exists())
 check('no_model_stack_imported',not any(x in sys.modules for x in ('torch','transformers','peft','bitsandbytes')))
 verify();value={'status':'PASS_NIGHT_ENGINE_WORKER_CPU','checks':CHECKS,'check_count':len(CHECKS),'implementation_sha256':digest(impl),
  'CPU_mock_loader_callbacks':len(callbacks),'actual_model_loads':0,'actual_GPU_operations':0,'actual_backwards':0,'updates':0,
  'elapsed_seconds':time.monotonic()-START,'peak_RSS_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
 dump(B/'CPU_RESULTS.json',value);print(json.dumps(value))
if __name__=='__main__':
 try:main()
 except BaseException as exc:
  dump(B/'CPU_FAILURE.json',{'status':'STOP_CPU_NO_MODEL_RETRY','error':repr(exc),'traceback':traceback.format_exc(),'checks':CHECKS});raise
