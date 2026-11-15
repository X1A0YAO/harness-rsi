"""True tiny Torch CPU graphs through the same engine/worker; no Qwen or CUDA."""
import builtins,hashlib,json,os,resource,sys,time,traceback,types,gc,ctypes
from vjp_common import B,ROOT,read,sha,dump,digest,setup,verify,CAPS,GATES
START=time.monotonic();CHECKS=[];old_import=builtins.__import__
def guarded(name,*args,**kw):
    if name.split('.')[0] in ('transformers','peft','bitsandbytes','accelerate','safetensors'):raise RuntimeError('No model libraries in CPU integration')
    return old_import(name,*args,**kw)
builtins.__import__=guarded
def audit(event,args):
    if event=='open' and isinstance(args[0],(str,bytes)) and os.fsdecode(args[0]).endswith(('.safetensors','.bin')):raise RuntimeError('No model weight reads')
    if event=='socket.connect':raise RuntimeError('No network')
sys.addaudithook(audit)
def check(name,value):
    if not value:raise AssertionError(name)
    if time.monotonic()-START>118 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss>512*1024:raise RuntimeError('CPU120s/512MiB cap')
    CHECKS.append(name)
def main():
    impl=verify();setup();check('CUDA_hidden',os.environ.get('CUDA_VISIBLE_DEVICES')=='')
    import numpy as np,torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    check('CUDA_not_initialized',not torch.cuda.is_initialized())
    def deny(*a,**kw):raise RuntimeError('GPU/model checkpoint/optimizer creation forbidden in CPU fixtures')
    torch.cuda._lazy_init=deny;torch.load=deny;torch.serialization.load=deny;torch.optim.Optimizer.__init__=deny
    from metrics import compare
    layout=[{'name':'large','shape':[1],'numel':1},{'name':'small','shape':[1],'numel':1}]
    check('small_block_gate_independent',not compare(np.array([1.,3e-7]),np.array([1.,0.]),layout)['gate_pass'])
    check('zero_reference_not_pass',not compare(np.zeros(2),np.zeros(2),layout)['gate_pass'])
    check('global_threshold_accept',compare(np.array([1.0005,0.]),np.array([1.,0.]),layout)['gate_pass'])
    check('CPU_fp64_stricter',not compare(np.array([1.0005,0.]),np.array([1.,0.]),layout,cpu_fp64=True)['gate_pass'])
    class Tiny:
        kind='CPU_TINY_GRAPH';cpu_fixture=True
        def __init__(self,out,repeat_fault=False,D_fault=False,nan_fault=False,forward_fail=None):
            self.out=out;self.repeat_fault=repeat_fault;self.D_fault=D_fault;self.nan_fault=nan_fault;self.forward_fail=forward_fail
            rng=np.random.default_rng(42);self.x=torch.tensor(rng.normal(size=(8,5)),dtype=torch.float64)
            self.parameters=[torch.tensor(rng.normal(size=(5,3))*.2,dtype=torch.float64,requires_grad=True),torch.tensor(rng.normal(size=(3,2))*.2,dtype=torch.float64,requires_grad=True)]
            self.layout=[{'name':name,'shape':list(p.shape),'numel':p.numel()} for name,p in zip(('W','V'),self.parameters)]
            z=np.tanh(self.x.numpy()@self.parameters[0].detach().numpy())@self.parameters[1].detach().numpy();e=np.exp(z-z.max(-1,keepdims=True));self.expected_probabilities=e/e.sum(-1,keepdims=True)
            self.input_lengths=[r['length'] for r in read(B/'PREPARED_INPUTS.json')];self.before=torch.get_rng_state().clone();self.root={'attempts':0,'completed':0,'input_tokens':0}
        def parameter_hash(self):return hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in self.parameters)).hexdigest()
        def restore(self):torch.set_rng_state(self.before)
        def rng_hash(self):return {'CPU':hashlib.sha256(bytes(torch.get_rng_state().tolist())).hexdigest(),'CUDA':None}
        def event(self,v):
            with (self.out/'events.jsonl').open('a') as f:f.write(json.dumps({'kind':'CPU_TINY_GRAPH_NOT_QWEN',**v},allow_nan=False)+'\n')
        def guard(self):
            peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;elapsed=time.monotonic()-START
            if elapsed>=118 or peak>512*1024:
                dump(self.out/'CPU_RESOURCE_STOP.json',{'elapsed_seconds':elapsed,'peak_RSS_KiB':peak,'limit_KiB':512*1024});raise RuntimeError('Tiny CPU context budget')
            # Allocation housekeeping only: no VJP/API/dtype/gate change.
            gc.collect();ctypes.CDLL(None).malloc_trim(0)
        def forward(self,i,path):
            self.root['attempts']+=1
            if self.root['attempts']==self.forward_fail:raise RuntimeError('Injected CPU forward failure')
            z=torch.tanh(self.x[i]@self.parameters[0])@self.parameters[1];self.root['completed']+=1;self.root['input_tokens']+=self.input_lengths[i];return z
        def synchronize(self,path):
            if (self.repeat_fault and path=='A2') or (self.D_fault and path=='D'):
                for p in self.parameters:p.grad.mul_(1.1)
            if self.nan_fault and path=='D':self.parameters[0].grad.fill_(float('nan'))
        def root_counts(self):return dict(self.root)
        def runtime_counts(self):return {'Qwen_loads':0,'GPU_operations':0,'checkpoint_installs':0,'optimizer_constructions':0,'updates':0,'tiny_root_forwards':self.root['completed']}
        def resource_snapshot(self):return {'peak_RSS_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'GPU_operations':0,'kind':'CPU_TINY_GRAPH'}
    from vjp_engine import execute
    out=B/'cpu_execution';out.mkdir(exist_ok=False);cases=[]
    for label,kwargs,forwards,backs,outcome in [
      ('full_pass',{},32,18,'MEASURED_ALL_PATHS'),('repeatability_stop',{'repeat_fault':True},16,2,'STOP_REPEATABILITY_GATE'),
      ('D_mismatch_measured',{'D_fault':True},32,18,'MEASURED_ALL_PATHS')]:
        folder=out/label;folder.mkdir();ctx=Tiny(folder,**kwargs);before=ctx.parameter_hash();result=execute(ctx,folder/'paths',START+120)
        check(label+'_counts',result['counts']['pair_forwards']==forwards and result['counts']['parameter_backwards']==backs and result['counts']['logit_derivatives']==1)
        check(label+'_outcome',result['outcome']==outcome and ctx.parameter_hash()==before)
        check(label+'_root_tokens',ctx.root['input_tokens']==sum(ctx.input_lengths)*(forwards//8))
        if label=='full_pass':check('full64_VJP_agrees',result['all_requested_numeric_gates_pass'] and max(v['relative_l2'] for v in result['comparisons'].values())<=1e-8)
        elif label=='repeatability_stop':check('no_D_or_B_after_repeat_failure',not (folder/'paths/D_ROW_00.npy').exists() and len(result['comparisons'])==1)
        else:check('D_failure_not_mislabeled_pass',not result['all_requested_numeric_gates_pass'] and not result['comparisons']['D_vs_A1']['gate_pass'] and (folder/'paths/B_ROW_07.npy').exists())
        cases.append({'name':label,'counts':result['counts'],'gate':result['all_requested_numeric_gates_pass'],'comparisons':{k:{n:v[n] for n in ('relative_l2','cosine','gate_pass')} for k,v in result['comparisons'].items()}})
    for label,kwargs,deadline,expected_forwards in [('forward_failure',{'forward_fail':3},START+120,3),('nonfinite_failure',{'nan_fault':True},START+120,17),('expired',{},START-1,0)]:
        folder=out/label;folder.mkdir();ctx=Tiny(folder,**kwargs)
        try:execute(ctx,folder/'paths',deadline)
        except RuntimeError:check(label+'_no_retry',ctx.root['attempts']==expected_forwards and (folder/'paths/engine_failure.json').exists())
        else:raise AssertionError('Fault ignored '+label)
    # Actual worker entry with only authority and deferred context factory substituted.
    import vjp_worker as worker
    old_auth=worker.authority;destination=out/'worker_entry'
    try:
        worker.authority=lambda *args:{'mode':'CPU_FIXTURE','out':str(destination)}
        check('actual_worker_entry',worker.run('fixture','fixture',START+120,context_factory=lambda d,t:Tiny(d))==0)
        w=read(destination/'worker_summary.json');check('worker_summary_not_fake_Qwen_load',w['kind']=='CPU_TINY_GRAPH' and w['runtime_counts']['Qwen_loads']==0 and w['engine_counts']['pair_forwards']==32)
    finally:worker.authority=old_auth
    from vjp_common import authority
    try:authority(B/'NO_SCOPE.json',B/'AUTHORIZATION_PENDING.json')
    except PermissionError:CHECKS.append('REAL_default_denied')
    else:raise AssertionError('Unapproved REAL allowed')
    check('no_REAL_directory_or_activation',not (B/'real_execution').exists() and not (B/'REAL_RESERVATION.json').exists())
    check('no_CUDA_model_modules',not torch.cuda.is_initialized() and not any(n in sys.modules for n in ('transformers','peft','bitsandbytes','safetensors','accelerate')))
    check('all_sources_unchanged',digest(verify())==digest(impl))
    result={'status':'PASS_ACTUAL_CPU_ENGINE_AND_WORKER','implementation_sha256':digest(impl),'controls':len(CHECKS),'control_names':CHECKS,'cases':cases,
      'elapsed_seconds':time.monotonic()-START,'peak_RSS_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'Python':sys.version,'torch':torch.__version__,'numpy':np.__version__,
      'Qwen_loads':0,'GPU_operations':0,'model_checkpoint_installs':0,'optimizer_constructions':0,'updates':0,'paid_API_calls':0,
      'CPU_tiny_forwards_backwards_are_not_Qwen_operations':True,'does_not_resolve_NF4_mismatch':True,
      'CPU_allocator_environment':{k:os.environ.get(k) for k in ('PYTHONMALLOC','MALLOC_ARENA_MAX')},'CPU_only_gc_and_malloc_trim':True}
    dump(B/'CPU_RESULTS.json',result)
    pending={'mode':'REAL','run_id':B.name,'caps':CAPS,'gates':GATES,'implementation_sha256':digest(impl),'CPU_results_sha256':sha(B/'CPU_RESULTS.json'),
      'out':str(B/'real_execution'),'supervision_out':str(B/'real_supervision')}
    dump(B/'PENDING_SCOPE.json',pending)
    print({k:v for k,v in result.items() if k not in ('control_names','cases')},flush=True)
if __name__=='__main__':
    try:main()
    except BaseException as exc:dump(B/'CPU_FAILURE.json',{'status':'STOP_CPU_PREPARATION','error':repr(exc),'traceback':traceback.format_exc(),'checks_passed':CHECKS,'elapsed_seconds':time.monotonic()-START,'peak_RSS_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss});raise
