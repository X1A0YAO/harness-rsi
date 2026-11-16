"""Actual installed PeftModelForCausalLM/LoRA integration on tiny CPU linear fixture.
No Qwen/model-cache/adapter tensor loads, CUDA, backward, optimizer or network.
"""
import ast,contextlib,hashlib,inspect,json,os,resource,socket,sys,time,traceback
from pathlib import Path
B=Path(__file__).resolve().parent;START=time.monotonic();CHECKS=[]
def save(p,v):
    with p.open('x') as f:json.dump(v,f,indent=2,allow_nan=False)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check(n,v):
    if not v:raise AssertionError(n)
    CHECKS.append(n)
    if time.monotonic()-START>300:raise RuntimeError('CPU300second cap')
def deny(n,fn):
    try:fn()
    except (RuntimeError,PermissionError):check(n,True);return
    raise AssertionError(n)
def main():
    check('CUDA_hidden',os.environ.get('CUDA_VISIBLE_DEVICES')=='')
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    socket.socket.connect=lambda *a,**k:(_ for _ in ()).throw(RuntimeError('Network forbidden'))
    import torch,peft,transformers
    torch.set_num_threads(1);torch.manual_seed(42)
    torch.cuda._lazy_init=lambda *a,**k:(_ for _ in ()).throw(RuntimeError('CUDA forbidden'))
    torch.load=lambda *a,**k:(_ for _ in ()).throw(RuntimeError('Saved weights forbidden'))
    torch.optim.Optimizer.__init__=lambda *a,**k:(_ for _ in ()).throw(RuntimeError('Optimizer forbidden'))
    torch.Tensor.backward=lambda *a,**k:(_ for _ in ()).throw(RuntimeError('Backward forbidden'))
    torch.autograd.backward=lambda *a,**k:(_ for _ in ()).throw(RuntimeError('Backward forbidden'))
    torch.autograd.grad=lambda *a,**k:(_ for _ in ()).throw(RuntimeError('Backward forbidden'))
    from peft import LoraConfig,get_peft_model,PeftModelForCausalLM
    from peft.tuners.tuners_utils import BaseTunerLayer
    from transformers import PretrainedConfig
    from frozen_role import FrozenEvaluationRoles
    from deterministic_role import StrictProposerRoles
    class TinyLinear(torch.nn.Module):
        def __init__(self):
            super().__init__();self.q_proj=torch.nn.Linear(4,4,bias=False);self.v_proj=torch.nn.Linear(4,4,bias=False)
            self.config=PretrainedConfig();self.config.model_type='cpu_fixture';self.name_or_path='CPU_RANDOM_LINEAR_NOT_LANGUAGE_MODEL'
        def prepare_inputs_for_generation(self,input_ids,**kwargs):return {'input_ids':input_ids}
        def forward(self,input_ids=None,**kwargs):return self.v_proj(torch.tanh(self.q_proj(input_ids)))
    model=get_peft_model(TinyLinear(),LoraConfig(r=2,lora_alpha=4,lora_dropout=0.,target_modules=['q_proj','v_proj'],bias='none',task_type='CAUSAL_LM'))
    check('actual_causal_LM_PEFT_wrapper',isinstance(model,PeftModelForCausalLM))
    layers=[m for m in model.modules() if isinstance(m,BaseTunerLayer)]
    check('actual_PEFT_LoRA_layers',len(layers)==2)
    with torch.no_grad():
        for n,p in model.named_parameters():
            if 'lora_B' in n:p.fill_(.02)
    model.requires_grad_(False);torch.use_deterministic_algorithms(True,warn_only=True)
    x=torch.tensor([[.1,.2,.3,.4]])
    # Actual old production role is the negative control; no copied PEFT method or fake dict.
    old=StrictProposerRoles(torch,model,layers)
    with torch.no_grad(),old.use('Executor'):model(input_ids=x)
    check('old_role_reproduces_active_adapter_trainability',any(p.requires_grad for p in model.parameters()))
    model.requires_grad_(False)
    roles=FrozenEvaluationRoles(torch,model,layers);traces=[]
    def model_hook(module,args,kwargs):
        roles.check();check('hook_no_grad_frozen_'+str(len(traces)),not torch.is_grad_enabled() and all(not p.requires_grad and p.grad is None for p in model.parameters()))
        traces.append({'role':roles.current,'adapters_disabled':[m.disable_adapters for m in layers],'training':model.training})
    hook=model.register_forward_pre_hook(model_hook,with_kwargs=True)
    params={n:p.detach().clone() for n,p in model.named_parameters()}
    def equal():return all(torch.equal(p,params[n]) for n,p in model.named_parameters())
    def outside():
        check('outside_owner_cleared_'+str(len(traces)),roles.current is None)
        check('outside_flags_frozen_'+str(len(traces)),all(not p.requires_grad and p.grad is None for p in model.parameters()))
        check('outside_determinism_restored_'+str(len(traces)),torch.are_deterministic_algorithms_enabled() and torch.is_deterministic_algorithms_warn_only_enabled())
    # Reproduce the failed scheduling boundary:32 Executor stages -> restore -> Proposer scores.
    for i in range(32):
        with roles.use('Executor'):
            out=model(input_ids=x);check('Executor_no_graph_'+str(i),not out.requires_grad and out.grad_fn is None)
        outside()
    with torch.no_grad():
        for n,p in model.named_parameters():p.copy_(params[n])
    roles.assert_frozen();check('restore_after32_Executor_roles_passes',True)
    for i in range(192):
        with roles.use('Proposer'):
            out=model(input_ids=x);check('Proposer_no_graph_'+str(i),not out.requires_grad and out.grad_fn is None)
        outside()
    check('weights_unchanged_after_full_score_schedule',equal())
    for role in ('Executor','Proposer'):
        before=model.training
        try:
            with roles.use(role):model(input_ids=x);raise ValueError('Injected role-body failure')
        except ValueError:pass
        outside();check(role+'_exception_restores_mode',model.training==before)
    with roles.use('Proposer'):
        deny('nested_role_denied',lambda:roles.use('Executor').__enter__())
        roles.check();model(input_ids=x)
    outside()
    deny('unknown_role_denied',lambda:roles.use('Other').__enter__())
    deny('unowned_forward_denied',lambda:model(input_ids=x))
    p=next(p for n,p in model.named_parameters() if 'lora_A' in n)
    p.requires_grad_(True)
    deny('stale_trainability_refused_at_entry',lambda:roles.use('Proposer').__enter__())
    p.requires_grad_(False)
    with roles.use('Proposer'):
        p.requires_grad_(True);deny('forward_rejects_unexpected_trainability',lambda:model(input_ids=x));p.requires_grad_(False)
    outside()
    # CPU-only adapter swaps plus Executor parity: active LoRA changes actor output, disabled does not.
    with roles.use('Executor'):base_a=model(input_ids=x).clone()
    with roles.use('Proposer'):actor_a=model(input_ids=x).clone()
    with torch.no_grad():
        for n,p in model.named_parameters():
            if 'lora_B' in n:p.fill_(.07)
    with roles.use('Executor'):base_b=model(input_ids=x).clone()
    with roles.use('Proposer'):actor_b=model(input_ids=x).clone()
    check('Executor_ignores_fixture_adapter_swap',torch.equal(base_a,base_b))
    check('Proposer_uses_fixture_adapter_swap',not torch.equal(actor_a,actor_b))
    with torch.no_grad():
        for n,p in model.named_parameters():p.copy_(params[n])
    outside();check('fixture_weights_restored_exactly',equal());hook.remove()
    for p in B.glob('*.py'):ast.parse(p.read_text(),filename=str(p))
    check('all_Python_syntax',True);check('CUDA_never_initialized',not torch.cuda.is_initialized())
    dependency_paths=[Path(inspect.getfile(PeftModelForCausalLM)),Path(inspect.getfile(BaseTunerLayer))]
    result={'status':'PASS_ACTUAL_PEFT_FROZEN_ROLE_CPU','checks':CHECKS,'check_count':len(CHECKS),'actual_dependency_versions':{'torch':torch.__version__,'peft':peft.__version__,'transformers':transformers.__version__},'dependency_source_sha256':{str(p):sha(p) for p in dependency_paths},'frozen_role_source_sha256':sha(B/'frozen_role.py'),'actual_PEFT_root_forwards':len(traces),'role_forward_trace':traces,'negative_control_old_role_failed_as_expected':True,'Qwen_or_saved_adapter_loads':0,'GPU_operations':0,'backwards':0,'optimizer_constructions':0,'optimizer_steps':0,'paid_API_calls':0,'fixture':'Random two-linear-layer CPU module, wrapped by actual PeftModelForCausalLM; fixture assignments are not Qwen training','elapsed_seconds':time.monotonic()-START,'peak_RSS_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    save(B/'CPU_RESULTS.json',result);print('PASS actual installed PEFT integration',len(CHECKS),'checks',len(traces),'fixture forwards')
if __name__=='__main__':
    try:main()
    except BaseException as e:
        save(B/'CPU_FAILURE.json',{'error':repr(e),'traceback':traceback.format_exc(),'checks':CHECKS,'GPU_operations':0});raise
