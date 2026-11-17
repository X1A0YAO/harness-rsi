"""Actual Torch/PEFT CPU checks and entire synthetic coordinator flow;0model/API calls."""
import ast,contextlib,itertools,json,math,os,random,sys
os.environ['CUDA_VISIBLE_DEVICES']=''
from fm_common import B,ROOT,ASSETS,read,save,digest,setup
from policy_core import ACTIONS,advantages,coefficients,distribution,operations
def main():
    setup();import torch
    if torch.cuda.is_initialized():raise RuntimeError('CPU CUDA exposure')
    def deny(*a,**kw):raise RuntimeError('CUDA initialization forbidden in CPU checks')
    torch.cuda._lazy_init=deny;torch.set_num_threads(1)
    checks=[]
    def check(name,value):
        if not value:raise AssertionError(name)
        checks.append(name)
    z=torch.tensor([[.2,-.3,.1],[-.1,.4,-.2]],dtype=torch.float64,requires_grad=True)
    es=torch.stack([z[0,a]+z[1,b] for a,b in ACTIONS]);lp=es.log_softmax(0);p=lp.exp();reward=[0.,1.,0.,1.,0.]
    exact=torch.autograd.grad(sum(p[i]*reward[i] for i in range(5)),z,retain_graph=True)[0]
    estimate=torch.zeros_like(z)
    for indices in itertools.product(range(5),repeat=4):
        rs=[reward[i] for i in indices];adv=advantages(rs);prob=math.prod(float(p[i].detach()) for i in indices)
        loss=-sum(a*lp[i] for a,i in zip(adv,indices))/4
        g=torch.autograd.grad(loss,z,retain_graph=True)[0];estimate-=prob*g
        terms=coefficients([ACTIONS[i] for i in indices],rs)
        linear=sum(z[k]*v for k,v in terms.items()) if terms else z.sum()*0
        check_scalar=abs(float((loss-linear).detach()))<1e-12
        if not check_scalar:raise AssertionError('normalizer cancellation')
    err=float((exact-estimate).abs().max());check('625groups_unbiased_gradient_against_exactJ',err<1e-12)
    check('zero_rewards_zero_coefficients',not coefficients([ACTIONS[i] for i in (0,1,2,3)],[1,1,1,1]))
    check('single_component_local_actions_only',all(a==0 or b==0 for a,b in ACTIONS))
    from transformers import Qwen3Config,Qwen3ForCausalLM
    from peft import get_peft_model,LoraConfig
    from peft.tuners.tuners_utils import BaseTunerLayer
    from deterministic_role import StrictProposerRoles
    from torch_scores import sequence_energy
    cfg=Qwen3Config(vocab_size=32,hidden_size=16,intermediate_size=32,num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=2,head_dim=8,attention_dropout=0.0,eos_token_id=2,pad_token_id=0)
    base=Qwen3ForCausalLM(cfg);base.requires_grad_(False)
    model=get_peft_model(base,LoraConfig(r=2,lora_alpha=4,lora_dropout=0.,target_modules=['q_proj','v_proj'],bias='none',task_type='CAUSAL_LM'))
    model.requires_grad_(False);roles=StrictProposerRoles(torch,model,[m for m in model.modules() if isinstance(m,BaseTunerLayer)])
    with roles.use('Executor'),torch.no_grad():
        check('actual_PEFT_all_adapters_disabled',all(m.disable_adapters for m in roles.layers));model(input_ids=torch.tensor([[1,3,4]]))
    check('actual_PEFT_restore_requires_grad_observed',any(p.requires_grad for n,p in model.named_parameters() if 'lora_' in n))
    model.requires_grad_(False)
    check('runtime_style_freeze_after_role_exit',all(not p.requires_grad for p in model.parameters()))
    for n,p0 in model.named_parameters():
        if 'lora_' in n:p0.requires_grad_(True)
    with roles.use('Proposer'):
        energy=sequence_energy(model,[1,7,8],[4,2],eos_id=2,device='cpu')
        full=model(input_ids=torch.tensor([[1,7,8,4]]),use_cache=False).logits[0].float().log_softmax(-1)
        manual=full[2,4]+full[3,2];check('actual_model_full_sequence_includesEOS_excludes_prompt',abs(float((energy-manual).detach()))<1e-5)
        energy.backward()
    check('actual_CPU_LoRA_gradient_nonzero',sum(float(p.grad.abs().sum()) for n,p in model.named_parameters() if 'lora_' in n and p.grad is not None)>0)
    from runner import Runner,RPC
    data=read(ASSETS/'DATA.json');gold={k:v for split in data for k,v in read(ASSETS/(split.upper()+'_GOLD.json')).items()};tasks={t['id']:t for values in data.values() for t in values};query={t['id'] for t in data['evaluation_query']};train={t['id'] for t in data['train_development']}
    class Fake:
        def __init__(self,kind,zero=False):self.kind=kind;self.zero=zero;self.updates=0;self.current='P0';self.calls=[]
        def call(self,cmd,args=None,**kw):
            args=args or {};self.calls.append((cmd,args))
            if cmd in ('phase','finish'):return {'phase':args.get('phase')}
            if cmd=='gate':return {'passed':True,'CPU_fixture_only':True}
            if cmd=='seal':return {'updates':self.updates,'parameter_sha256':'1'*64}
            if cmd=='restore':self.current='P0' if args['name']=='initial' else 'P1';return {}
            if cmd=='policy':
                e=[[0.,0.,0.],[0.,0.,0.]] if self.current=='P0' else [[0.,.001,0.],[0.,0.,0.]]
                prompts=[[1,2],[1,3]];return {**distribution(e),'prompts':prompts,'context_sha256':digest(prompts),'parameter_sha256':('0' if self.current=='P0' else '1')*64}
            if cmd=='update':
                check('synthetic_update_has_trainID_no_query',args['task_id'] in train and args['task_id'] not in query)
                self.updates+=1;return {'CPU_fixture_only':True,'parameter_hash_after':'1'*64}
            if cmd=='execute':
                key=args['key'];op=args['operations'];good=not self.zero and key not in query and (op['draft_instruction']=='DRAFT_QUANTITIES' or op['review_instruction']=='REVIEW_RECOMPUTE');text=gold[key] if good else '12345678901234567890';return {'text':text,'kept_ids':[1],'CPU_fixture_only':True}
            if cmd=='generate':
                key=next(k for k,t in tasks.items() if t['question'] in args['message']);good=not self.zero and key not in query and ('List the given quantities' in args['message'] or 'Recompute the requested quantity' in args['message']);text=gold[key] if good else '12345678901234567890'
                return {'status':'completed','answer':text,'result':{'response':{'metadata':{'usage':{'total_tokens':10}}}},'network_retryable':False,'CPU_fixture_only':True}
            raise ValueError(cmd)
    for name,zero in (('full',False),('zero',True)):
        out=B/('cpu_engine_'+name);out.mkdir();q=Fake('qwen',zero);g=Fake('glm',zero);r=Runner(out,{'qwen':q,'glm':g},fixture=name)
        with (out/'stdout.log').open('x') as f,contextlib.redirect_stdout(f):status=r.execute()
        if not zero:
            check('full_CPU_pipeline_budget_exact736',r.pipeline_counts=={'support':32,'round1':256,'train':64,'round2':384});check('full_CPU_Qwen_and_GLM736_each',r.stage_counts=={'qwen':736,'glm':736});check('full_CPU_updates_atmost16_and_nonzero',0<r.updates<=16)
        else:check('zero_signal_skips_updates_and_round2',status=='STOP_NO_EFFECTIVE_UPDATE' and r.updates==0 and r.pipeline_counts['round2']==0)
        for cmd,a in q.calls:
            if cmd in ('policy','gate'):check('support_only_Proposer_payload',not set(a['ids'])&query)
        save(out/'STATUS.json',{'status':status,'pipelines':r.pipeline_counts,'stage_counts':r.stage_counts,'virtual_updates':r.updates,'real_GPU_calls':0,'real_API_calls':0})
    from qwen_worker import Access
    access=Access(data);access.phase='train'
    try:access.allow('train_reward',[next(iter(query))]);raise AssertionError('query accepted')
    except PermissionError:checks.append('actual_access_rejects_query_as_reward')
    # Actual new Node wrapper, actual bridge/session code, injected transport: no key resolver call.
    for fixture in ('success','incomplete','network','wrong_format'):
        win='D:\\Proj\\harness-rsi\\bottleneck_diagnostics\\dual_executor64_20261117_v1\\cpu_node_'+fixture
        out=B/('cpu_node_client_'+fixture);out.mkdir()
        rpc=RPC(['/mnt/c/Program Files/nodejs/node.exe','D:\\Proj\\harness-rsi\\bottleneck_diagnostics\\dual_executor64_20261117_v1\\glm_rpc.mjs','--cpu-out='+win,'--fixture='+fixture],out,'glm')
        try:
            value=rpc.call('generate',{'message':'CPU fixture request'},timeout=15)
            if fixture=='success':check('actual_Node_final_only45',value['answer']=='45' and len(value['result']['response']['reasoning'])==1)
            elif fixture=='network':check('actual_Node_network_retry_classification',value['network_retryable'] is True)
            elif fixture=='incomplete':check('actual_Node_incomplete_no_retry',value['status']=='failed' and not value['network_retryable'])
            else:check('actual_Node_format_not_resampled',value['answer']=='Answer: 45')
            rpc.call('finish',timeout=5)
        finally:cleanup=rpc.close();check('actual_Node_owned_process_cleanup',cleanup['cleanup_confirmed'])
    for p in B.glob('*.py'):ast.parse(p.read_text(),filename=str(p))
    check('CPU_never_initialized_CUDA',not torch.cuda.is_initialized())
    save(B/'CPU_RESULTS.json',{'status':'PASS_CPU_MATH_PEFT_AND_ENGINE','checks':checks,'check_count':len(checks),'gradient_estimator_max_abs_error':err,'real_model_loads':0,'real_GPU_calls':0,'real_API_calls':0,'NF4_numerical_gate':'not yet run'})
    print(json.dumps({'status':'PASS_CPU_MATH_PEFT_AND_ENGINE','checks':len(checks),'gradient_max_error':err,'GPU':0,'API':0}))
if __name__=='__main__':main()
