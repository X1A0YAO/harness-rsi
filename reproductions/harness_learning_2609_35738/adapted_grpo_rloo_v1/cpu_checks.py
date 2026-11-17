"""Stdlib unittest checks; no pytest, CUDA, downloads, API or model loading."""
import ast, collections, dataclasses, itertools, json, os, re, sys, types, unittest
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np
import torch
torch.set_num_threads(1)
def forbidden(*a,**k):raise RuntimeError('CUDA forbidden in CPU checks')
torch.cuda._lazy_init=forbidden
from common import B, UP, dump
from objectives import advantages, loss, sampled_logp, sampling_support
from roles import Roles,parameter_hash,policy_context
from train_group import Rollout,GroupTrainer,teacher_logps

def extracted(path,names,ns):
    nodes=[]
    for node in ast.parse(path.read_text()).body:
        name=getattr(node,'name',None)
        if name in names:
            if hasattr(node,'decorator_list'):node.decorator_list=[]
            nodes.append(node)
        elif isinstance(node,(ast.Assign,ast.AnnAssign)):
            targets=node.targets if isinstance(node,ast.Assign) else [node.target]
            if any(isinstance(t,ast.Name) and t.id in names for t in targets):nodes.append(node)
    future=ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0)
    tree=ast.fix_missing_locations(ast.Module(body=[future]+nodes,type_ignores=[]))
    exec(compile(tree,str(path)+'[AST unit slice]','exec'),ns)
    return ns

def verl_ref():
    ns={'torch':torch,'np':np,'defaultdict':collections.defaultdict,'AlgoConfig':type('AlgoConfig',(),{}),
        'verl_F':types.SimpleNamespace(masked_sum=lambda x,m:(x*m).sum(),masked_mean=lambda x,m:(x*m).sum()/m.sum())}
    extracted(B/'verl_core_reference.py',{'compute_grpo_outcome_advantage','agg_loss','compute_policy_loss_vanilla'},ns)
    class Config(dict):
        def __getattr__(self,k):return self[k]
    return ns,Config(clip_ratio=.2,clip_ratio_low=None,clip_ratio_high=None,global_batch_info={})

class NumericalChecks(unittest.TestCase):
    def test_grpo_against_official_ast(self):
        ns,cfg=verl_ref()
        for seed in range(20):
            with self.subTest(seed=seed):
                g=torch.Generator().manual_seed(seed);r=torch.randn(4,generator=g,dtype=torch.float64)
                mask=torch.tensor([[1,1,1,1],[1,1,0,0],[1,1,1,0],[1,0,0,0]],dtype=torch.float64)
                tr=torch.zeros_like(mask);tr[:,0]=r
                ar,_=ns['compute_grpo_outcome_advantage'](tr,mask,np.array([0]*4))
                a=advantages(r,'grpo');torch.testing.assert_close(a[:,None]*mask,ar,atol=1e-12,rtol=1e-12)
                old=torch.randn(4,4,generator=g,dtype=torch.float64)-5
                new=(old+2*torch.randn(4,4,generator=g,dtype=torch.float64)).requires_grad_()
                ref,_=ns['compute_policy_loss_vanilla'](old,new,ar,mask,config=cfg)
                own=loss(new,old,mask,a,'grpo');torch.testing.assert_close(own,ref,atol=1e-12,rtol=1e-12)
                torch.testing.assert_close(torch.autograd.grad(own,new,retain_graph=True)[0],torch.autograd.grad(ref,new)[0],atol=1e-12,rtol=1e-12)
    def test_rloo_exact_unbiased(self):
        for k in (2,4):
            th=torch.tensor([.2,-.4,.7],dtype=torch.float64,requires_grad=True)
            p=th.softmax(0);r=torch.tensor([0,.3,1.3],dtype=torch.float64)
            truth=torch.autograd.grad((p*r).sum(),th,retain_graph=True)[0];expected=torch.zeros_like(th)
            for ids0 in itertools.product(range(3),repeat=k):
                ids=torch.tensor(ids0);lp=th.log_softmax(0)[ids,None]
                val=loss(lp,lp.detach(),torch.ones_like(lp),advantages(r[ids],'rloo'),'rloo')
                expected -= p[ids].prod().detach()*torch.autograd.grad(val,th,retain_graph=True)[0]
            torch.testing.assert_close(expected,truth,atol=1e-12,rtol=1e-12)
    def test_masks_equal_rewards_finite_difference(self):
        for method in ('grpo','rloo'):
            x=torch.full((4,3),-2.,dtype=torch.float64,requires_grad=True)
            m=torch.tensor([[1,1,0],[1,1,1],[1,0,0],[1,1,1]],dtype=torch.float64)
            a=advantages([.3]*4,method);self.assertEqual(int(torch.count_nonzero(a)),0)
            self.assertEqual(int(torch.count_nonzero(torch.autograd.grad(loss(x,x.detach(),m,a,method),x)[0])),0)
            a=advantages([0,.03,.3,1.3],method)
            old_fixed=x.detach().clone()
            self.assertTrue(torch.autograd.gradcheck(lambda y:loss(y,old_fixed,m,a,method),(x,),eps=1e-6,atol=1e-6))
            grad=torch.autograd.grad(loss(x,x.detach(),m,a,method),x)[0]
            self.assertEqual(int(torch.count_nonzero(grad[m==0])),0)
    def test_actual_peft_roles_and_updates_cpu(self):
        from transformers import Qwen3Config,Qwen3ForCausalLM
        from peft import LoraConfig,get_peft_model
        for method in ('grpo','rloo'):
            torch.manual_seed(42)
            base=Qwen3ForCausalLM(Qwen3Config(vocab_size=32,hidden_size=16,intermediate_size=32,num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=1,head_dim=8,attention_dropout=0.))
            model=get_peft_model(base,LoraConfig(r=2,lora_alpha=4,lora_dropout=0,target_modules=['q_proj','v_proj'],task_type='CAUSAL_LM'))
            roles=Roles(torch,model);before=parameter_hash(torch,model,adapter=False)
            opt=torch.optim.AdamW(roles.params,lr=1e-6,weight_decay=0,foreach=False,fused=False)
            rows=[]
            for j,seq in enumerate(([3,4,2],[5,2],[6,7,8,2],[9,2])):
                row=Rollout([1,10,11],list(seq),[],[],[0,.03,.3,1.3][j],parameter_hash(torch,model,adapter=True),False)
                with roles.use('proposer'):
                    out=model(input_ids=torch.tensor([row.prompt_ids+row.completion_ids]),use_cache=False)
                    logits=out.logits[0,len(row.prompt_ids)-1:-1]
                    # Select the sampled continuation from true truncated supports.
                    row.completion_ids=[]
                    # Regenerate prefix-sequentially so each behavior support is correctly conditioned.
                    for pos in range(len(seq)):
                        step=model(input_ids=torch.tensor([row.prompt_ids+row.completion_ids]),use_cache=False).logits[0,-1]
                        support=sampling_support(step).tolist();token=support[j%len(support)]
                        row.completion_ids.append(token);row.supports.append(support)
                        row.old_logps.append(float(sampled_logp(step,token,support)))
                row.policy_context_sha256=policy_context(torch,model,before)
                rows.append(row.seal())
            with roles.use('solver'):
                result=model(input_ids=torch.tensor([[1,10,11]]),use_cache=False).logits.detach().clone()
            self.assertFalse(any(p.requires_grad for p in model.parameters()))
            trainer=GroupTrainer(model,roles,opt,tolerance=1e-5)
            summary=trainer.update(rows,method)
            self.assertTrue(summary['updated']);self.assertGreater(summary['gradient_norm_before_clip'],0)
            self.assertEqual(trainer.updates,1)
            self.assertEqual(parameter_hash(torch,model,adapter=False),before)
            with roles.use('solver'):
                after=model(input_ids=torch.tensor([[1,10,11]]),use_cache=False).logits
            torch.testing.assert_close(result,after,atol=0,rtol=0)
            self.assertFalse(any(p.requires_grad for p in model.parameters()))
            with self.assertRaises(RuntimeError):trainer.update(rows,method)
            # Zero-advantage group must create no optimizer state and no parameter update.
            current=parameter_hash(torch,model,adapter=True)
            zeros=[dataclasses.replace(r,reward=.3,parameter_sha256=current,identity='').seal() for r in rows]
            opt2=torch.optim.AdamW(roles.params,lr=1e-6,weight_decay=0)
            zero_trainer=GroupTrainer(model,roles,opt2)
            self.assertFalse(zero_trainer.update(zeros,method)['updated'])
            self.assertEqual(len(opt2.state),0)
            with self.assertRaises(RuntimeError):zero_trainer.update(zeros,method)
            zeros[0].completion_ids[0]=-1
            with self.assertRaises(RuntimeError):zeros[0].verify(current)

if __name__=='__main__':
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(NumericalChecks))
    dump(B/'CPU_NUMERICAL_RESULTS_v2.json',{'status':'PASS' if result.wasSuccessful() else 'FAIL',
         'test_methods':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),
         'cuda_initialized':torch.cuda.is_initialized(),'real_task_updates':0,'tiny_random_cpu_updates':2 if result.wasSuccessful() else None,
         'limits':'Tiny CPU models and extracted official numerical functions; not full official environment integration or task learning.'})
    sys.exit(0 if result.wasSuccessful() else 1)
