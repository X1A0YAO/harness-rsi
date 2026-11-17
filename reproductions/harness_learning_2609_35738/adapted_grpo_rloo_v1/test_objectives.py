import ast, collections, itertools, types
import numpy as np
import pytest
import torch
from common import B
from objectives import advantages, loss, sampled_logp, sampling_support

def reference():
    tree = ast.parse((B/'verl_core_reference.py').read_text())
    names = {'compute_grpo_outcome_advantage','agg_loss','compute_policy_loss_vanilla'}
    funcs = []
    for node in tree.body:
        if isinstance(node,ast.FunctionDef) and node.name in names:
            node.decorator_list=[];funcs.append(node)
    module = ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0)]+funcs,type_ignores=[])
    class Config(dict):
        def __getattr__(self,k): return self[k]
    helper = types.SimpleNamespace(masked_sum=lambda x,m:(x*m).sum(), masked_mean=lambda x,m:(x*m).sum()/m.sum())
    ns={'torch':torch,'np':np,'defaultdict':collections.defaultdict,'verl_F':helper,'AlgoConfig':type('AlgoConfig',(),{})}
    exec(compile(ast.fix_missing_locations(module),'<pinned verl AST>','exec'),ns)
    cfg=Config(clip_ratio=.2,clip_ratio_low=None,clip_ratio_high=None,global_batch_info={})
    return ns,cfg

@pytest.mark.parametrize('seed',range(20))
def test_grpo_matches_pinned_verl_value_and_gradient(seed):
    ns,cfg=reference();g=torch.Generator().manual_seed(seed)
    rewards=torch.randn(4,dtype=torch.float64,generator=g)
    mask=torch.tensor([[1,1,1,1],[1,1,0,0],[1,1,1,0],[1,0,0,0]],dtype=torch.float64)
    token_r=torch.zeros_like(mask);token_r[:,0]=rewards
    ref_a,_=ns['compute_grpo_outcome_advantage'](token_r,mask,np.array([0]*4))
    a=advantages(rewards,'grpo')
    torch.testing.assert_close(a[:,None]*mask,ref_a,atol=1e-12,rtol=1e-12)
    old=torch.randn(4,4,generator=g,dtype=torch.float64)-5
    new=(old+torch.randn(4,4,generator=g,dtype=torch.float64)*2).requires_grad_()
    expected,_=ns['compute_policy_loss_vanilla'](old,new,ref_a,mask,config=cfg)
    actual=loss(new,old,mask,a,'grpo')
    torch.testing.assert_close(actual,expected,atol=1e-12,rtol=1e-12)
    torch.testing.assert_close(torch.autograd.grad(actual,new,retain_graph=True)[0],torch.autograd.grad(expected,new)[0],atol=1e-12,rtol=1e-12)

@pytest.mark.parametrize('k',[2,4])
def test_rloo_unbiased_exact_enumeration(k):
    theta=torch.tensor([.2,-.4,.7],dtype=torch.float64,requires_grad=True)
    p=theta.softmax(0);r=torch.tensor([.0,.3,1.3],dtype=torch.float64)
    true_grad=torch.autograd.grad((p*r).sum(),theta,retain_graph=True)[0]
    estimated=torch.zeros_like(theta)
    for choices in itertools.product(range(3),repeat=k):
        ids=torch.tensor(choices);lp=theta.log_softmax(0)[ids,None]
        l=loss(lp,lp.detach(),torch.ones_like(lp),advantages(r[ids],'rloo'),'rloo')
        gradient=-torch.autograd.grad(l,theta,retain_graph=True)[0]
        estimated += p[ids].prod().detach()*gradient
    torch.testing.assert_close(estimated,true_grad,atol=1e-12,rtol=1e-12)

@pytest.mark.parametrize('method',['grpo','rloo'])
def test_equal_reward_exact_zero_and_padding(method):
    x=torch.randn(4,5,dtype=torch.float64,requires_grad=True);old=x.detach().clone()
    mask=torch.tensor([[1,1,0,0,0],[1,1,1,0,0],[1,0,0,0,0],[1,1,1,1,1]],dtype=torch.float64)
    a=advantages([.3]*4,method)
    assert torch.equal(a,torch.zeros(4,dtype=torch.float64))
    grad=torch.autograd.grad(loss(x,old,mask,a,method),x)[0]
    assert torch.count_nonzero(grad)==0
    a=advantages([0,.3,.3,1.3],method)
    g=torch.autograd.grad(loss(x,old,mask,a,method),x)[0]
    assert torch.count_nonzero(g[mask==0])==0
    # RLOO includes final EOS exactly like every generated token, excludes PAD only.
    if method=='rloo': torch.testing.assert_close(g,-a[:,None].expand_as(x)*mask/4)

@pytest.mark.parametrize('method',['grpo','rloo'])
def test_finite_difference(method):
    x=torch.full((4,3),-2.,dtype=torch.float64,requires_grad=True)
    a=advantages([0,.03,.3,1.3],method);m=torch.ones_like(x)
    fixed_old=x.detach().clone()
    assert torch.autograd.gradcheck(lambda t:loss(t,fixed_old,m,a,method),(x,),eps=1e-6,atol=1e-6)

def test_truncated_distribution_logprob_gradient():
    logits=torch.linspace(-2,2,30,requires_grad=True)
    support=sampling_support(logits)
    probs=(logits[support]/.6).softmax(0)
    torch.testing.assert_close(probs.sum(),torch.tensor(1.))
    for t in support:
        lp=sampled_logp(logits,int(t),support.tolist())
        torch.testing.assert_close(lp,(logits[support]/.6).log_softmax(0)[(support==t).nonzero()[0,0]])
    with pytest.raises(ValueError):sampled_logp(logits,-1,support.tolist())
