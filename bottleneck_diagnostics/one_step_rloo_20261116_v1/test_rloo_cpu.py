import itertools,json,math,os,random,time
from pathlib import Path
from rloo import *
B=Path(__file__).resolve().parent
def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    import torch
    torch.set_num_threads(1)
    checks=[]
    def check(n,v):
        if not v:raise AssertionError(n)
        checks.append(n)
    for p in PATCHES:check('local_'+p,sum(a!=b for a,b in zip(apply_patch(H0,p).values(),H0.values()))<=1)
    check('constant_rewards_zero',advantages([1,1])==[0,0] and advantages([0]*4)==[0]*4)
    maxerr=0.
    for k in (2,4):
        for rewards in itertools.product((0.,1.),repeat=3):
            x=torch.tensor([-.3,.2,.8],dtype=torch.float64,requires_grad=True);p=x.softmax(0)
            exact=torch.autograd.grad(-(p*torch.tensor(rewards)).sum(),x)[0]
            estimated=torch.zeros(3,dtype=torch.float64)
            for actions in itertools.product(range(3),repeat=k):
                prob=math.prod(float(p[a].detach()) for a in actions)
                grad=torch.autograd.grad(loss(x.log_softmax(0)[list(actions)],[rewards[a] for a in actions]),x)[0]
                estimated+=prob*grad
            maxerr=max(maxerr,float((estimated-exact).abs().max()))
    check('K2_K4_exact_on_policy_gradient',maxerr<1e-12)
    z=torch.randn(2,4,7,dtype=torch.float64,requires_grad=True);y=torch.tensor([[1,2,6,999],[3,6,999,999]]);mask=torch.tensor([[1,1,1,0],[1,1,0,0]],dtype=torch.bool)
    got=sequence_logprob(z,y,mask)
    expected=torch.stack([sum(z[b,t].log_softmax(0)[y[b,t]] for t in range(4) if mask[b,t]) for b in range(2)])
    check('full_length_EOS_sum_padding_mask',torch.allclose(got,expected))
    got.sum().backward();check('padding_gradient_zero',bool((z.grad[~mask]==0).all()))
    x=torch.nn.Parameter(torch.zeros(5));opt=torch.optim.SGD([x],lr=.01);budget=Budget(60)
    # Controlled synthetic CPU rewards validate plumbing only, never used on Qwen.
    tr=Trainer(lambda s,g:x.log_softmax(0),lambda s,p:float(PATCHES.index(p)),opt,[x],budget)
    row=tr.step({},k=4);check('synthetic_CPU_nonzero_update',row['updated'] and row['gradient_norm']>0)
    flat=Trainer(lambda s,g:x.log_softmax(0),lambda s,p:1.,opt,[x],budget)
    before=x.detach().clone();row2=flat.step({},2);check('zero_credit_no_optimizer_step',not row2['updated'] and torch.equal(before,x))
    b=Budget(1);b.reserve_task()
    try:b.reserve_task()
    except RuntimeError:check('failed_attempt_no_budget_refund',b.tasks==1)
    else:raise AssertionError('Budget')
    try:second_patch(H0,'NOOP',{'gold':'1'})
    except ValueError:check('second_step_hidden_gold_rejected',True)
    else:raise AssertionError('gold leak')
    check('feedback_changes_fixed_second_rule',second_patch(H0,'NOOP',{'draft':'x','final':'x','format_valid':False})!=second_patch(H0,'NOOP',{'draft':'x','final':'1','format_valid':True}))
    check('CUDA_not_initialized',not torch.cuda.is_initialized())
    result={'status':'PASS_RLOO_CORE_CPU_NOT_QWEN_WORKER','checks':checks,'max_exact_gradient_error':maxerr,'synthetic_update':row,'zero_signal':row2,'real_Executor_calls':0,'Qwen_loads':0,'GPU_operations':0,'padding_and_EOS_verified':True,'limitation':'CPU reward table and parameter update are synthetic; no real-task gradient evidence.'}
    with (B/'CPU_RESULTS.json').open('x') as f:json.dump(result,f,indent=2)
    print('PASS',len(checks),'CPU controls',maxerr)
if __name__=='__main__':main()
