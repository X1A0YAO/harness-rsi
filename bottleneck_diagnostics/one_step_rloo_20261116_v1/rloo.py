"""On-policy single local intervention; no model imports at module import time."""
import math,random
PATCHES=('NOOP','DRAFT_QUANTITIES','DRAFT_EQUATION','REVIEW_RECOMPUTE','REVIEW_UNITS')
H0={'draft_instruction':'DRAFT_BASE','review_instruction':'REVIEW_BASE'}
def apply_patch(parent,patch):
    if patch not in PATCHES:raise ValueError('Unknown local patch')
    out=dict(parent)
    if patch!='NOOP':out['draft_instruction' if patch.startswith('DRAFT_') else 'review_instruction']=patch
    assert sum(out[k]!=parent[k] for k in parent)<=1
    return out
def second_patch(parent,first,public_feedback):
    # Closed public schema: never accepts gold, correctness, reward or hidden answers.
    if set(public_feedback)!={'draft','final','format_valid'}:raise ValueError('Public feedback schema')
    if type(public_feedback['format_valid']) is not bool:raise ValueError('Validity bool')
    # Fixed, untrained verification rule; feedback genuinely changes the selected patch.
    return 'REVIEW_RECOMPUTE' if not public_feedback['format_valid'] or first.startswith('DRAFT_') else 'DRAFT_EQUATION'
def advantages(rewards):
    if len(rewards)<2 or any(not math.isfinite(r) for r in rewards):raise ValueError('K>=2 finite rewards')
    return [(len(rewards)*r-sum(rewards))/(len(rewards)-1) for r in rewards]
def sequence_logprob(logits,targets,mask):
    """Already aligned completion logits/targets; mask includes EOS, excludes prompt/padding."""
    import torch
    if logits.shape[:-1]!=targets.shape or targets.shape!=mask.shape:raise ValueError('Aligned shape')
    if mask.dtype!=torch.bool or not bool(mask.any(-1).all()):raise ValueError('Nonempty bool completion mask')
    safe=targets.masked_fill(~mask,0)
    lp=logits.log_softmax(-1).gather(-1,safe.unsqueeze(-1)).squeeze(-1)
    return lp.masked_fill(~mask,0).sum(-1)
def loss(log_probs,rewards):
    import torch
    if log_probs.ndim!=1 or len(log_probs)!=len(rewards):raise ValueError('One full sequence logprob per action')
    a=torch.tensor(advantages(rewards),dtype=log_probs.dtype,device=log_probs.device)
    return -(a.detach()*log_probs).mean()
def sample(log_probs,k,rng):
    if k not in (2,4):raise ValueError('Frozen small groups only')
    if len(log_probs)!=len(PATCHES) or any(not math.isfinite(x) or x>1e-6 for x in log_probs) or abs(sum(math.exp(x) for x in log_probs)-1)>1e-6:raise ValueError('Normalized local policy')
    return rng.choices(range(len(PATCHES)),weights=[math.exp(x) for x in log_probs],k=k)

class Budget:
    def __init__(self,limit=60):self.limit=limit;self.tasks=0;self.stage_requests=0
    def reserve_task(self):
        if self.tasks>=self.limit:raise RuntimeError('60 task attempts exhausted')
        self.tasks+=1 # Attempt charged before execution; failure never refunds.
    def request(self):
        if self.stage_requests>=2*self.tasks:raise RuntimeError('Unreserved internal request')
        self.stage_requests+=1

class Trainer:
    """Backend supplies categorical complete-patch logprobs under one frozen state.

    score(state, grad) returns normalized logprobs over all5 canonical patch sequences.
    reward(state, patch) executes an already-reserved fresh task and returns real reward.
    This class never invents task labels or uses stale rollout data for another update.
    """
    def __init__(self,score,reward,optimizer,params,budget,seed=42):
        self.score,self.reward,self.optimizer,self.params,self.budget=score,reward,optimizer,list(params),budget
        self.rng=random.Random(seed);self.version=0
    def step(self,state,k=2):
        import torch
        version=self.version
        with torch.no_grad():old=self.score(state,False).detach()
        actions=sample(old.cpu().tolist(),k,self.rng)
        rewards=[]
        for a in actions:
            self.budget.reserve_task();rewards.append(float(self.reward(state,PATCHES[a])))
        adv=advantages(rewards)
        record={'version':version,'patches':[PATCHES[a] for a in actions],'rewards':rewards,'advantages':adv,'old_log_probs':[float(old[a]) for a in actions],'zero_advantage_fraction':sum(a==0 for a in adv)/k,'updated':False}
        if not any(adv):return record
        self.optimizer.zero_grad(set_to_none=True)
        current=self.score(state,True)
        if self.version!=version or not torch.allclose(current.detach(),old,atol=1e-5,rtol=0):raise RuntimeError('Stale or numerically inconsistent on-policy cache')
        value=loss(current[actions],rewards)
        value.backward()
        grad=torch.cat([p.grad.detach().flatten() if p.grad is not None else torch.zeros_like(p).flatten() for p in self.params])
        if not bool(torch.isfinite(grad).all()) or not float(grad.norm())>0:raise RuntimeError('Zero/nonfinite real task gradient')
        torch.nn.utils.clip_grad_norm_(self.params,1.,error_if_nonfinite=True)
        before=[p.detach().clone() for p in self.params];self.optimizer.step();self.version+=1
        delta=sum(float((p.detach()-q).double().square().sum()) for p,q in zip(self.params,before))**.5
        if not delta>0 or any(not bool(torch.isfinite(p).all()) for p in self.params):raise RuntimeError('Invalid parameter update')
        record.update(updated=True,gradient_norm=float(grad.norm()),parameter_delta_norm=delta,loss=float(value.detach()),new_log_probs_before_step=current[actions].detach().cpu().tolist())
        return record
