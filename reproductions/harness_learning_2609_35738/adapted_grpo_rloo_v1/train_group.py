"""Single on-policy group update, usable with a shared NF4 base and fresh LoRA.

This module does not load models or generate/grade code. Infrastructure integration
must pass separately before any real execution. One update maximum per cache.
"""
import dataclasses, math
import torch
from common import digest
from objectives import advantages, loss, sampled_logp, sampling_support
from roles import parameter_hash,policy_context

@dataclasses.dataclass
class Rollout:
    prompt_ids: list
    completion_ids: list
    supports: list
    old_logps: list
    reward: float
    parameter_sha256: str
    truncated: bool
    identity: str = ''
    policy_context_sha256: str = ''
    def seal(self):
        self.identity = digest(self.payload())
        return self
    def payload(self):
        return {k:v for k,v in dataclasses.asdict(self).items() if k!='identity'}
    def verify(self, current):
        if self.identity != digest(self.payload()) or self.parameter_sha256!=current:
            raise RuntimeError('Mutated/stale on-policy cache')
        n=len(self.completion_ids)
        if n<1 or len(self.supports)!=n or len(self.old_logps)!=n or not self.prompt_ids:
            raise RuntimeError('Invalid completion alignment')
        if not math.isfinite(self.reward) or not all(math.isfinite(v) for v in self.old_logps):
            raise RuntimeError('Nonfinite cache')
        if any(t not in s for t,s in zip(self.completion_ids,self.supports)):
            raise RuntimeError('Completion outside sampling support')

def teacher_logps(model, row, *, check_support=True, temperature=.6):
    """Only response positions, no prompt loss; actual EOS included, no synthetic EOS.

    Native model.model supplies hidden states; checkpointed vocabulary projection
    chunks avoid retaining a [full_context,vocab] logits graph on an 8GB card.
    """
    from torch.utils.checkpoint import checkpoint
    # PeftModel -> underlying causal LM; going through base_model preserves LoRA layers.
    causal=model.get_base_model() if hasattr(model,'get_base_model') else model
    device=next(causal.parameters()).device
    ids=row.prompt_ids+row.completion_ids
    inp=torch.tensor([ids],device=device,dtype=torch.long)
    hidden=causal.model(input_ids=inp,use_cache=False,return_dict=True).last_hidden_state
    n=len(row.prompt_ids); states=hidden[0,n-1:n-1+len(row.completion_ids)]
    results=[]
    # One-token projections are bounded even for long prompts; checkpoint drops logits.
    for i,state in enumerate(states):
        token=row.completion_ids[i]; support=row.supports[i]
        def project(h, token=token, support=support):
            logits=causal.lm_head(h)
            if check_support:
                rebuilt=sampling_support(logits,temperature=temperature).detach().cpu().tolist()
                if rebuilt!=support:raise RuntimeError('Behavior support changed before update')
            return sampled_logp(logits,token,support,temperature)
        if torch.is_grad_enabled(): results.append(checkpoint(project,state,use_reentrant=False))
        else:results.append(project(state))
    return torch.stack(results)

class GroupTrainer:
    def __init__(self,model,roles,optimizer,*,max_updates=1,tolerance=5e-3,context_sha=None,hooks=None):
        self.model,self.roles,self.optimizer=model,roles,optimizer
        self.max_updates,self.tolerance=max_updates,tolerance
        self.consumed=set();self.updates=0
        self.context_sha=context_sha or policy_context(torch,model)
        self.hooks=hooks or {}
    def update(self,rows,method):
        if method not in ('grpo','rloo') or len(rows)<2:raise ValueError('method/group')
        current=parameter_hash(torch,self.model,adapter=True)
        for row in rows:row.verify(current)
        if any(r.policy_context_sha256!=self.context_sha for r in rows):raise RuntimeError('Base/config/sampling context mismatch')
        if len({tuple(x.prompt_ids) for x in rows})!=1:raise RuntimeError('RLOO/GRPO group must share prompt')
        group_id=digest([x.identity for x in rows])
        if group_id in self.consumed:raise RuntimeError('On-policy group reuse forbidden')
        self.consumed.add(group_id)
        a=advantages([r.reward for r in rows],method)
        summary={'method':method,'rewards':[r.reward for r in rows],'advantages':a.tolist(),
                 'nonzero_advantages':int(torch.count_nonzero(a)),'group_size':len(rows),
                 'zero_advantage_group':bool(torch.count_nonzero(a)==0),
                 'parameter_sha256_before':current,'sequence_lengths':[len(r.completion_ids) for r in rows],
                 'old_logp_sums':[sum(r.old_logps) for r in rows],'updated':False}
        summary.update(group_identity=group_id,context_sha256=self.context_sha,
                       truncated=[r.truncated for r in rows],prompt_lengths=[len(r.prompt_ids) for r in rows],
                       total_completion_tokens=sum(len(r.completion_ids) for r in rows),new_logp_sums=[])
        if summary['zero_advantage_group']:
            summary.update(parameter_sha256_after=current,optimizer_steps=self.updates)
            return summary
        if self.updates>=self.max_updates:raise RuntimeError('Optimizer budget exhausted')
        self.optimizer.zero_grad(set_to_none=True)
        total_tokens=sum(len(r.completion_ids) for r in rows);max_error=0.;total_loss=0.
        with self.roles.use('proposer',grad=True):
            for row,adv in zip(rows,a):
                self.roles.check()
                if 'teacher' in self.hooks:self.hooks['teacher']()
                new=teacher_logps(self.model,row)
                summary['new_logp_sums'].append(float(new.detach().sum()))
                old=torch.tensor(row.old_logps,device=new.device,dtype=new.dtype)
                err=float((new.detach()-old).abs().max());max_error=max(max_error,err)
                if err>self.tolerance:raise RuntimeError('Generated/teacher probability mismatch')
                if method=='grpo':
                    ratio=(new-old).clamp(-20,20).exp()
                    terms=torch.maximum(-adv*ratio,-adv*ratio.clamp(.8,1.2))
                    if adv<0:terms=torch.minimum(-adv*torch.full_like(terms,3.),terms)
                    value=terms.sum()/total_tokens
                else:value=-adv*new.sum()/len(rows)
                if not torch.isfinite(value):raise RuntimeError('Nonfinite loss')
                if 'backward' in self.hooks:self.hooks['backward']()
                value.backward();total_loss+=float(value.detach())
            params=self.roles.params
            if any(p.grad is None or not torch.isfinite(p.grad).all() for p in params):raise RuntimeError('Invalid gradient')
            norm=torch.nn.utils.clip_grad_norm_(params,1.)
            if not math.isfinite(float(norm)) or float(norm)<=0:raise RuntimeError('Nonpositive/nonfinite task gradient')
            if 'before_update' in self.hooks:self.hooks['before_update']()
            self.optimizer.step();self.updates+=1
            if 'update' in self.hooks:self.hooks['update']()
        after=parameter_hash(torch,self.model,adapter=True)
        if after==current or any(not torch.isfinite(p).all() for p in self.roles.params):raise RuntimeError('Invalid optimizer result')
        summary.update(updated=True,parameter_sha256_after=after,optimizer_steps=self.updates,
                       loss=total_loss,gradient_norm_before_clip=float(norm),max_behavior_logp_error=max_error)
        return summary
