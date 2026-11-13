"""Explicitly budgeted raw-sequence probability replay, no new tokens/updates."""
import json,math,time
from pathlib import Path
import torch
from decoder import masked_log_probs

class CountedCallable:
    def __init__(self,model,trace,deadline,limit):
        self.base=model;self.config=model.config;self.training=model.training
        self.trace=trace;self.deadline=deadline;self.limit=limit;self.attempts=0;self.replay_mode=False
    def parameters(self):return self.base.parameters()
    def __call__(self,**kwargs):
        if time.monotonic()>=self.deadline or self.attempts>=self.limit:raise RuntimeError('Root forward/deadline cap')
        import resource
        if self.base.__class__.__name__=='ScriptedCallable' and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss>1536*1024:
            raise RuntimeError('CPU RSS cap')
        self.attempts+=1
        self.trace({'event':'root_forward_attempt','attempt':self.attempts,'replay':self.replay_mode,
          'input_tokens':kwargs['input_ids'].shape[1],'logits_to_keep':kwargs['logits_to_keep']})
        return self.base(**kwargs)

class ReplayBackend:
    def __init__(self,backend,counted,trace,out,deadline):
        self.base=backend;self.counted=counted;self.trace=trace;self.out=Path(out);self.deadline=deadline
        self.kind=backend.kind;self.requests=0;self.inputs=0;self.results=[];self.failed=False
    def generate(self,raw):
        if self.failed:raise RuntimeError('Terminal replay backend')
        try:
            request=json.loads(raw);result=self.base.generate(raw)
            if request['role']!='proposer':return result
            prompt=request['input_ids'];generated=result['generated_ids'];n=len(generated)
            ids=prompt+generated[:-1]
            if self.requests>=4 or not 1<=n<=64 or len(ids)>2048 or self.inputs+len(ids)>8192:raise RuntimeError('Replay budget cap')
            if time.monotonic()>=self.deadline:raise RuntimeError('Replay deadline')
            self.requests+=1;self.inputs+=len(ids)
            self.trace({'event':'replay_reserved','receipt':request['receipt'],'ordinal':self.requests,'input_tokens':len(ids),'new_tokens':0})
            device=self.base.provider.device;positions=torch.arange(len(ids),device=device,dtype=torch.long)
            self.counted.replay_mode=True
            try:
                devices=[] if device.type=='cpu' else [device.index]
                with torch.inference_mode(),torch.random.fork_rng(devices=devices):
                    output=self.counted(input_ids=torch.tensor([ids],dtype=torch.long,device=device),
                      attention_mask=torch.ones((1,len(ids)),dtype=torch.long,device=device),
                      position_ids=positions.unsqueeze(0),cache_position=positions,past_key_values=None,
                      use_cache=False,logits_to_keep=n,return_dict=True)
                    if tuple(output.logits.shape)!=(1,n,self.base.provider.vocab_size):raise ValueError('Replay shape')
                    logs=[]
                    for i,token in enumerate(generated):
                        lp,_=masked_log_probs(output.logits[0,i],self.base.suppressed)
                        if token in self.base.suppressed:raise ValueError('Suppressed replay target')
                        logs.append(float(lp[token].item()))
            finally:self.counted.replay_mode=False
            if len(logs)!=len(result['logprobs']) or len(logs)!=n:raise ValueError('Replay sequence length')
            if any(not math.isfinite(x) or x>0 for x in logs):raise ValueError('Nonfinite/positive replay logprob')
            differences=[x-y for x,y in zip(logs,result['logprobs'])]
            value={'receipt':request['receipt'],'input_tokens':len(ids),'generated_ids':generated,
             'sampled_logprobs':result['logprobs'],'replayed_logprobs':logs,
             'max_abs_token_logprob_delta':max(abs(x) for x in differences),'sequence_logprob_delta':sum(differences),
             'numerical_comparison':'DESCRIPTIVE_NO_TRAINING_ADMISSION','new_tokens':0}
            self.results.append(value);self.trace({'event':'replay_complete','value':value})
            return result
        except BaseException:self.failed=True;raise
