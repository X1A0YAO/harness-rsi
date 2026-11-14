"""Deferred existing loader, larger explicit stage-count caps within night allocation."""
import time
from anchor_common import setup
setup()
from interface_runtime import offline,fresh_host,verify_native,load_codec,load_real_model
class Counted:
    def __init__(self,base,trace,deadline):
        self.base=base;self.config=base.config;self.training=base.training;self.trace=trace;self.deadline=deadline;self.attempts=0;self.fed=0
    def parameters(self):return self.base.parameters()
    def __call__(self,**kw):
        n=kw['input_ids'].shape[1]
        if time.monotonic()>=self.deadline or self.attempts>=5632 or self.fed+n>71136:raise RuntimeError('5632 forward/71136 fed/deadline cap')
        self.attempts+=1;self.fed+=n;self.trace({'event':'root_forward_attempt','attempt':self.attempts,'input_tokens':n,'total_fed_tokens':self.fed})
        return self.base(**kw)
def backend_for(model,codec,registry,trace,deadline):
    from decoder import Backend,TorchProvider
    counted=Counted(model,trace,deadline);provider=TorchProvider(counted,'cuda:0','QWEN3_1.7B_DRAFT_ANCHOR_FROZEN_NF4')
    backend=Backend(provider,registry,codec.eos_id,codec.special_ids-{codec.eos_id},codec.valid_ids,trace,deadline,max_calls=32)
    return backend,counted
