"""Reuse the validated loader/decoder, with strictly smaller forward/input caps."""
import time
from interface_common import setup
setup()
from probe_runtime import offline,fresh_host,verify_native,load_codec,load_real_model,Counted

class StrictCounted(Counted):
    def __call__(self,**kw):
        n=kw['input_ids'].shape[1]
        if time.monotonic()>=self.deadline or self.attempts>=1024 or self.fed+n>33776:
            raise RuntimeError('1024 forward /33776 fed-token /deadline cap')
        return super().__call__(**kw)

def backend_for(model,codec,registry,trace,deadline):
    from decoder import Backend,TorchProvider
    counted=StrictCounted(model,trace,deadline)
    provider=TorchProvider(counted,'cuda:0','QWEN3_1.7B_INTERFACE_FROZEN_NF4')
    backend=Backend(provider,registry,codec.eos_id,codec.special_ids-{codec.eos_id},codec.valid_ids,trace,deadline,max_calls=16)
    return backend,counted
