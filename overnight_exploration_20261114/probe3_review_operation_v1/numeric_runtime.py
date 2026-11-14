"""Legacy frozen loader; strictly smaller root caps for this eight-request probe."""
import time
from numeric_common import setup
setup()
from interface_runtime import offline,fresh_host,verify_native,load_codec,load_real_model,StrictCounted
class Counted(StrictCounted):
    def __call__(self,**kw):
        n=kw['input_ids'].shape[1]
        if self.attempts>=512 or self.fed+n>16888:raise RuntimeError('512 root forward/16888 fed-token cap')
        return super().__call__(**kw)
def backend_for(model,codec,registry,trace,deadline):
    from decoder import Backend,TorchProvider
    counted=Counted(model,trace,deadline)
    provider=TorchProvider(counted,'cuda:0','QWEN3_1.7B_NUMERIC_SYSTEM_FROZEN_NF4')
    backend=Backend(provider,registry,codec.eos_id,codec.special_ids-{codec.eos_id},codec.valid_ids,trace,deadline,max_calls=8)
    return backend,counted
