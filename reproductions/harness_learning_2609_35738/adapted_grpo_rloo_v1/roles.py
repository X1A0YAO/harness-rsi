"""Actual shared-base role isolation, including the PEFT disable_adapter exit fix."""
import contextlib

class Roles:
    def __init__(self, torch, model):
        from peft.tuners.tuners_utils import BaseTunerLayer
        self.torch,self.model,self.current=torch,model,None
        self.layers=[m for m in model.modules() if isinstance(m,BaseTunerLayer)]
        self.params=[p for n,p in model.named_parameters() if 'lora_' in n]
        if not self.layers or not self.params:raise RuntimeError('fresh LoRA missing')
        if any(isinstance(m,torch.nn.Dropout) and m.p!=0 for m in model.modules()) or getattr(model.config,'attention_dropout',0)!=0:
            raise RuntimeError('Dropout must be zero for rollout/replay parity')
        self.freeze()
    def freeze(self):self.model.requires_grad_(False)
    def check(self):
        if self.current=='solver':
            if self.model.training or any(p.requires_grad for p in self.model.parameters()) or not all(m.disable_adapters for m in self.layers):
                raise RuntimeError('Solver isolation failed')
        elif self.current=='proposer':
            if any(m.disable_adapters for m in self.layers):raise RuntimeError('Proposer adapter disabled')
            if not self.torch.are_deterministic_algorithms_enabled() or self.torch.is_deterministic_algorithms_warn_only_enabled():raise RuntimeError('strict Proposer determinism required')
        else:raise RuntimeError('Unowned model operation')
    @contextlib.contextmanager
    def use(self,role,grad=False):
        if self.current is not None or role not in ('solver','proposer'):raise RuntimeError('nested/invalid role')
        self.current=role;t=self.torch
        det=t.are_deterministic_algorithms_enabled();warn=t.is_deterministic_algorithms_warn_only_enabled()
        self.freeze()
        try:
            if role=='solver':
                with self.model.disable_adapter():
                    self.model.eval();self.freeze();self.check()
                    with t.no_grad():yield
            else:
                t.use_deterministic_algorithms(True,warn_only=False)
                self.model.train(grad)
                for p in self.params:p.requires_grad_(grad)
                self.check()
                with t.set_grad_enabled(grad):yield
        finally:
            # PEFT may restore trainability when leaving disable_adapter(). Freeze AFTER exit.
            self.freeze();self.model.eval();self.current=None
            t.use_deterministic_algorithms(det,warn_only=warn)

def parameter_hash(torch,model,adapter=False):
    import hashlib
    h=hashlib.sha256()
    for n,p in list(model.named_parameters())+list(model.named_buffers()):
        if ('lora_' in n)!=adapter:continue
        h.update(n.encode());h.update(str((str(p.dtype),tuple(p.shape))).encode())
        h.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
        q=getattr(p,'quant_state',None)
        if q is not None:
            for k,v in sorted(q.as_dict(packed=True).items()):
                h.update(k.encode())
                if isinstance(v,torch.Tensor):h.update(v.cpu().contiguous().view(torch.uint8).numpy().tobytes())
                else:h.update(repr(v).encode())
    return h.hexdigest()

def policy_context(torch,model,base_sha=None):
    from common import digest
    return digest({'base_and_quant_sha256':base_sha or parameter_hash(torch,model,False),
                   'model_config':model.config.to_dict(),'sampling':{'temperature':.6,'top_k':20,'top_p':.95},
                   'likelihood':'saved-support normalized float32; actual EOS only; full completion'})
