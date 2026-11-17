"""Derive runtime only, retaining proven loader/numerical gates and immutable old sources."""
from fm_common import B,ROOT,save,sha
def replace(t,a,b):
    assert t.count(a)==1,a
    return t.replace(a,b)
def main():
    old=B.parent/'finite_menu_training_worker_20261116_v6'
    copies=('fm_roles.py','deterministic_role.py','fm_tensor.py','fm_contracts.py','g4_policy.py')
    for n in copies:
        with (B/n).open('x') as f:f.write((old/n).read_text())
    t=(old/'fm_runtime.py').read_text()
    t=replace(t,'from coverage_policy import coefficients, selected_loss','from policy_core import coefficients, selected_loss')
    t=t.replace('self.access.updates >= 8','self.access.updates >= 16').replace('max_calls=232','max_calls=736').replace("'SRS4_CORRECTED_ORIGINAL_POLICY'","'K4_IID_LOCAL_FIVE_ACTION_RLOO'")
    t=replace(t,'        def save_initial(self):', '''        def set_trainable(self, enabled):
            model.requires_grad_(False)
            for p in params: p.requires_grad_(enabled)
            if not enabled:
                optimizer.zero_grad(set_to_none=True)

        def load_start(self):
            from fm_common import sha
            source = read(B/'INITIAL_CHECKPOINT.json')
            if sha(ROOT/source['path']) != source['file_sha256']:
                raise RuntimeError('P0 source hash changed')
            state = torch.load(ROOT/source['path'], map_location='cpu', weights_only=True)
            if state['layout'] != layout or len(state['weights']) != len(params):
                raise RuntimeError('P0 layout mismatch')
            with torch.no_grad():
                for p, w in zip(params, state['weights']):
                    if w.dtype != p.dtype or w.shape != p.shape or not bool(torch.isfinite(w).all()):
                        raise RuntimeError('Invalid P0 tensor')
                    p.copy_(w.to(p.device))
            self.initial_hash = self.parameter_hash()
            if self.initial_hash != source['parameter_sha256'] or optimizer.state:
                raise RuntimeError('P0 hash or empty optimizer mismatch')
            self.set_trainable(False)
            return {'parameter_sha256': self.initial_hash, 'source': source, 'optimizer_empty': True}

        def save_initial(self):''')
    # Restoring PEFT adapter trainability after disable_adapter is expected. Explicitly
    # freeze after each Executor generation, including exception exits.
    t=replace(t,"                active.update(purpose=None, request=None)","                active.update(purpose=None, request=None)\n                self.set_trainable(False)")
    with (B/'fm_runtime.py').open('x') as f:f.write(t)
    save(B/'RUNTIME_DERIVATION.json',{'source':'finite_menu_training_worker_20261116_v6','original_sha256':{n:sha(old/n) for n in copies+('fm_runtime.py',)},'new_sha256':{n:sha(B/n) for n in copies+('fm_runtime.py',)},'changes':['K4 on-policy local5 loss replaces coverage importance estimator','load immutable v6 terminal weights as P0 and fresh Adam','freeze adapter flags after Executor role','caps16updates/736localrequests','old source untouched']})
    print('Prepared pinned runtime, no model/API')
if __name__=='__main__':main()
