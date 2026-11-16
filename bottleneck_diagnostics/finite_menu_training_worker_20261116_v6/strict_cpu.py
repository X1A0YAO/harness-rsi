import contextlib
import json
from pathlib import Path
from deterministic_role import StrictProposerRoles

class Flags:
    enabled, warning = True, True
    def are_deterministic_algorithms_enabled(self): return self.enabled
    def is_deterministic_algorithms_warn_only_enabled(self): return self.warning
    def use_deterministic_algorithms(self, enabled, warn_only=False): self.enabled, self.warning = enabled, warn_only
class Layer:
    disable_adapters = False
class Model:
    training = True
    def train(self, value=True): self.training = value
    def eval(self): self.training = False
    @contextlib.contextmanager
    def disable_adapter(self):
        layer.disable_adapters = True
        try: yield
        finally: layer.disable_adapters = False
flags, layer, model = Flags(), Layer(), Model()
roles = StrictProposerRoles(flags, model, [layer])
for throwing in (False, True):
    try:
        with roles.use('Proposer'):
            assert flags.enabled and not flags.warning
            roles.check()
            if throwing: raise ValueError('test')
    except ValueError: pass
    assert flags.enabled and flags.warning and roles.current is None
    with roles.use('Executor'):
        assert flags.enabled and flags.warning and layer.disable_adapters
        roles.check()
    assert model.training and not layer.disable_adapters
with (Path(__file__).parent/'STRICT_CPU_RESULTS.json').open('x') as f:
    json.dump({'status':'PASS_STRICT_ROLE_ENTRY_AND_EXCEPTION_RESTORATION_CPU','actual_model_operations':0,'actual_updates':0},f)
print('PASS strict entry, normal/exception restoration, unchanged Executor flags; CPU mock only')
