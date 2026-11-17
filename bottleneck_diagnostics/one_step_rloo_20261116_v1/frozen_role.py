"""Evaluation-only roles: restore freeze after PEFT restores adapter trainability."""
from contextlib import contextmanager
from deterministic_role import StrictProposerRoles

class FrozenEvaluationRoles(StrictProposerRoles):
    def assert_frozen(self):
        bad=[name for name,p in self.model.named_parameters() if p.requires_grad or p.grad is not None]
        if bad:
            raise RuntimeError('Frozen evaluation parameter flags/grad invalid: '+', '.join(bad[:8]))

    def check(self):
        super().check()
        self.assert_frozen()
        if self.torch.is_grad_enabled():
            raise RuntimeError('Evaluation forward must execute under no_grad')

    @contextmanager
    def use(self,role):
        # Reject nesting before entering cleanup; an invalid request must not alter owner state.
        if self.current is not None or role not in ('Executor','Proposer'):
            raise RuntimeError('Unknown or nested frozen evaluation role')
        self.assert_frozen()
        try:
            with self.torch.no_grad(), super().use(role):
                yield
                self.check()
        finally:
            # PEFT disable_adapter().__exit__ enables active adapters via set_adapter,
            # which intentionally sets requires_grad=True. Restore after that exit.
            self.model.requires_grad_(False)
            self.assert_frozen()
