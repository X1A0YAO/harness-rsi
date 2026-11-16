"""Strict deterministic algorithms only inside Proposer role; restore Executor state."""
from contextlib import contextmanager
from fm_roles import Roles


class StrictProposerRoles(Roles):
    def __init__(self, torch, model, layers):
        super().__init__(model, layers)
        self.torch = torch

    @contextmanager
    def use(self, role):
        enabled = self.torch.are_deterministic_algorithms_enabled()
        warning = self.torch.is_deterministic_algorithms_warn_only_enabled()
        try:
            if role == 'Proposer':
                self.torch.use_deterministic_algorithms(True, warn_only=False)
            with super().use(role):
                yield
        finally:
            self.torch.use_deterministic_algorithms(enabled, warn_only=warning)

    def check(self):
        super().check()
        if self.current == 'Proposer' and (not self.torch.are_deterministic_algorithms_enabled()
                                          or self.torch.is_deterministic_algorithms_warn_only_enabled()):
            raise RuntimeError('Proposer strict determinism required')
