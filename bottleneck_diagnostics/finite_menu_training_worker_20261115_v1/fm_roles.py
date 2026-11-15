"""Explicit role switching without recasting the frozen Executor's parameters."""
from contextlib import contextmanager


class Roles:
    def __init__(self, model, adapter_layers):
        self.model, self.layers, self.current = model, list(adapter_layers), None
        if not self.layers:
            raise RuntimeError('No auditable LoRA layers')

    def check(self):
        if self.current == 'Executor':
            if self.model.training or not all(layer.disable_adapters for layer in self.layers):
                raise RuntimeError('Executor must be eval with every adapter disabled')
        elif self.current == 'Proposer':
            if not self.model.training or any(layer.disable_adapters for layer in self.layers):
                raise RuntimeError('Proposer must use its active adapter in train/dropout0 mode')
        else:
            raise RuntimeError('Unowned model forward')

    @contextmanager
    def use(self, role):
        if self.current is not None or role not in ('Executor', 'Proposer'):
            raise RuntimeError('Unknown or nested model role')
        before = self.model.training
        self.current = role
        try:
            if role == 'Executor':
                with self.model.disable_adapter():
                    self.model.eval()
                    self.check()
                    yield
            else:
                self.model.train()
                self.check()
                yield
        finally:
            self.current = None
            self.model.train(before)
