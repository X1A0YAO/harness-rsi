"""Stdlib-only function-local torch proxy. The delegated allocation is unchanged."""
import functools
import types


class TorchProxy:
    def __init__(self, original, observe):
        self._original = original
        self._observe = observe

    def __getattr__(self, name):
        return getattr(self._original, name)

    def empty(self, *args, **kwargs):
        return self._observe(self._original.empty, args, kwargs)


def instrument(function, observe):
    if not isinstance(function, types.FunctionType) or 'torch' not in function.__globals__:
        raise TypeError('Expected Python warmup function with a torch global')
    namespace = dict(function.__globals__)
    namespace['torch'] = TorchProxy(namespace['torch'], observe)
    wrapped = types.FunctionType(function.__code__, namespace, function.__name__,
                                 function.__defaults__, function.__closure__)
    wrapped.__kwdefaults__ = function.__kwdefaults__
    functools.update_wrapper(wrapped, function)
    return wrapped
