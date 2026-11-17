"""Strict phase-sized reservations, root forward accounting, scalar gate metrics."""
import math
from fm_common import CAPS
from study_contract import Reservations


class WholeGroups(Reservations):
    LIMITS = {'train_parent': 16, 'train_reward': 128, 'eval_parent': 8, 'eval_query': 80}
    SIZE = {'train_parent': 16, 'train_reward': 16, 'eval_parent': 8, 'eval_query': 8}

    def __init__(self, trace=lambda row: None):
        super().__init__()
        self.trace = trace

    def event(self, name):
        self.trace({'event': name, 'used': self.used, 'reserved': self.reserved, 'ticket': self.ticket,
                    'stopped': self.stopped})

    def reserve(self, phase, requests, *, seconds_left):
        if requests != self.SIZE.get(phase):
            raise ValueError('Reserve the full predetermined experiment group before sampling')
        value = super().reserve(phase, requests, seconds_left=seconds_left)
        self.event('reserve_whole_group_before_draw')
        return value

    def request(self):
        super().request()
        self.event('consume_reserved_request_before_backend')

    def finish(self):
        super().finish()
        self.event('group_completed')

    def fail(self):
        super().fail()
        self.event('terminal_failure_no_retry')


class Counters:
    def __init__(self):
        self.values = {'Executor_requests': 0, 'Proposer_teacher_forwards': 0,
                       'parameter_backwards': 0, 'updates': 0, 'Executor_output_tokens': 0,
                       'root_forwards': 0, 'root_fed_tokens': 0}

    def add(self, key, n=1):
        if type(n) is not int or n < 0 or key not in self.values or self.values[key]+n > CAPS[key]:
            raise RuntimeError('Budget counter cap: '+key)
        self.values[key] += n


def gradient_gate(a, b):
    if len(a) != len(b) or not a or any(not math.isfinite(x) for x in list(a)+list(b)):
        raise RuntimeError('Gradient layout/finite gate')
    n2 = sum(x*x for x in a)
    m2 = sum(x*x for x in b)
    if n2 <= 0 or m2 <= 0:
        raise RuntimeError('Zero reference gradient at first informative group')
    relative = math.sqrt(sum((x-y)**2 for x, y in zip(a, b))/n2)
    cosine = sum(x*y for x, y in zip(a, b))/math.sqrt(n2*m2)
    return {'relative_l2': relative, 'cosine': cosine,
            'passed': relative <= 1e-3 and cosine >= .999999}
