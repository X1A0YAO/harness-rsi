"""Pure-CPU schedule, role access, and whole-group budget reservation."""
import copy
import hashlib
import math

from menu_policy import CAPS, digest


def training_schedule(ids):
    if len(ids) != 8 or len(set(ids)) != 8:
        raise ValueError('Exactly eight training development tasks')
    rows = []
    for group in range(16):
        ranked = sorted(ids, key=lambda key: hashlib.sha256(f'42|group={group}|{key}'.encode()).hexdigest())
        rows.append({'group': group, 'support_ids': ranked[:2], 'reward_ids': ranked[2:4]})
    return rows


def evaluation_episodes(support, query):
    if len(support) != 4 or len(query) != 8 or len(set(support + query)) != 12:
        raise ValueError('Four support and eight distinct query tasks')
    return [{'episode': i, 'support_ids': support[2*i:2*i+2], 'query_ids': query[4*i:4*i+4]} for i in range(2)]


def feedback_payload(rows, support_ids, *, masked):
    if len(rows) != 2 or [r['task_id'] for r in rows] != list(support_ids):
        raise PermissionError('Only ordered two-task support feedback')
    expected = {'task_id', 'question', 'parent_final', 'strict', 'correct'}
    if any(set(r) != expected or type(r['strict']) is not bool or type(r['correct']) is not bool for r in rows):
        raise ValueError('Closed support schema; no extra answer/reward/query fields')
    return [{'task_id': r['task_id'], 'question': r['question'],
             'parent_final': '[MASKED]' if masked else r['parent_final'],
             'strict': '[MASKED]' if masked else r['strict'],
             'correct': '[MASKED]' if masked else r['correct']} for r in copy.deepcopy(rows)]


class Access:
    def __init__(self, train_ids, support_ids, query_ids):
        all_ids = train_ids + support_ids + query_ids
        if len(train_ids) != 8 or len(support_ids) != 4 or len(query_ids) != 8 or len(set(all_ids)) != 20:
            raise ValueError('Closed disjoint split')
        self.train = frozenset(train_ids)
        self.support = frozenset(support_ids)
        self.query = frozenset(query_ids)
        self.training_sealed = False
        self.updates = 0
        self.sealed_adapter_hash = None

    def allow(self, role, ids):
        ids = tuple(ids)
        if not ids or len(set(ids)) != len(ids):
            raise PermissionError('Nonempty unique task IDs')
        accepted = {'train_parent': self.train, 'train_reward': self.train,
                    'eval_parent': self.support, 'eval_query': self.query}
        if role not in accepted or not set(ids) <= accepted[role]:
            raise PermissionError('Role/ID boundary')
        if role == 'eval_query' and not self.training_sealed:
            raise PermissionError('No outer-query access until terminal adapter is sealed')
        if role.startswith('train_') and self.training_sealed:
            raise PermissionError('No training access after query seal')

    def step(self):
        if self.training_sealed or self.updates >= CAPS['updates']:
            raise PermissionError('Update budget or seal')
        self.updates += 1

    def seal(self, adapter_hash):
        if self.training_sealed or not isinstance(adapter_hash, str) or len(adapter_hash) != 64:
            raise PermissionError('One terminal adapter seal')
        self.training_sealed = True
        self.sealed_adapter_hash = adapter_hash


class Reservations:
    """No tail truncation, random-N affordability filtering, or budget reallocation."""
    LIMITS = {'train_parent': 16, 'train_reward': 128, 'eval_parent': 8, 'eval_query': 80}
    def __init__(self):
        self.used = {k: 0 for k in self.LIMITS}
        self.reserved = {k: 0 for k in self.LIMITS}
        self.ticket = None
        self.stopped = False

    def reserve(self, phase, requests, *, seconds_left):
        if self.stopped or self.ticket is not None or phase not in self.LIMITS:
            raise PermissionError('Terminal/overlapping/unknown reservation')
        if type(requests) is not int or requests <= 0 or requests % 2 or not math.isfinite(seconds_left) or seconds_left <= 30:
            raise ValueError('Reserve complete pipelines before drawing, with closeout time')
        if self.used[phase] + self.reserved[phase] + requests > self.LIMITS[phase]:
            raise PermissionError('No overspend or phase-budget transfer')
        self.reserved[phase] += requests
        self.ticket = {'phase': phase, 'remaining': requests, 'original': requests}
        return digest({'ticket': self.ticket, 'used': self.used})

    def request(self):
        if self.stopped or self.ticket is None or self.ticket['remaining'] <= 0:
            raise PermissionError('Unreserved request forbidden')
        phase = self.ticket['phase']
        self.ticket['remaining'] -= 1
        self.reserved[phase] -= 1
        self.used[phase] += 1

    def finish(self):
        if self.stopped or self.ticket is None or self.ticket['remaining']:
            raise PermissionError('Incomplete group; do not normalize a partial sample')
        self.ticket = None

    def fail(self):
        self.stopped = True
