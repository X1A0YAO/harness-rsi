"""Finite-menu on-policy RLOO definitions; imports neither torch nor model packages."""
import hashlib
import json
import math
import random

OPS = (('DRAFT_BASE', 'DRAFT_QUANTITIES', 'DRAFT_EQUATION'),
       ('REVIEW_BASE', 'REVIEW_RECOMPUTE', 'REVIEW_UNITS'))
CAPS = {'seed': 42, 'model_loads': 1, 'tokenizer_loads': 1, 'sample_groups': 16,
        'Executor_requests': 232, 'Proposer_teacher_forwards': 212, 'parameter_backwards': 17,
        'updates': 16, 'Executor_output_tokens': 66816, 'root_forwards': 67028,
        'root_fed_tokens': 976128, 'wall_seconds': 3600, 'cleanup_seconds': 30,
        'artifact_bytes': 512 * 1024**2}


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def log_probs(energies):
    if len(energies) != 3 or any(type(x) not in (int, float) or not math.isfinite(x) for x in energies):
        raise ValueError('Three finite canonical sequence energies')
    mx = max(energies)
    logden = mx + math.log(sum(math.exp(x - mx) for x in energies))
    return [x - logden for x in energies]


def cache(energies, *, context_sha256, parameter_sha256, completion_sha256):
    if len(energies) != 2:
        raise ValueError('Two independently normalized slots')
    values = [[float(x) for x in slot] for slot in energies]
    logs = [log_probs(slot) for slot in values]
    record = {'energies': values, 'log_probs': logs,
              'probabilities': [[math.exp(x) for x in slot] for slot in logs],
              'context_sha256': context_sha256, 'parameter_sha256': parameter_sha256,
              'completion_sha256': completion_sha256, 'policy_kind': 'CANONICAL_ID_PLUS_EOS_RAW_SEQUENCE_ENERGY_SOFTMAX'}
    return json.loads(json.dumps(record, allow_nan=False))


def validate_cache(record, *, context_sha256, parameter_sha256, completion_sha256):
    expected = cache(record['energies'], context_sha256=context_sha256,
                     parameter_sha256=parameter_sha256, completion_sha256=completion_sha256)
    if record != expected:
        raise ValueError('Stale, tampered, or differently bound behavior cache')


def sample_pair(record, rng):
    if type(rng) is not random.Random:
        raise TypeError('Owned CPU RNG required')
    def draw(slot):
        u, cumulative = rng.random(), 0.0
        for a, p in enumerate(record['probabilities'][slot]):
            cumulative += p
            if u < cumulative:
                return a
        if abs(cumulative - 1) > 1e-12:
            raise ValueError('Probability conservation')
        return 2
    return tuple(tuple(draw(s) for s in range(2)) for _ in range(2))


def coefficients(actions, rewards):
    if len(actions) != 2 or any(len(a) != 2 or any(type(x) is not int or not 0 <= x < 3 for x in a) for a in actions):
        raise ValueError('Two joint actions, each with two three-way components')
    if len(rewards) != 2 or any(type(x) not in (int, float) or not math.isfinite(x) or not 0 <= x <= 1 for x in rewards):
        raise ValueError('Two detached strict mean rewards in [0,1]')
    advantage = rewards[0] - rewards[1]
    result = {}
    for i, action in enumerate(actions):
        weight = -0.5 * (advantage if i == 0 else -advantage)
        for slot, opcode in enumerate(action):
            key = (slot, opcode)
            result[key] = result.get(key, 0.0) + weight
    return {key: value for key, value in result.items() if value != 0}


def objective(energies, actions, rewards):
    # Exact cancellation of slot log-normalizers, not a sampled-softmax approximation.
    terms = coefficients(actions, rewards)
    return sum(coef * energies[slot][action] for (slot, action), coef in terms.items())


def normalized_objective(energies, actions, rewards):
    logs = [log_probs(row) for row in energies]
    advantage = rewards[0] - rewards[1]
    return -0.5 * advantage * sum(logs[s][actions[0][s]] - logs[s][actions[1][s]] for s in range(2))


def diagnostics(record):
    return {'entropy_by_slot': [-sum(p * lp for p, lp in zip(ps, ls))
                                for ps, ls in zip(record['probabilities'], record['log_probs'])],
            'argmax_actions': [max(range(3), key=lambda a: (row[a], -a)) for row in record['energies']]}


def kl(after, before):
    return sum(p * (lp - oldlp) for ps, ls, olds in zip(after['probabilities'], after['log_probs'], before['log_probs'])
               for p, lp, oldlp in zip(ps, ls, olds))


def budget_check():
    counts = {'train_parent': 8, 'train_reward': 16 * 2 * 2, 'eval_parent': 4, 'eval_query': 5 * 8}
    assert sum(counts.values()) * 2 == CAPS['Executor_requests']
    assert 16 * 6 + 16 * 4 + 4 + 4 * 2 * 6 == CAPS['Proposer_teacher_forwards']
    assert 16 + 1 == CAPS['parameter_backwards']
    assert sum(counts.values()) * (512 + 64) == CAPS['Executor_output_tokens']
    assert CAPS['Proposer_teacher_forwards'] + CAPS['Executor_output_tokens'] == CAPS['root_forwards']
    assert CAPS['Executor_requests'] * 2048 + CAPS['Executor_output_tokens'] + CAPS['Proposer_teacher_forwards'] * 2048 == CAPS['root_fed_tokens']
    return counts
