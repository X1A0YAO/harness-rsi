"""Fixed finite proposal with exact off-policy correction; no rejection sampling."""
import math
import random

NUM_TRAIN_GROUPS = 15


def joint_probabilities(behavior):
    ps, pr = behavior['probabilities']
    values = [ps[d]*pr[r] for d in range(3) for r in range(3)]
    if any(not math.isfinite(p) or p < 0 for p in values) or abs(sum(values)-1) > 1e-12:
        raise ValueError('Finite normalized joint target policy required')
    return values


def draw(values, rng):
    u, cumulative = rng.random(), 0.
    for i, p in enumerate(values):
        cumulative += p
        if u < cumulative:
            return i
    if abs(cumulative-1) > 1e-12:
        raise ValueError('Proposal probability conservation')
    return len(values)-1


def sample_distinct_pair(behavior, rng):
    if type(rng) is not random.Random:
        raise TypeError('Owned CPU RNG required')
    p = joint_probabilities(behavior)
    i = draw(p, rng)
    remaining = math.fsum(v for j, v in enumerate(p) if j != i)
    weight = 1-p[i]
    if not remaining > 0 or not weight > 0 or abs(remaining-weight) > 1e-12:
        raise ValueError('Degenerate target policy; no fallback or resampling')
    indices = [j for j in range(9) if j != i]
    q = [p[j]/remaining for j in indices]
    j = indices[draw(q, rng)]
    if i == j:
        raise AssertionError('Distinct proposal violated')
    return ((i//3, i%3), (j//3, j%3)), {
        'target_joint_probabilities': p, 'proposal_kind': 'ORDERED_PI_THEN_PI_EXCLUDING_FIRST',
        'first_joint_index': i, 'second_joint_index': j,
        'first_probability': p[i], 'second_conditional_probability': p[j]/remaining,
        'ordered_pair_proposal_probability': p[i]*p[j]/remaining,
        'detached_importance_weight': weight, 'random_draws': 2, 'rejection_draws': 0}


def gate_rows(data, schedule):
    ids = list(schedule[0]['support_ids'])
    by_id = {r['id']: r for r in data['train_development']}
    rows = [dict(task_id=key, question=by_id[key]['question'],
                 parent_final='[NUMERICAL_GATE_TEST_ONLY_NOT_AN_EXECUTOR_OUTPUT]', strict=False, correct=False) for key in ids]
    return ids, rows
