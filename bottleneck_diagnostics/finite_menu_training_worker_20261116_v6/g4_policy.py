"""Four IID factorized-policy samples and their matched leave-one-out loss."""
import math
import random

NUM_TRAIN_GROUPS = 8
GROUP_SIZE = 4


def draw(slot, rng):
    u, cumulative = rng.random(), 0.
    for action, p in enumerate(slot):
        cumulative += p
        if u < cumulative:
            return action
    if abs(cumulative-1) > 1e-12:
        raise ValueError('Probability conservation')
    return 2


def sample_g4(behavior, rng):
    if type(rng) is not random.Random:
        raise TypeError('Owned CPU RNG required')
    probabilities = behavior['probabilities']
    if len(probabilities) != 2 or any(len(slot) != 3 or any(not math.isfinite(p) or p < 0 for p in slot)
           or abs(sum(slot)-1) > 1e-12 for slot in probabilities):
        raise ValueError('Two normalized three-action slots')
    actions = tuple(tuple(draw(probabilities[s], rng) for s in range(2)) for _ in range(4))
    unique = len(set(actions))
    return actions, {'proposal_kind': 'FOUR_IID_FACTORISED_TARGET_POLICY_WITH_REPLACEMENT',
                     'random_draws': 8, 'rejection_draws': 0, 'unique_joint_actions': unique,
                     'duplicate_fraction': 1-unique/4, 'importance_correction': 'NONE_IID_TARGET_SAMPLES'}


def validate(actions, rewards):
    if len(actions) != 4 or any(len(a) != 2 or any(type(x) is not int or not 0 <= x < 3 for x in a) for a in actions):
        raise ValueError('Exactly four two-slot actions required')
    if len(rewards) != 4 or any(type(r) not in (int, float) or r not in (0., .5, 1.) for r in rewards):
        raise ValueError('Four unchanged two-task strict mean rewards in {0,.5,1}')


def advantages_g4(rewards):
    if len(rewards) != 4:
        raise ValueError('G4 required')
    return [(4*r-sum(rewards))/3 for r in rewards]


def coefficients_g4(actions, rewards):
    """Integer energy numerators: loss = sum(numerator*energy)/24."""
    validate(actions, rewards)
    wins = [int(2*r) for r in rewards]
    total = sum(wins)
    terms = {}
    for action, k in zip(actions, wins):
        numerator = -(4*k-total)
        for slot, a in enumerate(action):
            terms[slot, a] = terms.get((slot, a), 0)+numerator
    assert all(sum(v for (s, _), v in terms.items() if s == slot) == 0 for slot in range(2))
    return {key: value for key, value in terms.items() if value}


def selected_loss_g4(energies, actions, rewards):
    terms = coefficients_g4(actions, rewards)
    if not terms:
        if not energies:
            raise ValueError('Zero-credit backward requires an anchored scalar')
        return next(iter(energies.values()))*0
    if set(energies) != set(terms):
        raise ValueError('Exactly the selected nonzero energy numerators required')
    return energy_linear_form(energies, terms)


def energy_linear_form(energies, numerators):
    if not numerators or set(energies) != set(numerators) or any(type(n) is not int for n in numerators.values()):
        raise ValueError('Same nonempty keys and integer numerator coefficients required')
    return sum(n*energies[key] for key, n in numerators.items())/24


def objective_g4(energies, actions, rewards):
    return sum(n*energies[s][a] for (s, a), n in coefficients_g4(actions, rewards).items())/24


def gate_rows(data, schedule):
    ids = list(schedule[0]['support_ids'])
    by_id = {r['id']: r for r in data['train_development']}
    return ids, [dict(task_id=k, question=by_id[k]['question'],
                     parent_final='[NUMERICAL_GATE_TEST_ONLY_NOT_AN_EXECUTOR_OUTPUT]',
                     strict=False, correct=False) for k in ids]
