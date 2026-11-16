"""SRSWOR four of nine, finite-population-corrected original-policy gradient.

For S uniform among the 126 four-subsets, ghat=(8/3) sum_S p_i(R_i-Rbar) grad log p_i.
E[1_i(R_i-Rbar)] = (k-1)/(N-1) (R_i-Rpop).
Since sum_i p_i grad log p_i=0, E[ghat]=grad sum_i p_i R_i.
The returned detached energy coefficients include BOTH slot normalizers.
No IID LOO claim, no reward-dependent resampling, no derivative of behavior q.
"""
import itertools
import math
import random

NUM_TRAIN_GROUPS = 8
ACTIONS = tuple(itertools.product(range(3), repeat=2))
SUBSETS = tuple(itertools.combinations(ACTIONS, 4))

def probabilities(behavior):
    p = behavior['probabilities']
    if len(p) != 2 or any(len(v) != 3 or any(not math.isfinite(x) or x < 0 for x in v)
                         or abs(sum(v)-1) > 1e-12 for v in p):
        raise ValueError('Two normalized finite slot distributions required')
    return p

def sample_g4(behavior, rng):
    probabilities(behavior)
    if type(rng) is not random.Random:
        raise TypeError('Owned CPU Random required')
    # One uniform subset index, no policy/reward-dependent acceptance or retry.
    index = rng.randrange(len(SUBSETS))
    actions = SUBSETS[index]
    return actions, {'proposal_kind': 'UNIFORM_FOUR_SUBSET_OF_NINE', 'subset_index': index,
        'subset_probability': 1/126, 'marginal_inclusion_probability': 4/9,
        'pair_inclusion_probability': 1/6, 'unique_joint_actions': 4,
        'duplicate_fraction': 0, 'reward_dependent_resampling': False,
        'importance_correction': 'finite population (8/3) * p_joint * (R - sample_mean) score'}

def centered_rewards(rewards):
    if len(rewards) != 4 or any(type(r) not in (int, float) or r not in (0, .5, 1) for r in rewards):
        raise ValueError('Four unchanged two-task mean rewards required')
    return [r-sum(rewards)/4 for r in rewards]

def coefficients(actions, rewards, behavior):
    if len(actions) != 4 or len(set(map(tuple, actions))) != 4 or any(tuple(a) not in ACTIONS for a in actions):
        raise ValueError('Exactly four DISTINCT legal joint actions')
    p = probabilities(behavior)
    centered = centered_rewards(rewards)
    weighted = [(8/3)*p[0][a[0]]*p[1][a[1]]*c
                for a, c in zip(actions, centered)]
    total = math.fsum(weighted)
    terms = {(s, a): -(math.fsum(w for x, w in zip(actions, weighted) if x[s] == a)-p[s][a]*total)
             for s in range(2) for a in range(3)}
    if any(not math.isfinite(x) for x in terms.values()):
        raise ValueError('Nonfinite estimator coefficient')
    return {key: value for key, value in terms.items() if value != 0}

def selected_loss(energies, actions, rewards, behavior):
    terms = coefficients(actions, rewards, behavior)
    if not terms or set(energies) != set(terms):
        raise ValueError('Only nonzero task-credit energy keys can enter backward')
    return sum(terms[key]*energies[key] for key in terms)

def objective(energies, actions, rewards, behavior):
    return sum(w*energies[s][a] for (s,a), w in coefficients(actions, rewards, behavior).items())
