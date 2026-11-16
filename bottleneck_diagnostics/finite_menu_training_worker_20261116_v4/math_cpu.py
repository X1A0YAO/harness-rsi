"""Exact multinomial enumeration of the IID G4 leave-one-out score estimator."""
import collections
import itertools
import json
import math
import os
from pathlib import Path
import random
import sys
import time

B = Path(__file__).resolve().parent
sys.path.insert(0, str(B))
from fm_common import save
from menu_policy import cache
from g4_policy import coefficients_g4, advantages_g4, objective_g4, sample_g4


def main():
    started = time.monotonic()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    energies_cases = [([0., 0., 0.], [0., 0., 0.]), ([0., 1., -1.], [2., -1., .5]),
                      ([-1.72592031955719, -.226048246026039, -3.72592735290527], [-.011202672496438, -4.51157474517822, -8.88621044158936]),
                      ([-5., 0., -5.], [0., -4., -9.])]
    multisets = []
    for group in itertools.combinations_with_replacement(range(9), 4):
        counts = collections.Counter(group)
        multiplicity = 24//math.prod(math.factorial(n) for n in counts.values())
        multisets.append((counts, multiplicity))
    assert len(multisets) == 495 and sum(m for _, m in multisets) == 9**4
    max_bias = 0.; cases = 0; direct_cases = 0; max_direct_error = 0.
    for energy in energies_cases:
        c = cache(energy, context_sha256='a'*64, parameter_sha256='b'*64, completion_sha256='c'*64)
        p = [c['probabilities'][0][i//3]*c['probabilities'][1][i%3] for i in range(9)]
        weighted_groups = [(counts, multiplicity*math.prod(p[i]**n for i, n in counts.items())) for counts, multiplicity in multisets]
        assert abs(sum(prob for _, prob in weighted_groups)-1) <= 1e-12
        scores = [[float(k == i//3)-c['probabilities'][0][k] for k in range(3)]+
                  [float(k == i%3)-c['probabilities'][1][k] for k in range(3)] for i in range(9)]
        for reward in itertools.product((0., 1.), repeat=9):
            true = [sum(p[i]*reward[i]*scores[i][k] for i in range(9)) for k in range(6)]
            expected = [0.]*6
            for counts, probability in weighted_groups:
                total = sum(n*reward[i] for i, n in counts.items())
                # Sum coefficients is zero; log-normalizer score terms cancel exactly.
                for i, n in counts.items():
                    coefficient = n*(4*reward[i]-total)/12
                    expected[i//3] += probability*coefficient
                    expected[3+i%3] += probability*coefficient
            error = max(abs(x-y) for x, y in zip(expected, true))
            assert error <= 1e-12
            max_bias = max(max_bias, error); cases += 1
        rng = random.Random(42)
        for _ in range(100):
            actions, proposal = sample_g4(c, rng)
            assert len(actions) == 4 and proposal['random_draws'] == 8 and proposal['rejection_draws'] == 0
            assert proposal['unique_joint_actions'] == len(set(actions))
            for reward in ((0., 0., 0., 0.), (1., 0., .5, 1.), (0., .5, 1., 0.)):
                terms = coefficients_g4(actions, reward)
                assert all(sum(n for (s, _), n in terms.items() if s == slot) == 0 for slot in range(2))
                adv = advantages_g4(reward)
                normalized = -sum(a*sum(c['log_probs'][s][action[s]] for s in range(2)) for a, action in zip(adv, actions))/4
                error = abs(objective_g4(energy, actions, reward)-normalized)
                assert error <= 1e-12
                max_direct_error = max(max_direct_error, error); direct_cases += 1
    all_same = ((0, 0),)*4
    assert coefficients_g4(all_same, (1., 1., 1., 1.)) == {}
    assert advantages_g4((1., 1., 1., 1.)) == [0., 0., 0., 0.]
    try:
        coefficients_g4(((0, 0), (1, 0)), (1., 0.))
    except ValueError:
        pass
    else:
        raise AssertionError('G2 input accepted by G4 estimator')
    assert not any(k in sys.modules for k in ('torch', 'transformers', 'peft', 'bitsandbytes'))
    result = {'status': 'PASS_EXACT_IID_G4_LOO_ORIGINAL_TARGET_GRADIENT_CPU', 'reward_policy_cases': cases,
              'energy_cases': 4, 'binary_reward_tables_per_policy': 512, 'ordered_groups_per_table': 9**4,
              'exact_multinomial_groups_per_table': 495, 'maximum_gradient_bias': max_bias,
              'normalized_direct_loss_cases': direct_cases, 'maximum_normalized_direct_loss_error': max_direct_error,
              'IID_with_replacement': True, 'forced_distinct': False, 'temperature_modified': False,
              'GPU_operations': 0, 'model_loads': 0, 'actual_updates': 0,
              'limitation': 'Finite bandit/logit-gradient identities, not actual Qwen learning or gradient stability.',
              'seconds': time.monotonic()-started}
    save(B/'MATH_CPU_RESULTS.json', result)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
