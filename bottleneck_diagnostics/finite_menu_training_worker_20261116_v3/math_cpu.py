"""Exact score-gradient expectations for ordered distinct-pair correction."""
import itertools
import json
import math
import os
from pathlib import Path
import random
import time
import sys

B = Path(__file__).resolve().parent
sys.path.insert(0, str(B))
from fm_common import read, save
from menu_policy import cache
from distinct_pair import joint_probabilities, sample_distinct_pair


def main():
    started = time.monotonic()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    energy_cases = [([0., 0., 0.], [0., 0., 0.]),
                    ([0., 1., -1.], [2., -1., .5]),
                    ([-1.72592031955719, -.226048246026039, -3.72592735290527],
                     [-.011202672496438, -4.51157474517822, -8.88621044158936]),
                    ([-5., 0., -5.], [0., -4., -9.])]
    max_bias = 0.; max_uncorrected_bias = 0.; max_variance_excess = 0.; count = 0
    corrected_variance_sum = iid_variance_sum = 0.
    for energies in energy_cases:
        c = cache(energies, context_sha256='a'*64, parameter_sha256='b'*64, completion_sha256='c'*64)
        p = joint_probabilities(c)
        scores = [[float(k == i//3)-c['probabilities'][0][k] for k in range(3)]+
                  [float(k == i%3)-c['probabilities'][1][k] for k in range(3)] for i in range(9)]
        rng = random.Random(42)
        for _ in range(100):
            actions, proposal = sample_distinct_pair(c, rng)
            assert actions[0] != actions[1] and proposal['random_draws'] == 2 and proposal['rejection_draws'] == 0
            i, j = proposal['first_joint_index'], proposal['second_joint_index']
            assert abs(proposal['ordered_pair_proposal_probability']*proposal['detached_importance_weight']-p[i]*p[j]) <= 1e-14
        assert abs(sum(p[i]*p[j]/(1-p[i]) for i in range(9) for j in range(9) if i != j)-1) <= 1e-12
        for reward in itertools.product((0., 1.), repeat=9):
            true = [sum(p[i]*reward[i]*scores[i][k] for i in range(9)) for k in range(6)]
            corrected = [0.]*6; uncorrected = [0.]*6
            second_iid = second_corrected = 0.
            for i in range(9):
                for j in range(9):
                    if i == j:
                        continue
                    q, w = p[i]*p[j]/(1-p[i]), 1-p[i]
                    h = [.5*(reward[i]-reward[j])*(scores[i][k]-scores[j][k]) for k in range(6)]
                    for k in range(6):
                        corrected[k] += q*w*h[k]
                        uncorrected[k] += q*h[k]
                    square = sum(x*x for x in h)
                    second_iid += p[i]*p[j]*square
                    second_corrected += q*w*w*square
            bias = max(abs(x-y) for x, y in zip(corrected, true))
            max_bias = max(max_bias, bias)
            max_uncorrected_bias = max(max_uncorrected_bias, max(abs(x-y) for x, y in zip(uncorrected, true)))
            max_variance_excess = max(max_variance_excess, second_corrected-second_iid)
            assert bias <= 1e-12 and second_corrected-second_iid <= 1e-12
            norm2 = sum(x*x for x in true)
            corrected_variance_sum += second_corrected-norm2
            iid_variance_sum += second_iid-norm2
            count += 1
    singular = {'probabilities': [[1., 0., 0.], [1., 0., 0.]]}
    try:
        sample_distinct_pair(singular, random.Random(42))
    except ValueError:
        pass
    else:
        raise AssertionError('Degenerate proposal did not stop')
    assert not any(k in sys.modules for k in ('torch', 'transformers', 'peft', 'bitsandbytes'))
    result = {'status': 'PASS_EXACT_DISTINCT_PAIR_TARGET_GRADIENT_AND_VARIANCE_CPU', 'binary_reward_tables': count,
              'energy_cases': 4, 'ordered_pairs_per_table': 72, 'parameter_logits': 6,
              'maximum_gradient_bias': max_bias, 'maximum_uncorrected_gradient_bias': max_uncorrected_bias,
              'maximum_corrected_minus_IID_trace_variance': max_variance_excess,
              'mean_corrected_trace_variance': corrected_variance_sum/count,
              'mean_IID_trace_variance': iid_variance_sum/count,
              'interpretation': 'Exact finite-bandit score estimator only; not Qwen gradient variance or a learning result.',
              'new_model_loads': 0, 'GPU_operations': 0, 'actual_updates': 0,
              'seconds': time.monotonic()-started}
    save(B/'MATH_CPU_RESULTS.json', result)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
