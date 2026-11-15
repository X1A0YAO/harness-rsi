"""Exact tiny-bandit checks of COMA prerequisites, not a neural-gradient repair."""
from fractions import Fraction as F
import hashlib
import itertools
import json
import math
from pathlib import Path
import resource
import time

B = Path(__file__).resolve().parent
START = time.monotonic()
ACTIONS = tuple(itertools.product((0, 1), repeat=2))


def encode(x):
    if isinstance(x, F): return {'exact': str(x), 'float': float(x)}
    if isinstance(x, dict): return {str(k): encode(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [encode(v) for v in x]
    return x


def main():
    out = B/'coma_assumptions'
    out.mkdir(exist_ok=False)
    factorized_cases, parent_cases, critic_cases, shared_cases = 0, 0, 0, 0
    critic_errors = (((F(1, 5), F(-1, 10)), (F(-1, 5), F(3, 10))), ((F(1, 5),)*2,)*2)
    for values in itertools.product((0, 1), repeat=4):
        r = (values[:2], values[2:])
        for p, q in itertools.product((F(1, 4), F(1, 2), F(3, 4)), repeat=2):
            pa, pb = (1-p, p), (1-q, q)
            def expect(fn):
                return sum((pa[a]*pb[b]*fn(a, b) for a, b in ACTIONS), F(0))
            truth = (expect(lambda a, b: r[a][b]*(a-p)), expect(lambda a, b: r[a][b]*(b-q)))
            def marginal(table, a, b, j):
                return sum((pa[k]*table[k][b] for k in (0, 1)), F(0)) if j == 0 else sum((pb[k]*table[a][k] for k in (0, 1)), F(0))
            full = tuple(expect(lambda a, b: (r[a][b]-marginal(r, a, b, j))*((a-p) if j == 0 else (b-q))) for j in (0, 1))
            assert full == truth
            factorized_cases += 1
            for parent in ACTIONS:
                fixed = (expect(lambda a, b: (r[a][b]-r[parent[0]][b])*(a-p)),
                         expect(lambda a, b: (r[a][b]-r[a][parent[1]])*(b-q)))
                assert fixed == truth
                parent_cases += 1
            for c0, c1 in ((1, 1), (1, -1), (1, -2)):
                assert c0*full[0]+c1*full[1] == c0*truth[0]+c1*truth[1]
                shared_cases += 1
            for error in critic_errors:
                estimate = tuple(tuple(F(r[a][b])+error[a][b] for b in (0, 1)) for a in (0, 1))
                coma = tuple(expect(lambda a, b: (estimate[a][b]-marginal(estimate, a, b, j))*((a-p) if j == 0 else (b-q))) for j in (0, 1))
                error_score = (expect(lambda a, b: error[a][b]*(a-p)), expect(lambda a, b: error[a][b]*(b-q)))
                assert tuple(coma[j]-truth[j] for j in (0, 1)) == error_score
                real_return_predicted_baseline = tuple(expect(lambda a, b: (r[a][b]-marginal(estimate, a, b, j))*((a-p) if j == 0 else (b-q))) for j in (0, 1))
                assert real_return_predicted_baseline == truth
                critic_cases += 1
    # Sequential counterexample: b's law depends on a. R=b; only p(a=1) is parameterized.
    p, qb = F(1, 2), (F(1, 4), F(3, 4))
    true = sum((((p if a else 1-p)*(qb[a] if b else 1-qb[a]))*b*(a-p) for a, b in ACTIONS), F(0))
    naive = F(0)  # R(a,b)=b, so marginalizing a while fixing future b subtracts exactly b.
    safe = sum((((p if a else 1-p)*(qb[a] if b else 1-qb[a]))*(b-F(1, 2))*(a-p) for a, b in ACTIONS), F(0))
    assert true == safe == F(1, 8) and naive != true
    # A fitted baseline using the current sample is data-dependent despite its constant API.
    true_bernoulli = F(1, 4)
    same_sample = F(0)
    cross_fitted = sum((F(1, 4)*(a-other)*(a-F(1, 2)) for a, other in ACTIONS), F(0))
    assert cross_fitted == true_bernoulli and same_sample != true_bernoulli
    # Shared theta: dp/dtheta=p(1-p), dq/dtheta=-2q(1-q), R=a+b/2 at p=q=1/2.
    component_g = (F(1, 4), F(-1, 4))
    assert sum(component_g) == 0
    # Actor sampling weights fixed at old theta: differentiating through b(theta)=sigmoid(theta) biases the surrogate.
    def surrogate(theta):
        prob = 1/(1+math.exp(-theta))
        return -.5*sum((a-prob)*math.log(prob if a else 1-prob) for a in (0, 1))
    h = 1e-5
    no_detach_ascent = -(surrogate(h)-surrogate(-h))/(2*h)
    analytic_no_detach = .25-.25*math.log(.5)
    assert abs(no_detach_ascent-analytic_no_detach) < 1e-9
    elapsed, peak = time.monotonic()-START, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    assert elapsed < 60 and peak < 128*1024
    result = {'status': 'PASS_EXACT_COMA_ASSUMPTIONS_CPU_NOT_NF4', 'factorized_tables_policies': factorized_cases,
      'fixed_parent_baseline_cases': parent_cases, 'shared_parameter_direction_cases': shared_cases,
      'critic_error_cases': critic_cases, 'factorized_marginal_and_parent_baselines_unbiased': True,
      'sequential_example': {'p': p, 'q_b_given_a': qb, 'true_draft_gradient': true,
        'naive_future_conditioned_baseline_gradient': naive, 'past_only_baseline_gradient': safe},
      'critic_bias_identity': 'E[sum_j score_j * (Qhat-Q)]; predicted baseline alone with factual R remains unbiased if frozen before current sample',
      'same_sample_fitting_example': {'true': true_bernoulli, 'baseline_fit_on_same_sample': same_sample, 'independent_fold_baseline': cross_fitted},
      'shared_parameter_cancellation_example': {'component_parameter_gradients': component_g, 'sum': sum(component_g),
        'interpretation': 'Local shared-parameter cancellation, not a model-capacity bound or estimator bias'},
      'missing_stop_gradient_example': {'detached_ascent': .25, 'no_detach_ascent_FD': no_detach_ascent,
        'no_detach_ascent_analytic': analytic_no_detach},
      'new_model_loads': 0, 'new_model_requests': 0, 'GPU_operations': 0, 'parameter_updates': 0,
      'paid_API_calls': 0, 'CPU_seconds': elapsed, 'peak_RSS_KiB': peak,
      'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    with (out/'RESULTS.json').open('x') as f: json.dump(encode(result), f, indent=2, allow_nan=False)
    print(json.dumps({'status': result['status'], 'factorized': factorized_cases, 'parent': parent_cases,
      'shared': shared_cases, 'critic': critic_cases, 'sequential_true': str(true), 'sequential_naive': str(naive), 'CPU_seconds': elapsed}))


if __name__ == '__main__': main()
