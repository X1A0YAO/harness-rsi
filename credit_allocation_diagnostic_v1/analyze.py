"""Finite CPU-only component-allocation bound. No numpy/torch/model imports."""
import hashlib
import itertools
import json
import math
import platform
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
sys.path.insert(0, str(ROOT))
from harness_rsi_4060_smoke import reward as original_reward

STATES = list(itertools.product((0, 1), repeat=2))
ACTIONS = STATES
G = 4
METHODS = ('O', 'F', 'S', 'S_fixed_oracle', 'S_parent_oracle')
reward_calls = 0


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reward(state, action):
    global reward_calls
    reward_calls += 1
    return original_reward(state, action)


def moments(items):
    assert abs(sum(w for w, _ in items) - 1) < 1e-12
    mean = [sum(w * v[j] for w, v in items) for j in range(2)]
    cov = [[sum(w * (v[j] - mean[j]) * (v[k] - mean[k]) for w, v in items)
            for k in range(2)] for j in range(2)]
    return mean, cov


def trace(c):
    return c[0][0] + c[1][1]


def psd(c):
    assert c[0][0] >= -1e-12 and c[1][1] >= -1e-12
    assert abs(c[0][1] - c[1][0]) < 1e-12
    assert c[0][0] * c[1][1] - c[0][1] ** 2 >= -1e-12


def optimal(norms):
    # All archived points are interior and have nonzero deletion effects.
    assert min(norms) > 0
    return [n / sum(norms) for n in norms]


def run():
    start = time.monotonic()
    assert not (BASE / 'results.json').exists(), 'Never overwrite completed results'
    pp = ROOT / 'round3_credit_assignment/policy_points.json'
    ep = ROOT / 'round3_credit_assignment/gradient_exact.json'
    points = json.loads(pp.read_text())
    archived = json.loads(ep.read_text())
    assert len(points['policies']) == 7
    sources = [pp, ep, ROOT / 'harness_rsi_4060_smoke.py',
               ROOT / 'round3_credit_assignment/estimators.py',
               ROOT / 'round3_credit_assignment/gradient_oracle.py',
               BASE / 'PLAN.md', Path(__file__).resolve()]
    for row in points['provenance']:
        cache = ROOT / row['cache']
        assert sha(cache) == row['cache_sha256']
        data = json.loads(cache.read_text())
        states = data['initial' if row['policy'] == 'initial' else 'final']['states']
        assert [s['probabilities'] for s in states] == points['policies'][row['policy']]
        sources.append(cache)
    before = {str(p.relative_to(ROOT)): sha(p) for p in sources}
    rows, aggregates = [], []
    max_archive_error = max_bias = max_fd = max_grid_gap = 0.0
    groups_count = parents_count = 0
    for name, policies in points['policies'].items():
        local = []
        for state, p in zip(STATES, policies):
            assert len(p) == 2 and all(len(x) == 2 and min(x) > 0 and abs(sum(x)-1) < 1e-12 for x in p)
            targets = (state[0] ^ state[1], 1 - state[1])
            q = [p[j][targets[j]] for j in range(2)]
            oracle = [(2*targets[j]-1)*q[j]*(1-q[j])*(.7+.25*q[1-j]) for j in range(2)]
            z = [math.log(x[1]/x[0]) for x in p]
            def objective(logits):
                pp1 = [1 / (1 + math.exp(-a)) for a in logits]
                qq = [pp1[j] if targets[j] else 1-pp1[j] for j in range(2)]
                return .7*(qq[0]+qq[1])-.7+.25*qq[0]*qq[1]
            for j in range(2):
                up, dn = z[:], z[:]
                up[j] += 1e-5; dn[j] -= 1e-5
                err = abs((objective(up)-objective(dn))/2e-5-oracle[j])
                max_fd = max(max_fd, err)
                assert err < 2e-10
            parents = []
            for a in ACTIONS:
                parents_count += 1
                w = p[0][a[0]] * p[1][a[1]]
                r = reward(state, a)
                h = []
                for j in range(2):
                    deletion = list(a); deletion[j] = None
                    delta = r - reward(state, tuple(deletion))
                    closed_delta = (.35 if a[j] == targets[j] else -.35) + .25 * (a == targets)
                    assert abs(delta - closed_delta) < 1e-14
                    h.append((a[j] - p[j][1]) * delta)
                parents.append({'actions': a, 'weight': w, 'reward': r, 'h': h,
                                'oracle_selection': optimal([abs(v) for v in h])})
            second = [sum(x['weight']*x['h'][j]**2 for x in parents) for j in range(2)]
            fixed_p = optimal([math.sqrt(v) for v in second])
            # Cauchy-Schwarz objective minimum and finite-grid independent check.
            fixed_min = sum(math.sqrt(v) for v in second)**2
            assert abs(sum(second[j]/fixed_p[j] for j in range(2))-fixed_min) < 1e-13
            grid_min = min(second[0]/(k/1000)+second[1]/(1-k/1000) for k in range(1,1000))
            assert grid_min >= fixed_min - 1e-13
            max_grid_gap = max(max_grid_gap, grid_min-fixed_min)
            distributions = {'F': [(x['weight'], x['h']) for x in parents]}
            selections = {}
            for method in ('S', 'S_fixed_oracle', 'S_parent_oracle'):
                dist = []
                extra = [[0.0]*2 for _ in range(2)]
                for x in parents:
                    h, w = x['h'], x['weight']
                    probs = [.5, .5] if method == 'S' else fixed_p if method == 'S_fixed_oracle' else x['oracle_selection']
                    conditional = []
                    for j in range(2):
                        v = [0.0, 0.0]; v[j] = h[j] / probs[j]
                        dist.append((w*probs[j], v)); conditional.append((probs[j], v))
                    cm, cc = moments(conditional)
                    assert max(abs(cm[j]-h[j]) for j in range(2)) < 1e-13
                    psd(cc)
                    for j,k in itertools.product(range(2), repeat=2):
                        extra[j][k] += w * cc[j][k] / G
                    if method == 'S_parent_oracle':
                        assert abs(trace(cc)-2*abs(h[0]*h[1])) < 1e-13
                        optimum = sum(abs(v) for v in h)**2
                        assert abs(sum(h[j]**2/probs[j] for j in range(2))-optimum) < 1e-13
                        assert min(h[0]**2/(k/1000)+h[1]**2/(1-k/1000) for k in range(1,1000)) >= optimum-1e-13
                distributions[method] = dist
                selections[method] = extra
            records = {}
            for method, dist in distributions.items():
                mean, covariance = moments(dist)
                covariance = [[v/G for v in row] for row in covariance]
                psd(covariance)
                records[method] = {'mean': mean, 'covariance': covariance, 'trace': trace(covariance)}
            # Independent G=4 Outcome-RLOO enumeration: do not assume IID per-parent baselines.
            odist = []
            for group in itertools.product(range(4), repeat=G):
                groups_count += 1
                bundle = [parents[k] for k in group]
                returns = [x['reward'] for x in bundle]
                v = [sum((x['actions'][j]-p[j][1])*(x['reward']-(sum(returns)-x['reward'])/(G-1))
                         for x in bundle)/G for j in range(2)]
                odist.append((math.prod(x['weight'] for x in bundle), v))
            om, oc = moments(odist)
            psd(oc)
            records['O'] = {'mean': om, 'covariance': oc, 'trace': trace(oc)}
            for method, rec in records.items():
                max_bias = max(max_bias, max(abs(a-b) for a,b in zip(rec['mean'], oracle)))
                assert max(abs(a-b) for a,b in zip(rec['mean'], oracle)) < 1e-12
                if method in ('O','F','S'):
                    old = next(x for x in archived['per_state'] if x['policy']==name and x['state']==list(state) and x['method']==method)
                    err = max(abs(rec['covariance'][j][k]-old['covariance'][j][k]) for j,k in itertools.product(range(2),repeat=2))
                    max_archive_error = max(max_archive_error, err)
                    assert err < 1e-12
                if method in selections:
                    for j,k in itertools.product(range(2),repeat=2):
                        assert abs(rec['covariance'][j][k]-records['F']['covariance'][j][k]-selections[method][j][k]) < 1e-12
                    psd(selections[method])
            assert records['F']['trace'] <= records['S_parent_oracle']['trace']+1e-12 <= records['S_fixed_oracle']['trace']+2e-12 <= records['S']['trace']+3e-12
            row = {'policy': name, 'state': state, 'oracle': oracle, 'parents': parents,
                   'fixed_oracle_selection': fixed_p, 'methods': records,
                   'selection_covariance': selections}
            rows.append(row); local.append(row)
        mus = [x['oracle'] for x in local]
        mu8 = [v/4 for mu in mus for v in mu]
        state_trace = sum(sum(v*v for v in mu) for mu in mus)/4 - sum(v*v for v in mu8)
        agg = {'policy': name, 'state_selection_trace_8d': state_trace, 'methods': {}}
        for method in METHODS:
            within = sum(x['methods'][method]['trace'] for x in local)/4
            c8 = [[-mu8[j]*mu8[k] for k in range(8)] for j in range(8)]
            for s, row in enumerate(local):
                for j,k in itertools.product(range(2),repeat=2):
                    c8[2*s+j][2*s+k] += (row['methods'][method]['covariance'][j][k]+mus[s][j]*mus[s][k])/4
            joint = sum(c8[j][j] for j in range(8))
            assert abs(joint-within-state_trace) < 1e-12
            cost = 4 if method=='O' else 12 if method=='F' else 8
            agg['methods'][method] = {'within_state_trace': within, 'random_state_trace_8d': joint,
                'random_state_covariance_8d': c8, 'nominal_conditions_per_group': cost,
                'within_trace_times_nominal_cost': within*cost, 'random_trace_times_nominal_cost': joint*cost,
                'oracle_information_acquisition_cost_excluded': 'oracle' in method}
        v = {m: agg['methods'][m]['within_state_trace'] for m in METHODS}
        agg['parent_oracle_reduction_fraction_of_uniform_total'] = (v['S']-v['S_parent_oracle'])/v['S']
        agg['parent_oracle_removed_fraction_of_selection_noise'] = (v['S']-v['S_parent_oracle'])/(v['S']-v['F'])
        agg['parent_oracle_remaining_selection_trace'] = v['S_parent_oracle']-v['F']
        agg['parent_oracle_to_full_trace_ratio'] = v['S_parent_oracle']/v['F']
        aggregates.append(agg)
    assert parents_count == 112 and groups_count == 7168 and reward_calls == 336
    assert before == {str(p.relative_to(ROOT)):sha(p) for p in sources}
    assert 'torch' not in sys.modules
    checks = {'status': 'PASS_EXACT_ALLOCATION_BOUND', 'elapsed_seconds': time.monotonic()-start,
              'python': platform.python_version(), 'source_input_sha256': before,
              'policies': 7, 'state_policy_points': 28, 'single_parents': parents_count,
              'outcome_groups': groups_count, 'deterministic_toy_reward_function_calls': reward_calls,
              'new_executor_calls': 0, 'gpu_calls': 0, 'model_loads': 0, 'training_updates': 0,
              'max_archived_covariance_error': max_archive_error, 'max_mean_error': max_bias,
              'max_finite_difference_error': max_fd, 'max_fixed_grid_minus_optimum': max_grid_gap,
              'oracle_information_cost': 'not measured; nominal cost products are optimistic bounds',
              'scope': 'independent single-component HT selection; logit coordinates before optimizer'}
    assert checks['elapsed_seconds'] < 180
    for filename, obj in [('results.json', {'per_state': rows, 'aggregates': aggregates}), ('VALIDATION.json', checks)]:
        with (BASE/filename).open('x') as f:
            json.dump(obj, f, indent=2)
    print(json.dumps(checks, indent=2))
    for agg in aggregates:
        print(agg['policy'], {m:round(agg['methods'][m]['within_state_trace'],9) for m in METHODS},
              'oracle_reduction',round(agg['parent_oracle_reduction_fraction_of_uniform_total'],6))


if __name__ == '__main__':
    run()
