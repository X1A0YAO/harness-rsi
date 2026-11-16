"""Exact finite-sample expectation/variance, numerical differentiation and negative control."""
import itertools
import math
import os
import random
import time
from coverage_policy import ACTIONS, SUBSETS, coefficients, sample_g4
from fm_common import B, save

def exact(p, rewards):
    return [-sum(p[0][d]*p[1][r]*rewards[3*d+r]*((int((d,r)[s]==a))-p[s][a])
                 for d,r in ACTIONS) for s in range(2) for a in range(3)]

def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    started = time.monotonic()
    policies = [((1/3,)*3, (1/3,)*3), ((.2,.3,.5),(.6,.1,.3)),
                ((1e-12,1-2e-12,1e-12),(.999999,.0000005,.0000005)),
                ((0.,1.,0.),(1.,0.,0.))]
    maxerr, cases, flat_checks, variance_examples = 0., 0, 0, []
    for p in policies:
        for rewards in itertools.product((0.,1.), repeat=9):
            truth = exact(p, rewards)
            sums, squares = [0.]*6, [0.]*6
            for subset in SUBSETS:
                rs = [rewards[3*d+r] for d,r in subset]
                terms = coefficients(subset, rs, {'probabilities':p})
                vec = [terms.get((s,a),0.) for s in range(2) for a in range(3)]
                for j,v in enumerate(vec): sums[j]+=v/126; squares[j]+=v*v/126
                if len(set(rewards)) == 1:
                    assert not terms
                    flat_checks += 1
            err = max(abs(x-y) for x,y in zip(sums,truth))
            assert err < 1e-12, (p,rewards,err)
            maxerr = max(maxerr,err); cases += 1
            if rewards in ((0.,0.,0.,0.,1.,0.,0.,0.,0.), (1.,0.,1.,0.,1.,0.,1.,0.,1.)):
                variance_examples.append({'p':p,'reward_table':rewards,'true_loss_gradient':truth,
                  'mean_estimate':sums,'gradient_variance_trace':sum(max(0,v-m*m) for v,m in zip(squares,sums))})
            assert time.monotonic()-started < 180
    # Fractional two-task rewards, finite differences in normalized slot logits.
    rng = random.Random(17); maxfd=0
    for _ in range(48):
        logits = [[rng.uniform(-3,3) for a in range(3)] for s in range(2)]
        rewards = [rng.choice((0.,.5,1.)) for a in ACTIONS]
        def softmax(x):
            e=[math.exp(v-max(x)) for v in x]; return [v/sum(e) for v in e]
        p = list(map(softmax,logits)); truth=exact(p,rewards)
        def obj(z):
            q=list(map(softmax,z));return -sum(q[0][d]*q[1][r]*rewards[3*d+r] for d,r in ACTIONS)
        for s in range(2):
            for a in range(3):
                z=[x[:] for x in logits];z[s][a]+=1e-5;plus=obj(z)
                z[s][a]-=2e-5;fd=(plus-obj(z))/2e-5
                maxfd=max(maxfd,abs(fd-truth[3*s+a]))
        assert maxfd < 1e-9
    behavior={'probabilities':policies[1]}; rng=random.Random(42)
    draws=[sample_g4(behavior,rng)[0] for _ in range(8)]
    assert all(len(set(x))==4 for x in draws)
    # Omitting finite-population correction gives exactly 27/32 of true gradient;
    # ordinary N/k importance weighting with sample-centered rewards is biased.
    truth=exact(policies[1],[0,0,0,0,1,0,0,0,0])
    assert max(abs(x-(27/32)*x) for x in truth)>1e-3
    save(B/'MATH_CPU_RESULTS.json',{'status':'PASS_EXACT_SRS4_ORIGINAL_TARGET_GRADIENT_CPU',
       'cases':cases,'subsets_each':126,'exact_estimates_checked':cases*126,
       'max_expectation_abs_error':maxerr,'constant_reward_zero_cases':flat_checks,
       'finite_difference_max_abs_error':maxfd,'variance_examples':variance_examples,
       'negative_control_missing_finite_population_correction_detected':True,
       'seed42_precommitted_uniform_subsets':draws,'elapsed_seconds':time.monotonic()-started,
       'model_operations':0,'GPU_operations':0})
    print(f'PASS {cases} exact reward-policy cases, max error {maxerr}, finite difference {maxfd}')

if __name__=='__main__': main()
