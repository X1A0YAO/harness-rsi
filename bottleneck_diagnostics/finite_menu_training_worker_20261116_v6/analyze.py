"""Post-run read-only analysis. Never launches or imports a model."""
import csv
import hashlib
import json
import math
from pathlib import Path
import time

B = Path(__file__).resolve().parent
ROOT = B.parents[1]
W = B
O, S = W/'real_execution', W/'real_supervision'


def read(p):
    return json.loads(p.read_text())


def optional(p):
    return read(p) if p.exists() else None


def save(p, value):
    with p.open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False)


def main():
    start = time.monotonic()
    controller = read(S/'controller_summary.json')
    supervisor = read(S/'supervisor.json')
    assert not supervisor.get('cleanup') or supervisor['cleanup']['confirmed_no_live_owned']
    assert controller['status'] in ('COMPLETE', 'STOP_NO_RETRY', 'STOP', 'FAILED') or controller['status'].startswith('STOP')
    requests = sorted(O.glob('request_*.json'))
    responses = [read(p) for p in sorted(O.glob('response_*.json'))]
    teachers = [read(p) for p in sorted(O.glob('teacher_*.json'))]
    pipelines = [read(p) for p in sorted(O.glob('pipeline_*.json'))]
    behaviors = [read(p) for p in sorted(O.glob('behavior_*.json'))]
    steps = [read(p) for p in sorted(O.glob('step_*.json'))]
    root = [json.loads(line) for line in (O/'root_trace.jsonl').read_text().splitlines()] if (O/'root_trace.jsonl').exists() else []
    failure = optional(O/'worker_failure.json')
    summary = optional(O/'EXPERIMENT_SUMMARY.json')
    gate = optional(O/'INDEPENDENT_NUMERICAL_GATE.json')
    costs = {'base_load_attempts': int((O/'model_load_attempt.json').exists()),
             'base_loads_completed': int((O/'model_metadata.json').exists()),
             'Executor_request_files': len(requests), 'Executor_response_files': len(responses),
             'complete_pipelines': len(pipelines), 'Proposer_teacher_completed': len(teachers),
             'Proposer_grad_teacher_completed': sum(t['grad'] for t in teachers),
             'Executor_input_tokens_completed': sum(len(read(p)['input_ids']) for p in requests if (O/p.name.replace('request_', 'response_')).exists()),
             'Executor_new_tokens_including_EOS': sum(len(r['generated_ids']) for r in responses),
             'root_forward_attempts': len(root), 'root_fed_token_attempts': sum(r['input_tokens'] for r in root),
             'Proposer_teacher_input_tokens_completed': sum(len(t['input_ids']) for t in teachers),
             'Proposer_scored_completion_tokens_completed': sum(len(t['completion_ids']) for t in teachers),
             'updates_recorded': sum(not s['update'].get('skipped_zero_task_credit', False) for s in steps),
             'failure_counters': None if failure is None else failure.get('counters'),
             'global_elapsed_seconds': optional(W/'REAL_EXIT.json'),
             'paid_API_calls': 0, 'retries': 0}
    costs['checkpoint_recomputation_note'] = 'Root pre-hook counts root forwards; checkpoint submodule recomputation is included in backward wall time, not an extra root forward.'
    telemetry = [json.loads(line) for line in (S/'telemetry.jsonl').read_text().splitlines()] if (S/'telemetry.jsonl').exists() else []
    resources = {'admission': read(S/'admission.json'), 'final': optional(S/'final_memory.json'),
                 'min_running_commit_headroom_GiB': min((r['headroom_gib'] for r in telemetry), default=None),
                 'max_observed_allocated_GPU_bytes': max((r.get('resource', {}).get('GPU_allocated', 0) for r in responses+teachers), default=0),
                 'max_observed_GPU_peak_allocated_bytes_after_loader_reset': max((r.get('resource', {}).get('GPU_peak_allocated', 0) for r in responses+teachers), default=0),
                 'owned_cleanup': supervisor.get('cleanup')}
    train = []
    for r in behaviors:
        step = next((s for s in steps if s['group']['group'] == r['group']['group']), None)
        update = {} if step is None else step['update']
        train.append({'group': r['group']['group'], 'reward0': r['rewards'][0], 'reward1': r['rewards'][1], 'reward2': r['rewards'][2], 'reward3': r['rewards'][3],
                      'mean_sample_reward': sum(r['rewards'])/len(r['rewards']), 'advantage0': r['advantages'][0],
                      'same_joint_action': len(set(tuple(a) for a in r['actions'])) == 1,
                      'unique_joint_actions': len(set(tuple(a) for a in r['actions'])),
                      'duplicate_fraction': r['proposal']['duplicate_fraction'],
                      'zero_advantage_items': sum(a == 0 for a in r['advantages']),
                      'all_zero_advantages': all(a == 0 for a in r['advantages']),
                      'counterfactual_IID_four_identical_probability_NOT_actual_sampler': sum((pd*pr)**4 for pd in r['behavior']['probabilities'][0] for pr in r['behavior']['probabilities'][1]),
                      'distinct_action_reward_tie': len(set(tuple(a) for a in r['actions'])) > 1 and len(set(r['rewards'])) == 1,
                      'draft_entropy': r['diagnostics']['entropy_by_slot'][0], 'review_entropy': r['diagnostics']['entropy_by_slot'][1],
                      'draft_BASE_probability': r['behavior']['probabilities'][0][0],
                      'review_BASE_probability': r['behavior']['probabilities'][1][0],
                      'sampled_actions': r['actions'], 'coefficient_l2': math.sqrt(sum(x*x for x in r['energy_gradient_coefficients'].values())),
                      'scalar_loss': update.get('scalar_loss'), 'raw_gradient_norm': update.get('raw_gradient_norm'),
                      'update_norm': update.get('update_norm'), 'AdamW_steps': update.get('AdamW_steps'),
                      'step_recorded': step is not None, 'skipped_zero_task_credit': update.get('skipped_zero_task_credit', False)})
    with (B/'TRAINING_CURVE.csv').open('x', newline='') as f:
        fields = list(train[0]) if train else ['group', 'mean_sample_reward']
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader(); writer.writerows(train)
    query = [p for p in pipelines if p['purpose'] == 'eval_query']
    seals = optional(O/'EVALUATION_POLICY_SEAL.json')
    paired, expectations, confidence, policies = {}, [], [], []
    if query:
        assert seals is not None and (O/'TERMINAL_ADAPTER_SEAL.json').exists()
        by_policy = {}
        for p in query:
            by_policy.setdefault(p['label'], {})[p['task_id']] = int(p['score']['correct'])
        for left, right in [('terminal_full', 'initial_full'), ('terminal_full', 'H0'),
                            ('terminal_full', 'terminal_masked'), ('initial_full', 'initial_masked')]:
            common = sorted(set(by_policy.get(left, {})) & set(by_policy.get(right, {})))
            paired[left+'_minus_'+right] = {'tasks': common, 'left_correct': sum(by_policy[left][k] for k in common),
                'right_correct': sum(by_policy[right][k] for k in common),
                'rescues': [k for k in common if by_policy[left][k] > by_policy[right][k]],
                'regressions': [k for k in common if by_policy[left][k] < by_policy[right][k]],
                'net': sum(by_policy[left][k]-by_policy[right][k] for k in common)}
        draft = ['DRAFT_BASE', 'DRAFT_QUANTITIES', 'DRAFT_EQUATION']
        review = ['REVIEW_BASE', 'REVIEW_RECOMPUTE', 'REVIEW_UNITS']
        grids = {}
        for p in query:
            action = (draft.index(p['operations']['draft_instruction']), review.index(p['operations']['review_instruction']))
            taskgrid = grids.setdefault(p['task_id'], {})
            score = int(p['score']['correct'])
            if action in taskgrid and taskgrid[action] != score:
                raise RuntimeError('Frozen greedy duplicate score disagreement')
            taskgrid[action] = score
        episodes = read(B/'assets/EVALUATION_EPISODES.json')
        for policy in seals:
            ps, pr = policy['behavior']['probabilities']
            policies.append({'episode': policy['episode'], 'policy': policy['policy'],
                             'probabilities': [ps, pr], 'entropy': policy['diagnostics']['entropy_by_slot'],
                             'chosen_actions': policy['diagnostics']['argmax_actions'],
                             'BASE_joint_probability': ps[0]*pr[0]})
            for task in episodes[policy['episode']]['query_ids']:
                grid = grids.get(task, {})
                known = sum(ps[d]*pr[r] for d, r in grid)
                lower = sum(ps[d]*pr[r]*reward for (d, r), reward in grid.items())
                expectations.append({'task_id': task, 'episode': policy['episode'], 'policy': policy['policy'],
                                     'observed_cells': len(grid), 'known_probability_mass': known,
                                     'exact_expectation': lower if len(grid) == 9 else None,
                                     'reward_lower_bound': lower, 'reward_upper_bound': min(1., lower+max(0., 1-known)),
                                     'missing_reason': None if len(grid) == 9 else 'Not all nine joint-action rewards collected; no extra evaluation authorized.'})
                chosen = tuple(policy['diagnostics']['argmax_actions'])
                confidence.append({'task_id': task, 'policy': policy['policy'], 'episode': policy['episode'],
                                   'joint_action': list(chosen), 'chosen_joint_probability': ps[chosen[0]]*pr[chosen[1]],
                                   'chosen_joint_correct': grid.get(chosen),
                                   'component_wrong_action_labels_available': False})
    result = {'status': controller['status'], 'gate': gate, 'failure': failure, 'costs': costs, 'resources': resources,
              'evaluation': None if summary is None else summary['evaluation'], 'paired': paired,
              'policy_diagnostics': policies, 'query_expected_reward': expectations, 'joint_confidence': confidence,
              'exact_menu_KL': None if summary is None else summary['exact_finite_menu_KL'],
              'training_rows': train, 'zero_query_gold_access_on_early_failure': not (O/'TERMINAL_ADAPTER_SEAL.json').exists() and not query,
              'interpretation_limits': ['Single seed and <=16 updates cannot establish broad transfer or RL impossibility.',
                  'Masked feedback is an evaluation intervention; no separately trained masked model.',
                  'Wrong joint reward does not identify which component is wrong.',
                  'Training sampled rewards are not held-out per-step learning curves.',
                  'No Full/Sparse/S-CLOO or critic training was run.'],
              'analysis_seconds': time.monotonic()-start}
    save(B/'ANALYSIS.json', result)
    print(json.dumps({'status': controller['status'], 'costs': costs, 'gate_passed': None if gate is None else gate['passed'], 'paired': paired}))


if __name__ == '__main__':
    main()
