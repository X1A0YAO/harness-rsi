"""Reconstruct the stopped attempt from saved evidence only; no new model calls."""
import ast
import json
import math
from pathlib import Path
import random
import sys

B = Path(__file__).resolve().parent
ROOT = B.parents[1]
W = ROOT/'bottleneck_diagnostics/finite_menu_training_worker_20261115_v2'
sys.path.insert(0, str(W))
from fm_common import digest, read, save, sha, verify
from menu_policy import coefficients, normalized_objective, objective, sample_pair, validate_cache


def tuples(value):
    return tuple(tuples(x) for x in value) if isinstance(value, list) else value


def main():
    implementation = verify()
    out = W/'real_execution'
    summary = read(B/'ANALYSIS.json')
    failure = read(out/'worker_failure.json')
    assert failure['error'] == "RuntimeError('STOP_NO_LEARNING_SIGNAL_IN_FIRST_FOUR_GROUPS')"
    assert failure['counters']['updates'] == failure['counters']['parameter_backwards'] == 0
    assert failure['runtime_attempts']['optimizer_step_attempts'] == 0
    assert failure['counters']['Executor_requests'] == 56
    assert failure['phase_ledger']['used'] == {'train_parent': 16, 'train_reward': 32, 'eval_parent': 8, 'eval_query': 0}
    rows = []
    for p in sorted(out.glob('behavior_*.json')):
        record = read(p)
        c = record['behavior']
        validate_cache(c, context_sha256=c['context_sha256'], parameter_sha256=c['parameter_sha256'], completion_sha256=c['completion_sha256'])
        rng = random.Random()
        rng.setstate(tuples(record['sampler_rng_before']))
        drawn = sample_pair(c, rng)
        assert drawn == tuples(record['actions'])
        assert rng.getstate() == tuples(record['sampler_rng_after'])
        assert record['actions'] == [[1, 0], [1, 0]] and record['advantages'] == [0., 0.]
        assert not coefficients(record['actions'], record['rewards'])
        assert objective(c['energies'], record['actions'], record['rewards']) == 0
        assert normalized_objective(c['energies'], record['actions'], record['rewards']) == 0
        assert all(math.isfinite(x) for slot in c['energies'] for x in slot)
        assert all(abs(sum(slot)-1) <= 1e-12 for slot in c['probabilities'])
        action_probability = c['probabilities'][0][1]*c['probabilities'][1][0]
        observed_mean = record['rewards'][0]
        rows.append({'group': record['group']['group'], 'probabilities': c['probabilities'],
                     'entropy_by_slot': record['diagnostics']['entropy_by_slot'],
                     'sampled_joint_action': record['actions'][0], 'sampled_mean_reward': observed_mean,
                     'sampled_joint_probability': action_probability,
                     'joint_collision_probability': math.prod(sum(p*p for p in slot) for slot in c['probabilities']),
                     'reward_grid_observed_cells': 1, 'reward_grid_cells_required_for_exact': 9,
                     'exact_expected_reward': None,
                     'expected_reward_lower_bound': action_probability*observed_mean,
                     'expected_reward_upper_bound': action_probability*observed_mean+1-action_probability,
                     'advantage': 0, 'sampler_RNG_replay_matches': True,
                     'parameter_sha256': c['parameter_sha256']})
    assert len(rows) == 4 and len({r['parameter_sha256'] for r in rows}) == 1
    steps = [read(p) for p in sorted(out.glob('step_*.json'))]
    assert len(steps) == 4 and all(s['update'] == {'skipped_before_gate': True} for s in steps)
    access = [json.loads(line) for line in (out/'access.jsonl').read_text().splitlines()]
    assert not any(r.get('file') == 'EVALUATION_QUERY_GOLD.json' for r in access)
    assert not any((out/name).exists() for name in ('FIRST_UPDATE_GRADIENT_GATE.json', 'TERMINAL_ADAPTER_SEAL.json', 'EVALUATION_POLICY_SEAL.json', 'terminal_adapter_optimizer.pt'))
    assert (out/'initial_adapter.pt').exists() and (out/'failure_adapter_optimizer.pt').exists()
    roots = [json.loads(line) for line in (out/'root_trace.jsonl').read_text().splitlines()]
    assert len(roots) == 3141 and sum(r['input_tokens'] for r in roots) == 24070
    assert all(r['all_adapters_disabled'] for r in roots if r['role'] == 'Executor')
    assert len([r for r in roots if r['role'] == 'Proposer']) == 24
    pipes = [read(p) for p in sorted(out.glob('pipeline_*.json'))]
    assert len(pipes) == 28 and all(p['purpose'] != 'eval_query' for p in pipes)
    result = {'status': 'PASS_READ_ONLY_STOP_EVIDENCE_AUDIT_NO_RETRY', 'source_pins_unchanged': len(implementation['source_sha256']),
              'gate_status': 'NOT_REACHED_NO_INFORMATIVE_GROUP; NOT_A_NUMERICAL_FAILURE_OR_PASS',
              'groups': rows, 'all_four_collision_event_probability_given_logged_policies': math.prod(r['joint_collision_probability'] for r in rows),
              'observed_eight_action_trace_probability_given_logged_policies': math.prod(r['sampled_joint_probability']**2 for r in rows),
              'probability_interpretation': 'Descriptive under saved no-update policies and independent with-replacement draws, not a p-value or probability of no learning under other rewards.',
              'strict_pipeline_finals': sum(p['score']['strict'] for p in pipes), 'pipelines': len(pipes),
              'query_requests': 0, 'query_gold_reads': 0, 'actual_backwards': 0, 'actual_updates': 0,
              'initial_and_failure_checkpoint_sha256': {p.name: sha(p) for p in (out/'initial_adapter.pt', out/'failure_adapter_optimizer.pt')},
              'final_base_quantization_hash_check_missing': True,
              'owned_process_cleanup_confirmed': summary['resources']['owned_cleanup']['confirmed_no_live_owned']}
    for p in B.glob('*.py'):
        ast.parse(p.read_text(), filename=str(p))
    save(B/'STOP_AUDIT.json', result)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
