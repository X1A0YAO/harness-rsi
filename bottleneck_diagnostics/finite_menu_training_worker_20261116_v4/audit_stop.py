"""Read-only audit of the failed identical-schedule gate and prior preservation."""
import ast
import difflib
import json
from pathlib import Path
import sys

B = Path(__file__).resolve().parent
sys.path.insert(0, str(B))
from fm_common import ROOT, read, save, sha, verify


def main():
    implementation = verify()
    out, sup = B/'real_execution', B/'real_supervision'
    gate, failure = read(out/'INDEPENDENT_NUMERICAL_GATE.json'), read(out/'worker_failure.json')
    pair = gate['same_schedule_pair']
    assert gate['passed'] is False and pair['passed'] is False
    assert pair['relative_l2'] > .001 and pair['cosine'] < .999999
    assert gate['extra_menu_pair'] is None and not (out/'independent_A3_gradient.pt').exists()
    assert 'recomputed_probabilities' not in gate
    assert pair['loss_difference'] == pair['selected_energy_repeat_max_difference'] == 0
    assert gate['A1_cache_energy_max_difference'] == gate['A2_cache_energy_max_difference'] == 0
    assert gate['A1_gradient_norm'] > 0 and gate['A2_gradient_norm'] > 0
    assert gate['test_gradients_cleared'] and gate['optimizer_state_entries_after'] == 0
    assert gate['parameter_sha256_after'] == gate['behavior_cache']['parameter_sha256']
    assert failure['runtime_attempts']['optimizer_step_attempts'] == 0
    expected = {'Executor_requests': 0, 'Proposer_teacher_forwards': 10, 'parameter_backwards': 2,
                'updates': 0, 'Executor_output_tokens': 0, 'root_forwards': 10, 'root_fed_tokens': 4075}
    assert failure['counters'] == expected
    assert not any(failure['phase_ledger']['used'].values())
    assert not list(out.glob('behavior_*.json')) and not list(out.glob('request_*.json'))
    teachers = [read(p) for p in sorted(out.glob('teacher_*.json'))]
    assert len(teachers) == 10 and sum(t['grad'] for t in teachers) == 4
    assert teachers[6]['input_ids'] == teachers[8]['input_ids'] and teachers[7]['input_ids'] == teachers[9]['input_ids']
    assert teachers[6]['completion_ids'] == teachers[8]['completion_ids'] and teachers[7]['completion_ids'] == teachers[9]['completion_ids']
    assert sum(len(t['input_ids']) for t in teachers) == 4075
    assert sum(len(t['completion_ids']) for t in teachers) == 50
    events = [json.loads(line) for line in (out/'access.jsonl').read_text().splitlines()]
    assert not any(e.get('file') == 'EVALUATION_QUERY_GOLD.json' for e in events)
    assert not (out/'TERMINAL_ADAPTER_SEAL.json').exists() and not (out/'EVALUATION_POLICY_SEAL.json').exists()
    assert read(sup/'supervisor.json')['cleanup']['confirmed_no_live_owned']
    old = B.parent/'finite_menu_training_worker_20261116_v3'
    old_receipt = read(old/'SYNC_RECEIPT.json')
    for record in old_receipt['files']:
        assert sha(ROOT/record['path']) == record['sha256']
    for name, record in read(old/'STOP_AUDIT.json')['raw_tensors_preserved'].items():
        assert sha(old/'real_execution'/name) == record['sha256']
    older_audit = read(ROOT/'bottleneck_diagnostics/finite_menu_rloo_pilot_20261116_v1/STOP_AUDIT.json')
    for name, expected_sha in older_audit['initial_and_failure_checkpoint_sha256'].items():
        assert sha(B.parent/'finite_menu_training_worker_20261115_v2/real_execution'/name) == expected_sha
    diff = []
    for name in ('fm_common.py', 'fm_contracts.py', 'fm_engine.py', 'fm_runtime.py', 'cpu_fixture.py', 'cpu_integration.py', 'prepare.py'):
        diff.extend(difflib.unified_diff((old/name).read_text().splitlines(True), (B/name).read_text().splitlines(True),
                                        fromfile='v3/'+name, tofile='v4/'+name))
    with (B/'DIFF_FROM_V3.patch').open('x') as f:
        f.writelines(diff)
    for p in B.glob('*.py'):
        ast.parse(p.read_text(), filename=str(p))
    raw_tensors = {p.name: {'bytes': p.stat().st_size, 'sha256': sha(p)} for p in (
        out/'initial_adapter.pt', out/'failure_adapter_optimizer.pt', out/'independent_A1_gradient.pt', out/'independent_A2_gradient.pt')}
    result = {'status': 'PASS_READ_ONLY_G4_PREPARATION_AND_IDENTICAL_SCHEDULE_FAILURE_AUDIT',
              'source_pins_unchanged': len(implementation['source_sha256']),
              'previous_v3_published_files_preserved': len(old_receipt['files']), 'previous_v3_raw_tensor_states_preserved': 4,
              'previous_v2_adapter_states_preserved': 2, 'gate_status': 'FAIL_SAME_SCHEDULE_REPEATABILITY',
              'extra_menu_comparison': 'NOT_RUN_STOP_ON_FIRST_FAILURE',
              'full_menu_probability_recompute': 'NOT_RUN_SCHEDULED_IN_A3',
              'actual_counters': expected, 'actual_training_groups': 0, 'query_gold_reads': 0,
              'duplicate_fraction': None, 'zero_advantage_fraction': None, 'effective_training_updates': None,
              'missing_ratios_reason': 'No task sampling or training group, denominator zero; not 0 percent.',
              'direct_normalized_scalar_difference': abs(gate['A1_scalar_loss']-gate['normalized_full_menu_scalar_loss']),
              'raw_tensors_preserved': raw_tensors, 'owned_cleanup_confirmed': True,
              'new_model_operations_for_this_audit': 0, 'final_base_quant_hash_and_fresh_host_snapshot_missing': True}
    save(B/'STOP_AUDIT.json', result)
    print(json.dumps({'status': result['status'], 'source_pins': len(implementation['source_sha256']),
                      'previous_files_preserved': len(old_receipt['files']), 'new_model_operations': 0}))


if __name__ == '__main__':
    main()
