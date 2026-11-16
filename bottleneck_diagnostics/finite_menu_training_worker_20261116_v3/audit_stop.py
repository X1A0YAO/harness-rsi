"""Audit only already-saved evidence; no model/Torch imports or GPU operations."""
import ast
import difflib
import hashlib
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
    assert gate['passed'] is False and gate['relative_l2'] > 1e-3 and gate['cosine'] < .999999
    assert gate['loss_difference'] == gate['cache_probability_max_difference'] == gate['selected_energy_max_difference'] == 0
    assert gate['A1_gradient_norm'] > 0 and gate['A2_gradient_norm'] > 0
    assert gate['parameter_sha256_after'] == gate['behavior_cache']['parameter_sha256']
    assert gate['test_gradients_cleared'] and gate['optimizer_state_entries_after'] == 0
    assert failure['runtime_attempts']['optimizer_step_attempts'] == 0
    expected = {'Executor_requests': 0, 'Proposer_teacher_forwards': 14, 'parameter_backwards': 2,
                'updates': 0, 'Executor_output_tokens': 0, 'root_forwards': 14, 'root_fed_tokens': 5696}
    assert failure['counters'] == expected
    assert all(n == 0 for n in failure['phase_ledger']['used'].values())
    assert not list(out.glob('behavior_*.json')) and not list(out.glob('request_*.json'))
    assert not (out/'TERMINAL_ADAPTER_SEAL.json').exists() and not (out/'EVALUATION_POLICY_SEAL.json').exists()
    access = [json.loads(line) for line in (out/'access.jsonl').read_text().splitlines()]
    assert not any(r.get('file') == 'EVALUATION_QUERY_GOLD.json' for r in access)
    teachers = [read(p) for p in sorted(out.glob('teacher_*.json'))]
    assert len(teachers) == 14 and sum(t['grad'] for t in teachers) == 4
    assert sum(len(t['input_ids']) for t in teachers) == 5696
    assert sum(len(t['completion_ids']) for t in teachers) == 70
    assert teachers[6]['input_ids'] == teachers[12]['input_ids'] and teachers[7]['input_ids'] == teachers[13]['input_ids']
    assert teachers[6]['energy'] == teachers[12]['energy'] and teachers[7]['energy'] == teachers[13]['energy']
    assert read(sup/'supervisor.json')['cleanup']['confirmed_no_live_owned']
    old_receipt = read(ROOT/'bottleneck_diagnostics/finite_menu_rloo_pilot_20261116_v1/SYNC_RECEIPT.json')
    for record in old_receipt['files']:
        assert sha(ROOT/record['path']) == record['sha256']
    old_audit = read(ROOT/'bottleneck_diagnostics/finite_menu_rloo_pilot_20261116_v1/STOP_AUDIT.json')
    for name, expected_sha in old_audit['initial_and_failure_checkpoint_sha256'].items():
        assert sha(B.parent/'finite_menu_training_worker_20261115_v2/real_execution'/name) == expected_sha
    changes = []
    old = B.parent/'finite_menu_training_worker_20261115_v2'
    for name in ('fm_common.py', 'fm_contracts.py', 'fm_engine.py', 'fm_runtime.py', 'cpu_fixture.py', 'cpu_integration.py'):
        changes.extend(difflib.unified_diff((old/name).read_text().splitlines(True), (B/name).read_text().splitlines(True),
                                          fromfile='v2/'+name, tofile='v3/'+name))
    with (B/'DIFF_FROM_V2.patch').open('x') as f:
        f.writelines(changes)
    for p in B.glob('*.py'):
        ast.parse(p.read_text(), filename=str(p))
    records = {p.name: {'bytes': p.stat().st_size, 'sha256': sha(p)} for p in (
        out/'initial_adapter.pt', out/'failure_adapter_optimizer.pt', out/'independent_A1_gradient.pt', out/'independent_A2_gradient.pt')}
    save(B/'STOP_AUDIT.json', {'status': 'PASS_READ_ONLY_NUMERICAL_FAILURE_AND_PRESERVATION_AUDIT',
        'source_pins_unchanged': len(implementation['source_sha256']), 'previous_published_files_preserved': len(old_receipt['files']),
        'previous_adapter_states_preserved': 2, 'gate_status': 'FAIL_GRADIENT_CONSISTENCY_TWO_THRESHOLDS',
        'actual_counters': failure['counters'], 'actual_train_groups': 0, 'duplicate_action_ratio': None,
        'zero_advantage_ratio': None, 'ratio_missing_reason': 'No actual training group; denominator zero.',
        'query_gold_reads': 0, 'owned_cleanup_confirmed': True, 'raw_tensors_preserved': records,
        'no_extra_model_operation_for_this_audit': True,
        'call_schedule_caveat': 'A1 includes four unused no-grad menu forwards after its two selected grad forwards; A2 has only the two selected forwards. Same selected inputs/energies/scalar/parameters/RNG, but not byte-identical whole call schedules.',
        'final_base_quantization_hash_check_missing': True, 'fresh_final_host_snapshot_missing_on_failure': True})
    print(json.dumps({'status': 'PASS_READ_ONLY_STOP_AUDIT', 'source_pins': len(implementation['source_sha256']),
                      'previous_files': len(old_receipt['files']), 'model_operations': 0, 'updates': 0}))


if __name__ == '__main__':
    main()
