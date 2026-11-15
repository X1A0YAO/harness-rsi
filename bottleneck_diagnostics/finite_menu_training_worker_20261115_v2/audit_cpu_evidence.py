"""Read-only evidence audit; no worker launch, model import, GPU or optimization."""
import ast
from pathlib import Path
import json

from fm_common import B, CAPS, digest, read, save, sha, verify


def main():
    implementation = verify()
    cpu, tensor = read(B/'CPU_RESULTS.json'), read(B/'CPU_TENSOR_RESULTS.json')
    scope = read(B/'DRAFT_SCOPE.json')
    assert cpu['status'] == 'PASS_REAL_WORKER_CPU_INTEGRATION_NOT_NF4'
    assert cpu['implementation_sha256'] == digest(implementation)
    assert scope['CPU_results_sha256'] == sha(B/'CPU_RESULTS.json')
    assert scope['CPU_tensor_results_sha256'] == sha(B/'CPU_TENSOR_RESULTS.json')
    assert scope['caps'] == CAPS and read(B/'AUTHORIZATION_PENDING.json')['approved'] is False
    assert tensor['status'] == 'PASS_CPU_RUNTIME_TENSOR_BYTES_NOT_NF4'
    for name, expected in tensor['source_sha256'].items():
        assert sha(B/name) == expected
    full = B/'cpu_execution/full/worker'
    result = read(full/'EXPERIMENT_SUMMARY.json')
    assert result['mode'] == 'CPU_FIXTURE' and result['pipeline_count'] == 116
    ledgers = [json.loads(line) for line in (full/'phase_ledger.jsonl').read_text().splitlines()]
    assert ledgers[0]['event'] == 'reserve_whole_group_before_draw'
    assert ledgers[-1]['event'] == 'group_completed'
    assert ledgers[-1]['used'] == {'train_parent': 16, 'train_reward': 128, 'eval_parent': 8, 'eval_query': 80}
    assert read(full/'worker_summary.json')['actual_model_updates'] == 0
    evidence = {}
    for name in ('first_gradient_failure', 'cached_energy_failure', 'parent_isolation_failure',
                 'request_failure', 'no_learning_signal', 'terminal_restore_failure'):
        folder = B/'cpu_execution'/name/'worker'
        failure = read(folder/'worker_failure.json')
        assert failure['status'] == 'STOP_NO_RETRY'
        assert failure['phase_ledger']['used']['eval_query'] == 0
        assert not (folder/'EVALUATION_POLICY_SEAL.json').exists() or name == 'terminal_restore_failure'
        assert not any(json.loads(line).get('file') == 'EVALUATION_QUERY_GOLD.json' for line in (folder/'access.jsonl').read_text().splitlines())
        assert failure['failure_checkpoint']['saved'] is True and failure['failure_checkpoint']['CPU_fixture_only'] is True
        evidence[name] = {'query_requests': 0, 'query_gold_reads': 0, 'failure_fixture_saved': True,
                          'virtual_updates': failure['counters']['updates'], 'real_updates': 0}
    assert not any((B/name).exists() for name in ('REAL_RESERVATION.json', 'real_execution', 'real_supervision', 'REAL_LAUNCH_ATTEMPT.json'))
    files = list(B.glob('*.py'))
    for file in files: ast.parse(file.read_text(), filename=str(file))
    save(B/'EVIDENCE_AUDIT.json', {'status': 'PASS_CPU_EVIDENCE_AUDIT_NOT_REAL_NF4', 'source_pins_checked': len(implementation['source_sha256']),
      'worker_CPU_controls': cpu['check_count'], 'runtime_tensor_cases': tensor['case_count'], 'new_Python_AST_files': len(files),
      'fault_evidence': evidence, 'default_authorization': False, 'new_model_loads': 0,
      'GPU_operations': 0, 'actual_optimizer_steps': 0, 'complete_goal_or_learning_result': False})
    print({'status': 'PASS_CPU_EVIDENCE_AUDIT_NOT_REAL_NF4', 'sources': len(implementation['source_sha256']),
           'worker_controls': cpu['check_count'], 'tensor_cases': tensor['case_count'], 'syntax_files': len(files)})


if __name__ == '__main__':
    main()
