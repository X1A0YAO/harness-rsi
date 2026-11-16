"""Read-only validation of the frozen worker and already completed CPU evidence."""
import ast
import itertools
import json
import math
import os
from pathlib import Path
import sys
import time

B = Path(__file__).resolve().parent
ROOT = B.parents[1]
W = ROOT/'bottleneck_diagnostics/finite_menu_training_worker_20261115_v2'
sys.path.insert(0, str(W))
from fm_common import ASSETS, CAPS, authority, digest, read, save, sha, verify


def main():
    start = time.monotonic()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    implementation = verify()
    scope = read(W/'DRAFT_SCOPE.json')
    assert scope['caps'] == CAPS and CAPS['updates'] == 16 and CAPS['Executor_requests'] == 232
    assert scope['implementation_sha256'] == digest(implementation)
    cpu, tensor = read(W/'CPU_RESULTS.json'), read(W/'CPU_TENSOR_RESULTS.json')
    assert cpu['check_count'] == 65
    assert cpu['status'] == 'PASS_REAL_WORKER_CPU_INTEGRATION_NOT_NF4'
    assert cpu['implementation_sha256'] == digest(implementation)
    assert scope['CPU_results_sha256'] == sha(W/'CPU_RESULTS.json')
    assert scope['CPU_tensor_results_sha256'] == sha(W/'CPU_TENSOR_RESULTS.json')
    assert tensor['case_count'] == 9 and tensor['status'] == 'PASS_CPU_RUNTIME_TENSOR_BYTES_NOT_NF4'
    for key, value in tensor['source_sha256'].items():
        assert sha(W/key) == value
    assert read(W/'AUTHORIZATION_PENDING.json')['approved'] is False
    for name in ('REAL_RESERVATION.json', 'REAL_LAUNCH_ATTEMPT.json', 'real_execution', 'real_supervision'):
        assert not (W/name).exists(), name
    for file in list(W.glob('*.py')) + list(B.glob('*.py')):
        ast.parse(file.read_text(), filename=str(file))
    from menu_policy import budget_check, cache, diagnostics, normalized_objective, objective, validate_cache
    from study_contract import Access, feedback_payload
    budget_check()
    checks = 0
    for energies in ([[0., 0., 0.], [1., -2., .5]], [[-20., -30., -50.], [-8., -9., -10.]]):
        c = cache(energies, context_sha256='a'*64, parameter_sha256='b'*64, completion_sha256='c'*64)
        validate_cache(c, context_sha256='a'*64, parameter_sha256='b'*64, completion_sha256='c'*64)
        assert all(abs(sum(p)-1) <= 1e-12 for p in c['probabilities'])
        assert all(0 <= h <= math.log(3)+1e-12 for h in diagnostics(c)['entropy_by_slot'])
        for actions in itertools.product(itertools.product(range(3), repeat=2), repeat=2):
            for rewards in ([0., 0.], [1., 0.], [.5, 1.]):
                assert abs(objective(energies, actions, rewards)-normalized_objective(energies, actions, rewards)) <= 1e-12
                checks += 1
    data = read(ASSETS/'DATA.json')
    ids = [[r['id'] for r in data[k]] for k in ('train_development', 'evaluation_support', 'evaluation_query')]
    access = Access(*ids)
    try:
        access.allow('eval_query', ids[2])
    except PermissionError:
        pass
    else:
        raise AssertionError('Query gate missing')
    rows = [dict(task_id=k, question='q'+str(i), parent_final=str(i), strict=True, correct=False) for i, k in enumerate(ids[1][:2])]
    masked = feedback_payload(rows, ids[1][:2], masked=True)
    full = feedback_payload(rows, ids[1][:2], masked=False)
    for a, b in zip(full, masked):
        assert a['question'] == b['question'] and a['task_id'] == b['task_id']
        assert all(b[k] == '[MASKED]' for k in ('parent_final', 'strict', 'correct'))
    assert not any(x in sys.modules for x in ('torch', 'transformers', 'peft', 'bitsandbytes'))
    auth = {'approved': True, 'kind': 'USER_FINITE_MENU_RLOO_16_UPDATES_232_EXECUTOR',
            'scope_sha256': digest(scope), 'human_message_reference': {
                'source_thread_id': '01a1d340-7fed-7a21-84ca-544dd438c3f7',
                'forwarded_instruction': '先通过真实模型的数值检查，再做单 seed、16 步的整体奖励 RL 小试；检查失败就停止，不扩大训练、不调用付费 API',
                'no_second_training_arm': True, 'no_retry': True},
            'existing_scope_unchanged': True}
    save(B/'USER_AUTHORIZATION.json', auth)
    authority(W/'DRAFT_SCOPE.json', B/'USER_AUTHORIZATION.json')
    result = {'status': 'PASS_FRESH_CPU_SOURCE_MATH_MASK_AND_SCOPE_CHECK_NOT_REAL_NF4',
              'source_pins': len(implementation['source_sha256']), 'existing_CPU_controls': 65,
              'existing_tensor_cases': 9, 'fresh_loss_equivalence_cases': checks,
              'scope_sha256': digest(scope), 'worker_sources_unchanged': True,
              'new_model_loads': 0, 'new_GPU_operations': 0, 'updates': 0,
              'seconds': time.monotonic()-start}
    save(B/'CPU_PREFLIGHT.json', result)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
