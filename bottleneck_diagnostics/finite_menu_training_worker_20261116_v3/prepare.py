"""Freeze sources before checks, then bind the new explicit user authorization."""
import argparse
import ast
import json
from pathlib import Path

from fm_common import B, ROOT, CAPS, KIND, digest, read, save, sha, verify


def freeze():
    old = B.parent/'finite_menu_training_worker_20261115_v2'
    pins = dict(read(old/'IMPLEMENTATION.json')['source_sha256'])
    for path, expected in pins.items():
        if sha(ROOT/path) != expected:
            raise RuntimeError('Prior frozen source changed: '+path)
    for p in list(B.glob('*.py'))+[B/'RUN_PLAN.md', B/'independent_gate_method.txt', B/'MODEL_SPEC.json']:
        if p.suffix == '.py':
            ast.parse(p.read_text(), filename=str(p))
        pins[p.relative_to(ROOT).as_posix()] = sha(p)
    save(B/'IMPLEMENTATION.json', {'source_sha256': pins, 'caps': CAPS,
          'planned_groups': 15, 'planned_updates_max': 15, 'planned_Executor_requests': 224,
          'independent_gate_teacher_max': 14, 'independent_gate_backwards': 2,
          'sampling': 'ordered distinct pair, detached w=1-pi(first), exact original-target correction'})
    save(B/'AUTHORIZATION_PENDING.json', {'approved': False, 'kind': KIND})
    print(json.dumps({'status': 'FROZEN_NEW_VERSION_NOT_YET_CPU_CHECKED', 'source_pins': len(pins)}))


def authorize():
    implementation = verify()
    cpu, math = read(B/'CPU_RESULTS.json'), read(B/'MATH_CPU_RESULTS.json')
    assert cpu['status'] == 'PASS_REAL_WORKER_CPU_INTEGRATION_NOT_NF4'
    assert cpu['implementation_sha256'] == digest(implementation)
    assert math['status'] == 'PASS_EXACT_DISTINCT_PAIR_TARGET_GRADIENT_AND_VARIANCE_CPU'
    tensor = read(B/'CPU_TENSOR_RESULTS.json')
    for name, expected in tensor['source_sha256'].items():
        assert sha(B/name) == expected
    scope = {'mode': 'REAL', 'caps': CAPS, 'implementation_sha256': digest(implementation),
             'CPU_results_sha256': sha(B/'CPU_RESULTS.json'), 'CPU_tensor_results_sha256': sha(B/'CPU_TENSOR_RESULTS.json'),
             'MATH_CPU_results_sha256': sha(B/'MATH_CPU_RESULTS.json'),
             'out': str(B/'real_execution'), 'supervision_out': str(B/'real_supervision'),
             'planned_groups': 15, 'planned_updates_max': 15, 'planned_Executor_requests': 224,
             'independent_gate_included_in_original_caps': True,
             'checkpoint_initialization': 'fresh LoRA on original frozen NF4 base; no historical adapter',
             'paid_API_calls': 0, 'single_attempt': True}
    save(B/'DRAFT_SCOPE.json', scope)
    save(B/'USER_AUTHORIZATION.json', {'approved': True, 'kind': KIND, 'scope_sha256': digest(scope),
         'human_message_reference': {'source_thread_id': '01a1d340-7fed-7a21-84ca-544dd438c3f7',
             'instruction': '先把真实模型数值检查和非零奖励信号分开，再处理重复采样；检查通过后单seed最多16步，原预算内，失败停止不重试',
             'new_attempt_after_previous_terminal': True}})
    from fm_common import authority
    authority(B/'DRAFT_SCOPE.json', B/'USER_AUTHORIZATION.json')
    print(json.dumps({'status': 'EXPLICIT_NEW_USER_AUTHORIZATION_BOUND_AFTER_CPU', 'scope_sha256': digest(scope)}))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('stage', choices=('freeze', 'authorize'))
    a = p.parse_args()
    freeze() if a.stage == 'freeze' else authorize()
