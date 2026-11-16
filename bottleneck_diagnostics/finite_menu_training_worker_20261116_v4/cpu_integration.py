"""CPU-only REAL worker/engine orchestration and bounded supervisor integration."""
import ast
import contextlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
import traceback

from fm_common import B, CAPS, STATUS, append, digest, fixture_scope, read, save, setup, sha, verify

START = time.monotonic()
CHECKS = []


def guard():
    if time.monotonic()-START > 180 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss > 384*1024:
        raise RuntimeError('CPU worker integration180s/384MiB cap')


def check(name, value):
    if not value: raise AssertionError(name)
    CHECKS.append(name)
    guard()


def deny(name, fn):
    try: fn()
    except Exception:
        check(name, True)
        return
    raise AssertionError('Expected refusal: '+name)


def main():
    out = B/'cpu_execution'
    out.mkdir(exist_ok=False)
    check('CUDA_hidden', os.environ.get('CUDA_VISIBLE_DEVICES') == '')
    implementation = verify()
    syntax = list(B.glob('*.py'))
    for p in syntax: ast.parse(p.read_text(), filename=str(p))
    check('all_new_Python_syntax', True)
    from fm_contracts import Counters, WholeGroups, gradient_gate
    counter = Counters()
    deny('counter_17th_update_refused', lambda: counter.add('updates', 17))
    deny('counter_negative_increment_refused', lambda: counter.add('root_forwards', -1))
    groups = WholeGroups()
    deny('partial_two_request_training_group_refused', lambda: groups.reserve('train_reward', 2, seconds_left=100))
    deny('whole_query_budget_not_one_group', lambda: groups.reserve('eval_query', 80, seconds_left=100))
    check('gradient_gate_same_vector_pass', gradient_gate([1., 2.], [1., 2.])['passed'])
    check('gradient_gate_direction_or_scale_mismatch_detected', not gradient_gate([1., 2.], [1.1, 2.])['passed'])
    deny('zero_gradient_cannot_qualify_gate', lambda: gradient_gate([0., 0.], [0., 0.]))
    from fm_roles import Roles
    class Layer:
        disable_adapters = False
    class Model:
        training = True
        def train(self, value=True): self.training = value
        def eval(self): self.training = False
        @contextlib.contextmanager
        def disable_adapter(self):
            layer.disable_adapters = True
            try: yield
            finally: layer.disable_adapters = False
    layer, model = Layer(), Model()
    roles = Roles(model, [layer])
    deny('unowned_model_forward_refused', roles.check)
    with roles.use('Executor'):
        check('Executor_eval_all_adapters_disabled', not model.training and layer.disable_adapters)
    check('Executor_exit_restores_adapter_and_mode', model.training and not layer.disable_adapters and roles.current is None)
    with roles.use('Proposer'):
        check('Proposer_train_adapter_enabled', model.training and not layer.disable_adapters)
        deny('nested_role_refused', lambda: roles.use('Executor').__enter__())
    try:
        with roles.use('Executor'):
            raise RuntimeError('fixture role error')
    except RuntimeError: pass
    check('exception_restores_role_flags', model.training and not layer.disable_adapters and roles.current is None)

    from cpu_fixture import Fixture
    from fm_worker import run
    results = {}
    cases = [('full', None, None), ('first_gradient_failure', 'gradient_mismatch', 'first-gradient'),
             ('cached_energy_failure', 'energy_drift', 'cache drift'),
             ('extra_forward_failure', 'extra_mismatch', 'extra-forward'),
             ('parent_isolation_failure', 'parent_mutation', 'initial proposer'),
             ('request_failure', 'request_failure', 'request failure'),
             ('no_learning_signal', 'no_signal', 'NO_LEARNING_SIGNAL'),
             ('terminal_restore_failure', 'bad_restore', 'restoration mismatch')]
    for name, fault, error in cases:
        folder = out/name
        folder.mkdir()
        scope = {'mode': 'CPU_FIXTURE', 'caps': CAPS, 'out': str(folder/'worker')}
        save(folder/'scope.json', scope)
        factory = lambda path, deadline, fault=fault: Fixture(path, deadline, fault)
        try:
            value = run(folder/'scope.json', B/'AUTHORIZATION_PENDING.json', START+170,
                        context_factory=factory, _cpu_fixture=True)
        except Exception as exc:
            if error is None or error not in str(exc): raise
            value = read(folder/'worker/worker_failure.json')
            check(name+'_terminal_failure_saved', value['status'] == 'STOP_NO_RETRY')
            check(name+'_no_query_pipeline_started', not (folder/'worker/EXPERIMENT_SUMMARY.json').exists())
            check(name+'_no_real_optimizer_step', value['runtime_attempts']['actual_optimizer_steps'] == 0)
            if name in ('first_gradient_failure', 'cached_energy_failure', 'parent_isolation_failure', 'request_failure', 'no_learning_signal'):
                check(name+'_zero_virtual_step_before_gate', value['counters']['updates'] == 0)
            check(name+'_no_query_gold_read', not any(x.get('file') == 'EVALUATION_QUERY_GOLD.json' for x in [json.loads(line) for line in (folder/'worker/access.jsonl').read_text().splitlines()]))
        else:
            check('full_flow_116_pipeline_232_Executor_callbacks', value['pipeline_count'] == 116 and value['counter']['Executor_requests'] == 232)
            check('full_flow_at_most8_virtual_update_callbacks', 1 <= value['updates'] <= 8 and value['counter']['updates'] == value['updates'])
            check('full_flow_at_most17_virtual_backward_callbacks', value['counter']['parameter_backwards'] == value['updates']+3 and value['counter']['parameter_backwards'] <= 17)
            check('full_flow_teacher_budget', value['counter']['Proposer_teacher_forwards'] <= 212)
            check('full_flow_five_by_eight_query_scores', all(v['correct'] <= 8 for v in value['evaluation'].values()) and len(value['evaluation']) == 5)
            check('full_flow_terminal_and_policy_seals_exist', (folder/'worker/TERMINAL_ADAPTER_SEAL.json').exists() and (folder/'worker/EVALUATION_POLICY_SEAL.json').exists())
            summary = read(folder/'worker/worker_summary.json')
            check('worker_summary_marks_zero_actual_training', summary['actual_model_updates'] == 0 and summary['CPU_virtual_optimizer_callbacks'] == value['updates'] and summary['mode'] == 'CPU_FIXTURE')
            events = [json.loads(line) for line in (folder/'worker/access.jsonl').read_text().splitlines()]
            check('phase_reader_query_gold_read_only_after_both_seals', events[-1]['file'] == 'EVALUATION_QUERY_GOLD.json')
            deny('same_output_cannot_be_retried', lambda: run(folder/'scope.json', B/'AUTHORIZATION_PENDING.json', START+170,
                 context_factory=factory, _cpu_fixture=True))
        results[name] = {'status': value['status'], 'counter': value.get('counter', value.get('counters')),
                         'CPU_fixture_only': True}
        guard()
    bad_scope = {'mode': 'REAL', 'caps': CAPS, 'out': str(B/'real_execution')}
    deny('CPU_seam_cannot_enter_REAL', lambda: fixture_scope(bad_scope))
    deny('CPU_seam_cannot_write_external_folder', lambda: fixture_scope({'mode': 'CPU_FIXTURE', 'caps': CAPS, 'out': '/tmp/forbidden-harness-real-output'}))
    # Default CLI paths fail on authorization before importing a loader or creating REAL artifacts.
    for program in ('fm_worker.py', 'fm_activate.py', 'fm_launch.py'):
        command = [sys.executable, '-B', str(B/program)]
        if program == 'fm_worker.py': command += ['--deadline', str(START+170)]
        result = subprocess.run(command, capture_output=True, timeout=10, env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''})
        (out/(program+'.stdout')).write_bytes(result.stdout)
        (out/(program+'.stderr')).write_bytes(result.stderr)
        check(program+'_default_denied_before_loading', result.returncode != 0 and b'Separate explicit short-training approval' in result.stderr)
    check('denials_create_no_REAL_files_or_reservation', not any((B/name).exists() for name in
          ('REAL_RESERVATION.json', 'REAL_LAUNCH_ATTEMPT.json', 'real_execution', 'real_supervision', 'LAUNCH_FAILURE.json')))

    setup()
    from supervision import supervise
    from closeout import finalize
    host = lambda timeout: {'committed_bytes': 20*1024**3, 'commit_limit_bytes': 40*1024**3, 'CPU_FIXTURE': True}
    child_summary = out/'child_summary.json'
    tag = 'f'*64
    command = [sys.executable, '-B', str(B/'cpu_child.py'), '--summary', str(child_summary), '--scope-hash', tag]
    sup = supervise(command, out/'supervision_success', host, timeout_seconds=10, interval=.1, cleanup_cap=2)
    check('supervisor_child_exits_and_owned_processes_clean', sup['status'] == 'WORKER_EXITED_OK' and sup['cleanup']['confirmed_no_live_owned'])
    closed = finalize(supervisor=sup, worker_path=child_summary, expected_status=STATUS, scope_sha256=tag,
      mode='CPU_FIXTURE', deadline=time.monotonic()+10, directories=(out/'supervision_success',),
      artifact_limit=10*1024**2, summary_path=out/'closeout_success.json', snapshot_path=out/'not_real_memory.json',
      host_query=lambda timeout: (_ for _ in ()).throw(AssertionError('No real telemetry in CPU closeout')))
    check('bounded_closeout_pass_no_host_query', closed['status'] == 'COMPLETE' and closed['final_host_query_attempts'] == 0)
    timed = supervise([sys.executable, '-B', str(B/'cpu_child.py'), '--sleep', '5'], out/'supervision_timeout',
                       host, timeout_seconds=.3, interval=.05, term_grace=.1, cleanup_cap=2)
    check('deadline_stops_and_cleans_owned_child', timed['status'] == 'STOP_DEADLINE' and timed['cleanup']['confirmed_no_live_owned'])
    low = supervise(command, out/'supervision_low_memory', lambda timeout: {'committed_bytes': 39*1024**3, 'commit_limit_bytes': 40*1024**3},
                      timeout_seconds=1, interval=.1, cleanup_cap=2)
    check('low_memory_never_launches_child', low['status'] == 'STOP_ADMISSION_LOW' and not low['worker_started'])
    close_late = finalize(supervisor=sup, worker_path=child_summary, expected_status=STATUS, scope_sha256=tag,
      mode='REAL', deadline=time.monotonic()+.01, directories=(out/'supervision_success',), artifact_limit=10*1024**2,
      summary_path=out/'closeout_late.json', snapshot_path=out/'never_snapshot.json',
      host_query=lambda timeout: (_ for _ in ()).throw(AssertionError('Insufficient reserve must deny query')))
    check('closeout_does_not_squeeze_host_query_into_expired_budget', close_late['status'] == 'STOP_NO_RETRY' and close_late['final_host_query_attempts'] == 0)
    check('no_Torch_HF_Peft_BNB_imported', not any(name in sys.modules for name in ('torch', 'transformers', 'peft', 'bitsandbytes')))
    verify()
    guard()
    result = {'status': 'PASS_REAL_WORKER_CPU_INTEGRATION_NOT_NF4', 'checks': CHECKS, 'check_count': len(CHECKS),
      'mode': 'CPU_FIXTURE', 'Python_files_syntax_checked': len(syntax), 'cases': results,
      'implementation_sha256': digest(implementation), 'source_pins': len(implementation['source_sha256']),
      'model_loads': 0, 'real_Executor_requests': 0, 'real_Proposer_forwards': 0, 'actual_optimizer_steps': 0,
      'GPU_operations': 0, 'paid_API_calls': 0, 'NF4_backward_validated': False,
      'elapsed_seconds': time.monotonic()-START, 'peak_RSS_KiB': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    save(B/'CPU_RESULTS.json', result)
    print(json.dumps(result))


if __name__ == '__main__':
    try: main()
    except BaseException as exc:
        save(B/'CPU_FAILURE.json', {'status': 'STOP_CPU_INTEGRATION_NO_GPU_NO_RETRY', 'error': repr(exc),
          'traceback': traceback.format_exc(), 'checks': CHECKS, 'elapsed_seconds': time.monotonic()-START,
          'peak_RSS_KiB': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
        raise
