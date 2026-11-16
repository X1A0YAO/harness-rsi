"""Create v4 from frozen v3 source only; no overwrites or experiment launch."""
from pathlib import Path
B = Path(__file__).resolve().parent
OLD = B.parent/'finite_menu_training_worker_20261116_v3'


def change(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError('Construction occurrence count: '+old[:90])
    return text.replace(old, new)


def write(name, value):
    with (B/name).open('x') as f:
        f.write(value)


def main():
    for name in ('fm_roles.py', 'fm_tensor.py', 'fm_worker.py', 'fm_launch.py', 'fm_activate.py', 'cpu_child.py',
                 'cpu_tensor_check.py', 'MODEL_SPEC.json', 'CPU_TENSOR_RESULTS.json'):
        with (B/name).open('xb') as f:
            f.write((OLD/name).read_bytes())
    common = (OLD/'fm_common.py').read_text()
    common = change(common, 'USER_FINITE_MENU_RLOO_DECOUPLED_GATE_DISTINCT_IS_V3', 'USER_FINITE_MENU_IID_G4_RLOO_MATCHED_SCHEDULE_GATE_V4')
    common = change(common, 'COMPLETE_DISTINCT_IS_RLOO_SHORT_PILOT', 'COMPLETE_IID_G4_RLOO_SHORT_PILOT')
    write('fm_common.py', common)
    contracts = (OLD/'fm_contracts.py').read_text()
    contracts = change(contracts, "'train_reward': 120", "'train_reward': 128")
    contracts = change(contracts, "'train_reward': 8, 'eval_parent': 8, 'eval_query': 8}", "'train_reward': 16, 'eval_parent': 8, 'eval_query': 8}")
    write('fm_contracts.py', contracts)
    engine = (OLD/'fm_engine.py').read_text()
    engine = change(engine, 'from distinct_pair import sample_distinct_pair, NUM_TRAIN_GROUPS, gate_rows',
                    'from g4_policy import sample_g4, NUM_TRAIN_GROUPS, gate_rows, advantages_g4, coefficients_g4 as coefficients')
    engine = change(engine, 'Reserve the whole G2 x two-task cost', 'Reserve the whole G4 x two-task cost')
    engine = change(engine, 'sample_distinct_pair(behavior, rng)', 'sample_g4(behavior, rng)')
    engine = change(engine, "'advantages': [rewards[0]-rewards[1], rewards[1]-rewards[0]],", "'advantages': advantages_g4(rewards),")
    engine = change(engine, 'OUTCOME_RLOO_DISTINCT_ORDERED_PAIR_WITH_DETACHED_IMPORTANCE_CORRECTION', 'OUTCOME_RLOO_G4_IID_LEAVE_ONE_OUT')
    engine = change(engine, "repeat_gate=False,\n                                       importance_weight=proposal['detached_importance_weight'])", 'repeat_gate=False)')
    engine = change(engine, 'pipeline_index != 112', 'pipeline_index != 116')
    write('fm_engine.py', engine)
    runtime = (OLD/'fm_runtime.py').read_text()
    runtime = change(runtime, '    from menu_policy import OPS, coefficients, cache', '    from menu_policy import OPS, cache\n    from g4_policy import coefficients_g4 as coefficients, selected_loss_g4 as selected_loss')
    runtime = change(runtime, '    from torch_scores import sequence_energy, selected_loss', '    from torch_scores import sequence_energy')
    start = runtime.index('        def independent_gate(self, prompts):')
    end = runtime.index('        def backward_and_step(', start)
    runtime = runtime[:start]+(B/'gate_method.txt').read_text()+'\n'+runtime[end:]
    runtime = change(runtime, 'def backward_and_step(self, prompts, actions, rewards, behavior, repeat_gate, importance_weight):',
                     'def backward_and_step(self, prompts, actions, rewards, behavior, repeat_gate):')
    runtime = change(runtime, 'if repeat_gate or not self.gate_passed or not 0 < importance_weight <= 1:', 'if repeat_gate or not self.gate_passed:')
    runtime = change(runtime, 'selected_loss(selected, actions, rewards) * float(importance_weight)', 'selected_loss(selected, actions, rewards)')
    runtime = change(runtime, 'if self.access.updates >= 15:', 'if self.access.updates >= 8:')
    runtime = change(runtime, "'scalar_loss': loss_value, 'detached_importance_weight': importance_weight,", "'scalar_loss': loss_value, 'estimator': 'IID_G4_LOO',")
    write('fm_runtime.py', runtime)
    fixture = (OLD/'cpu_fixture.py').read_text()
    fixture = change(fixture, 'from menu_policy import coefficients, objective', 'from g4_policy import coefficients_g4 as coefficients, objective_g4 as objective')
    start = fixture.index('    def independent_gate(self, prompts):')
    end = fixture.index('    def backward_and_step(', start)
    new_gate = '''    def independent_gate(self, prompts):
        if self.fault == 'energy_drift':
            raise RuntimeError('Injected selected-energy cache drift')
        amount, backwards = (10, 2) if self.fault == 'gradient_mismatch' else (16, 3)
        for _ in range(amount): self._teacher()
        self.counter.add('parameter_backwards', backwards)
        same = gradient_gate([1., 2.], [1.1, 2.] if self.fault == 'gradient_mismatch' else [1., 2.])
        extra = None if not same['passed'] else gradient_gate([1., 2.], [1.1, 2.] if self.fault == 'extra_mismatch' else [1., 2.])
        save(self.out/'INDEPENDENT_NUMERICAL_GATE.json', {'same_schedule_pair': same, 'extra_menu_pair': extra,
             'passed': same['passed'] and extra['passed'], 'CPU_fixture_only': True, 'optimizer_steps': 0})
        if not same['passed']: raise RuntimeError('Injected first-gradient mismatch')
        if not extra['passed']: raise RuntimeError('Injected extra-forward mismatch')
        self.gate_passed = True

'''
    fixture = fixture[:start]+new_gate+fixture[end:]
    fixture = change(fixture, 'def backward_and_step(self, prompts, actions, rewards, behavior, repeat_gate, importance_weight):',
                     'def backward_and_step(self, prompts, actions, rewards, behavior, repeat_gate):')
    fixture = change(fixture, 'if repeat_gate or not self.gate_passed or not 0 < importance_weight <= 1:', 'if repeat_gate or not self.gate_passed:')
    fixture = change(fixture, 'importance_weight*objective(behavior[\'energies\'], actions, rewards)', 'objective(behavior[\'energies\'], actions, rewards)')
    write('cpu_fixture.py', fixture)
    checks = (OLD/'cpu_integration.py').read_text()
    checks = change(checks, "('cached_energy_failure', 'energy_drift', 'cache drift'),", "('cached_energy_failure', 'energy_drift', 'cache drift'),\n             ('extra_forward_failure', 'extra_mismatch', 'extra-forward'),")
    checks = change(checks, "value['pipeline_count'] == 112 and value['counter']['Executor_requests'] == 224", "value['pipeline_count'] == 116 and value['counter']['Executor_requests'] == 232")
    checks = change(checks, 'full_flow_112_pipeline_224_Executor_callbacks', 'full_flow_116_pipeline_232_Executor_callbacks')
    checks = change(checks, "1 <= value['updates'] <= 15", "1 <= value['updates'] <= 8")
    checks = change(checks, 'full_flow_at_most15_virtual_update_callbacks', 'full_flow_at_most8_virtual_update_callbacks')
    checks = change(checks, "value['counter']['parameter_backwards'] == value['updates']+2", "value['counter']['parameter_backwards'] == value['updates']+3")
    write('cpu_integration.py', checks)
    print('New v4 constructed; no checks, model operations or training executed by this builder.')


if __name__ == '__main__':
    main()
