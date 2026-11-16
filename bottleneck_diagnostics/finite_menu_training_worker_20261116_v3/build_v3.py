"""Construct a new version only. Never changes or launches the old attempt."""
from pathlib import Path
import shutil

B = Path(__file__).resolve().parent
OLD = B.parent/'finite_menu_training_worker_20261115_v2'


def replace(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError('Construction replacement count: '+old[:70])
    return text.replace(old, new)


def write(name, text):
    with (B/name).open('x') as f:
        f.write(text)


def main():
    for name in ('fm_roles.py', 'fm_tensor.py', 'fm_worker.py', 'fm_launch.py', 'fm_activate.py', 'cpu_child.py', 'cpu_tensor_check.py'):
        with (B/name).open('xb') as f:
            f.write((OLD/name).read_bytes())
    for name in ('MODEL_SPEC.json', 'CPU_TENSOR_RESULTS.json'):
        with (B/name).open('xb') as f:
            f.write((OLD/name).read_bytes())
    common = (OLD/'fm_common.py').read_text()
    common = replace(common, "KIND = 'USER_FINITE_MENU_RLOO_16_UPDATES_232_EXECUTOR'", "KIND = 'USER_FINITE_MENU_RLOO_DECOUPLED_GATE_DISTINCT_IS_V3'")
    common = replace(common, "STATUS = 'COMPLETE_FINITE_MENU_RLOO_SHORT_PILOT'", "STATUS = 'COMPLETE_DISTINCT_IS_RLOO_SHORT_PILOT'")
    write('fm_common.py', common)
    contracts = (OLD/'fm_contracts.py').read_text()
    contracts = replace(contracts, "    SIZE = {'train_parent': 16, 'train_reward': 8, 'eval_parent': 8, 'eval_query': 8}", "    LIMITS = {'train_parent': 16, 'train_reward': 120, 'eval_parent': 8, 'eval_query': 80}\n    SIZE = {'train_parent': 16, 'train_reward': 8, 'eval_parent': 8, 'eval_query': 8}")
    write('fm_contracts.py', contracts)
    engine = (OLD/'fm_engine.py').read_text()
    engine = replace(engine, 'from study_contract import Access', 'from distinct_pair import sample_distinct_pair, NUM_TRAIN_GROUPS, gate_rows\nfrom study_contract import Access')
    engine = replace(engine, "    gate_passed, step_records, behavior_records = False, [], []", "    learning_started, step_records, behavior_records = False, [], []")
    marker = "    for role, ids, gold in (('train_parent', train, train_gold), ('eval_parent', support, support, support_gold)):"
    # The exact original loop has three elements per tuple.
    marker = "    for role, ids, gold in (('train_parent', train, train_gold), ('eval_parent', support, support_gold)):"
    engine = replace(engine, marker, "    ctx.save_initial()\n    gate_ids, test_rows = gate_rows(data, read(ASSETS/'TRAIN_SCHEDULE.json'))\n    ctx.independent_gate(ctx.prompts(test_rows, gate_ids, False))\n    if not ctx.gate_passed or ctx.parameter_hash() != ctx.initial_hash:\n        raise RuntimeError('Independent no-update gate did not preserve initial parameters')\n\n"+marker)
    engine = replace(engine, "    ctx.save_initial()\n\n    for group in read(ASSETS/'TRAIN_SCHEDULE.json'):", "\n    for group in read(ASSETS/'TRAIN_SCHEDULE.json')[:NUM_TRAIN_GROUPS]:")
    engine = replace(engine, '        actions = sample_pair(behavior, rng)', "        actions, proposal = sample_distinct_pair(behavior, rng)")
    engine = replace(engine, "'updates_before': access.updates}", "'updates_before': access.updates, 'proposal': proposal,\n                  'estimator': 'OUTCOME_RLOO_DISTINCT_ORDERED_PAIR_WITH_DETACHED_IMPORTANCE_CORRECTION'}")
    engine = replace(engine, '        if not gate_passed and not terms:', '        if not learning_started and not terms:')
    engine = replace(engine, "'skipped_before_gate': True", "'skipped_before_learning_signal': True")
    engine = replace(engine, '        update = ctx.backward_and_step(prompts, actions, rewards, behavior, repeat_gate=not gate_passed)', "        update = ctx.backward_and_step(prompts, actions, rewards, behavior, repeat_gate=False,\n                                       importance_weight=proposal['detached_importance_weight'])")
    engine = replace(engine, '        gate_passed = True', '        learning_started = True')
    engine = replace(engine, '    if not gate_passed or access.updates < 1 or ctx.parameter_hash() == ctx.initial_hash:', '    if not learning_started or access.updates < 1 or ctx.parameter_hash() == ctx.initial_hash:')
    engine = replace(engine, 'pipeline_index != 116', 'pipeline_index != 112')
    engine = replace(engine, "'gradient_gate_passed': gate_passed", "'gradient_gate_passed': ctx.gate_passed")
    write('fm_engine.py', engine)
    runtime = (OLD/'fm_runtime.py').read_text()
    runtime = replace(runtime, '        def backward_and_step(self, prompts, actions, rewards, behavior, repeat_gate):', "        def backward_and_step(self, prompts, actions, rewards, behavior, repeat_gate, importance_weight):\n            if repeat_gate or not self.gate_passed or not 0 < importance_weight <= 1:\n                raise PermissionError('Independent gate and finite detached importance weight required')")
    runtime = replace(runtime, '                loss = selected_loss(selected, actions, rewards)', '                loss = selected_loss(selected, actions, rewards) * float(importance_weight)')
    start = runtime.index('            gate = None\n            if repeat_gate:')
    end = runtime.index('            if not self.gate_passed:', start)
    runtime = runtime[:start]+'            gate = None  # Independent gate has already completed without an optimizer step.\n'+runtime[end:]
    runtime = replace(runtime, '            if self.access.updates >= 16:', '            if self.access.updates >= 15:')
    runtime = replace(runtime, "'scalar_loss': loss_value,", "'scalar_loss': loss_value, 'detached_importance_weight': importance_weight,")
    new_gate = (B/'independent_gate_method.txt').read_text()
    runtime = replace(runtime, '        def backward_and_step(self, prompts, actions, rewards, behavior, repeat_gate, importance_weight):', new_gate+'\n        def backward_and_step(self, prompts, actions, rewards, behavior, repeat_gate, importance_weight):')
    write('fm_runtime.py', runtime)
    fixture = (OLD/'cpu_fixture.py').read_text()
    fixture = replace(fixture, "        if self.fault == 'no_signal':\n            return [[0., -10000., -10000.] for _ in (0, 1)]\n", '')
    fixture = replace(fixture, "        right = operations['draft_instruction'] == 'DRAFT_QUANTITIES'", "        right = operations['draft_instruction'] == 'DRAFT_QUANTITIES' and self.fault != 'no_signal'")
    fixture = replace(fixture, '    def backward_and_step(self, prompts, actions, rewards, behavior, repeat_gate):', "    def independent_gate(self, prompts):\n        if self.fault == 'energy_drift':\n            raise RuntimeError('Injected selected-energy cache drift')\n        for _ in range(14): self._teacher()\n        self.counter.add('parameter_backwards', 2)\n        gate = gradient_gate([1., 2.], [1.1, 2.] if self.fault == 'gradient_mismatch' else [1., 2.])\n        save(self.out/'INDEPENDENT_NUMERICAL_GATE.json', {**gate, 'CPU_fixture_only': True, 'optimizer_steps': 0})\n        if not gate['passed']: raise RuntimeError('Injected first-gradient mismatch')\n        self.gate_passed = True\n        return gate\n\n    def backward_and_step(self, prompts, actions, rewards, behavior, repeat_gate, importance_weight):\n        if repeat_gate or not self.gate_passed or not 0 < importance_weight <= 1:\n            raise PermissionError('Independent gate and importance weight required')")
    start = fixture.index('        gate = None\n        if repeat_gate:')
    end = fixture.index('        if not self.gate_passed:', start)
    fixture = fixture[:start]+'        gate = None\n'+fixture[end:]
    fixture = replace(fixture, "'scalar_loss': objective(behavior['energies'], actions, rewards)", "'scalar_loss': importance_weight*objective(behavior['energies'], actions, rewards)")
    write('cpu_fixture.py', fixture)
    integration = (OLD/'cpu_integration.py').read_text()
    integration = replace(integration, "            check('full_flow_116_pipeline_232_Executor_callbacks', value['pipeline_count'] == 116 and value['counter']['Executor_requests'] == 232)", "            check('full_flow_112_pipeline_224_Executor_callbacks', value['pipeline_count'] == 112 and value['counter']['Executor_requests'] == 224)")
    integration = replace(integration, "            check('full_flow_16_virtual_update_callbacks', value['updates'] == 16 and value['counter']['updates'] == 16)", "            check('full_flow_at_most15_virtual_update_callbacks', 1 <= value['updates'] <= 15 and value['counter']['updates'] == value['updates'])")
    integration = replace(integration, "            check('full_flow_17_virtual_backward_callbacks', value['counter']['parameter_backwards'] == 17)", "            check('full_flow_at_most17_virtual_backward_callbacks', value['counter']['parameter_backwards'] == value['updates']+2 and value['counter']['parameter_backwards'] <= 17)")
    integration = replace(integration, "summary['CPU_virtual_optimizer_callbacks'] == 16", "summary['CPU_virtual_optimizer_callbacks'] == value['updates']")
    write('cpu_integration.py', integration)
    print('New v3 constructed; no CPU suite, GPU, model load or optimizer operation performed by this builder.')


if __name__ == '__main__':
    main()
