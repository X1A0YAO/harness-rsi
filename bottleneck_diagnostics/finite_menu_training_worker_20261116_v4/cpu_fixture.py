"""Hardware seam only: virtual counters, no Torch/model/optimizer or parameter update."""
from fm_common import ASSETS, CAPS, append, digest, read, save, setup
from fm_contracts import Counters, gradient_gate
from g4_policy import coefficients_g4 as coefficients, objective_g4 as objective


class Fixture:
    kind = 'CPU_FIXTURE'
    def __init__(self, out, deadline, fault=None):
        self.out, self.deadline, self.fault = out, deadline, fault
        self.counter = Counters()
        self.attempts = {'model_loads': 0, 'tokenizer_loads': 0, 'optimizer_constructions': 0,
                         'actual_optimizer_steps': 0, 'virtual_optimizer_callbacks': 0}
        self.revision, self.access, self.gate_passed = 0, None, False
        self.initial_hash = self.parameter_hash()
        self.snapshots = {}
        setup()
        from bottleneck_diagnostics.output_semantics_contract_v1.contracts import answer_value, _metric
        self.interface, self.metric = answer_value, _metric

    def guard(self):
        import time
        if time.monotonic() >= self.deadline:
            raise RuntimeError('CPU fixture deadline')

    def bind(self, access):
        self.access = access

    def parameter_hash(self):
        return digest({'virtual_fixture_revision': self.revision})

    def prompts(self, rows, ids, masked):
        if len(rows) != 2 or [x['task_id'] for x in rows] != ids:
            raise PermissionError('Fixture support order')
        return [[len(str(rows)), int(masked), slot] for slot in (0, 1)]

    def _teacher(self):
        self.counter.add('Proposer_teacher_forwards')
        self.counter.add('root_forwards')
        self.counter.add('root_fed_tokens', 6)

    def energies(self, prompts):
        self.guard()
        for _ in range(6): self._teacher()
        return [[-.1*a+.01*self.revision*(a+s) for a in range(3)] for s in (0, 1)]

    def generate(self, key, operations, stage, purpose, pipeline, draft):
        self.guard()
        self.access.allow(purpose, [key])
        self.counter.add('Executor_requests')
        n = self.counter.values['Executor_requests']
        if self.fault == 'request_failure' and n == 7:
            raise RuntimeError('Injected fixture request failure; terminal')
        if self.fault == 'parent_mutation' and n == 1:
            self.revision += 1
        self.counter.add('Executor_output_tokens')
        self.counter.add('root_forwards')
        self.counter.add('root_fed_tokens', 1)
        if purpose.startswith('train_'):
            gold = read(ASSETS/'TRAIN_GOLD.json')[key]
        elif purpose == 'eval_parent':
            gold = read(ASSETS/'EVALUATION_SUPPORT_GOLD.json')[key]
        else:
            if not self.access.training_sealed:
                raise PermissionError('Fixture cannot obtain outer gold before seal')
            gold = read(ASSETS/'EVALUATION_QUERY_GOLD.json')[key]
        # Fixture gold is used only to create controlled parser/correctness branches.
        # It is not a model prediction or a real Executor result.
        right = operations['draft_instruction'] == 'DRAFT_QUANTITIES' and self.fault != 'no_signal'
        text = gold if right else str(self.metric.parse_number(gold)+1)
        return {'text': text if stage == 'review' else 'CPU fixture draft', 'kept_ids': [1],
                'generated_ids': [1], 'CPU_fixture': True, 'receipt': n-1}

    def score(self, text, gold):
        packet = self.interface(text, role='EXECUTOR_VALUE')
        value = self.metric.score(packet['rendered'] if packet['accepted'] else '', self.metric.parse_number(gold))
        return {'strict': packet['accepted'], 'correct': bool(value['numeric_correct']), 'CPU_fixture': True}

    def save_initial(self):
        self.snapshots['initial'] = self.revision
        save(self.out/'INITIAL_FIXTURE_ONLY.json', {'virtual_revision': self.revision, 'actual_parameters': 0})

    def save_terminal(self):
        self.snapshots['terminal'] = self.revision
        save(self.out/'TERMINAL_FIXTURE_ONLY.json', {'virtual_revision': self.revision, 'actual_parameters': 0})

    def restore(self, name):
        if not self.access.training_sealed:
            raise PermissionError('No fixture checkpoint swapping before seal')
        self.revision = self.snapshots[name]
        if self.fault == 'bad_restore' and name == 'terminal':
            self.revision += 1

    def independent_gate(self, prompts):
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

    def backward_and_step(self, prompts, actions, rewards, behavior, repeat_gate):
        if repeat_gate or not self.gate_passed:
            raise PermissionError('Independent gate and importance weight required')
        if self.access.training_sealed or self.parameter_hash() != behavior['parameter_sha256']:
            raise PermissionError('Stale fixture behavior or terminal training')
        terms = coefficients(actions, rewards)
        amount = len(terms) if terms else 1
        for _ in range(amount): self._teacher()
        if self.fault == 'energy_drift':
            raise RuntimeError('Injected selected-energy cache drift')
        self.counter.add('parameter_backwards')
        gate = None
        if not self.gate_passed:
            raise PermissionError('Virtual optimizer callback before gate')
        before = self.parameter_hash()
        self.counter.add('updates')
        self.attempts['virtual_optimizer_callbacks'] += 1
        self.revision += 1
        return {'parameter_hash_before': before, 'gate_passed': True, 'new_gate': gate,
                'scalar_loss': objective(behavior['energies'], actions, rewards), 'CPU_virtual_step_only': True}

    def final_checks(self):
        return {'CPU_fixture_only': True, 'real_NF4_base_or_optimizer_tested': False,
                'actual_parameter_updates': 0}

    def save_failure_checkpoint(self):
        save(self.out/'FAILURE_FIXTURE_ONLY.json', {'virtual_revision': self.revision, 'actual_parameters': 0})
        return {'saved': True, 'CPU_fixture_only': True, 'actual_parameters': 0}
