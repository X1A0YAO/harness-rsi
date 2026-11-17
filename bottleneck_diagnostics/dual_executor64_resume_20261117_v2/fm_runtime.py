"""Deferred single-load NF4 context. Importing this module loads no model or Torch."""
import contextlib
import hashlib
import math
import os
import time

from fm_common import ASSETS, B, CAPS, ROOT, append, digest, read, save, setup


def load_context(out, deadline):
    setup()
    from probe_runtime import offline, fresh_host, verify_native, load_codec, load_real_model
    offline()
    spec = read(B/'MODEL_SPEC.json')
    fresh_host(out, 'preimport_memory.json', deadline)
    verify_native(spec, out, deadline)
    os.environ.update(CUBLAS_WORKSPACE_CONFIG=':4096:8', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    torch, codec = load_codec(spec)
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    data = read(ASSETS/'DATA.json')
    from utility_prompts import templates, executor_ids
    rebuilt = templates(codec, {'support': data['train_development']+data['evaluation_support'], 'query': data['evaluation_query']})
    if rebuilt != read(ASSETS/'EXECUTOR_TEMPLATES.json'):
        raise RuntimeError('HF/Rust Executor prompt mismatch before base load')
    completions = read(ASSETS/'COMPLETIONS.json')
    from menu_policy import OPS, cache
    from policy_core import coefficients, selected_loss
    for slot in range(2):
        for index, key in enumerate(OPS[slot]):
            if list(codec.encode(key))+[codec.eos_id] != completions['completion_ids_including_EOS'][slot][index]:
                raise RuntimeError('HF/Rust canonical completion mismatch before base load')
    base = load_real_model(torch, spec, out, deadline)
    # Deliberately do not call prepare_model_for_kbit_training: it recasts nonquantized
    # base tensors and changes the frozen Executor's numeric path. Preserve its dtypes.
    originals = [(name, p, p.dtype, tuple(p.shape)) for name, p in base.named_parameters()]
    original_buffers = [(name, p, p.dtype, tuple(p.shape)) for name, p in base.named_buffers()]
    from peft import LoraConfig, get_peft_model
    from peft.tuners.tuners_utils import BaseTunerLayer
    base.requires_grad_(False)
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0,
      target_modules=['q_proj', 'v_proj'], bias='none', task_type='CAUSAL_LM'), autocast_adapter_dtype=True)
    model.config.use_cache = False
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    params = [p for _, p in named]
    if sum(p.numel() for p in params) != 1605632 or any(p.dtype != torch.float32 or not p.is_cuda for p in params):
        raise RuntimeError('Unexpected FP32 LoRA layout/device')
    if any(p.requires_grad or p.dtype != dtype or tuple(p.shape) != shape for _, p, dtype, shape in originals):
        raise RuntimeError('Frozen base dtype/shape/gradient mutation')
    if any(isinstance(m, torch.nn.Dropout) and m.p != 0 for m in model.modules()):
        raise RuntimeError('Nonzero dropout is outside repeatability protocol')
    from fm_roles import Roles as BaseRoles
    from deterministic_role import StrictProposerRoles
    roles = StrictProposerRoles(torch, model, [m for m in model.modules() if isinstance(m, BaseTunerLayer)])
    from fm_contracts import Counters
    counter = Counters()
    from decoder import Backend
    from probe_engine import validate
    from torch_scores import sequence_energy
    from prompts import policy_ids
    from bottleneck_diagnostics.output_semantics_contract_v1.contracts import CATALOGUE, answer_value, _metric

    def tensor_bytes(h, value):
        from fm_tensor import update_tensor_hash
        update_tensor_hash(h, value)

    def base_hash():
        h = hashlib.sha256()
        def walk(x):
            if isinstance(x, torch.Tensor):
                h.update(str((str(x.dtype), tuple(x.shape))).encode())
                tensor_bytes(h, x)
            elif isinstance(x, dict):
                for k in sorted(x):
                    h.update(str(k).encode()); walk(x[k])
            elif isinstance(x, (tuple, list)):
                for part in x: walk(part)
            else:
                h.update(str(x).encode())
        for name, p, dtype, shape in originals+original_buffers:
            if p.dtype != dtype or tuple(p.shape) != shape or p.requires_grad:
                raise RuntimeError('Executor base changed dtype/shape/grad flag')
            h.update(name.encode()); walk(p)
            quant = getattr(p, 'quant_state', None)
            if quant is not None:
                walk(quant.as_dict(packed=False))
        return h.hexdigest()

    frozen_hash = base_hash()
    layout = [{'name': name, 'shape': list(p.shape), 'dtype': str(p.dtype), 'numel': p.numel()} for name, p in named]
    save(out/'LoRA_LAYOUT.json', layout)
    optimizer = torch.optim.AdamW(params, lr=1e-5, betas=(.9, .999), eps=1e-8,
                                 weight_decay=0.0, foreach=False, fused=False)
    active = {'purpose': None, 'request': None}

    class Registry:
        support = ()  # No autoregressive actor request is accepted by the backend.
        def split(self, key, phase):
            purpose = active['purpose']
            ctx.access.allow(purpose, [key])
            if phase != ('query' if purpose == 'eval_query' else 'initial'):
                raise PermissionError('Executor purpose/phase mismatch')
            return 'iid_query' if phase == 'query' else 'pilot'

    class Provider:
        device = torch.device('cuda:0')
        identity = 'PINNED_FROZEN_BASE_WITH_ALL_LORA_DISABLED'
        vocab_size = int(model.config.vocab_size)
        forward_attempts = 0
        def step(self, input_ids, past, processed):
            roles.check()
            if roles.current != 'Executor':
                raise PermissionError('Executor provider in a proposer role')
            if past is not None and int(past.get_seq_length()) != processed:
                raise RuntimeError('KV position mismatch')
            n = input_ids.shape[1]
            positions = torch.arange(processed, processed+n, dtype=torch.long, device=self.device)
            self.forward_attempts += 1
            output = model(input_ids=input_ids, attention_mask=torch.ones((1, processed+n), dtype=torch.long, device=self.device),
              position_ids=positions[None], cache_position=positions, past_key_values=past,
              use_cache=True, logits_to_keep=1, return_dict=True)
            if tuple(output.logits.shape) != (1, 1, self.vocab_size) or output.past_key_values is None or int(output.past_key_values.get_seq_length()) != processed+n:
                raise RuntimeError('Last-logit/KV contract')
            return output.logits[0, -1], output.past_key_values

    class ExecutorBackend(Backend):
        def validate(self, raw):
            value = super().validate(raw)
            if value['role'] != 'executor':
                raise PermissionError('No autoregressive Proposer requests in finite-menu scope')
            return value

    class Context:
        kind = 'REAL'
        def __init__(self):
            self.codec = codec
            self.counter = counter
            self.attempts = {'model_load_attempts': 1, 'model_loads': 1, 'tokenizer_loads': 1,
                             'optimizer_constructions': 1, 'optimizer_step_attempts': 0}
            self.teacher_rows, self.initial, self.terminal, self.access = [], None, None, None
            self.initial_hash = self.parameter_hash()
            self.initial_rng = None
            self.gate_passed = False
            self.last_artifact_check = 0.0

        def guard(self):
            if time.monotonic() >= deadline:
                raise RuntimeError('REAL worker deadline')
            if time.monotonic()-self.last_artifact_check >= 1.0:
                if sum(p.stat().st_size for p in out.rglob('*') if p.is_file()) > CAPS['artifact_bytes']-4096:
                    raise RuntimeError('Artifact cap/reserve')
                self.last_artifact_check = time.monotonic()

        def bind(self, access):
            self.access = access

        def parameter_hash(self):
            h = hashlib.sha256()
            for p in params: tensor_bytes(h, p)
            return h.hexdigest()

        def vector(self):
            return torch.cat([p.detach().flatten().cpu() for p in params])

        def grad_vector(self):
            return torch.cat([(torch.zeros_like(p) if p.grad is None else p.grad).detach().flatten().cpu() for p in params])

        def prompts(self, rows, ids, masked):
            return [policy_ids(codec, rows, ids, CATALOGUE, slot, masked=masked) for slot in (0, 1)]

        def resource(self):
            import resource
            return {'GPU_allocated': torch.cuda.memory_allocated(0), 'GPU_reserved': torch.cuda.memory_reserved(0),
                    'GPU_peak_allocated': torch.cuda.max_memory_allocated(0), 'peak_RSS_KiB': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}

        def one_energy(self, prompts, slot, action, *, grad):
            self.guard()
            counter.add('Proposer_teacher_forwards')
            serial = counter.values['Proposer_teacher_forwards']
            target = completions['completion_ids_including_EOS'][slot][action]
            started = time.monotonic()
            with roles.use('Proposer'), (contextlib.nullcontext() if grad else torch.no_grad()):
                value = sequence_energy(model, prompts[slot], target, eos_id=codec.eos_id, device='cuda:0')
            row = {'teacher_forward': serial, 'slot': slot, 'action': action, 'grad': grad,
                   'input_ids': prompts[slot]+target[:-1], 'completion_ids': target,
                   'energy': float(value.detach()), 'seconds': time.monotonic()-started, 'resource': self.resource()}
            save(out/f'teacher_{serial:03d}.json', row)
            self.teacher_rows.append({'teacher_forward': serial, 'slot': slot, 'action': action, 'grad': grad})
            return value

        def energies(self, prompts):
            return [[float(self.one_energy(prompts, slot, action, grad=False)) for action in range(3)] for slot in (0, 1)]

        def generate(self, key, operations, stage, purpose, pipeline, draft):
            self.guard()
            self.access.allow(purpose, [key])
            ids = executor_ids(rebuilt, key, operations, stage, () if draft is None else draft['kept_ids'])
            receipt = counter.values['Executor_requests']
            counter.add('Executor_requests')
            q = {'receipt': receipt, 'role': 'executor', 'phase': 'query' if purpose == 'eval_query' else 'initial',
                 'task_ids': [key], 'input_ids': ids, 'max_new_tokens': 512 if stage == 'draft' else 64,
                 'metadata': {'pipeline': pipeline, 'stage': stage, 'purpose': purpose, 'operations': operations},
                 'stream_id': None, 'policy': {'sample': False, 'temperature': 1, 'top_p': 1, 'top_k': 0,
                   'eos_id': codec.eos_id, 'suppress_ids': sorted(codec.special_ids-{codec.eos_id})}}
            save(out/f'request_{receipt:03d}.json', q)
            active.update(purpose=purpose, request=receipt)
            started = time.monotonic()
            try:
                with roles.use('Executor'):
                    raw = backend.generate(json_bytes(q))
                value = validate(raw, q, codec)
                counter.add('Executor_output_tokens', len(value['generated_ids']))
                value.update(seconds=time.monotonic()-started, raw=raw, resource=self.resource(), receipt=receipt)
                save(out/f'response_{receipt:03d}.json', value)
                return value
            finally:
                active.update(purpose=None, request=None)
                self.set_trainable(False)

        def score(self, text, gold):
            packet = answer_value(text, role='EXECUTOR_VALUE')
            result = _metric.score(packet['rendered'] if packet['accepted'] else '', _metric.parse_number(gold))
            return {'strict': packet['accepted'], 'correct': bool(result['numeric_correct']),
                    'interface': packet, 'metric': result}

        def set_trainable(self, enabled):
            model.requires_grad_(False)
            for p in params: p.requires_grad_(enabled)
            if not enabled:
                optimizer.zero_grad(set_to_none=True)

        def load_start(self):
            from fm_common import sha
            source = read(B/'INITIAL_CHECKPOINT.json')
            if sha(ROOT/source['path']) != source['file_sha256']:
                raise RuntimeError('P0 source hash changed')
            state = torch.load(ROOT/source['path'], map_location='cpu', weights_only=True)
            if state['layout'] != layout or len(state['weights']) != len(params):
                raise RuntimeError('P0 layout mismatch')
            with torch.no_grad():
                for p, w in zip(params, state['weights']):
                    if w.dtype != p.dtype or w.shape != p.shape or not bool(torch.isfinite(w).all()):
                        raise RuntimeError('Invalid P0 tensor')
                    p.copy_(w.to(p.device))
            self.initial_hash = self.parameter_hash()
            if self.initial_hash != source['parameter_sha256'] or optimizer.state:
                raise RuntimeError('P0 hash or empty optimizer mismatch')
            self.set_trainable(False)
            return {'parameter_sha256': self.initial_hash, 'source': source, 'optimizer_empty': True}

        def save_initial(self):
            self.initial = [p.detach().cpu().clone() for p in params]
            torch.save({'layout': layout, 'weights': self.initial, 'sha256': self.initial_hash}, out/'initial_adapter.pt')
            self.initial_rng = (torch.get_rng_state(), torch.cuda.get_rng_state_all())

        def save_resume_checkpoint(self, name):
            if not name.endswith('.pt') or '/' in name:
                raise ValueError('Owned checkpoint filename required')
            path = out/name
            torch.save({'layout': layout, 'weights': [p.detach().cpu().clone() for p in params],
                        'parameter_sha256': self.parameter_hash(), 'optimizer': optimizer.state_dict(),
                        'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all(),
                        'counters': dict(counter.values), 'attempts': dict(self.attempts)}, path)
            from fm_common import sha
            return {'path': str(path.relative_to(ROOT)), 'file_sha256': sha(path),
                    'parameter_sha256': self.parameter_hash(), 'optimizer_state_entries': len(optimizer.state)}

        def save_terminal(self):
            self.terminal = [p.detach().cpu().clone() for p in params]
            torch.save({'layout': layout, 'weights': self.terminal, 'sha256': self.parameter_hash(),
                        'optimizer': optimizer.state_dict()}, out/'terminal_adapter_optimizer.pt')

        def restore(self, name):
            if not self.access.training_sealed or name not in ('initial', 'terminal'):
                raise PermissionError('Only sealed evaluation adapter restoration')
            weights = self.initial if name == 'initial' else self.terminal
            with torch.no_grad():
                for p, weight in zip(params, weights): p.copy_(weight.to(p.device))

        def independent_gate(self, prompts):
            from g4_policy import energy_linear_form
            if self.access.training_sealed or self.counter.values['updates'] or optimizer.state:
                raise PermissionError('Gate requires fresh parameters and empty optimizer')
            binding = self.parameter_hash()
            state = (torch.get_rng_state(), torch.cuda.get_rng_state_all())
            record = {'purpose': 'NUMERICAL_ONLY_ARTIFICIAL_COEFFICIENTS_NOT_TASK_REWARDS',
                      'actions': [[0, 0], [1, 0], [0, 0], [1, 0]],
                      'artificial_energy_numerators': {'0:0': -8, '0:1': 8}, 'denominator': 24,
                      'passed': False, 'optimizer_steps': 0, 'phase': 'cache',
                      'same_schedule_pair': None, 'extra_menu_pair': None,
                      'thresholds': {'energy_abs': 1e-5, 'probability_abs': 1e-5, 'loss_abs': 1e-5,
                                     'relative_gradient_l2': 1e-3, 'gradient_cosine_min': .999999},
                      'A1_A2_schedule': ['zero_grad', 'restore_RNG', 'grad(0,0)', 'grad(0,1)', 'direct_scalar_backward'],
                      'A3_schedule': ['zero_grad', 'restore_RNG', 'grad(0,0)', 'grad(0,1)',
                                      'no_grad(0,2)', 'no_grad(1,0)', 'no_grad(1,1)', 'no_grad(1,2)', 'direct_scalar_backward']}
            try:
                cached = cache(self.energies(prompts), context_sha256=digest(prompts),
                               parameter_sha256=binding, completion_sha256=digest(completions))
                record['behavior_cache'] = cached
                record['normalized_full_menu_scalar_loss'] = (-8*cached['log_probs'][0][0]+8*cached['log_probs'][0][1])/24
                save(out/'INDEPENDENT_GATE_CACHE.json', record)
                keys = ((0, 0), (0, 1))
                def backward(label, extra):
                    self.guard()
                    optimizer.zero_grad(set_to_none=True)
                    torch.set_rng_state(state[0]); torch.cuda.set_rng_state_all(state[1])
                    values = {key: self.one_energy(prompts, *key, grad=True) for key in keys}
                    if extra:
                        for key in ((0, 2), (1, 0), (1, 1), (1, 2)):
                            values[key] = self.one_energy(prompts, *key, grad=False)
                        rebuilt = cache([[float(values[s, a].detach()) for a in range(3)] for s in range(2)],
                          context_sha256=digest(prompts), parameter_sha256=binding, completion_sha256=digest(completions))
                        record['recomputed_probabilities'] = rebuilt['probabilities']
                        record['cache_probability_max_difference'] = max(abs(x-y) for s in range(2)
                          for x, y in zip(cached['probabilities'][s], rebuilt['probabilities'][s]))
                        if record['cache_probability_max_difference'] > 1e-5:
                            raise RuntimeError('Gate full probability cache mismatch')
                    maximum = max(abs(float(v.detach())-cached['energies'][s][a]) for (s, a), v in values.items())
                    record[label+'_cache_energy_max_difference'] = maximum
                    if maximum > 1e-5:
                        raise RuntimeError('Gate recomputed energy mismatch')
                    loss = energy_linear_form({key: values[key] for key in keys}, {(0, 0): -8, (0, 1): 8})
                    if not bool(torch.isfinite(loss)) or abs(float(loss.detach())-record['normalized_full_menu_scalar_loss']) > 1e-5:
                        raise RuntimeError('Gate direct/normalized scalar mismatch')
                    counter.add('parameter_backwards')
                    with roles.use('Proposer'):
                        loss.backward()
                    torch.cuda.synchronize()
                    gradient = self.grad_vector()
                    norm = float(gradient.double().norm())
                    if not bool(torch.isfinite(gradient).all()) or not norm > 0:
                        raise RuntimeError('Gate gradient zero or nonfinite')
                    torch.save(gradient, out/('independent_'+label+'_gradient.pt'))
                    record[label+'_gradient_norm'] = norm
                    record[label+'_scalar_loss'] = float(loss.detach())
                    return gradient, float(loss.detach()), {str(k): float(values[k].detach()) for k in keys}
                def compare(left, right):
                    a, b = left[0].double(), right[0].double()
                    metrics = {'relative_l2': float((a-b).norm())/float(a.norm()),
                               'cosine': float(torch.dot(a, b))/(float(a.norm())*float(b.norm())),
                               'loss_difference': abs(left[1]-right[1]),
                               'selected_energy_repeat_max_difference': max(abs(left[2][k]-right[2][k]) for k in left[2])}
                    metrics['passed'] = metrics['relative_l2'] <= 1e-3 and metrics['cosine'] >= .999999 and metrics['loss_difference'] <= 1e-5 and metrics['selected_energy_repeat_max_difference'] <= 1e-5
                    return metrics
                record['phase'] = 'A1_selected_only'
                a1 = backward('A1', False)
                record['phase'] = 'A2_identical_selected_only_schedule'
                a2 = backward('A2', False)
                record['same_schedule_pair'] = compare(a1, a2)
                record.update(relative_l2=record['same_schedule_pair']['relative_l2'], cosine=record['same_schedule_pair']['cosine'])
                if not record['same_schedule_pair']['passed']:
                    raise RuntimeError('Gate identical-call-schedule repeatability failed')
                record['phase'] = 'A3_extra_unused_menu_forwards'
                a3 = backward('A3', True)
                record['extra_menu_pair'] = compare(a2, a3)
                record.update(relative_l2=record['extra_menu_pair']['relative_l2'], cosine=record['extra_menu_pair']['cosine'])
                if not record['extra_menu_pair']['passed']:
                    raise RuntimeError('Gate extra-menu-forward comparison failed')
                if self.parameter_hash() != binding or optimizer.state or self.attempts['optimizer_step_attempts']:
                    raise RuntimeError('Gate changed parameters or optimizer state')
                record['phase'] = 'passed_before_cleanup'
                record['passed'] = True
            except BaseException as exc:
                record['error'] = repr(exc)
                raise
            finally:
                optimizer.zero_grad(set_to_none=True)
                torch.set_rng_state(state[0]); torch.cuda.set_rng_state_all(state[1])
                record['test_gradients_cleared'] = all(p.grad is None for p in params)
                record['parameter_sha256_after'] = self.parameter_hash()
                record['optimizer_state_entries_after'] = len(optimizer.state)
                save(out/'INDEPENDENT_NUMERICAL_GATE.json', record)
            if not record['test_gradients_cleared']:
                raise RuntimeError('Gate gradients not cleared')
            self.gate_passed = True
            return record

        def backward_and_step(self, prompts, actions, rewards, behavior, repeat_gate):
            if repeat_gate or not self.gate_passed:
                raise PermissionError('Independent gate and finite detached importance weight required')
            if self.access.training_sealed or self.parameter_hash() != behavior['parameter_sha256']:
                raise PermissionError('Stale/terminal update')
            before = self.vector()
            binding = self.parameter_hash()
            state = (torch.get_rng_state(), torch.cuda.get_rng_state_all())
            terms = coefficients(actions, rewards, behavior)
            keys = list(terms) if terms else [(0, actions[0][0])]
            def backward():
                optimizer.zero_grad(set_to_none=True)
                selected = {key: self.one_energy(prompts, *key, grad=True) for key in keys}
                maximum = max(abs(float(value.detach())-behavior['energies'][s][a]) for (s, a), value in selected.items())
                if maximum > 1e-5:
                    raise RuntimeError('Selected sequence energy differs from behavior cache')
                loss = selected_loss(selected, actions, rewards, behavior)
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError('Nonfinite direct scalar loss')
                counter.add('parameter_backwards')
                # Keep the Proposer owner active for checkpoint recomputation and role audit.
                with roles.use('Proposer'):
                    loss.backward()
                torch.cuda.synchronize()
                grad = self.grad_vector()
                if not bool(torch.isfinite(grad).all()) or not float(grad.double().norm()) > 0:
                    raise RuntimeError('Zero or nonfinite real task LoRA gradient')
                return float(loss.detach()), grad, maximum, {f'{s}:{a}': float(v.detach()) for (s, a), v in selected.items()}
            loss_value, gradient, maximum, selected_energies = backward()
            gate = None  # Independent gate has already completed without an optimizer step.
            if not self.gate_passed:
                raise PermissionError('Optimizer step before gradient gate')
            norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True))
            if self.access.updates >= 16:
                raise RuntimeError('Optimizer step cap')
            counter.add('updates')
            self.attempts['optimizer_step_attempts'] += 1
            optimizer.step()
            torch.cuda.synchronize()
            after = self.vector()
            if not bool(torch.isfinite(after).all()):
                raise RuntimeError('Nonfinite adapter after update')
            delta = after-before
            if self.parameter_hash() == binding or not float(delta.double().norm()) > 0:
                raise RuntimeError('Task optimizer step produced no parameter change')
            mom1 = sum(float(v['exp_avg'].double().square().sum()) for v in optimizer.state.values())
            mom2 = sum(float(v['exp_avg_sq'].double().square().sum()) for v in optimizer.state.values())
            steps = sorted({int(v['step'].item()) for v in optimizer.state.values()})
            return {'gate_passed': True, 'new_gate': gate, 'parameter_hash_before': binding,
                    'parameter_hash_after': self.parameter_hash(), 'scalar_loss': loss_value, 'estimator': 'K4_IID_LOCAL_FIVE_ACTION_RLOO',
                    'selected_energy_max_difference': maximum, 'raw_gradient_norm': float(gradient.double().norm()),
                    'energy_coefficients': {f'{s}:{a}': v for (s,a),v in terms.items()},
                    'gradient_nonzero_elements': int((gradient != 0).sum()),
                    'preclip_norm': norm, 'clip_factor': min(1.0, 1.0/(norm+1e-6)), 'update_norm': float(delta.norm()),
                    'update_dot_unclipped_gradient': float(torch.dot(delta.double(), gradient.double())),
                    'AdamW_exp_avg_norm': math.sqrt(mom1), 'AdamW_exp_avg_sq_norm': math.sqrt(mom2), 'AdamW_steps': steps}

        def save_failure_checkpoint(self):
            if time.monotonic() >= deadline:
                return {'saved': False, 'reason': 'Worker deadline: no extra checkpoint runtime'}
            size = sum(p.stat().st_size for p in out.rglob('*') if p.is_file())
            if size+32*1024**2 > CAPS['artifact_bytes']-4096:
                return {'saved': False, 'reason': 'No reserved artifact capacity for failure checkpoint'}
            weights = [p.detach().cpu().clone() for p in params]
            torch.save({'layout': layout, 'weights': weights, 'optimizer': optimizer.state_dict(),
                        'runtime_attempts': self.attempts}, out/'failure_adapter_optimizer.pt')
            return {'saved': True, 'path': 'failure_adapter_optimizer.pt'}

        def final_checks(self):
            after = base_hash()
            if after != frozen_hash:
                raise RuntimeError('Executor base/quantization state changed')
            if counter.values['updates'] != self.access.updates or backend.calls != counter.values['Executor_requests']:
                raise RuntimeError('Actual update/request conservation')
            return {'base_tensor_and_quant_state_sha256_before': frozen_hash, 'base_tensor_and_quant_state_sha256_after': after,
                    'all_Executor_root_calls_adapter_disabled': True, 'base_dtype_preserved': True,
                    'scope_has_no_extra_unbudgeted_parity_model_calls': True}

    def json_bytes(value):
        import json
        return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()

    ctx = Context()
    backend = ExecutorBackend(Provider(), Registry(), codec.eos_id, codec.special_ids-{codec.eos_id}, codec.valid_ids,
                              lambda event: append(out/'backend_trace.jsonl', event), deadline, max_calls=524)
    def pre_hook(module, args, kwargs):
        ctx.guard(); roles.check()
        n = int(kwargs['input_ids'].numel())
        counter.add('root_forwards'); counter.add('root_fed_tokens', n)
        append(out/'root_trace.jsonl', {'root_attempt': counter.values['root_forwards'], 'role': roles.current,
               'input_tokens': n, 'request': active['request'], 'all_adapters_disabled': roles.current == 'Executor'})
    model.register_forward_pre_hook(pre_hook, with_kwargs=True)
    save(out/'runtime_metadata.json', {'model_loads': 1, 'tokenizer_loads': 1, 'LoRA': {'rank': 8, 'alpha': 16, 'dropout': 0},
      'optimizer': {'name': 'AdamW', 'lr': 1e-5, 'weight_decay': 0.0, 'betas': [.9, .999], 'eps': 1e-8, 'foreach': False, 'fused': False},
      'base_dtypes_preserved': True, 'prepare_model_for_kbit_training_called': False,
      'gradient_checkpointing': 'nonreentrant', 'adapter_dtype': 'float32', 'base_sha256': frozen_hash,
      'frozen_executor_precision_matches_original_loader': True,
      'teacher_policy': 'full unmasked vocabulary sequence energy + EOS, slot menu softmax; distinct from old free generation'})
    return ctx
