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
    # Evaluation only: no checkpoint recomputation or backward.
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
    model.requires_grad_(False)
    if any(p.requires_grad for p in model.parameters()):
        raise RuntimeError('All weights must be frozen')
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
            self.counter = counter
            self.attempts = {'model_load_attempts': 1, 'model_loads': 1, 'tokenizer_loads': 1,
                             'optimizer_constructions': 0, 'optimizer_step_attempts': 0}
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
            if grad: raise PermissionError('Evaluation forbids gradients')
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

        def score(self, text, gold):
            packet = answer_value(text, role='EXECUTOR_VALUE')
            result = _metric.score(packet['rendered'] if packet['accepted'] else '', _metric.parse_number(gold))
            return {'strict': packet['accepted'], 'correct': bool(result['numeric_correct']),
                    'interface': packet, 'metric': result}

        def load_adapters(self):
            from fm_common import sha
            source = read(B/'ADAPTER_SOURCES.json')
            self.snapshots = {}
            for name, item in source.items():
                path = ROOT/item['path']
                if sha(path) != item['file_sha256']:
                    raise RuntimeError('Saved adapter source changed')
                state = torch.load(path, map_location='cpu', weights_only=True)
                if state['layout'] != layout:
                    raise RuntimeError('Adapter layout mismatch')
                weights = state['weights']
                if len(weights) != len(params) or any(w.dtype != p.dtype or tuple(w.shape) != tuple(p.shape) or not bool(torch.isfinite(w).all()) for w,p in zip(weights,params)):
                    raise RuntimeError('Invalid saved adapter tensors')
                self.snapshots[name] = weights
                self.restore(name)
                if self.parameter_hash() != item['parameter_sha256']:
                    raise RuntimeError('Loaded adapter parameter hash mismatch')
            self.restore('initial')
            save(out/'ADAPTER_LOAD_VERIFICATION.json', {'sources': source, 'all_frozen': True, 'optimizer_constructions': 0})

        def restore(self, name):
            if name not in ('initial', 'terminal'):
                raise PermissionError('Only two source checkpoints')
            with torch.no_grad():
                for p, weight in zip(params, self.snapshots[name]): p.copy_(weight.to(p.device))
            if self.parameter_hash() != read(B/'ADAPTER_SOURCES.json')[name]['parameter_sha256']:
                raise RuntimeError('Adapter restore hash mismatch')
            if any(p.requires_grad or p.grad is not None for p in model.parameters()):
                raise RuntimeError('Evaluation acquired gradient state')

        def save_failure_checkpoint(self):
            return {'saved': False, 'reason': 'Frozen source weights preserved; zero updates'}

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
                              lambda event: append(out/'backend_trace.jsonl', event), deadline, max_calls=672)
    def pre_hook(module, args, kwargs):
        ctx.guard(); roles.check()
        n = int(kwargs['input_ids'].numel())
        counter.add('root_forwards'); counter.add('root_fed_tokens', n)
        append(out/'root_trace.jsonl', {'root_attempt': counter.values['root_forwards'], 'role': roles.current,
               'input_tokens': n, 'request': active['request'], 'all_adapters_disabled': roles.current == 'Executor'})
    model.register_forward_pre_hook(pre_hook, with_kwargs=True)
    save(out/'runtime_metadata.json', {'model_loads': 1, 'tokenizer_loads': 1, 'LoRA': {'rank': 8, 'alpha': 16, 'dropout': 0},
      'optimizer': None, 'all_parameters_frozen': True,
      'base_dtypes_preserved': True, 'prepare_model_for_kbit_training_called': False,
      'gradient_checkpointing': 'disabled_no_backward', 'adapter_dtype': 'float32', 'base_sha256': frozen_hash,
      'frozen_executor_precision_matches_original_loader': True,
      'teacher_policy': 'full unmasked vocabulary sequence energy + EOS, slot menu softmax; distinct from old free generation'})
    return ctx
