"""One immutable local model for both evaluation roles."""
import os
import sys
import time

from common import ROOT, append, dump


def sampling_for(role, kwargs):
    if role == 'proposer':
        return {'temperature': .6, 'top_p': .95, 'top_k': 20,
                'presence_penalty': 0., 'max_new_tokens': 1024}
    limit = int(kwargs.get('max_tokens', 256))
    settings = {'temperature': float(kwargs.get('temperature', .7)),
                'top_p': float(kwargs.get('top_p', .8)),
                'top_k': int(kwargs.get('top_k', 20)),
                'presence_penalty': float(kwargs.get('presence_penalty', 1.5)),
                'max_new_tokens': min(256, limit)}
    if not (0 <= settings['temperature'] <= 2 and
            0 < settings['top_p'] <= 1 and 1 <= settings['top_k'] <= 20 and
            0 <= settings['presence_penalty'] <= 2 and limit >= 1):
        raise ValueError('Unsupported sampling settings')
    return settings


def sample(torch, logits, generated, rng, settings):
    from objectives import sampling_support
    logits = logits.float()
    penalty = settings['presence_penalty']
    if generated and penalty:
        logits = logits.clone()
        logits[sorted(set(generated))] -= penalty
    temperature = settings['temperature']
    if temperature == 0:
        return int(logits.argmax()), 0.
    support = sampling_support(logits, temperature, settings['top_k'], settings['top_p'])
    probs = (logits[support] / temperature).softmax(-1).cpu()
    index = int(torch.multinomial(probs, 1, generator=rng))
    return int(support[index]), float(probs[index].log())


class LocalModel:
    def __init__(self, out, cfg):
        self.out = out
        self.caps = cfg['caps']
        self.deadline = time.monotonic() + self.caps['wall_seconds']
        self.count = dict.fromkeys(('model_loads', 'proposer_requests', 'solver_requests',
                                   'task_executions', 'new_tokens', 'root_forwards',
                                   'backwards', 'updates', 'external_api_calls'), 0)
        self.last_host = time.monotonic()
        sys.path.insert(0, str(ROOT / 'deployments/qwen3_4b_bnb_v1'))
        from load_qwen4b import load
        self.add('model_loads')
        self.model, self.tokenizer, admission = load()
        import torch
        from bottleneck_diagnostics.resource_load_v1.controller import host_snapshot, headroom_gib
        from roles import parameter_hash
        self.torch = torch
        self.host_snapshot, self.headroom_gib = host_snapshot, headroom_gib
        torch.set_num_threads(1)
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True)
        self.base_sha = parameter_hash(torch, self.model)
        self.eos = set(self.model.generation_config.eos_token_id)
        if self.tokenizer.eos_token_id not in self.eos or not self.model.is_loaded_in_4bit:
            raise RuntimeError('Deployment EOS/quantization changed')
        if self.model.training or any(p.requires_grad or not p.is_cuda for p in self.model.parameters()):
            raise RuntimeError('Expected fully frozen CUDA Base, both roles')
        dump(out / 'ADMISSION.json', admission)
        dump(out / 'MODEL_IDENTITY.json', {'base_and_quant_sha256': self.base_sha,
                'roles': 'same frozen base; no adapter loaded', 'native_eos_ids': sorted(self.eos),
                'model_manifest': cfg['deployment']})

    def guard(self):
        now = time.monotonic()
        if now >= self.deadline:
            raise TimeoutError('Whole GPU stage wall limit')
        if hasattr(self, 'torch') and now - self.last_host > 30:
            self.last_host = now
            host = self.host_snapshot(timeout=10)
            append(self.out / 'MEMORY.jsonl', host)
            if self.headroom_gib(host) < 4:
                raise RuntimeError('Runtime host commit below 4 GiB')

    def add(self, key):
        self.guard()
        if self.count[key] >= self.caps.get(key, float('inf')):
            raise RuntimeError('Budget exhausted: ' + key)
        self.count[key] += 1
        if key not in ('new_tokens', 'root_forwards'):
            append(self.out / 'COUNTERS.jsonl', {'time': time.time(), 'counter': key,
                                                 'value': self.count[key]})

    def task(self, key):
        self.add('task_executions')

    def generate(self, messages, role, seed, key, settings):
        started = time.monotonic()
        self.add(role + '_requests')
        t = self.torch
        ids = self.tokenizer.apply_chat_template(messages, tokenize=True,
                    add_generation_prompt=True, enable_thinking=False)
        if len(ids) > self.caps['prompt_tokens']:
            raise RuntimeError('Prompt cap; no truncation')
        rng = t.Generator(device='cpu').manual_seed(seed)
        completion, logps = [], []
        past, fed = None, ids
        with t.inference_mode():
            for _ in range(settings['max_new_tokens']):
                self.add('root_forwards')
                self.add('new_tokens')
                result = self.model(input_ids=t.tensor([fed], device='cuda'),
                    past_key_values=past, use_cache=True, return_dict=True, logits_to_keep=1)
                past = result.past_key_values
                token, lp = sample(t, result.logits[0, -1], completion, rng, settings)
                completion.append(token)
                logps.append(lp)
                if token in self.eos:
                    break
                fed = [token]
        data = {'key': key, 'role': role, 'seed': seed, 'messages': messages,
                'prompt_ids': ids, 'completion_ids': completion, 'sampled_logps': logps,
                'text': self.tokenizer.decode(completion, skip_special_tokens=True),
                'truncated': completion[-1] not in self.eos, 'sampling': settings,
                'elapsed_s': time.monotonic() - started}
        dump(self.out / (key + '_generation.json'), data)
        return data

    def solver(self, messages, kwargs, seed, key):
        request = self.count['solver_requests'] + 1
        append(self.out / 'SOLVER_REQUESTS.jsonl',
               {'task_key': key, 'request': request, 'seed': seed, 'requested_kwargs': kwargs})
        return self.generate(messages, 'solver', seed, f'solver_{request:03d}',
                             sampling_for('solver', kwargs))['text']

    def final(self):
        from roles import parameter_hash
        t = self.torch
        after = parameter_hash(t, self.model)
        if self.base_sha != after or any(p.requires_grad for p in self.model.parameters()):
            raise RuntimeError('Frozen base verification failed')
        return {'counts': self.count, 'base_sha256_before': self.base_sha, 'base_sha256_after': after,
                'peak_allocated_mib': t.cuda.max_memory_allocated() / 1024**2,
                'peak_reserved_mib': t.cuda.max_memory_reserved() / 1024**2}
