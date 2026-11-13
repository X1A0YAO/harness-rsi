"""Single instrumented native-path model load, no training. Separate approval required."""
import argparse
import faulthandler
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback
from instrument import instrument

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
PLAN = BASE / 'PLAN.json'
OUT = BASE / 'execution'
NATIVE = Path('/home/lxy/harness-rsi-load-probe-v1/model')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def dump(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def check(record):
    plan = json.loads(PLAN.read_text())
    assert plan['model_load_attempts'] == 1 and plan['max_forward_pairs'] == 8
    assert plan['training_updates'] == 0
    assert all(sha(ROOT / p) == h for p, h in plan['sources'].items())
    if record.get('approved') is not True or record.get('plan_sha256') != sha(PLAN):
        raise PermissionError('Explicit approval for this single instrumented load is required')
    if not record.get('human_message_reference'):
        raise PermissionError('Missing human approval reference')
    return plan


def execute(plan, approval):
    OUT.mkdir(exist_ok=False)
    inherited = {k: os.environ.get(k) for k in ('PYTORCH_ALLOC_CONF', 'PYTORCH_CUDA_ALLOC_CONF', 'CUDA_VISIBLE_DEVICES')}
    # Preserve the prior loading configuration. Unexpected overriding setting aborts.
    if inherited['PYTORCH_ALLOC_CONF'] is not None:
        raise RuntimeError('Unexpected overriding allocator setting; do not silently clear it')
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_IMPLICIT_TOKEN='1',
        HF_HUB_DISABLE_TELEMETRY='1', TOKENIZERS_PARALLELISM='false',
        PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True', CUBLAS_WORKSPACE_CONFIG=':4096:8',
        TORCH_SHOW_CPP_STACKTRACES='1', TORCH_DISABLE_ADDR2LINE='1')
    dump(OUT / 'admission.json', {'plan_sha256': sha(PLAN), 'approval_sha256': sha(approval),
         'inherited_allocator_settings': inherited, 'started_unix_time': time.time()})
    for item in plan['files']:
        path = NATIVE / item['name']
        assert path.stat().st_size == item['bytes'] and sha(path) == item['sha256']
    dump(OUT / 'native_files_verified.json', {'files': plan['files'], 'path': str(NATIVE)})
    versions = {p: importlib.metadata.version(p) for p in plan['versions']}
    assert versions == plan['versions']
    faulthandler.enable(all_threads=True)
    sys.path.insert(0, str(ROOT))
    import torch
    import transformers.modeling_utils as modeling
    import harness_rsi_4060_smoke as original
    from bottleneck_diagnostics.objectives import STATES, summarize
    assert torch.cuda.is_available()
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.cuda.reset_peak_memory_stats()
    def snapshot():
        return {'free_total_bytes': list(torch.cuda.mem_get_info()), 'allocated': torch.cuda.memory_allocated(),
                'reserved': torch.cuda.memory_reserved(), 'peak_allocated': torch.cuda.max_memory_allocated(),
                'peak_reserved': torch.cuda.max_memory_reserved(), 'backend': torch.cuda.get_allocator_backend()}
    def event(data):
        data['unix_time'] = time.time()
        with (OUT / 'warmup.jsonl').open('a') as f:
            f.write(json.dumps(data, allow_nan=False) + '\n')
    dump(OUT / 'environment.json', {'versions': versions, 'gpu': torch.cuda.get_device_name(0),
         'cuda': torch.version.cuda, 'git_version': torch.version.git_version, 'snapshot': snapshot(),
         'allocator': os.environ['PYTORCH_CUDA_ALLOC_CONF'], 'python': sys.version})
    counts = {'warmup_calls': 0, 'empty_calls': 0, 'forward_pairs': 0, 'model_load_attempts': 0}
    def observe(delegate, args, kwargs):
        counts['empty_calls'] += 1
        assert counts['empty_calls'] <= 1, 'Unexpected additional explicit warmup allocation;stop'
        shape = args[0] if len(args) == 1 and isinstance(args[0], (tuple, list)) else args
        assert kwargs['dtype'] == torch.float16
        event({'event': 'empty_before', 'shape': list(shape), 'numel': math.prod(shape),
               'request_bytes': math.prod(shape)*2, 'dtype': str(kwargs['dtype']),
               'device': str(kwargs.get('device')), 'requires_grad': kwargs.get('requires_grad'),
               'snapshot': snapshot()})
        try:
            result = delegate(*args, **kwargs)
        except BaseException:
            event({'event': 'empty_exception', 'traceback': traceback.format_exc()})
            raise
        event({'event': 'empty_return', 'snapshot': snapshot()})
        return result
    original_warmup = modeling.caching_allocator_warmup
    observed_warmup = instrument(original_warmup, observe)
    def wrapper(model, device_map, quantizer):
        counts['warmup_calls'] += 1
        assert counts['warmup_calls'] == 1
        event({'event': 'warmup_enter', 'device_map_entries': len(device_map),
               'device_values': sorted({str(v) for v in device_map.values()}),
               'quantizer_type': type(quantizer).__name__, 'snapshot': snapshot()})
        value = observed_warmup(model, device_map, quantizer)
        event({'event': 'warmup_return', 'snapshot': snapshot()})
        return value
    modeling.caching_allocator_warmup = wrapper
    started = time.monotonic()
    try:
        counts['model_load_attempts'] = 1
        dump(OUT / 'model_load_started.json', {'attempt': 1, 'unix_time': time.time()})
        try:
            model, tokenizer = original.init_model(str(NATIVE), 8, None)
        finally:
            modeling.caching_allocator_warmup = original_warmup
        assert counts['warmup_calls'] == counts['empty_calls'] == 1
        assert model.is_loaded_in_4bit and all(p.is_cuda for p in model.parameters())
        ids = original.action_ids(tokenizer)
        assert ids == [15, 16]
        model.eval()
        probabilities = []
        with torch.no_grad():
            for state in STATES:
                pairs = []
                for component in (0, 1):
                    assert counts['forward_pairs'] < 8
                    counts['forward_pairs'] += 1
                    pairs.append(original.choice_logits(model, tokenizer, state, component, ids).double().softmax(-1).cpu().tolist())
                probabilities.append(pairs)
        result = summarize(probabilities)
        assert abs(result['J'] - .07467462021197377) <= 1e-5
        dump(OUT / 'summary.json', {'status': 'PASS_LOAD_INITIAL_POLICY_ONLY', 'counts': counts,
             'monitor_reward_enumerations': 16, 'training_updates': 0, 'result': result,
             'load_and_monitor_seconds': time.monotonic()-started, 'final_snapshot': snapshot()})
    except BaseException:
        dump(OUT / 'summary.json', {'status': 'STOP_NO_RETRY', 'counts': counts, 'training_updates': 0,
             'traceback': traceback.format_exc(), 'load_and_monitor_seconds': time.monotonic()-started})
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--approval-file', required=True)
    args = parser.parse_args()
    plan = check(json.loads(Path(args.approval_file).read_text()))
    execute(plan, args.approval_file)
