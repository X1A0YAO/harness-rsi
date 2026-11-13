"""One optional-warmup bypass isolation; reused frozen load-only worker, no training."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import traceback

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
OUT = BASE / 'execution'
PLAN = BASE / 'PLAN.json'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def dump(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def main():
    plan = json.loads(PLAN.read_text())
    assert plan['model_load_max'] == 1 and plan['forward_pairs_max'] == 8 and plan['training_updates'] == 0
    assert all(sha(ROOT / p) == h for p, h in plan['sources'].items())
    assert os.environ.get('PYTORCH_ALLOC_CONF') is None, 'Unexpected overriding allocator config'
    OUT.mkdir(exist_ok=False)
    dump(OUT / 'admission.json', {'plan_sha256': sha(PLAN), 'authorization': plan['authorization'],
         'inherited_allocator': {k: os.environ.get(k) for k in ('PYTORCH_ALLOC_CONF', 'PYTORCH_CUDA_ALLOC_CONF')}})
    native = Path(plan['native_path'])
    for f in plan['files']:
        assert (native / f['name']).stat().st_size == f['bytes'] and sha(native / f['name']) == f['sha256']
    dump(OUT / 'native_files_verified.json', {'files': plan['files']})
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_IMPLICIT_TOKEN='1',
        HF_HUB_DISABLE_TELEMETRY='1', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
        CUBLAS_WORKSPACE_CONFIG=':4096:8', TOKENIZERS_PARALLELISM='false',
        TORCH_SHOW_CPP_STACKTRACES='1', TORCH_DISABLE_ADDR2LINE='1')
    helper_path = ROOT / 'bottleneck_diagnostics/load_diagnostic_v1/run_load_probe.py'
    spec = importlib.util.spec_from_file_location('frozen_load_worker', helper_path)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    helper.OUT = OUT
    assert helper.NATIVE == native
    import transformers.modeling_utils as modeling
    original_warmup = modeling.caching_allocator_warmup
    calls = []
    def bypass(model, device_map, quantizer):
        assert not calls, 'Additional warmup invocation forbidden'
        calls.append({'device_map_entries': len(device_map), 'device_values': sorted({str(v) for v in device_map.values()}),
                      'quantizer_type': type(quantizer).__name__, 'action': 'skip_optional_caching_allocator_warmup'})
        dump(OUT / 'bypass.json', calls[0])
        return None
    modeling.caching_allocator_warmup = bypass
    try:
        helper.worker('gpu_native', plan)
        assert len(calls) == 1
        summary = {'status': 'PASS_LOAD_WITH_WARMUP_BYPASS', 'bypass_calls': len(calls), 'training_updates': 0}
    except BaseException:
        summary = {'status': 'STOP_BYPASS_LOAD_FAILED_NO_RETRY', 'bypass_calls': len(calls),
                   'training_updates': 0, 'traceback': traceback.format_exc()}
        dump(OUT / 'summary.json', summary)
        raise
    finally:
        modeling.caching_allocator_warmup = original_warmup
    dump(OUT / 'summary.json', summary)


if __name__ == '__main__':
    main()
