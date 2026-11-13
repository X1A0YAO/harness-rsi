"""CPU proxy tests and immutable single-load scope; no Torch import."""
import ast
import json
import subprocess
import sys
import tempfile
import types
from pathlib import Path
from instrument import instrument
from run import BASE, ROOT, PLAN, OUT, sha, dump

calls, observed = [], []
sentinel = object()
failure = RuntimeError('synthetic failure identity')
def empty(*args, **kwargs):
    calls.append((args, kwargs))
    if kwargs.get('fail'):
        raise failure
    return sentinel
fake = types.SimpleNamespace(empty=empty, float16=object(), extra=object())
namespace = {'torch': fake}
exec('def warmup(n, *, fail=False):\n    return torch.empty(n, dtype=torch.float16, device="cuda:0", requires_grad=False, fail=fail)\n', namespace)
original = namespace['warmup']
def observe(delegate, args, kwargs):
    observed.append((args, dict(kwargs)))
    return delegate(*args, **kwargs)
wrapped = instrument(original, observe)
assert wrapped(123) is sentinel and calls == observed
assert original.__globals__['torch'] is fake and wrapped.__code__ is original.__code__
assert wrapped.__globals__['torch'].extra is fake.extra
try:
    wrapped(456, fail=True)
    raise AssertionError('Exception swallowed')
except RuntimeError as error:
    assert error is failure
assert calls == observed and len(calls) == 2
assert original(789) is sentinel and len(observed) == 2
source_path = ROOT / '.venv-round1/lib/python3.10/site-packages/transformers/modeling_utils.py'
source = source_path.read_text()
start = source.index('def caching_allocator_warmup(')
end = source.index('\ndef get_disk_only_shard_files', start)
parsed = ast.parse(source[start:end])
empty_calls = [n for n in ast.walk(parsed) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
               and isinstance(n.func.value, ast.Name) and n.func.value.id == 'torch' and n.func.attr == 'empty']
assert len(empty_calls) == 1
ast.parse((BASE / 'run.py').read_text())
subprocess.run(['bash', '-n', str(BASE / 'launch.sh')], check=True)
previous = json.loads((BASE.parent / 'load_diagnostic_v1/PLAN.json').read_text())
paths = ['bottleneck_diagnostics/warmup_trace_v1/' + f for f in ('instrument.py', 'run.py', 'launch.sh', 'prepare_validate.py')]
paths += ['harness_rsi_4060_smoke.py', 'bottleneck_diagnostics/objectives.py',
          '.venv-round1/lib/python3.10/site-packages/transformers/modeling_utils.py']
plan = {'authorization_basis': '2026-11-13 standing user authorization for small-scale experiments, verified in coordination chat',
        'model_load_attempts': 1, 'max_forward_pairs': 8, 'training_updates': 0, 'backward_calls': 0,
        'max_monitor_reward_enumerations': 16, 'max_explicit_warmup_calls': 1,
        'overall_timeout_seconds': 600, 'kill_grace_seconds': 30, 'paid_api_calls': 0,
        'native_directory': '/home/lxy/harness-rsi-load-probe-v1/model', 'files': previous['files'],
        'versions': previous['versions'], 'sources': {p: sha(ROOT / p) for p in paths},
        'stop_rule': 'Any error stops this one attempt;no retry,allocator override,warmup bypass,model fallback or training.'}
dump(PLAN, plan)
with tempfile.TemporaryDirectory(prefix='warmup-trace-cpu-') as folder:
    denied = Path(folder) / 'denied.json'
    denied.write_text(json.dumps({'approved': False, 'plan_sha256': sha(PLAN)}))
    proc = subprocess.run([sys.executable, str(BASE / 'run.py'), '--approval-file', str(denied)], capture_output=True, text=True)
    assert proc.returncode != 0 and 'PermissionError' in proc.stderr
    assert not OUT.exists()
assert 'torch' not in sys.modules
dump(BASE / 'CPU_VALIDATION.json', {'status': 'PASS_PROXY_CPU_AND_ADMISSION_ONLY', 'torch_imported': False,
     'model_loads': 0, 'actual_gpu_operations': 0, 'synthetic_delegate_calls': len(calls),
     'preserves_return_and_exception_identity': True, 'preserves_positional_and_keyword_arguments': True,
     'original_function_globals_unchanged': True, 'real_warmup_static_torch_empty_calls': len(empty_calls),
     'false_approval_rejected': True, 'plan_sha256': sha(PLAN), 'negative_test_stderr': proc.stderr,
     'limitation': 'Synthetic proxy/static checks;does not validate real CUDA loading or timing neutrality.'})
print(json.dumps({'status': 'PASS_CPU_ONLY', 'plan_sha256': sha(PLAN), 'torch_imported': False}))
