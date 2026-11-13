"""Freeze and validate only CPU/admission behavior. Never import Torch."""
import ast
import ctypes
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from probe import BASE, OUT, PLAN, SIZES, MODES, dump, sha

assert 'torch' not in sys.modules
ast.parse((BASE / 'probe.py').read_text())
subprocess.run(['bash', '-n', str(BASE / 'launch.sh')], check=True)
plan = {'status': 'PENDING_NEW_HUMAN_APPROVAL', 'modes': list(MODES), 'sizes_bytes': list(SIZES),
        'maximum_live_tensor_payload_bytes': max(SIZES), 'maximum_workers': 2,
        'maximum_explicit_tensor_allocation_requests': 6, 'model_loads': 0, 'training_updates': 0,
        'backward_calls': 0, 'paid_api_calls': 0, 'worker_timeout_seconds': 240,
        'overall_timeout_seconds': 600, 'kill_grace_seconds': 30,
        'source_sha256': {p: sha(BASE / p) for p in ('probe.py', 'launch.sh', 'prepare_and_validate.py')},
        'note': 'Tensor requests only;CUDA context,allocator granularity and internal retries are additional.Each size released before next;first exception stops that arm;signal/timeout stops whole sequence.'}
dump(PLAN, plan)
unsigned = ctypes.c_ulonglong(-1).value
display = f'{float(unsigned)/1024**3:.2f} GiB'
assert display == '17179869184.00 GiB'
with tempfile.TemporaryDirectory(prefix='allocator-admission-') as folder:
    denied = Path(folder) / 'denied.json'
    denied.write_text(json.dumps({'approved': False, 'plan_sha256': sha(PLAN)}))
    result = subprocess.run([sys.executable, str(BASE / 'probe.py'), '--approval-file', str(denied)], capture_output=True, text=True)
    assert result.returncode != 0 and 'PermissionError' in result.stderr
    assert not OUT.exists()
dump(BASE / 'CPU_VALIDATION.json', {'status': 'PASS_SYNTAX_AND_ADMISSION_ONLY',
     'torch_imported': 'torch' in sys.modules, 'gpu_allocations': 0, 'real_model_loads': 0,
     'false_approval_denied': True, 'uint64_not_available_sentinel': unsigned,
     'sentinel_format_result': display, 'sentinel_interpretation': 'Consistent with logged value;raw NVML field was not captured in failed process.',
     'plan_sha256': sha(PLAN), 'rejection_stderr': result.stderr})
print(json.dumps({'plan_sha256': sha(PLAN), 'sentinel_format': display, 'torch_imported': False}))
