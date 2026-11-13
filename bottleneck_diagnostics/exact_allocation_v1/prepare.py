"""Record purpose and scope before execution;stdlib only."""
import ast
import hashlib
import json
import subprocess
from pathlib import Path

base = Path(__file__).resolve().parent
trace = base.parent / 'warmup_trace_v1/execution/warmup.jsonl'
events = [json.loads(s) for s in trace.read_text().splitlines()]
request = next(e for e in events if e['event'] == 'empty_before')
assert request['numel'] == 860287488 and request['request_bytes'] == 1720574976
assert request['dtype'] == 'torch.float16' and request['requires_grad'] is False
ast.parse((base / 'run.py').read_text())
subprocess.run(['bash', '-n', str(base / 'launch.sh')], check=True)
plan = {'purpose': 'Replay the traced exact float16 request as the first explicit tensor allocation in fresh standalone processes;compare allocator toggle without loading models.',
        'authorization': 'Verified standing small-scale grant:user message01a1d45f-d4d1-71c0-934e-e5d20c98e3ed,coordination chat01a1d340-7fed-7a21-84ca-544dd438c3f7.See paper/AUTHORIZATION_UPDATE_20261113.md.',
        'numel': 860287488, 'bytes': 1720574976, 'dtype': 'float16', 'max_workers': 2,
        'max_explicit_tensor_requests': 2, 'model_loads': 0, 'training_updates': 0, 'paid_api_calls': 0,
        'modes': ['False', 'True'], 'worker_timeout': 240, 'whole_timeout': 600, 'kill_grace': 30,
        'stop': 'One request perworker;no retry.Any signal/timeout stops remainder;ordinary exception permits other fixed configuration.',
        'source_sha256': hashlib.sha256((base / 'run.py').read_bytes()).hexdigest(),
        'launcher_sha256': hashlib.sha256((base / 'launch.sh').read_bytes()).hexdigest(),
        'input_trace_sha256': hashlib.sha256(trace.read_bytes()).hexdigest(),
        'cpu_validation': 'Syntax and exact request extraction only;no Torch imported/no GPU used before execution.'}
with (base / 'PLAN.json').open('x') as f:
    json.dump(plan, f, indent=2)
print(json.dumps({'plan_sha256': hashlib.sha256((base / 'PLAN.json').read_bytes()).hexdigest(), 'bytes': plan['bytes']}))
