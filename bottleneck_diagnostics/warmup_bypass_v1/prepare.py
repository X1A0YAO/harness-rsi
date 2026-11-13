"""Freeze one loading-path change and resource scope before execution;stdlib only."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
ast.parse((BASE / 'run.py').read_text())
subprocess.run(['bash', '-n', str(BASE / 'launch.sh')], check=True)
previous = json.loads((BASE.parent / 'load_diagnostic_v1/PLAN.json').read_text())
sources = ['bottleneck_diagnostics/warmup_bypass_v1/' + p for p in ('run.py', 'launch.sh', 'prepare.py')]
sources += ['bottleneck_diagnostics/load_diagnostic_v1/run_load_probe.py', 'harness_rsi_4060_smoke.py',
            'bottleneck_diagnostics/objectives.py', '.venv-round1/lib/python3.10/site-packages/transformers/modeling_utils.py']
plan = {'purpose': 'Isolate optional caching allocator warmup:temporarily skip that function only and attempt original native-path weight loading plus initial policy verification.',
        'authorization': 'Standing user small-scale grant verified in message01a1d45f-d4d1-71c0-934e-e5d20c98e3ed.See paper/AUTHORIZATION_UPDATE_20261113.md.',
        'model_load_max': 1, 'forward_pairs_max': 8, 'monitor_reward_enumerations_max': 16,
        'training_updates': 0, 'backward_calls': 0, 'paid_api_calls': 0,
        'timeout_seconds': 600, 'kill_grace_seconds': 30,
        'native_path': '/home/lxy/harness-rsi-load-probe-v1/model',
        'files': previous['files'], 'versions': previous['versions'],
        'sources': {p: sha(ROOT / p) for p in sources},
        'stop': 'Any failure stops this single attempt.No retry,dependency update,allocator change,CPU fallback or training.',
        'validation': 'Syntax passed;original load-only worker reused with unchanged source hash.GPU behavior remains unverified.'}
with (BASE / 'PLAN.json').open('x') as stream:
    json.dump(plan, stream, indent=2)
print(json.dumps({'plan_sha256': sha(BASE / 'PLAN.json'), 'model_load_max': 1, 'training_updates': 0}))
