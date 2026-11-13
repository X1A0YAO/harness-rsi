"""Read-only failure and Windows-commit evidence audit;no Torch/model imports."""
import hashlib
import json
from pathlib import Path
import subprocess
import time

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
OUT = BASE / 'execution'
read = lambda p: json.loads(p.read_text(encoding='utf-8'))
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
plan = read(BASE / 'PLAN.json')
assert all(sha(ROOT / p) == h for p, h in plan['sources'].items())
assert read(OUT / 'native_files_verified.json')['files'] == plan['files']
summary = read(OUT / 'summary.json')
assert summary['status'] == 'STOP_BYPASS_LOAD_FAILED_NO_RETRY' and summary['bypass_calls'] == 1
assert summary['training_updates'] == 0
assert 'create_quantized_param' in summary['traceback'] and '_quantize' in summary['traceback']
assert 'Tried to allocate 24.00 MiB' in summary['traceback']
assert 'OutOfMemoryError' in summary['traceback']
assert not (OUT / 'gpu_native.json').exists()
assert (BASE / 'launcher/exit_code').read_text().strip() == '1'
proc = subprocess.run(['pgrep', '-af', 'warmup_bypass_v1/run.py'], capture_output=True, text=True)
assert proc.returncode == 1 and not proc.stdout
with (BASE / 'TERMINAL_STATUS.json').open('x') as f:
    json.dump({'time': time.time(), 'command': proc.args, 'exit_code': proc.returncode, 'output': proc.stdout}, f, indent=2)
data = read(OUT / 'windows_commit_events.json')
rows = []
for event in data['events']:
    assert event['id'] == 2004
    values = event['system_info']
    charge, limit = int(values['SystemCommitCharge']), int(values['SystemCommitLimit'])
    rows.append({'time_utc': event['time_utc'], 'commit_charge_bytes': charge, 'commit_limit_bytes': limit,
                 'remaining_bytes': limit-charge, 'remaining_mib': (limit-charge)/1024**2,
                 'commit_usage_percent': 100*charge/limit,
                 'available_physical_bytes': int(values['PhysicalMemorySize'])-int(values['PhysicalMemoryUsage'])})
assert len(rows) == 4 and all(r['commit_usage_percent'] > 99 for r in rows)
audit = {'status': 'PASS_FAILURE_AND_COMMIT_RECORDS', 'gpu_load_success': False,
         'model_load_attempts': 1, 'warmup_bypass_calls': 1, 'policy_forwards': 0,
         'training_updates': 0, 'new_gpu_or_model_calls_in_audit': 0,
         'events': rows, 'pagefile_automatic_managed': data['automatic_managed_pagefile'],
         'limitation': 'Repeated temporal association with critical host commit pressure, not an intervention proving sole causality.',
         'input_sha256': {str(p.relative_to(ROOT)).replace('\\','/'): sha(p)
                          for folder in (OUT, BASE / 'launcher') for p in sorted(folder.iterdir()) if p.is_file()}}
with (BASE / 'AUDIT.json').open('x') as f:
    json.dump(audit, f, indent=2)
print(json.dumps({k:v for k,v in audit.items() if k!='input_sha256'}, indent=2))
