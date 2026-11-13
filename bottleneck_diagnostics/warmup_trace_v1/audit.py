"""Read-only joint audit of the traced loading failure and exact allocation contrast."""
import hashlib
import json
import math
from pathlib import Path

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
EXACT = BASE.parent / 'exact_allocation_v1'


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


plan = read(BASE / 'PLAN.json')
assert all(sha(ROOT / p) == h for p, h in plan['sources'].items())
assert read(BASE / 'execution/native_files_verified.json')['files'] == plan['files']
assert read(BASE / 'execution/admission.json')['plan_sha256'] == sha(BASE / 'PLAN.json')
traced = read(BASE / 'execution/summary.json')
assert traced['status'] == 'STOP_NO_RETRY'
assert traced['counts'] == {'warmup_calls': 1, 'empty_calls': 1, 'forward_pairs': 0, 'model_load_attempts': 1}
assert traced['training_updates'] == 0 and 'OutOfMemoryError' in traced['traceback']
assert (BASE / 'launcher/exit_code').read_text().strip() == '1'
events = [json.loads(s) for s in (BASE / 'execution/warmup.jsonl').read_text().splitlines()]
assert [e['event'] for e in events] == ['warmup_enter', 'empty_before', 'empty_exception']
request = events[1]
assert request['request_bytes'] == math.prod(request['shape'])*2 == 1720574976
assert request['dtype'] == 'torch.float16' and request['requires_grad'] is False
assert request['snapshot']['allocated'] == request['snapshot']['reserved'] == 0
exact_plan = read(EXACT / 'PLAN.json')
assert exact_plan['source_sha256'] == sha(EXACT / 'run.py')
assert exact_plan['launcher_sha256'] == sha(EXACT / 'launch.sh')
assert exact_plan['input_trace_sha256'] == sha(BASE / 'execution/warmup.jsonl')
exact_summary = read(EXACT / 'execution/summary.json')
assert [r['mode'] for r in exact_summary['rows']] == ['False', 'True']
assert exact_summary['model_loads'] == exact_summary['training_updates'] == 0
rows = []
for row in exact_summary['rows']:
    mode = row['mode']
    assert read(EXACT / ('execution/' + mode + '.exit.json')) == row
    before = read(EXACT / ('execution/' + mode + '.before.json'))
    assert before['numel'] == request['numel'] and before['bytes'] == request['request_bytes']
    assert before['dtype'] == 'float16' and before['first_explicit_tensor_allocation'] is True
    result = read(EXACT / ('execution/' + mode + '.result.json'))
    if row['exit_code'] == 0:
        assert result['status'] == 'PASS'
        assert result['held']['allocated'] == request['request_bytes']
        assert result['released']['allocated'] == result['released']['reserved'] == 0
    else:
        assert result['status'] == 'FAIL' and result['traceback']
    rows.append({'mode': mode, 'exit_code': row['exit_code'], 'before': before, 'result': result})
expected_exit = 0 if all(r['exit_code'] == 0 for r in rows) else 1
assert (EXACT / 'launcher/exit_code').read_text().strip() == str(expected_exit)
audit = {'status': 'PASS_RECORDED_ACCOUNTING', 'warmup_model_load_success': False,
         'warmup_counts': traced['counts'], 'request': request,
         'difference_from_previous1640MiB_bytes': request['request_bytes'] - 1640*1024**2,
         'exact_contrast': rows, 'all_new_training_updates': 0, 'model_load_attempts_this_scope': 1,
         'standalone_exact_requests': 2, 'new_gpu_operations_in_audit': 0,
         'files_sha256': {str(p.relative_to(ROOT)).replace('\\', '/'): sha(p)
                           for base in (BASE, EXACT) for folder in (base / 'execution', base / 'launcher')
                           for p in sorted(folder.iterdir()) if p.is_file()}}
with (BASE / 'DIAGNOSTIC_AUDIT.json').open('x') as f:
    json.dump(audit, f, indent=2)
print(json.dumps({'status': audit['status'], 'request_bytes': request['request_bytes'],
                  'difference_bytes': audit['difference_from_previous1640MiB_bytes'],
                  'exact_contrast_exit_codes': [r['exit_code'] for r in rows]}, indent=2))
