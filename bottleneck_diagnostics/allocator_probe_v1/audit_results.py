"""Audit completed probe records without importing Torch or allocating on GPU."""
import hashlib
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent
OUT = BASE / 'execution'


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


plan = read(BASE / 'PLAN.json')
assert all(sha(BASE / p) == h for p, h in plan['source_sha256'].items())
assert read(OUT / 'admission.json')['plan_sha256'] == sha(BASE / 'PLAN.json')
summary = read(OUT / 'summary.json')
assert summary['model_loads'] == summary['training_updates'] == 0
arms = []
for row in summary['arms']:
    mode = row['expandable_segments']
    assert read(OUT / (mode + '.exit.json')) == row
    start = read(OUT / (mode + '.started.json'))
    assert start['config'] == f'backend:native,expandable_segments:{mode}'
    path = OUT / (mode + '.jsonl')
    events = [json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []
    requests = [e['requested_bytes'] for e in events if e['event'] == 'before_allocation']
    passes = [e['requested_bytes'] for e in events if e['event'] == 'allocation_write_pass']
    releases = [e['requested_bytes'] for e in events if e['event'] == 'released']
    failures = [e for e in events if e['event'] == 'failure']
    assert requests == plan['sizes_bytes'][:len(requests)]
    assert passes == plan['sizes_bytes'][:len(passes)]
    assert releases == passes and len(failures) <= 1
    if events:
        env = events[0]
        assert env['event'] == 'environment' and env['allocator_backend'] == 'native'
        assert env['config'] == start['config']
        assert env['torch'] == '2.9.1+cu128' and env['cuda'] == '12.8'
    else:
        env = None
    if row['exit_code'] == 0:
        result = read(OUT / (mode + '.summary.json'))
        assert result['status'] == 'PASS_ALLOCATION_ONLY'
        assert requests == passes == releases == result['sizes_bytes'] == plan['sizes_bytes']
        assert not failures
    elif failures:
        assert len(requests) == len(passes) + 1
        assert events[-1] == failures[0] and failures[0]['requested_bytes'] == requests[-1]
        assert not (OUT / (mode + '.summary.json')).exists()
    arms.append({'expandable_segments': mode, 'exit_code': row['exit_code'],
         'requests_bytes': requests, 'passed_bytes': passes, 'released_bytes': releases,
         'failure': failures[0] if failures else None, 'environment': env,
         'final_snapshot': read(OUT / (mode + '.summary.json'))['final_snapshot'] if row['exit_code'] == 0 else None})
assert [a['expandable_segments'] for a in arms] == plan['modes'][:len(arms)]
assert sum(len(a['requests_bytes']) for a in arms) <= plan['maximum_explicit_tensor_allocation_requests']
exit_code = int((BASE / 'launcher/exit_code').read_text())
assert exit_code == (0 if len(arms) == 2 and all(a['exit_code'] == 0 for a in arms) else 1)
audit = {'status': 'PASS_RECORDED_PROBE_ACCOUNTING', 'does_not_mean_all_allocations_passed': True,
         'frozen_sources_unchanged': True, 'new_gpu_calls_in_audit': 0, 'model_loads': 0, 'training_updates': 0,
         'explicit_requests': sum(len(a['requests_bytes']) for a in arms), 'arms': arms,
         'input_sha256': {str(p.relative_to(BASE)).replace('\\', '/'): sha(p)
                         for folder in (OUT, BASE / 'launcher') for p in sorted(folder.iterdir()) if p.is_file()}}
with (BASE / 'EXECUTION_AUDIT.json').open('x') as stream:
    json.dump(audit, stream, indent=2)
print(json.dumps({k: v for k, v in audit.items() if k != 'input_sha256'}, indent=2))
