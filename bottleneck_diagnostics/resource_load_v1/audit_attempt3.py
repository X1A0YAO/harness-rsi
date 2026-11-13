"""Read saved results and /proc only; no Torch, CUDA, model calls or training."""
import hashlib
import json
import os
from pathlib import Path

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
OUT = BASE / 'attempt3'
RUN = BASE / 'execution'
def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
plan = read(BASE / 'PLAN.json')
auth = read(OUT / 'authorization.json')
assert sha(BASE / 'PLAN.json') == auth['plan_sha256'] == '64c49809266293e1d3160ffc6c4477308cef87a6457e2829eb8116dc83e12f80'
assert sha(BASE / 'attempt3_driver.py') == auth['driver_sha256']
assert all(sha(ROOT / p) == h for p, h in plan['sources'].items())
for filename, key in [('AUDIT.json', 'artifact_sha256'), ('EXECUTION_AUDIT.json', 'input_sha256'), ('attempt2/AUDIT.json', 'inputs_sha256')]:
    assert all(sha(BASE / p) == h for p, h in read(BASE / filename)[key].items())
assert read(RUN / 'native_files_verified.json')['files'] == plan['files']
assert read(RUN / 'environment_before_load.json')['versions'] == plan['versions']
pre = read(OUT / 'preflight.stdout.json')
assert pre['status'] == 'PREFLIGHT_PASS_ONLY'
assert read(OUT / 'preflight.exit.json')['exit_code'] == 0
assert read(OUT / 'worker_check.json')['matches'] == []
assert read(OUT / 'driver_summary.json')['launcher_exit_code'] == 0
assert (BASE / 'launcher.exit_code').read_text().strip() == '0'
summary = read(RUN / 'summary.json')
assert summary['status'] == 'PASS_RESOURCE_GATED_LOAD_ONLY'
assert summary['training_updates'] == 0 and summary['elapsed_seconds'] < 600
supervisor = read(RUN / 'supervisor.json')
assert supervisor['returncode'] == 0
assert supervisor['cleanup']['owned_group_present_after_cleanup'] is False
try:
    os.killpg(supervisor['pgid'], 0)
except ProcessLookupError:
    group_absent = True
else:
    raise AssertionError('Process group still exists; investigate identity, do not kill')
gpu = read(RUN / 'gpu_native.json')
assert gpu['status'] == 'PASS_LOAD_AND_INITIAL_POLICY_ONLY'
assert [gpu[k] for k in ('model_loads', 'forward_pairs', 'monitor_reward_enumerations', 'optimizer_updates')] == [1, 8, 16, 0]
points = read(ROOT / 'round3_credit_assignment/policy_points.json')
provenance = points['provenance'][0]
assert sha(ROOT / provenance['cache']) == provenance['cache_sha256']
states = gpu['result']['states']
assert [s['probabilities'] for s in states] == points['policies']['initial']
expected = []
for s in states:
    x, y = s['state']
    assert s['q0'] == s['probabilities'][0][x ^ y]
    assert s['q1'] == s['probabilities'][1][1-y]
    value = .7 * (s['q0'] + s['q1']) - .7 + .25 * s['q0'] * s['q1']
    assert abs(value - s['expected_reward']) < 1e-14
    expected.append(value)
assert abs(sum(expected)/4 - gpu['result']['J']) < 1e-14
telemetry = [json.loads(line) for line in (RUN / 'host_telemetry.jsonl').read_text().splitlines()]
for row in telemetry:
    s = row['snapshot']
    assert abs((s['commit_limit_bytes'] - s['committed_bytes']) / 1024**3 - row['headroom_gib']) < 1e-12
assert min(row['headroom_gib'] for row in telemetry) >= 2
events = read(OUT / 'windows_event2004.json')
assert events['status'] == 'PASS_QUERY' and events['event_count'] == 0
inputs = list(RUN.iterdir()) + list(OUT.iterdir()) + [BASE / 'launcher.log', BASE / 'launcher.exit_code', BASE / 'attempt3_driver.py', ROOT / 'round3_credit_assignment/policy_points.json']
result = {
    'status': 'PASS_LOAD_ONLY_AUDIT', 'model_loads': 1, 'no_grad_forwards': 8,
    'training_updates': 0, 'original_sources_and_prior_artifacts_unchanged': True,
    'owned_group_absent_at_audit': group_absent, 'all_16_action_probabilities_equal_saved_initial': True,
    'J': gpu['result']['J'], 'probability_max_abs_difference': 0.0,
    'preflight_headroom_gib': pre['snapshot']['headroom_gib'],
    'telemetry_samples': len(telemetry), 'sampled_min_headroom_gib': min(r['headroom_gib'] for r in telemetry),
    'peak_allocated_gib': gpu['peak_allocated_bytes']/1024**3,
    'peak_reserved_gib': gpu['peak_reserved_bytes']/1024**3,
    'windows_event2004_count': events['event_count'],
    'limitations': 'One load/inference run only; sampled host counters; no backward or optimizer validation; no sole-cause attribution.',
    'input_sha256': {str(p.relative_to(ROOT)): sha(p) for p in sorted(inputs) if p.is_file()},
    'audit_source_sha256': sha(Path(__file__))
}
with (OUT / 'AUDIT.json').open('x') as f:
    json.dump(result, f, indent=2)
print(json.dumps({k:v for k,v in result.items() if k != 'input_sha256'}, indent=2))
