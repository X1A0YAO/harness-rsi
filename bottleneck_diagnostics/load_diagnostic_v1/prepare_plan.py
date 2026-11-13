"""Freeze file identities and sources; no new model/mmap attempt."""
import json
from pathlib import Path
from run_load_probe import BASE, ROOT, SOURCE, digest, dump

old = json.loads((BASE.parent / 'failure_bottleneck_v1_seed42_20261113/cached_shard_hashes.json').read_text())
previous = {p['blob_name']: p for p in old}
files = []
for p in sorted(SOURCE.iterdir()):
    blob = p.resolve().name
    if p.suffix == '.safetensors':
        assert previous[blob]['matches_content_address'] and previous[blob]['bytes'] == p.stat().st_size
        value = previous[blob]['sha256']
    else:
        value = digest(p)
    files.append({'name': p.name, 'bytes': p.stat().st_size, 'sha256': value})
assert len(files) == 9 and sum(p['bytes'] for p in files) < 4_100_000_000
paths = ('bottleneck_diagnostics/load_diagnostic_v1/run_load_probe.py',
         'bottleneck_diagnostics/load_diagnostic_v1/launch.sh',
         'bottleneck_diagnostics/load_diagnostic_v1/prepare_plan.py',
         'harness_rsi_4060_smoke.py', 'bottleneck_diagnostics/objectives.py')
plan = {'status': 'PENDING_SEPARATE_HUMAN_APPROVAL', 'max_model_loads': 1,
        'max_optimizer_updates': 0, 'max_backward_calls': 0, 'max_model_forward_pairs': 8,
        'max_monitor_reward_enumerations': 16, 'max_cpu_worker_processes': 3,
        'timeout_seconds': 900, 'kill_grace_seconds': 30, 'paid_api_calls': 0,
        'max_new_copy_bytes': 4_100_000_000, 'files': files,
        'versions': json.loads((BASE / 'STORAGE_PREFLIGHT.json').read_text())['packages'],
        'sources': {p: digest(ROOT / p) for p in paths},
        'prior_large_shard_hash_evidence': 'bottleneck_diagnostics/failure_bottleneck_v1_seed42_20261113/cached_shard_hashes.json',
        'note': 'Large shard digests reused from read-only Windows verification; first approved worker rechecks all bytes through WSL buffered reads.'}
dump(BASE / 'PLAN.json', plan)
print(json.dumps({'plan_sha256': digest(BASE / 'PLAN.json'), 'copy_bytes': sum(f['bytes'] for f in files)}, indent=2))
