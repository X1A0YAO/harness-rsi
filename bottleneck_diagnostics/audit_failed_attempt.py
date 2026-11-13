"""Read-only audit of the failed attempt; stdlib only, never imports Torch."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / 'bottleneck_diagnostics'
RUN = BASE / 'runs/bottleneck_v1_seed42_20261113'
FAIL = BASE / 'failure_bottleneck_v1_seed42_20261113'


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


plan = read(BASE / 'RUN_CONTRACT.json')
assert all(digest(ROOT / p) == h for p, h in plan['source_sha256'].items())
assert digest(BASE / plan['cpu_gate_path'].split('bottleneck_diagnostics/')[1]) == plan['cpu_gate_sha256']
raw = read(RUN / 'manifest.json')
assert raw['state'] == 'RUNNING' and raw['total']['optimizer_updates'] == 0 and raw['completed'] == []
assert [p.name for p in RUN.iterdir()] == ['manifest.json']
status = read(BASE / 'EXECUTION_STATUS.json')
assert status['contract_sha256'] == raw['contract_sha256'] == digest(BASE / 'RUN_CONTRACT.json')
assert status['observed_optimizer_updates'] == 0
assert (BASE / 'execution_bottleneck_v1_seed42_20261113/exit_code').read_text().strip() == '135'
assert read(FAIL / 'process_check.json')['exit_code'] == 1
assert not read(FAIL / 'process_check.json')['output']
assert all(s['matches_content_address'] and s['sha256'] == s['blob_name'] for s in read(FAIL / 'cached_shard_hashes.json'))
kernel = (FAIL / 'dmesg.txt').read_text()
assert 'python: potentially unexpected fatal signal 7' in kernel
ast.parse((BASE / 'analyze_completed.py').read_text())
result = subprocess.run([sys.executable, str(BASE / 'analyze_completed.py')], capture_output=True, text=True)
assert result.returncode != 0 and 'AssertionError' in result.stderr
assert not (BASE / 'analysis_bottleneck_v1_seed42_20261113').exists()
(FAIL / 'incomplete_analysis_denied.log').write_text(result.stderr, encoding='utf-8')
artifact_paths = [BASE / 'EXECUTION_STATUS.json', RUN / 'manifest.json']
artifact_paths += sorted((BASE / 'execution_bottleneck_v1_seed42_20261113').glob('*'))
artifact_paths += sorted(FAIL.glob('*'))
audit = {'status': 'PASS_FAILURE_ACCOUNTING_ONLY', 'model_or_training_success': False,
         'frozen_sources_unchanged': True, 'no_new_training_or_evaluator_calls_in_audit': True,
         'complete_analysis_refuses_partial_input': True, 'torch_imported': 'torch' in sys.modules,
         'input_sha256': {str(p.relative_to(ROOT)).replace('\\', '/'): digest(p) for p in artifact_paths if p.is_file()}}
out = BASE / 'FAILURE_AUDIT.json'
with out.open('x', encoding='utf-8') as stream:
    json.dump(audit, stream, indent=2)
print(json.dumps({k: v for k, v in audit.items() if k != 'input_sha256'}, indent=2))
