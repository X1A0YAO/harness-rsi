"""Small disposable-file test plus rejection of false approval; no real model probes."""
import ast
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from run_load_probe import BASE, OUT, NATIVE, PLAN, check, digest, dump

ast.parse((BASE / 'run_load_probe.py').read_text())
subprocess.run(['bash', '-n', str(BASE / 'launch.sh')], check=True)
with tempfile.TemporaryDirectory(prefix='harness-load-plan-test-') as temp:
    folder = Path(temp)
    sample = folder / 'sample.bin'
    sample.write_bytes(bytes(range(256)) * 256)
    assert digest(sample) == digest(sample, mapped=True)
    denied = folder / 'denied.json'
    denied.write_text(json.dumps({'approved': False, 'plan_sha256': digest(PLAN)}))
    run = subprocess.run([sys.executable, str(BASE / 'run_load_probe.py'), '--approval-file', str(denied)], capture_output=True, text=True)
    assert run.returncode != 0 and 'PermissionError' in run.stderr
    assert not OUT.exists() and not NATIVE.parent.exists()
    assert 'torch' not in sys.modules
    dump(BASE / 'PROPOSAL_VALIDATION.json', {'status': 'PASS_PROPOSAL_CPU_ONLY',
         'synthetic_mmap_test_bytes': 65536, 'real_checkpoint_mmap_attempts': 0,
         'new_model_load_attempts': 0, 'native_checkpoint_copy_created': False,
         'false_approval_rejected': True, 'model_runtime_validated': False,
         'torch_imported': False, 'plan_sha256': digest(PLAN),
         'negative_test_stderr': run.stderr})
print('PASS: syntax,65KB synthetic buffered/mmap parity,false approval rejected;no model/native copy')
