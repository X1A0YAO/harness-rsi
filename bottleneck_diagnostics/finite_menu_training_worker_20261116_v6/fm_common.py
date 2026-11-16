"""Identity, source binding, explicit authorization and append-only artifacts."""
import hashlib
import json
import os
from pathlib import Path
import sys

B = Path(__file__).resolve().parent
ROOT = B.parents[1]
PREP = ROOT/'bottleneck_diagnostics/finite_menu_training_preparation_20261115_v1'
ASSETS = B/'assets'
sys.path.insert(0, str(PREP))
from menu_policy import CAPS, digest

KIND = 'USER_FINITE_MENU_COVERAGE_SRS4_CORRECTED_V6'
STATUS = 'COMPLETE_STRICT_DETERMINISTIC_COVERAGE_PILOT'


def setup():
    for p in (ROOT, ROOT/'bottleneck_diagnostics/newtask_utility_20261115_v2',
              ROOT/'overnight_exploration_20261113/generation_backend_cpu_v1',
              ROOT/'overnight_exploration_20261113/pilot_supervision_cpu_v1',
              ROOT/'bottleneck_diagnostics/telemetry_closeout_v2', PREP, B):
        sys.path.insert(0, str(p))
    from utility_common import setup as old_setup
    old_setup()
    sys.path.insert(0, str(PREP))
    sys.path.insert(0, str(B))


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def save(p, value):
    with Path(p).open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())


def append(p, value):
    with Path(p).open('a') as f:
        f.write(json.dumps(value, separators=(',', ':'), allow_nan=False)+'\n')
        f.flush()
        os.fsync(f.fileno())


def verify():
    implementation = read(B/'IMPLEMENTATION.json')
    for path, expected in implementation['source_sha256'].items():
        if sha(ROOT/path) != expected:
            raise RuntimeError('Source changed: '+path)
    return implementation


def authority(scope_path, auth_path):
    auth = read(auth_path)
    if auth.get('approved') is not True or auth.get('kind') != KIND or not auth.get('human_message_reference'):
        raise PermissionError('Separate explicit short-training approval required')
    scope = read(scope_path)
    implementation = verify()
    if scope.get('mode') != 'REAL' or scope.get('caps') != CAPS or auth.get('scope_sha256') != digest(scope):
        raise PermissionError('Wrong mode/caps/scope binding')
    if scope.get('implementation_sha256') != digest(implementation):
        raise PermissionError('Implementation binding')
    cpu = read(B/'CPU_RESULTS.json')
    if cpu['status'] != 'PASS_REAL_WORKER_CPU_INTEGRATION_NOT_NF4' or scope.get('CPU_results_sha256') != sha(B/'CPU_RESULTS.json'):
        raise RuntimeError('Worker CPU integration gate')
    if read(B/'CPU_TENSOR_RESULTS.json')['status'] != 'PASS_CPU_RUNTIME_TENSOR_BYTES_NOT_NF4' or scope.get('CPU_tensor_results_sha256') != sha(B/'CPU_TENSOR_RESULTS.json'):
        raise RuntimeError('Runtime tensor utility CPU gate')
    for key, name in (('MATH_CPU_results_sha256','MATH_CPU_RESULTS.json'),
                      ('coverage_tensor_results_sha256','COVERAGE_TENSOR_RESULTS.json'),
                      ('strict_CPU_results_sha256','STRICT_CPU_RESULTS.json')):
        if scope.get(key) != sha(B/name):
            raise RuntimeError('Additional CPU evidence binding: '+name)
    if scope['out'] != str(B/'real_execution') or scope['supervision_out'] != str(B/'real_supervision'):
        raise PermissionError('Exclusive REAL output namespace')
    return scope


def fixture_scope(scope):
    path = Path(scope['out']).resolve()
    if scope.get('mode') != 'CPU_FIXTURE' or scope.get('caps') != CAPS or not path.is_relative_to((B/'cpu_execution').resolve()):
        raise PermissionError('CPU fixtures cannot enter REAL or external paths')
    return scope
