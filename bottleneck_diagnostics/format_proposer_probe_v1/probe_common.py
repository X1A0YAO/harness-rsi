"""Stdlib identities and exclusive persistence for the authorised 16 requests."""
import hashlib,json,os,sys,time
from pathlib import Path
B=Path(__file__).resolve().parent;ROOT=B.parents[1]
OLD=ROOT/'overnight_exploration_20261113/frozen_pilot_ready_v1'
DESIGN_SHA='24c336beed4d31636ba432c45a30d4a0c9b650a6e1bb0a19078aacdd3a113b71'
STATUS='COMPLETE_FORMAT_PROPOSER_ZERO_UPDATE_NOT_RL'
def freeze(v):return json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def digest(v):return hashlib.sha256(freeze(v)).hexdigest()
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024**2),b''):h.update(block)
    return h.hexdigest()
def read(path):return json.loads(Path(path).read_text())
def rows(path):return [json.loads(s) for s in Path(path).read_text().splitlines()]
def dump(path,v):
    with Path(path).open('x',encoding='utf-8') as f:json.dump(v,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
def setup_paths():
    for path in (ROOT,ROOT/'bottleneck_diagnostics/telemetry_closeout_v2',OLD.parent/'pilot_supervision_cpu_v1',
      OLD.parent/'gsm8k_pilot_cpu_v1',OLD.parent/'gsm8k_feedback_v2',OLD.parent/'gsm8k_tokenizer_v1',
      OLD.parent/'generation_backend_cpu_v1'):
        sys.path.insert(0,str(path))
def verify_implementation():
    design=read(B/'PROPOSED_SCOPE.json')
    if digest(design)!=DESIGN_SHA:raise RuntimeError('Approved design changed')
    impl=read(B/'IMPLEMENTATION.json')
    if impl['design_sha256']!=DESIGN_SHA:raise RuntimeError('Wrong implementation design')
    for p,h in {**design['source_sha256'],**impl['source_sha256']}.items():
        if sha(ROOT/p)!=h:raise RuntimeError('Source identity changed: '+p)
    return design,impl
def authority(scope_path,auth_path):
    auth=read(auth_path)
    if auth.get('approved') is not True or auth.get('kind')!='USER_EXPLICIT_NEW_GPU_SCOPE':raise PermissionError('No matching REAL approval')
    scope=read(scope_path)
    if auth.get('scope_sha256')!=digest(scope) or not auth.get('user_verbatim'):raise PermissionError('Unbound approval')
    design,impl=verify_implementation()
    if scope['caps']!=design['caps'] or scope['design_sha256']!=DESIGN_SHA or scope['implementation_sha256']!=digest(impl):
        raise PermissionError('Unreviewed scope or budget')
    if scope['out']!=str(B/'real_execution_20261114') or scope['supervision_out']!=str(B/'real_supervision_20261114'):
        raise PermissionError('Wrong output/latch namespace')
    if sha(B/'CPU_INTEGRATION_RESULTS.json')!=scope['CPU_results_sha256'] or read(B/'CPU_INTEGRATION_RESULTS.json')['status']!='PASS_CPU_INTEGRATION':
        raise RuntimeError('CPU integration not passed or changed')
    return scope,design
