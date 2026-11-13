"""Stdlib scope/authorization checks BEFORE optional heavyweight imports."""
import hashlib,json,os,time
from pathlib import Path
B=Path(__file__).resolve().parent;ROOT=B.parent.parent
CAPS={'model_loads':1,'seed':42,'episodes':28,'generation_requests':60,'replay_requests':4,
 'generation_input_tokens':122880,'replay_input_tokens':8192,'total_input_tokens':131072,
 'output_tokens':28928,'root_forward_attempts':28932,'updates':0,'backwards':0,'wall_seconds':1800,
 'cleanup_seconds':10,'artifact_bytes':134217728,'paid_API_calls':0}
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(4*1024**2),b''):h.update(block)
    return h.hexdigest()
def freeze(v):return json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def digest(v):return hashlib.sha256(freeze(v)).hexdigest()
def dump(path,value):
    with Path(path).open('x') as f:json.dump(value,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
def check(scope_path,auth_path,mode):
    scope=json.loads(Path(scope_path).read_text());auth=json.loads(Path(auth_path).read_text())
    if scope['mode']!=mode or scope['caps']!=CAPS:raise PermissionError('Wrong mode or unreviewed budget')
    kind='USER_EXPLICIT_NEW_GPU_SCOPE' if mode=='REAL' else 'CPU_TEST_ONLY_NOT_GPU_APPROVAL'
    if auth.get('approved') is not True or auth.get('kind')!=kind or auth.get('scope_sha256')!=digest(scope):raise PermissionError('No explicit matching approval')
    if mode=='REAL' and not auth.get('approval_reference'):raise PermissionError('Approval provenance required')
    for path,value in scope['source_sha256'].items():
        if sha(ROOT/path)!=value:raise RuntimeError('Source identity changed: '+path)
    expected_out=B/('gpu_execution' if mode=='REAL' else 'cpu_execution')
    expected_super=B/('gpu_supervision' if mode=='REAL' else 'cpu_supervision')
    if Path(scope['out']).resolve()!=expected_out or Path(scope['supervision_out']).resolve()!=expected_super:
        raise PermissionError('Output scope cannot be moved to evade attempt latch')
    return scope,auth
