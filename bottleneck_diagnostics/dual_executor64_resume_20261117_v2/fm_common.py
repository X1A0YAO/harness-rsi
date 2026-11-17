"""Independent bounded experiment identities; old runs remain read-only."""
import hashlib,json,os,sys
from pathlib import Path
B=Path(__file__).resolve().parent;ROOT=B.parents[1];ASSETS=B.parent/'dual_executor64_20261117_v1/assets_v3'
CAPS={'Executor_requests':524,'Proposer_teacher_forwards':338,'parameter_backwards':19,'updates':16,'Executor_output_tokens':150912,'root_forwards':205099,'root_fed_tokens':9891772,'artifact_bytes':2*1024**3}
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(4*1024**2),b''):h.update(block)
    return h.hexdigest()
def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def save(p,v):
    with Path(p).open('x',encoding='utf8') as f:json.dump(v,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
def append(p,v):
    with Path(p).open('a',encoding='utf8') as f:f.write(json.dumps(v,separators=(',',':'),allow_nan=False)+'\n');f.flush()
def setup():
    old=ROOT/'bottleneck_diagnostics/finite_menu_training_worker_20261116_v6'
    sys.path.insert(0,str(old))
    # Avoid importing another same-name common module. Recreate its path-only setup.
    for p in (ROOT,ROOT/'bottleneck_diagnostics/newtask_utility_20261115_v2',ROOT/'overnight_exploration_20261113/generation_backend_cpu_v1',ROOT/'overnight_exploration_20261113/pilot_supervision_cpu_v1',ROOT/'bottleneck_diagnostics/telemetry_closeout_v2',ROOT/'bottleneck_diagnostics/finite_menu_training_preparation_20261115_v1'):
        sys.path.insert(0,str(p))
    from utility_common import setup as legacy;legacy()
    sys.path.insert(0,str(ROOT/'bottleneck_diagnostics/finite_menu_training_preparation_20261115_v1'))
    sys.path.insert(0,str(B))
