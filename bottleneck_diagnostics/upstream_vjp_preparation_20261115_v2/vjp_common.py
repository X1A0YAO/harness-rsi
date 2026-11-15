"""Admission and identities only; no torch import or model loading."""
import hashlib,json,os,sys
from pathlib import Path
B=Path(__file__).resolve().parent;ROOT=B.parents[1]
OLD=ROOT/'bottleneck_diagnostics/backward_scaling_probe_v1'
MODEL_SCOPE=ROOT/'bottleneck_diagnostics/display_boundary_audit_v1/PENDING_SCOPE.json'
CHECKPOINT=ROOT/'bottleneck_diagnostics/optimizer_history_execution_v2/execution/seed42/EXACT_J/probe16/before.pt'
STATUS='DONE_BOUNDED_UPSTREAM_DIAGNOSTIC_ZERO_UPDATES'
CAPS={'model_loads':1,'checkpoint_installs':1,'pair_forwards':32,'parameter_backwards':18,'logit_derivatives':1,'input_tokens':2352,
 'generated_tokens':0,'updates':0,'optimizer_constructions':0,'paid_API_calls':0,'wall_seconds':600,'cleanup_seconds':10,
 'artifact_bytes':536870912,'saved_gradient_bytes':268435456,'new_CPU_array_bytes':536870912}
GATES={'relative_l2':1e-3,'cosine':.999999,'parameter_reference_norm_cutoff':1e-6,'parameter_relative_l2':1e-2,'small_parameter_absolute_l2':1e-7,'CPU_fp64_relative_l2':1e-8}
def freeze(v):return json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def digest(v):return hashlib.sha256(freeze(v)).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for x in iter(lambda:f.read(1048576),b''):h.update(x)
    return h.hexdigest()
def dump(p,v):
    with Path(p).open('x',encoding='utf-8') as f:json.dump(v,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
def setup():
    sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'bottleneck_diagnostics/newtask_utility_20261115_v2'))
    from utility_common import setup as previous
    previous();sys.path.insert(0,str(B))
def verify():
    impl=read(B/'IMPLEMENTATION.json')
    for name,h in impl['source_sha256'].items():
        if sha(ROOT/name)!=h:raise RuntimeError('Source changed '+name)
    return impl
def authority(scope_path,approval_path):
    a=read(approval_path)
    if a.get('approved') is not True or a.get('kind')!='USER_B_FULL_UPSTREAM_REPEAT_32_18_ZERO_UPDATE':raise PermissionError('Separate explicit B GPU approval absent')
    s=read(scope_path);impl=verify();cpu=read(B/'CPU_RESULTS.json')
    if not a.get('human_message_reference') or a['scope_sha256']!=digest(s) or s['implementation_sha256']!=digest(impl):raise PermissionError('Human approval/code/scope binding')
    if s['caps']!=CAPS or s['gates']!=GATES or s['mode']!='REAL':raise PermissionError('Bounded REAL scope mismatch')
    if cpu['status']!='PASS_ACTUAL_CPU_ENGINE_AND_WORKER' or s['CPU_results_sha256']!=sha(B/'CPU_RESULTS.json'):raise RuntimeError('CPU integration gate')
    if s['out']!=str(B/'real_execution') or s['supervision_out']!=str(B/'real_supervision'):raise PermissionError('Exclusive new output path')
    return s
