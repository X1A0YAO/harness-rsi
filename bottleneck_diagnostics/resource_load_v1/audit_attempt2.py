"""Audit second authorization's saved denial, with no live resource/model calls."""
import hashlib
import json
from pathlib import Path

BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]
OUT=BASE/'attempt2'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
plan=read(BASE/'PLAN.json')
auth=read(OUT/'authorization.json')
assert auth['plan_sha256']==sha(BASE/'PLAN.json')=='64c49809266293e1d3160ffc6c4477308cef87a6457e2829eb8116dc83e12f80'
assert auth['driver_sha256']==sha(BASE/'attempt2_driver.py')
assert all(sha(ROOT/p)==h for p,h in plan['sources'].items())
assert all(sha(BASE/p)==h for p,h in read(BASE/'AUDIT.json')['artifact_sha256'].items())
assert all(sha(BASE/p)==h for p,h in read(BASE/'EXECUTION_AUDIT.json')['input_sha256'].items())
pre=read(OUT/'preflight.stdout.json')
assert pre['status']=='STOP_ADMISSION' and read(OUT/'preflight.exit.json')['exit_code']==2
assert read(OUT/'worker_check.json')['matches']==[]
assert read(OUT/'driver_summary.json')=={'status':'STOP_FRESH_PREFLIGHT_NO_LOAD','model_loads':0,'forwards':0,'training_updates':0}
assert (OUT/'preflight.stderr.log').read_bytes()==b''
assert not (OUT/'launcher_invocation.json').exists()
assert all(not (BASE/p).exists() for p in ('execution','launcher.log','launcher.exit_code'))
s=pre['snapshot']; headroom=(s['commit_limit_bytes']-s['committed_bytes'])/1024**3
assert abs(headroom-s['headroom_gib'])<1e-12 and headroom<12
old=read(ROOT/'bottleneck_diagnostics/host_resource_review_v1/SNAPSHOT_CORRECTED.json')
now=read(OUT/'postmortem_host.json')
old_size=old['pagefile_usage'][0]['AllocatedBaseSize']; new_size=now['pagefile_usage'][0]['AllocatedBaseSize']
assert old['pagefile_usage'][0]['Name']==now['pagefile_usage'][0]['Name']
result={'status':'PASS_DENIED_ATTEMPT_ACCOUNTING_NOT_MODEL_SUCCESS','model_loads':0,'forwards':0,'training_updates':0,
        'fresh_preflight_headroom_gib':headroom,'frozen_sources_and_prior_artifacts_unchanged':True,
        'original_launcher_not_invoked':True,'pagefile_allocated_mib_previous':old_size,
        'pagefile_allocated_mib_postmortem':new_size,'pagefile_reduction_gib':(old_size-new_size)/1024,
        'pagefile_causality_limit':'Observed capacity reduction; trigger and prior CUDA causality not established.',
        'inputs_sha256':{str(p.relative_to(BASE)):sha(p) for p in sorted(OUT.iterdir()) if p.is_file()},
        'audit_source_sha256':sha(Path(__file__))}
with (OUT/'AUDIT.json').open('x') as f:json.dump(result,f,indent=2)
print(json.dumps(result,indent=2))
