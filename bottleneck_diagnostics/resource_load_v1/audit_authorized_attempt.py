"""Read saved admission denial; no model, GPU, live counter query or retries."""
import hashlib
import json
from pathlib import Path

BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p): return json.loads(p.read_text(encoding='utf-8'))
plan=read(BASE/'PLAN.json')
assert sha(BASE/'PLAN.json')=='64c49809266293e1d3160ffc6c4477308cef87a6457e2829eb8116dc83e12f80'
assert all(sha(ROOT/p)==h for p,h in plan['sources'].items())
before=read(BASE/'AUDIT.json')
assert all(sha(BASE/p)==h for p,h in before['artifact_sha256'].items())
pre=read(BASE/'PREFLIGHT_AUTHORIZED.json')
exit_record=read(BASE/'PREFLIGHT_AUTHORIZED.exit.json')
assert pre['status']=='STOP_ADMISSION' and exit_record['exit_code']==2
assert exit_record['existing_worker_matches']==[]
assert pre['model_loads']==pre['training_updates']==0
assert pre['plan_sha256']==sha(BASE/'PLAN.json')
s=pre['snapshot']
headroom=(s['commit_limit_bytes']-s['committed_bytes'])/1024**3
assert abs(headroom-s['headroom_gib'])<1e-12 and headroom<12
absent=['execution','launcher.log','launcher.exit_code']
assert all(not (BASE/p).exists() for p in absent)
assert (BASE/'PREFLIGHT_AUTHORIZED.stderr.log').read_bytes()==b''
files=['EXECUTION_AUTHORIZATION.md','PREFLIGHT_AUTHORIZED.json','PREFLIGHT_AUTHORIZED.exit.json',
       'PREFLIGHT_AUTHORIZED.stderr.log','REPORT.md','audit_authorized_attempt.py']
result={'status':'PASS_ADMISSION_FAILURE_ACCOUNTING_NOT_MODEL_SUCCESS',
        'frozen_plan_and_sources_unchanged':True,'prior_preparation_artifacts_unchanged':True,
        'headroom_gib':headroom,'preflight_exit_code':2,'model_load_attempts':0,
        'model_forwards':0,'training_updates':0,'new_gpu_calls_in_audit':0,
        'confirmed_absent':absent,'input_sha256':{p:sha(BASE/p) for p in files},
        'interpretation':'The authorized attempt stopped before launch. No inference about current CUDA model-load viability.'}
with (BASE/'EXECUTION_AUDIT.json').open('x') as f:
    json.dump(result,f,indent=2)
print(json.dumps(result,indent=2))
