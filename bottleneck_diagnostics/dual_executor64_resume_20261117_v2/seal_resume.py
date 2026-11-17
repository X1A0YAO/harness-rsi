"""Source and immutable predecessor binding before any new live request."""
import ast,difflib,json,os
from pathlib import Path
from fm_common import B,ROOT,ASSETS,read,save,sha,digest
OLD=B.parent/'dual_executor64_20261117_v1'
def bridge():return Path('C:/Users/64313/codex-glm-bridge' if os.name=='nt' else '/mnt/c/Users/64313/codex-glm-bridge')
def verify_seal():
    m=read(B/'IMPLEMENTATION.json')
    for p,h in {**m['previous_source_sha256'],**m['source_sha256'],**m['previous_evidence_sha256']}.items():
        if sha(ROOT/p)!=h:raise RuntimeError('Frozen source/evidence changed: '+p)
    for n,h in m['bridge_sha256'].items():
        if sha(bridge()/n)!=h:raise RuntimeError('Production response contract changed')
    p0=read(B/'INITIAL_CHECKPOINT.json')
    if sha(ROOT/p0['path'])!=p0['file_sha256']:raise RuntimeError('Immutable P0 checkpoint changed')
    if read(B/'CPU_RESULTS.json')['status']!='PASS_RESUME_CPU_INTEGRATION' or read(B/'CPU_CLEANUP_RESULTS.json')['status']!='PASS_BOUNDED_CLEANUP_AND_STATE_CPU':raise RuntimeError('CPU gates not passed')
    return m
def main():
    original=read(OLD/'IMPLEMENTATION.json');old_evidence={}
    for manifest in (OLD/'publication_prep/PUBLICATION_MANIFEST_v2.json',OLD/'publication_final/COMPLETE_MANIFEST_v2.json'):
        for r in read(manifest)['files']:
            assert sha(ROOT/r['path'])==r['sha256'],r['path'];old_evidence[r['path']]=r['sha256']
    for name in ('real_execution/PIPELINES.jsonl','real_execution/EVENTS.jsonl','real_execution/RUN_STATUS.json','real_execution/P0_SELECTION_SEAL.json'):
        old_evidence[(OLD/name).relative_to(ROOT).as_posix()]=sha(OLD/name)
    assert read(B/'CPU_RESULTS.json')['status']=='PASS_RESUME_CPU_INTEGRATION'
    assert read(B/'CPU_CLEANUP_RESULTS.json')['status']=='PASS_BOUNDED_CLEANUP_AND_STATE_CPU'
    for p in B.glob('*.py'):ast.parse(p.read_text(),filename=str(p))
    diffs=[]
    for a,b in (('runner.py','runner_base.py'),('fm_runtime.py','fm_runtime.py'),('fm_common.py','fm_common.py'),('glm_rpc.mjs','glm_rpc.mjs'),('qwen_worker.py','qwen_worker.py')):
        diffs+=list(difflib.unified_diff((OLD/a).read_text().splitlines(True),(B/b).read_text().splitlines(True),fromfile=OLD.name+'/'+a,tofile=B.name+'/'+b))
    with (B/'DIFF_FROM_STOPPED_RUN.patch').open('x') as f:f.writelines(diffs)
    files=list(B.glob('*.py'))+list(B.glob('*.mjs'))+[B/'PLAN.md',B/'MODEL_SPEC.json',B/'INITIAL_CHECKPOINT.json',B/'CPU_RESULTS.json',B/'CPU_CLEANUP_RESULTS.json',B/'DIFF_FROM_STOPPED_RUN.patch']
    m={'source_sha256':{p.relative_to(ROOT).as_posix():sha(p) for p in files},'previous_source_sha256':original['source_sha256'],'previous_evidence_sha256':old_evidence,'bridge_sha256':original['bridge_sha256'],'source_CPU_evidence_sha256':sha(OLD/'CPU_RESULTS.json'),'remaining_budget':{'Qwen_requests':524,'GLM_logical_requests':528,'new_network_retries':3,'new_GLM_attempts':531,'cumulative_GLM_attempts':746,'task_updates':16,'new_model_loads':1,'new_artificial_backwards':3,'new_GPU_wall_seconds':14400,'new_total_wall_seconds':18000}}
    save(B/'IMPLEMENTATION.json',m)
    save(B/'AUTHORIZATION.json',{'approved':True,'user_instruction':'从断点处继续','scope':'Same64 tasks, original support/P0/reward/K4/optimizer/update ceiling; one additional same-model load; only missing pipelines; original first/second-round objective retained','implementation_sha256':digest(m),'GLM_authorization':'Existing lab GLM; no answer/format resampling;max3new network retries, cumulative actual attempts<=746'})
    verify_seal();print(json.dumps({'status':'SEALED_RESUME_CPU_PASS','new_source_files':len(m['source_sha256']),'old_evidence_files':len(old_evidence),'new_GPU_or_API_calls':0}))
if __name__=='__main__':main()
