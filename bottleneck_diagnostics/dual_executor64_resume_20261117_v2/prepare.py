"""Copy a new recovery namespace; immutable previous evidence is never written."""
import hashlib,json
from pathlib import Path
B=Path(__file__).resolve().parent;ROOT=B.parents[1];OLD=B.parent/'dual_executor64_20261117_v1'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(n,text):
    with (B/n).open('x',encoding='utf8') as f:f.write(text)
def save(n,v):write(n,json.dumps(v,indent=2)+'\n')
def main():
    original=read(OLD/'IMPLEMENTATION.json')
    for p,h in original['source_sha256'].items():assert sha(ROOT/p)==h,p
    assert read(OLD/'real_execution/RUN_STATUS.json')['updates']==0
    names=('fm_common.py','fm_runtime.py','fm_roles.py','deterministic_role.py','fm_tensor.py','fm_contracts.py','g4_policy.py','policy_core.py','qwen_worker.py','glm_rpc.mjs','MODEL_SPEC.json','INITIAL_CHECKPOINT.json')
    for n in names:
        text=(OLD/n).read_text()
        if n=='fm_common.py':
            text=text.replace("ASSETS=B/'assets_v3'","ASSETS=B.parent/'dual_executor64_20261117_v1/assets_v3'")
            text=text.replace("'Executor_requests':736","'Executor_requests':524").replace("'Proposer_teacher_forwards':450","'Proposer_teacher_forwards':338").replace("'Executor_output_tokens':211968","'Executor_output_tokens':150912").replace("'root_forwards':220000","'root_forwards':205099").replace("'root_fed_tokens':10000000","'root_fed_tokens':9891772")
        if n=='fm_runtime.py':text=text.replace('max_calls=736','max_calls=524')
        if n=='qwen_worker.py':text=text.replace('6*3600','4*3600')
        if n=='glm_rpc.mjs':text=text.replace('calls>=746','calls>=531')
        write(n,text)
    text=(OLD/'runner.py').read_text()
    text=text.replace('self.started+8*3600','self.started+5*3600').replace('self.api_retries>=10','self.api_retries>=3').replace('self.glm_attempts>=746','self.glm_attempts>=531')
    text=text.replace("'episode':episode,'draft':draft","'episode':episode,'origin_run':B.name,'draft':draft")
    # Service-specific limits; old Qwen is no longer charged against a new counter.
    text=text.replace("if self.stage_counts[executor]>736:","if self.stage_counts[executor]>({'qwen':524,'glm':528}[executor]):")
    text=text.replace('if self.glm_tokens>=1000000:','if self.glm_tokens+69789>=1000000:')
    write('runner_base.py',text)
    save('DERIVATION.json',{'old_directory':OLD.name,'source_sha256':{n:sha(OLD/n) for n in names+('runner.py',)},'original_seal_sha256':sha(OLD/'IMPLEMENTATION.json'),'preserved_old_failure':True,'changes':['new namespace','new remaining counters','4hGPU/5hwhole','max3new network retries','row provenance','same policy/reward/optimizer/dtypes']})
    print('Prepared separate recovery namespace; no model/API')
if __name__=='__main__':main()
