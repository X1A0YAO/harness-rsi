"""Bind final code, frozen splits, immutable checkpoint and CPU evidence before GPU."""
import ast,json,os
from pathlib import Path
from fm_common import B,ROOT,ASSETS,read,save,sha,digest
def sources():
    own=list(B.glob('*.py'))+list(B.glob('*.mjs'))+[B/'PLAN.md',B/'PREPARATION_NOTES.md',B/'MODEL_SPEC.json',B/'INITIAL_CHECKPOINT.json',B/'CPU_RESULTS.json',B/'DATA_AUDIT.json']+list(ASSETS.glob('*.json'))
    old=B.parent/'finite_menu_training_preparation_20261115_v1'
    own += [old/n for n in ('menu_policy.py','torch_scores.py','prompts.py','study_contract.py')]
    for folder,names in (('newtask_utility_20261115_v2',('utility_common.py','utility_prompts.py')),('format_proposer_probe_v1',('probe_common.py','probe_runtime.py','probe_engine.py')),('glm_executor_contract_live_20261117_v1',('worker.mjs',)),('glm_response_contract_20261117_v1',('responses-contract.mjs','client-contract.mjs'))):own.extend(B.parent/folder/n for n in names)
    return sorted(set(own))
def bridge_dir():return Path('C:/Users/64313/codex-glm-bridge' if os.name=='nt' else '/mnt/c/Users/64313/codex-glm-bridge')
def verify_seal():
    m=read(B/'IMPLEMENTATION.json')
    for p,h in m['source_sha256'].items():
        if sha(ROOT/p)!=h:raise RuntimeError('sealed source changed: '+p)
    for n,h in m['bridge_sha256'].items():
        if sha(bridge_dir()/n)!=h:raise RuntimeError('deployed bridge changed')
    src=read(B/'INITIAL_CHECKPOINT.json')
    if sha(ROOT/src['path'])!=src['file_sha256']:raise RuntimeError('P0 checkpoint source changed')
    if read(B/'CPU_RESULTS.json')['status']!='PASS_CPU_MATH_PEFT_AND_ENGINE':raise RuntimeError('CPU gate not pass')
    return m
def main():
    cpu=read(B/'CPU_RESULTS.json');assert cpu['status']=='PASS_CPU_MATH_PEFT_AND_ENGINE' and cpu['real_API_calls']==cpu['real_GPU_calls']==0
    assert read(B/'DATA_AUDIT.json')['status']=='PASS'
    for p in B.glob('*.py'):ast.parse(p.read_text(),filename=str(p))
    for fixture in ('success','network','incomplete','wrong_format'):
        rs=[json.loads(x) for x in (B/('cpu_node_'+fixture)/'EVENTS.jsonl').read_text().splitlines()]
        assert rs[-1]['type']=='BRIDGE_EXIT_AUDIT' and rs[-1]['cleanup_confirmed']
    m={'source_sha256':{p.relative_to(ROOT).as_posix():sha(p) for p in sources()},'bridge_sha256':{n:sha(bridge_dir()/n) for n in ('server.mjs','responses-contract.mjs')},'budget':{'evaluation_pipelines':640,'support_pipelines':32,'training_candidate_pipelines':64,'Qwen_requests':736,'GLM_logical_requests':736,'GLM_actual_max746':746,'max_updates':16,'max_loads':1,'GPU_wall_seconds':21600,'whole_wall_seconds':28800,'cleanup_seconds':30},'CPU_results_sha256':sha(B/'CPU_RESULTS.json'),'query_manifest_sha256':sha(ASSETS/'DATA.json'),'initial_checkpoint':read(B/'INITIAL_CHECKPOINT.json')}
    expected=read(B.parent/'glm_response_contract_20261117_v1/AUDIT.json')['deployed_file_sha256'];assert m['bridge_sha256']==expected
    save(B/'IMPLEMENTATION.json',m)
    save(B/'AUTHORIZATION.json',{'approved':True,'source_thread_id':'01a1d340-7fed-7a21-84ca-544dd438c3f7','latest_user_instruction':'64 new tasks; Qwen3-1.7B and GLM5.3 Executors; Qwen3-1.7B Proposer; first round then independent-support weight update then second round','supersedes_old_no_training':True,'implementation_sha256':digest(m),'paid_API':'existing lab GLM only','network_retries':'30/60second backoff;max2perrequest,max10overall; no answer/format resampling'})
    verify_seal();print(json.dumps({'status':'SEALED_READY_FOR_RESOURCE_ADMISSION','source_files':len(m['source_sha256']),'query_tasks':64,'API_calls':0,'loads':0,'updates':0}))
if __name__=='__main__':main()
