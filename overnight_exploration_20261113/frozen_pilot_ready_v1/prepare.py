"""Stdlib metadata freeze. No native weight reads or model/tokenizer import."""
import ast,json
from common import B,ROOT,CAPS,sha,digest,dump

OWN=('PLAN.md','common.py','runtime.py','worker.py','replay.py','launch.py','prepare.py','verify.py','run_cpu.sh','launch_real.sh')
DEPENDENCIES={
 'gsm8k_pilot_cpu_v1':('protocol.py','runner.py','RESULTS.json'),
 'gsm8k_feedback_v2':('feedback.py','RESULTS.json'),
 'generation_backend_cpu_v1':('decoder.py','logging_feedback.py','RESULTS.json'),
 'gsm8k_tokenizer_v1':('codec.py','RESULTS.json'),
 'pilot_supervision_cpu_v1':('supervision.py','OLD_SOURCE_ANCHORS.json','RESULTS.json'),
 'contract_v1':('core.py','RESULTS.json'),
 'contract_v2':('journal.py','RESULTS.json'),
 'gsm8k_candidate_v1':('score.py','CANDIDATE_SPLITS.json','SOURCE_MANIFEST.json','RESULTS.json',
   'sources/grade_school_math/data/train.jsonl','sources/grade_school_math/data/test.jsonl'),
}
def main():
    source={}
    for name in OWN:
        p=B/name
        if p.suffix=='.py':ast.parse(p.read_text(),filename=str(p))
        source[str(p.relative_to(ROOT))]=sha(p)
    for folder,names in DEPENDENCIES.items():
        d=B.parent/folder;proof=json.loads((d/'RESULTS.json').read_text())
        for name in names:
            p=d/name;value=sha(p)
            if name in proof.get('source_sha256',{}) and value!=proof['source_sha256'][name]:raise RuntimeError('Frozen source changed: '+str(p))
            source[str(p.relative_to(ROOT))]=value
    anchors=json.loads((B.parent/'pilot_supervision_cpu_v1/OLD_SOURCE_ANCHORS.json').read_text())
    for path,value in anchors.items():
        if sha(ROOT/path)!=value:raise RuntimeError('Old supervisor dependency changed')
        source[path]=value
    plan_path=ROOT/'bottleneck_diagnostics/load_diagnostic_v1/PLAN.json';old=json.loads(plan_path.read_text())
    source[str(plan_path.relative_to(ROOT))]=sha(plan_path)
    for mode in ('REAL','CPU_FIXTURE'):
        scope={'schema_version':1,'run_id':'frozen-pilot-assembly-v1-'+mode.lower(),'mode':mode,'caps':CAPS,
          'source_sha256':source,'out':str(B/('gpu_execution' if mode=='REAL' else 'cpu_execution')),
          'supervision_out':str(B/('gpu_supervision' if mode=='REAL' else 'cpu_supervision')),
          'native_path':'/home/lxy/harness-rsi-load-probe-v1/model','native_files':old['files'],'versions':old['versions'],
          'model_revision':'70d244cc86ccca08cf5af4e1e306ecf908b1ad5e','cpu_test_wall_seconds':180,
          'replay_comparison':'DESCRIPTIVE_NO_THRESHOLD_NO_TRAINING_ADMISSION'}
        name='REAL_SCOPE.json' if mode=='REAL' else 'CPU_SCOPE.json';dump(B/name,scope)
        dump(B/('AUTHORIZATION_PENDING.json' if mode=='REAL' else 'CPU_AUTH.json'),
          {'approved':mode=='CPU_FIXTURE','kind':'USER_EXPLICIT_NEW_GPU_SCOPE' if mode=='REAL' else 'CPU_TEST_ONLY_NOT_GPU_APPROVAL',
           'scope_sha256':digest(scope),'approval_reference':None,
           'note':'NOT_APPROVED. Overnight GPU allowance is zero.' if mode=='REAL' else 'Artificial CPU fixture permission; cannot approve REAL execution.'})
    dump(B/'PREPARED.json',{'status':'FROZEN_FOR_ONE_CPU_ASSEMBLY_ATTEMPT','source_sha256':source,
      'manifest_sha256':{n:sha(B/n) for n in ('REAL_SCOPE.json','CPU_SCOPE.json','AUTHORIZATION_PENDING.json','CPU_AUTH.json')},
      'native_weights_read':0,'heavyweight_imports':0})
if __name__=='__main__':main()
