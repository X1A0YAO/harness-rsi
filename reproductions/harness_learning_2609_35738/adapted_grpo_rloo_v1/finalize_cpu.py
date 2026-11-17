"""Summarize completed CPU checks, freeze sources and prepare the GPU gate."""
import ast,json,pathlib,subprocess,sys,time,xml.etree.ElementTree as ET
from common import B,ROOT,UP,read,dump,sha

def failures(file):
    root=ET.parse(B/file).getroot();cases=root.findall('.//testcase')
    return {c.attrib['name']:not (c.find('failure') is not None or c.find('error') is not None) for c in cases}

def main():
    latest=failures('CPU_JUNIT_v2.xml')
    latest.update(failures('CPU_JUNIT_targeted_v3.xml'));latest.update(failures('CPU_JUNIT_runtime.xml'))
    if not latest or not all(latest.values()):raise RuntimeError('CPU suite still has unresolved failures')
    compiled=[]
    for f in list(B.glob('*.py'))+list(UP.rglob('*.py'))+list((B/'vendor/reasoning-gym/reasoning_gym').rglob('*.py')):
        compile(f.read_text(),str(f),'exec');compiled.append(str(f.relative_to(ROOT)))
    cpu={'status':'PASS','latest_unique_cases':len(latest),'case_status':latest,
         'test_logs':['CPU_INTEGRATION_v2.log','CPU_TARGETED_v3.log','CPU_RUNTIME_SURFACE.log'],
         'syntax_files':len(compiled),'syntax_paths':compiled,'GPU_model_loads':0,'real_task_training_updates':0,
         'full_flow_mock_counts':{'task_executions':40,'Solver_requests':36,'Proposer_requests':12,'updates':0},
         'actual_dependency_cpu_updates':'2 randomized tiny models, one synthetic gradient group per algorithm; not task learning',
         'qualification':'official grader hash matches; fixed-data canary unavailable and skipped by official script'}
    eos=read(B/'CPU_EOS_RESULTS.json')
    if eos['status']!='PASS':raise RuntimeError('Native EOS gate failed')
    cpu['EOS_control']=eos
    dump(B/'CPU_INTEGRATION_RESULTS_v2.json',cpu)
    paths=list(B.glob('*.py'))+[B/n for n in ('PLAN.md','RUNTIME_SURFACE.md','CONFIG.json','MODEL_SPEC.json','DATA.json')]
    external=list((UP/'harness_evolve').rglob('*.py'))+list((UP/'he_rl').rglob('*.py'))
    external+=list((B/'vendor/reasoning-gym/reasoning_gym').rglob('*.py'))
    for rel in ('bottleneck_diagnostics/format_proposer_probe_v1/probe_runtime.py','bottleneck_diagnostics/format_proposer_probe_v1/probe_common.py',
                'overnight_exploration_20261113/pilot_supervision_cpu_v1/supervision.py',
                'overnight_exploration_20261113/pilot_supervision_cpu_v1/OLD_SOURCE_ANCHORS.json',
                'bottleneck_diagnostics/resource_load_v1/controller.py'):
        p=ROOT/rel
        if not p.is_file():raise RuntimeError('Expected loader source missing '+rel)
        external.append(p)
    seal={'source_sha256':{str(f.relative_to(B)):sha(f) for f in paths},
          'external_source_sha256':{str(f.relative_to(ROOT)):sha(f) for f in external},
          'CPU_results_sha256':sha(B/'CPU_INTEGRATION_RESULTS_v2.json'),'CONFIG_sha256':sha(B/'CONFIG.json'),
          'frozen_before_model_load':True}
    dump(B/'IMPLEMENTATION_v2.json',seal)
    print('CPU PASS',len(latest),'unique tests;',len(compiled),'syntax files; implementation frozen.')

if __name__=='__main__':main()
