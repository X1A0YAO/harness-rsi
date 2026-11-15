"""Fresh stdlib-process checks: no pending template can start REAL work."""
import json,subprocess,sys,time
from vjp_common import B,ROOT,read,dump,digest,sha
START=time.monotonic()
def main():
    fixture=B/'admission_fixtures';fixture.mkdir(exist_ok=False);records=[]
    child='''import sys,json,time
sys.path.insert(0,sys.argv[1])
import vjp_worker,activate,vjp_launch
from vjp_common import B
mode=sys.argv[2];approval=sys.argv[3]
try:
 if mode=='worker':vjp_worker.run(B/'PENDING_SCOPE.json',approval,time.monotonic()+10)
 elif mode=='activate':activate.main(approval)
 else:vjp_launch.run(approval)
except PermissionError as e:
 print(json.dumps({'denied':True,'reason':str(e),'mode':mode,'torch_imported':'torch' in sys.modules,'REAL_directory':(B/'real_execution').exists(),'reservation':(B/'REAL_RESERVATION.json').exists()}))
else:raise RuntimeError('Unapproved REAL accepted')
'''
    def reject(mode,path):
        result=json.loads(subprocess.check_output([sys.executable,'-B','-c',child,str(B),mode,str(path)],cwd=ROOT,text=True,timeout=20))
        if not result['denied'] or result['torch_imported'] or result['REAL_directory'] or result['reservation']:raise RuntimeError('Admission isolation failure')
        records.append(result)
    for mode in ('worker','activate','launch'):reject(mode,B/'AUTHORIZATION_PENDING.json')
    bad={'approved':True,'kind':'USER_B_FULL_UPSTREAM_REPEAT_32_18_ZERO_UPDATE','human_message_reference':'CPU DENIAL FIXTURE NOT APPROVAL','scope_sha256':'wrong'}
    dump(fixture/'wrong_binding.json',bad);reject('worker',fixture/'wrong_binding.json')
    actual_scope=read(B/'PENDING_SCOPE.json');bad_kind={**bad,'kind':'USER_FOUR_TASK_NINE_CONFIG_COVERAGE','scope_sha256':digest(actual_scope)}
    dump(fixture/'other_experiment_approval.json',bad_kind);reject('worker',fixture/'other_experiment_approval.json')
    checked=json.loads(subprocess.check_output([sys.executable,'-B',str(B/'vjp_worker.py'),'--check'],cwd=ROOT,text=True,timeout=20))
    if checked['torch_imported'] or checked['model_started'] or (B/'real_execution').exists() or (B/'REAL_RESERVATION.json').exists():raise RuntimeError('Check started work')
    dump(B/'CPU_ADMISSION.json',{'status':'PASS_FRESH_PROCESS_ADMISSION','rejections':records,'check_mode':checked,'elapsed_seconds':time.monotonic()-START,
      'torch_imported':False,'Qwen_loads':0,'GPU_operations':0,'updates':0,'paid_API_calls':0})
    print({'status':'PASS_FRESH_PROCESS_ADMISSION','rejections':len(records),'no_REAL_work':True},flush=True)
if __name__=='__main__':main()
