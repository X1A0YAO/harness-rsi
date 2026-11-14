"""Preserved-v1 controller replacement; old REAL attempt remains consumed.

This version is CPU-checked only. No new diagnostic worker/scope is authorised.
Default execution still consults v1's false approval and refuses before imports.
"""
import argparse,json,signal,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
OLD=ROOT/'overnight_exploration_20261113/frozen_pilot_ready_v1'
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(OLD))
from common import B,CAPS,check,digest,dump
from closeout import FINAL_RESERVE_SECONDS,HOST_QUERY_SECONDS,finalize,local_artifact_check

def run(scope_path,auth_path,mode):
    started=time.monotonic();scope,auth=check(scope_path,auth_path,mode)
    attempts=B/'attempts';attempts.mkdir(exist_ok=True)
    marker=attempts/(scope['run_id']+'.json')
    try:dump(marker,{'scope_sha256':digest(scope),'attempt_consumed':True,'mode':mode,'pid':__import__('os').getpid()})
    except FileExistsError:raise PermissionError('Run attempt already consumed; no retry')
    seconds=CAPS['wall_seconds'] if mode=='REAL' else scope['cpu_test_wall_seconds']
    deadline=started+seconds
    worker_deadline=deadline-FINAL_RESERVE_SECONDS if mode=='REAL' else deadline
    out=Path(scope['out']);superout=Path(scope['supervision_out'])
    if out.exists() or superout.exists():raise RuntimeError('Existing outputs: do not overwrite')
    sys.path.insert(0,str(OLD.parent/'pilot_supervision_cpu_v1'))
    from supervision import supervise,host_snapshot
    def interrupted(sig,frame):raise RuntimeError('External deadline/interrupt')
    signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
    cap=CAPS['artifact_bytes'] if mode=='REAL' else 32*1024**2
    def telemetry(timeout):
        local_artifact_check((out,superout),cap)
        if mode=='REAL':return host_snapshot(timeout=timeout)
        return {'committed_bytes':0,'commit_limit_bytes':32*1024**3,'available_physical_mib':32768,
          'kind':'SYNTHETIC_CPU_TELEMETRY_NOT_HOST_ADMISSION'}
    command=[str(ROOT/'.venv-round1/bin/python'),'-u',str(OLD/'worker.py'),'--mode',mode,
      '--scope',str(Path(scope_path).resolve()),'--authorization',str(Path(auth_path).resolve()),'--deadline',str(worker_deadline)]
    if mode=='REAL':command=['/usr/bin/env','CUDA_VISIBLE_DEVICES=0']+command
    status=supervise(command,superout,telemetry,timeout_seconds=max(.001,worker_deadline-time.monotonic()),
      interval=.2 if mode=='CPU_FIXTURE' else 5,cleanup_cap=10)
    expected='COMPLETE_CPU_FIXTURE_NOT_CAPABILITY_DATA' if mode=='CPU_FIXTURE' else 'COMPLETE_FROZEN_CAPABILITY_AND_NUMERIC_DIAGNOSTIC_NOT_RL'
    result=finalize(supervisor=status,worker_path=out/'worker_summary.json',expected_status=expected,
      scope_sha256=digest(scope),mode=mode,deadline=deadline,directories=(out,superout),artifact_limit=cap,
      summary_path=superout/'controller_summary.json',snapshot_path=superout/'final_memory.json',host_query=host_snapshot)
    return 0 if result['status']=='COMPLETE' else 1

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=('REAL','CPU_FIXTURE'),default='REAL')
    p.add_argument('--scope');p.add_argument('--authorization');a=p.parse_args()
    scope=a.scope or str(OLD/('REAL_SCOPE.json' if a.mode=='REAL' else 'CPU_SCOPE.json'))
    auth=a.authorization or str(OLD/('AUTHORIZATION_PENDING.json' if a.mode=='REAL' else 'CPU_AUTH.json'))
    try:return run(scope,auth,a.mode)
    except PermissionError as exc:
        print(json.dumps({'status':'DENIED_BEFORE_HEAVY_IMPORT','reason':str(exc),
          'torch_imported':'torch' in sys.modules,'transformers_imported':'transformers' in sys.modules}),flush=True);return 3
    except BaseException as exc:
        print(json.dumps({'status':'STOP_NO_RETRY','error':repr(exc)}),flush=True);return 1
if __name__=='__main__':raise SystemExit(main())
