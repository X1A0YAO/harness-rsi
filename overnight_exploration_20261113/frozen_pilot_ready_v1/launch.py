"""One attempt per frozen run ID. REAL is denied until separately approved."""
import argparse,json,os,signal,sys,time
from pathlib import Path
from common import B,ROOT,CAPS,check,digest,dump

def run(scope_path,auth_path,mode):
    started=time.monotonic();scope,auth=check(scope_path,auth_path,mode)
    attempts=B/'attempts';attempts.mkdir(exist_ok=True)
    marker=attempts/(scope['run_id']+'.json')
    try:dump(marker,{'scope_sha256':digest(scope),'attempt_consumed':True,'mode':mode,'pid':os.getpid()})
    except FileExistsError:raise PermissionError('Run attempt already consumed; no retry')
    seconds=CAPS['wall_seconds'] if mode=='REAL' else scope['cpu_test_wall_seconds']
    deadline=started+seconds;out=Path(scope['out']);superout=Path(scope['supervision_out'])
    if out.exists() or superout.exists():raise RuntimeError('Existing outputs: do not overwrite')
    sys.path.insert(0,str(B.parent/'pilot_supervision_cpu_v1'))
    from supervision import supervise,host_snapshot
    def interrupted(sig,frame):raise RuntimeError('External deadline/interrupt')
    signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
    def telemetry(timeout):
        total=sum(p.stat().st_size for directory in (out,superout) if directory.exists() for p in directory.rglob('*') if p.is_file())
        if total>(32*1024**2 if mode=='CPU_FIXTURE' else CAPS['artifact_bytes']):raise RuntimeError('Artifact cap')
        if mode=='REAL':return host_snapshot(timeout=timeout)
        return {'committed_bytes':0,'commit_limit_bytes':32*1024**3,'available_physical_mib':32768,
          'kind':'SYNTHETIC_CPU_TELEMETRY_NOT_HOST_ADMISSION'}
    command=[str(ROOT/'.venv-round1/bin/python'),'-u',str(B/'worker.py'),'--mode',mode,
      '--scope',str(Path(scope_path).resolve()),'--authorization',str(Path(auth_path).resolve()),'--deadline',str(deadline)]
    # The reused supervisor hides GPUs. Only a newly approved REAL scope may
    # explicitly restore device0 in its same-PID exec; CPU never receives it.
    if mode=='REAL':command=['/usr/bin/env','CUDA_VISIBLE_DEVICES=0']+command
    status=supervise(command,superout,telemetry,timeout_seconds=max(.001,deadline-time.monotonic()),
      interval=.2 if mode=='CPU_FIXTURE' else 5,cleanup_cap=10)
    success=status['status']=='WORKER_EXITED_OK' and status.get('cleanup',{}).get('confirmed_no_live_owned') is True
    if success:
        worker=json.loads((out/'worker_summary.json').read_text())
        expected='COMPLETE_CPU_FIXTURE_NOT_CAPABILITY_DATA' if mode=='CPU_FIXTURE' else 'COMPLETE_FROZEN_CAPABILITY_AND_NUMERIC_DIAGNOSTIC_NOT_RL'
        success=worker['status']==expected and worker['source_scope_sha256']==digest(scope)
        telemetry(.01)  # Final artifact cap; CPU does not query the host.
    dump(superout/'controller_summary.json',{'status':'COMPLETE' if success else 'STOP_NO_RETRY',
      'mode':mode,'elapsed_seconds':time.monotonic()-started,'scope_sha256':digest(scope),'supervisor_status':status['status']})
    return 0 if success else 1

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=('REAL','CPU_FIXTURE'),default='REAL')
    p.add_argument('--scope');p.add_argument('--authorization');a=p.parse_args()
    scope=a.scope or str(B/('REAL_SCOPE.json' if a.mode=='REAL' else 'CPU_SCOPE.json'))
    auth=a.authorization or str(B/('AUTHORIZATION_PENDING.json' if a.mode=='REAL' else 'CPU_AUTH.json'))
    try:return run(scope,auth,a.mode)
    except PermissionError as exc:
        print(json.dumps({'status':'DENIED_BEFORE_HEAVY_IMPORT','reason':str(exc),
          'torch_imported':'torch' in sys.modules,'transformers_imported':'transformers' in sys.modules}),flush=True);return 3
    except BaseException as exc:
        print(json.dumps({'status':'STOP_NO_RETRY','error':repr(exc)}),flush=True);return 1
if __name__=='__main__':raise SystemExit(main())
