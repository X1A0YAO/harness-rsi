"""One 90-minute attempt including fresh admission and closeout; no retries."""
import os,time,signal,traceback
from pathlib import Path
from utility_common import B,ROOT,STATUS,CAPS,authority,setup,read,digest,dump
def run():
    scope,_=authority(B/'EXECUTION_SCOPE.json',B/'REAL_AUTHORIZATION.json');start=scope['started_unix'];remaining=start+5400-time.time()
    dump(B/'REAL_ATTEMPT.json',{'attempt':1,'scope_sha256':digest(scope),'pid':os.getpid()})
    if remaining<=15 or start>time.time()+1:raise RuntimeError('Expired/invalid admission clock')
    deadline=time.monotonic()+remaining;worker_deadline=deadline-15;out=Path(scope['out']);sup=Path(scope['supervision_out'])
    if out.exists() or sup.exists():raise RuntimeError('Existing output; no retry')
    setup()
    from supervision import supervise,host_snapshot
    from closeout import local_artifact_check,finalize
    def interrupted(sig,frame):raise RuntimeError('External deadline/interrupt')
    signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
    def telemetry(timeout):local_artifact_check((out,sup),CAPS['artifact_bytes']);return host_snapshot(timeout=timeout)
    command=['/usr/bin/env','CUDA_VISIBLE_DEVICES=0',str(ROOT/'.venv-round1/bin/python'),'-B','-u',str(B/'utility_worker.py'),
      '--scope',str(B/'EXECUTION_SCOPE.json'),'--authorization',str(B/'REAL_AUTHORIZATION.json'),'--deadline',str(worker_deadline)]
    status=supervise(command,sup,telemetry,timeout_seconds=max(.001,worker_deadline-time.monotonic()),interval=5,cleanup_cap=10)
    final=finalize(supervisor=status,worker_path=out/'worker_summary.json',expected_status=STATUS,scope_sha256=digest(scope),mode='REAL',
      deadline=deadline,directories=(out,sup),artifact_limit=CAPS['artifact_bytes'],summary_path=sup/'controller_summary.json',snapshot_path=sup/'final_memory.json',host_query=host_snapshot)
    dump(B/'REAL_EXIT.json',{'status':final['status'],'returncode':0 if final['status']=='COMPLETE' else 1,'global_elapsed_seconds':time.time()-start,'completed_unix':time.time(),'retries':0})
    return 0 if final['status']=='COMPLETE' else 1
if __name__=='__main__':
    try:raise SystemExit(run())
    except BaseException as exc:
        if isinstance(exc,SystemExit):raise
        try:dump(B/'LAUNCH_FAILURE.json',{'status':'STOP_NO_RETRY','error':repr(exc),'traceback':traceback.format_exc()})
        except FileExistsError:pass
        traceback.print_exc();raise SystemExit(1)
