"""Single supervised REAL attempt; original 900s includes every admission/check."""
import json,os,signal,subprocess,sys,time,traceback
from pathlib import Path
from probe_common import B,ROOT,STATUS,authority,digest,dump,read,setup_paths

def run():
    scope,design=authority(B/'EXECUTION_SCOPE.json',B/'REAL_AUTHORIZATION.json')
    dump(B/'REAL_ATTEMPT.json',{'scope_sha256':digest(scope),'attempt_consumed':True,'pid':os.getpid()})
    start=read(B/'RUN_START.json')['started_unix'];remaining=start+900-time.time()
    if start>time.time()+1 or remaining<=15:raise RuntimeError('Expired/invalid start')
    deadline=time.monotonic()+remaining;worker_deadline=deadline-15
    out=Path(scope['out']);sup=Path(scope['supervision_out'])
    if out.exists() or sup.exists():raise RuntimeError('Existing output; no overwrite')
    setup_paths()
    from supervision import supervise,host_snapshot
    from closeout import local_artifact_check,finalize
    def interrupted(sig,frame):raise RuntimeError('External total deadline/interrupt')
    signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
    def telemetry(timeout):
        local_artifact_check((out,sup),67108864)
        return host_snapshot(timeout=timeout)
    command=['/usr/bin/env','CUDA_VISIBLE_DEVICES=0',str(ROOT/'.venv-round1/bin/python'),'-B','-u',str(B/'probe_worker.py'),
      '--scope',str(B/'EXECUTION_SCOPE.json'),'--authorization',str(B/'REAL_AUTHORIZATION.json'),'--deadline',str(worker_deadline)]
    status=supervise(command,sup,telemetry,timeout_seconds=max(.001,worker_deadline-time.monotonic()),interval=5,cleanup_cap=10)
    final=finalize(supervisor=status,worker_path=out/'worker_summary.json',expected_status=STATUS,scope_sha256=digest(scope),
      mode='REAL',deadline=deadline,directories=(out,sup),artifact_limit=67108864,summary_path=sup/'controller_summary.json',
      snapshot_path=sup/'final_memory.json',host_query=host_snapshot)
    dump(B/'REAL_EXIT.json',{'status':final['status'],'returncode':0 if final['status']=='COMPLETE' else 1,
      'global_elapsed_seconds':time.time()-start,'completed_unix':time.time(),'retries':0})
    return 0 if final['status']=='COMPLETE' else 1

if __name__=='__main__':
    try:raise SystemExit(run())
    except BaseException as exc:
        if isinstance(exc,SystemExit):raise
        try:dump(B/'LAUNCH_FAILURE.json',{'status':'STOP_NO_RETRY','error':repr(exc),'traceback':traceback.format_exc()})
        except FileExistsError:pass
        traceback.print_exc();raise SystemExit(1)
