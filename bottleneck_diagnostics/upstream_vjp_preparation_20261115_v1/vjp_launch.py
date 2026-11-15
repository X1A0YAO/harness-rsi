"""Existing ownership/telemetry supervisor, one600s run after explicit approval."""
import argparse,os,signal,time,traceback
from pathlib import Path
from vjp_common import B,ROOT,CAPS,STATUS,authority,read,sha,digest,dump,setup
def run(approval):
    scope=authority(B/'PENDING_SCOPE.json',approval);reservation=read(B/'REAL_RESERVATION.json')
    if reservation['scope_sha256']!=digest(scope) or reservation['approval_sha256']!=sha(approval):raise PermissionError('Reservation/approval binding')
    dump(B/'REAL_ATTEMPT.json',{'attempt':1,'scope_sha256':digest(scope),'pid':os.getpid()})
    start=reservation['started_unix'];remaining=start+600-time.time()
    if remaining<=15 or start>time.time()+1:raise RuntimeError('Admission deadline invalid')
    deadline=time.monotonic()+remaining;worker_deadline=deadline-15;out=Path(scope['out']);sup=Path(scope['supervision_out'])
    if out.exists() or sup.exists():raise RuntimeError('Outputs exist; no restart')
    setup()
    from supervision import supervise,host_snapshot
    from closeout import local_artifact_check,finalize
    def interrupt(sig,frame):raise RuntimeError('External deadline/interrupt')
    signal.signal(signal.SIGTERM,interrupt);signal.signal(signal.SIGINT,interrupt)
    def memory(timeout):local_artifact_check((out,sup),CAPS['artifact_bytes']);return host_snapshot(timeout=timeout)
    command=['/usr/bin/env','CUDA_VISIBLE_DEVICES=0',str(ROOT/'.venv-round1/bin/python'),'-B','-u',str(B/'vjp_worker.py'),
      '--scope',str(B/'PENDING_SCOPE.json'),'--approval',str(Path(approval).resolve()),'--deadline',str(worker_deadline)]
    s=supervise(command,sup,memory,timeout_seconds=max(.001,worker_deadline-time.monotonic()),interval=5,cleanup_cap=10)
    result=finalize(supervisor=s,worker_path=out/'worker_summary.json',expected_status=STATUS,scope_sha256=digest(scope),mode='REAL',deadline=deadline,
      directories=(out,sup),artifact_limit=CAPS['artifact_bytes'],summary_path=sup/'controller_summary.json',snapshot_path=sup/'final_memory.json',host_query=host_snapshot)
    dump(B/'REAL_EXIT.json',{'status':result['status'],'global_elapsed_seconds':time.time()-start,'completed_unix':time.time(),'retries':0})
    return 0 if result['status']=='COMPLETE' else 1
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--approval',default=str(B/'AUTHORIZATION_PENDING.json'));a=p.parse_args()
    try:raise SystemExit(run(a.approval))
    except PermissionError as exc:
        print(__import__('json').dumps({'status':'DENIED_BEFORE_MODEL_IMPORT','error':str(exc),'torch_imported':'torch' in __import__('sys').modules}),flush=True);raise SystemExit(3)
    except BaseException as exc:
        if isinstance(exc,SystemExit):raise
        try:dump(B/'LAUNCH_FAILURE.json',{'status':'STOP_NO_RETRY','error':repr(exc),'traceback':traceback.format_exc()})
        except FileExistsError:pass
        raise
