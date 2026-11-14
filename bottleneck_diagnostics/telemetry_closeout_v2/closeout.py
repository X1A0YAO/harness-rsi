"""Stdlib closeout: local size checks and bounded host telemetry are separate."""
import json,os,time
from pathlib import Path

HOST_QUERY_SECONDS=10.0
FINAL_RESERVE_SECONDS=15.0  # Inside the global deadline, never extra runtime.
SUMMARY_RESERVE_BYTES=4096

class StopCloseout(RuntimeError):pass

def dump(path,value):
    with Path(path).open('x',encoding='utf-8') as f:
        json.dump(value,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())

def artifact_bytes(directories):
    return sum(p.stat().st_size for d in directories if Path(d).exists()
      for p in Path(d).rglob('*') if p.is_file())

def local_artifact_check(directories,limit):
    size=artifact_bytes(directories)
    if size>limit-SUMMARY_RESERVE_BYTES:raise StopCloseout('ARTIFACT_CAP_OR_SUMMARY_RESERVE')
    return size

def finalize(*,supervisor,worker_path,expected_status,scope_sha256,mode,deadline,
             directories,artifact_limit,summary_path,snapshot_path,host_query,
             now=time.monotonic,persist=dump):
    """No worker launch, model import, retry, cached telemetry or deadline extension."""
    result={'status':'STOP_NO_RETRY','mode':mode,'scope_sha256':scope_sha256,
      'supervisor_status':supervisor.get('status'),'final_host_query_attempts':0,
      'query_timeout_seconds':None,'fresh_final_telemetry':False,'retries':0}
    phase='worker_validation'
    try:
        if supervisor.get('status')!='WORKER_EXITED_OK' or supervisor.get('cleanup',{}).get('confirmed_no_live_owned') is not True:
            raise StopCloseout('WORKER_OR_CLEANUP_NOT_COMPLETE')
        worker=json.loads(Path(worker_path).read_text())
        if worker.get('status')!=expected_status or worker.get('source_scope_sha256')!=scope_sha256:
            raise StopCloseout('WORKER_SUMMARY_IDENTITY')
        phase='local_artifact_check'
        result['artifact_bytes_before_closeout']=local_artifact_check(directories,artifact_limit)
        if mode=='REAL':
            phase='final_host_telemetry'
            remaining=deadline-now()
            # Do not squeeze a Windows process into an accidental 10ms remainder.
            if remaining<HOST_QUERY_SECONDS:raise StopCloseout('INSUFFICIENT_TIME_FOR_FINAL_QUERY')
            result['query_timeout_seconds']=HOST_QUERY_SECONDS
            result['final_host_query_attempts']=1
            snapshot=host_query(timeout=HOST_QUERY_SECONDS)
            if now()>=deadline:raise StopCloseout('DEADLINE_AFTER_FINAL_QUERY')
            from bottleneck_diagnostics.resource_load_v1.controller import headroom_gib
            available=headroom_gib(snapshot)
            result['final_headroom_gib']=available
            if available<2:raise StopCloseout('FINAL_HOST_PRESSURE')
            phase='snapshot_persistence'
            persist(snapshot_path,snapshot)
            result['fresh_final_telemetry']=True
        elif mode!='CPU_FIXTURE':raise StopCloseout('UNKNOWN_MODE')
        phase='final_local_artifact_check'
        result['artifact_bytes_before_summary']=local_artifact_check(directories,artifact_limit)
        if now()>=deadline:raise StopCloseout('DEADLINE_BEFORE_FINAL_SUMMARY')
        result['status']='COMPLETE';result['reason']='ALL_CONTROLLER_CHECKS_PASSED'
    except BaseException as exc:
        result.update(status='STOP_NO_RETRY',failure_phase=phase,error=repr(exc)[:2000])
    result['observed_monotonic']=now()
    # Persist a terminal failure even if the worker was successful. Never overwrite.
    try:
        if len(json.dumps(result,indent=2,allow_nan=False).encode())>SUMMARY_RESERVE_BYTES:
            raise StopCloseout('SUMMARY_RESERVE_TOO_SMALL')
        persist(summary_path,result)
    except BaseException as exc:
        result.update(status='STOP_NO_RETRY',terminal_summary_persisted=False,
          terminal_persistence_error=repr(exc)[:2000])
        print(json.dumps(result,allow_nan=False),flush=True)
    return result
