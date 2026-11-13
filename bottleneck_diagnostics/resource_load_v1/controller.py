"""Resource-gated single load. Stdlib parent; CPU-only injectable supervisor tests."""
import argparse
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
PLAN = BASE / 'PLAN.json'


def dump(path, data):
    with Path(path).open('x', encoding='utf-8') as f:
        json.dump(data, f, indent=2, allow_nan=False)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4*1024**2), b''):
            h.update(block)
    return h.hexdigest()


def headroom_gib(snapshot):
    charge = snapshot['committed_bytes']
    limit = snapshot['commit_limit_bytes']
    if isinstance(charge, bool) or isinstance(limit, bool):
        raise ValueError('Boolean memory counter')
    if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in (charge, limit)):
        raise ValueError('Non-numeric memory counter')
    if limit <= 0 or charge < 0 or charge > limit:
        raise ValueError('Invalid commit range')
    return (limit-charge)/1024**3


def host_snapshot(timeout=10):
    script = 'D:\\Proj\\harness-rsi\\bottleneck_diagnostics\\resource_load_v1\\host_snapshot.ps1'
    p = subprocess.run(['powershell.exe','-NoProfile','-NonInteractive','-ExecutionPolicy',
                        'Bypass','-File',script], capture_output=True, timeout=timeout)
    if p.returncode:
        raise RuntimeError('Windows counter query failed: '+p.stderr.decode('utf-8', errors='replace')[:2000])
    result = json.loads(p.stdout.decode('utf-8-sig'))
    result['headroom_gib'] = headroom_gib(result)
    return result


def group_exists(pgid):
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False


def terminate_owned(proc, grace=5):
    # This function is only given a Popen created below with start_new_session=True.
    pgid = proc.pid
    actions = []
    if group_exists(pgid):
        os.killpg(pgid, signal.SIGTERM); actions.append('SIGTERM')
        try:
            proc.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            pass
        if group_exists(pgid):
            os.killpg(pgid, signal.SIGKILL); actions.append('SIGKILL')
    proc.wait(timeout=5)
    return {'signals': actions, 'returncode': proc.returncode,
            'owned_group_present_after_cleanup': group_exists(pgid)}


def child_parent_death_guard(expected_parent):
    # Linux PR_SET_PDEATHSIG, preserved by the ordinary Python exec below.
    libc=ctypes.CDLL(None,use_errno=True)
    if libc.prctl(1,int(signal.SIGKILL),0,0,0)!=0:
        os._exit(125)
    if os.getppid()!=expected_parent:
        os._exit(125)


def supervise(command, out, snapshot_fn, deadline, interval=5, stop_gib=2, grace=5):
    """No admission override on the CLI: injected snapshot_fn is CPU test seam only."""
    out = Path(out)
    proc = None
    outcome = {'status':'NOT_STARTED','worker_started':False}
    try:
        with (out/'worker.log').open('x') as log, (out/'host_telemetry.jsonl').open('x') as telemetry:
            parent_pid=os.getpid()
            proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=True,
                                    preexec_fn=lambda:child_parent_death_guard(parent_pid))
            outcome.update(worker_started=True, pid=proc.pid, pgid=proc.pid)
            dump(out/'owned_worker.json', {'pid':proc.pid, 'pgid':proc.pid,
                                         'command':command, 'started_unix':time.time()})
            while True:
                remaining = deadline-time.monotonic()
                if remaining <= 0:
                    outcome['status']='STOP_DEADLINE'; break
                code = proc.poll()
                if code is not None:
                    outcome.update(status='WORKER_EXITED_OK' if code==0 else 'STOP_WORKER_FAILURE',
                                   returncode=code)
                    break
                try:
                    snapshot = snapshot_fn(min(10, remaining))
                    available = headroom_gib(snapshot)
                    telemetry.write(json.dumps({'time':time.time(), 'snapshot':snapshot,
                                                'headroom_gib':available})+'\n'); telemetry.flush()
                except Exception as e:
                    outcome.update(status='STOP_TELEMETRY_UNAVAILABLE', error=repr(e)); break
                if available < stop_gib:
                    outcome['status']='STOP_HOST_COMMIT_PRESSURE'; break
                delay = min(interval, max(0, deadline-time.monotonic()))
                if delay:
                    try:
                        proc.wait(timeout=delay)
                    except subprocess.TimeoutExpired:
                        pass
    except BaseException as e:
        outcome.update(status='STOP_SUPERVISOR_EXCEPTION', error=repr(e))
    finally:
        if proc is not None:
            try:
                outcome['cleanup'] = terminate_owned(proc, grace)
            except Exception as e:
                outcome.update(status='STOP_CLEANUP_UNCONFIRMED', cleanup_error=repr(e))
        dump(out/'supervisor.json', outcome)
    return outcome


def check_plan():
    plan = json.loads(PLAN.read_text())
    assert plan['max_model_loads']==1 and plan['max_optimizer_updates']==0
    assert plan['max_model_forward_pairs']==8 and plan['timeout_seconds']==600
    assert plan['admission_headroom_gib']==12 and plan['stop_headroom_gib']==2
    assert all(digest(ROOT/p)==h for p,h in plan['sources'].items())
    return plan


def main():
    def interrupted(signum, frame):
        raise InterruptedError('Supervisor received signal '+str(signum))
    signal.signal(signal.SIGTERM,interrupted)
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preflight',action='store_true')
    mode.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    plan=check_plan()
    if args.preflight:
        snapshot=host_snapshot()
        result={'status':'PREFLIGHT_PASS_ONLY' if headroom_gib(snapshot)>=12 else 'STOP_ADMISSION',
                'snapshot':snapshot, 'model_loads':0, 'training_updates':0, 'plan_sha256':digest(PLAN)}
        print(json.dumps(result,indent=2))
        return 0 if result['status']=='PREFLIGHT_PASS_ONLY' else 2
    started=time.monotonic()
    out=BASE/'execution'; out.mkdir(exist_ok=False)
    try:
        snapshot=host_snapshot()
        if headroom_gib(snapshot)<12:
            dump(out/'summary.json',{'status':'STOP_ADMISSION','snapshot':snapshot,'worker_started':False,
                                    'model_loads':0,'training_updates':0})
            return 2
    except Exception as e:
        dump(out/'summary.json',{'status':'STOP_ADMISSION_UNKNOWN','error':repr(e),'worker_started':False,
                                'model_loads':0,'training_updates':0})
        return 2
    dump(out/'admission.json',{'snapshot':snapshot,'plan_sha256':digest(PLAN),
                              'authorization':plan['authorization'],'started_unix':time.time()})
    command=[str(ROOT/'.venv-round1/bin/python'),str(BASE/'worker.py')]
    result=supervise(command,out,host_snapshot,started+600)
    success=(result['status']=='WORKER_EXITED_OK' and (out/'gpu_native.json').exists()
             and not result.get('cleanup',{}).get('owned_group_present_after_cleanup', True))
    if success:
        observed=json.loads((out/'gpu_native.json').read_text())
        success=(observed['status']=='PASS_LOAD_AND_INITIAL_POLICY_ONLY'
                 and observed['model_loads']==1 and observed['forward_pairs']==8
                 and observed['optimizer_updates']==0)
    dump(out/'summary.json',{'status':'PASS_RESOURCE_GATED_LOAD_ONLY' if success else 'STOP_NO_RETRY',
        'supervisor':result,'training_updates':0,'elapsed_seconds':time.monotonic()-started,
        'model_load_count_note':'started marker precedes imports; inspect worker artifacts to distinguish attempts from completed loads'})
    return 0 if success else 1


if __name__=='__main__':
    raise SystemExit(main())
