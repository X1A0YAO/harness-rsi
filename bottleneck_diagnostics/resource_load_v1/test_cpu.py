"""CPU-only process supervision integration checks, including abrupt parent death."""
import ctypes
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from controller import BASE, PLAN, check_plan, dump, digest, headroom_gib, supervise


def snapshot(headroom):
    return {'committed_bytes':int((64-headroom)*1024**3),'commit_limit_bytes':64*1024**3}


def main():
    started=time.monotonic()
    check_plan()
    out=BASE/'cpu_validation';out.mkdir(exist_ok=False)
    assert not (BASE/'execution').exists()
    cases=[]
    for invalid in ({},{'committed_bytes':float('nan'),'commit_limit_bytes':4},
                    {'committed_bytes':-1,'commit_limit_bytes':4},
                    {'committed_bytes':5,'commit_limit_bytes':4},
                    {'committed_bytes':True,'commit_limit_bytes':4}):
        try:
            headroom_gib(invalid)
        except (KeyError,ValueError):
            pass
        else:
            raise AssertionError('Invalid counter accepted')
    assert headroom_gib(snapshot(11.5))<12<=headroom_gib(snapshot(12))
    cases.append({'case':'invalid_and_boundary_admission','status':'PASS','invalid_inputs':5})
    config=[('success','import time;time.sleep(.04)',lambda _:snapshot(16),2,'WORKER_EXITED_OK'),
            ('failed_exit','raise SystemExit(7)',lambda _:snapshot(16),2,'STOP_WORKER_FAILURE'),
            ('low_headroom','import time;time.sleep(10)',lambda _:snapshot(1.5),2,'STOP_HOST_COMMIT_PRESSURE'),
            ('deadline','import time;time.sleep(10)',lambda _:snapshot(16),.15,'STOP_DEADLINE')]
    def missing(_):
        raise ValueError('simulated missing counters')
    config.append(('missing_counters','import time;time.sleep(10)',missing,2,'STOP_TELEMETRY_UNAVAILABLE'))
    for name,code,probe,limit,expected in config:
        folder=out/name;folder.mkdir()
        result=supervise([sys.executable,'-c',code],folder,probe,time.monotonic()+limit,interval=.02,grace=.1)
        assert result['status']==expected,result
        assert not result['cleanup']['owned_group_present_after_cleanup'],result
        cases.append({'case':name,'status':'PASS','observed':result})
    folder=out/'term_ignored';folder.mkdir()
    ready=folder/'ready'
    code='import signal,time;from pathlib import Path;signal.signal(signal.SIGTERM,signal.SIG_IGN);Path('+repr(str(ready))+').write_text("ready");time.sleep(10)'
    def pressure_when_ready(_):
        return snapshot(1 if ready.exists() else 16)
    result=supervise([sys.executable,'-c',code],folder,pressure_when_ready,time.monotonic()+2,interval=.02,grace=.1)
    assert result['status']=='STOP_HOST_COMMIT_PRESSURE' and result['cleanup']['signals']==['SIGTERM','SIGKILL'],result
    assert not result['cleanup']['owned_group_present_after_cleanup']
    cases.append({'case':'term_ignored_kill_escalation','status':'PASS','observed':result})
    # Test process alone becomes a subreaper so it can reap the orphaned fake worker.
    libc=ctypes.CDLL(None,use_errno=True)
    assert libc.prctl(36,1,0,0,0)==0
    code=('import os,subprocess,sys;sys.path.insert(0,'+repr(str(BASE))+');'
          'from controller import child_parent_death_guard;parent=os.getpid();'
          'p=subprocess.Popen([sys.executable,"-c","import time;time.sleep(10)"],'
          'start_new_session=True,preexec_fn=lambda:child_parent_death_guard(parent));'
          'print(p.pid,flush=True);os._exit(0)')
    parent=subprocess.Popen([sys.executable,'-c',code],stdout=subprocess.PIPE,text=True)
    child=int(parent.stdout.readline().strip());parent.stdout.close()
    assert parent.wait(timeout=3)==0
    deadline=time.monotonic()+3
    reaped=0
    while time.monotonic()<deadline:
        reaped,status=os.waitpid(child,os.WNOHANG)
        if reaped:
            break
        time.sleep(.01)
    if not reaped:
        os.kill(child,signal.SIGKILL);os.waitpid(child,0)
        raise AssertionError('Parent-death guard failed; fake worker was forcibly cleaned up')
    assert (os.WIFSIGNALED(status) and os.WTERMSIG(status)==signal.SIGKILL) or (os.WIFEXITED(status) and os.WEXITSTATUS(status)==125)
    assert libc.prctl(36,0,0,0,0)==0
    cases.append({'case':'abrupt_parent_death','status':'PASS','reaped_pid':child,'wait_status':status})
    # Direct worker entry without an admission receipt must stop before Torch imports.
    p=subprocess.run([sys.executable,str(BASE/'worker.py')],capture_output=True,text=True,timeout=5)
    assert p.returncode!=0 and 'admission.json' in p.stderr and 'FileNotFoundError' in p.stderr
    (out/'missing_receipt.log').write_text(p.stdout+p.stderr)
    assert not (BASE/'execution').exists()
    assert 'torch' not in sys.modules
    cases.append({'case':'worker_without_receipt','status':'PASS','returncode':p.returncode})
    result={'status':'PASS_CPU_SUPERVISION_ONLY','cases':cases,'elapsed_seconds':time.monotonic()-started,
            'gpu_calls':0,'model_loads':0,'training_updates':0,'plan_sha256':digest(PLAN),
            'limitation':'Fake Python workers only; no CUDA failure, model capacity or real-load performance validated.'}
    dump(BASE/'CPU_VALIDATION.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
