"""New explicit authorization: fresh preflight, then at most one frozen launcher."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

BASE=Path(__file__).resolve().parent
OUT=BASE/'attempt3'
EXPECTED_PLAN='64c49809266293e1d3160ffc6c4477308cef87a6457e2829eb8116dc83e12f80'
def dump(name,value):
    with (OUT/name).open('x',encoding='utf-8') as f:
        json.dump(value,f,indent=2,ensure_ascii=False)


def main():
    assert not (BASE/'execution').exists() and not (BASE/'launcher.log').exists()
    assert hashlib.sha256((BASE/'PLAN.json').read_bytes()).hexdigest()==EXPECTED_PLAN
    OUT.mkdir(exist_ok=False)
    dump('authorization.json',{'user_instruction':'现在重新检查内存准入，通过后按原方案做一次加载诊断，最多加载一次模型、做8个无梯度前向，不训练。失败就停止。',
        'recorded_unix':time.time(),'plan_sha256':EXPECTED_PLAN,
        'driver_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'new_attempt':3,'prior_attempt':'attempt2/preflight.stdout.json: denied before any load; user rebooted after approved pagefile change'})
    names={'worker.py','run_load_probe.py','harness_rsi_bottleneck_diagnostics.py','harness_rsi_4060_smoke.py'}
    matches=[]
    for p in Path('/proc').iterdir():
        if not p.name.isdigit() or int(p.name)==os.getpid():
            continue
        try:
            args=(p/'cmdline').read_bytes().decode(errors='replace').split('\0')
        except (FileNotFoundError,ProcessLookupError,PermissionError):
            continue
        scripts=[Path(a).name for a in args if Path(a).name in names]
        if scripts:
            matches.append({'pid':int(p.name),'scripts':scripts})
    dump('worker_check.json',{'matches':matches})
    assert not matches, 'An existing project worker must not be duplicated'
    pre=subprocess.run(['python3',str(BASE/'controller.py'),'--preflight'],capture_output=True,text=True,timeout=30)
    (OUT/'preflight.stdout.json').open('x').write(pre.stdout)
    (OUT/'preflight.stderr.log').open('x').write(pre.stderr)
    dump('preflight.exit.json',{'exit_code':pre.returncode})
    print(pre.stdout,flush=True)
    if pre.returncode!=0:
        dump('driver_summary.json',{'status':'STOP_FRESH_PREFLIGHT_NO_LOAD','model_loads':0,'forwards':0,'training_updates':0})
        return pre.returncode
    parsed=json.loads(pre.stdout)
    assert parsed['status']=='PREFLIGHT_PASS_ONLY' and parsed['snapshot']['headroom_gib']>=12
    dump('launcher_invocation.json',{'started_unix':time.time(),'command':['bash',str(BASE/'launch.sh')],
                                    'launch_max':1,'no_retry':True})
    print('Fresh preflight passed; invoking the unchanged bounded launcher exactly once.',flush=True)
    proc=subprocess.run(['bash',str(BASE/'launch.sh')])
    summary=json.loads((BASE/'execution/summary.json').read_text()) if (BASE/'execution/summary.json').exists() else None
    dump('driver_summary.json',{'status':'LAUNCHER_ENDED_NO_RETRY','launcher_exit_code':proc.returncode,'execution_summary':summary,'training_updates':0})
    print(json.dumps({'launcher_exit_code':proc.returncode,'summary':summary},indent=2),flush=True)
    return proc.returncode


if __name__=='__main__':
    raise SystemExit(main())
