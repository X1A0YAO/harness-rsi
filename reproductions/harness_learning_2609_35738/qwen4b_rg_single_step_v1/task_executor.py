"""Independent code subprocess and parent-side original grader/reward."""
import json,os,selectors,signal,subprocess,time
from pathlib import Path
from common import ENV,PY,UP,dump,digest
B=Path(__file__).resolve().parent

def sandbox_command(env):
    native_python=PY.resolve().parents[1]
    mounts=('/usr',str(native_python),str(ENV),str(UP/'harness_evolve'))
    cmd=['/usr/bin/bwrap','--unshare-all','--die-with-parent','--new-session','--clearenv',
         '--tmpfs','/tmp','--proc','/proc','--dev','/dev',
         '--symlink','usr/lib','/lib','--symlink','usr/lib64','/lib64','--chdir','/tmp']
    for mount in mounts:
        cmd.extend(('--ro-bind',mount,mount))
    python_alias=os.path.dirname(os.path.dirname(os.readlink(PY)))
    if python_alias!=str(native_python):
        cmd.extend(('--symlink',str(native_python),python_alias))
    cmd.extend(('--ro-bind',str(B/'harness_child.py'),'/task/harness_child.py'))
    for key,value in env.items():
        cmd.extend(('--setenv',key,value))
    return cmd+['--',str(PY),'/task/harness_child.py']

def execute(code,question,engine,seed,out,key,timeout=120):
    if hasattr(engine,'task'):engine.task(key)
    out.mkdir(parents=True,exist_ok=True)
    env=dict(PATH='/usr/bin',LANG='C.UTF-8',CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',
             OMP_NUM_THREADS='1',PYTHONHASHSEED='0',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
             PYTHONDONTWRITEBYTECODE='1')
    started=time.monotonic();events=[];sel=selectors.DefaultSelector()
    with (out/(key+'.stderr')).open('x') as err:
        p=subprocess.Popen(sandbox_command(env),stdin=subprocess.PIPE,stdout=subprocess.PIPE,
            stderr=err,text=True,bufsize=1,env=env,start_new_session=True)
        try:
            p.stdin.write(json.dumps({'code':code,'question':question,'timeout_s':timeout})+'\n');p.stdin.flush()
            sel.register(p.stdout,selectors.EVENT_READ)
            result=None
            while time.monotonic()-started<timeout+5:
                engine.guard()
                if not sel.select(min(1.,timeout+5-(time.monotonic()-started))):continue
                line=p.stdout.readline()
                if not line:break
                if not line.startswith('@RPC@'):raise RuntimeError('Malformed executor RPC')
                event=json.loads(line[5:]);events.append(event)
                if event['kind']=='solver':
                    text=engine.solver(event['messages'],event['kwargs'],seed+len(events)-1,key)
                    p.stdin.write(json.dumps({'content':text})+'\n');p.stdin.flush()
                    event['solver_response']=text
                elif event['kind']=='result':result=event;break
                else:raise RuntimeError('Unknown executor RPC kind')
            if result is None:result={'kind':'result','status':'runtime_err','error':'child timeout/EOF','calls':sum(x['kind']=='solver' for x in events)}
            if p.poll() is None:
                try:p.wait(timeout=2)
                except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGTERM);p.wait(timeout=2)
            result.update(elapsed_s=time.monotonic()-started,child_returncode=p.returncode)
            dump(out/(key+'.json'),{'public_input':{'code_sha256':digest(code),'question':question},'events':events,'verdict':result})
            if result.get('error')=='child timeout/EOF' or p.returncode!=0:
                raise RuntimeError(f'Executor infrastructure failure: {key}, {result}; '
                                   f'stderr={(out/(key+".stderr")).read_text()[-2000:]}')
            return result
        finally:
            sel.close()
            if p.poll() is None:
                os.killpg(p.pid,signal.SIGKILL);p.wait(timeout=2)

