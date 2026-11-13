"""Finite stdlib dummy only. Never imports model/frameworks or loads weights."""
import ctypes,json,os,signal,subprocess,sys,time
from pathlib import Path
mode=sys.argv[1];out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
def guard(parent):
    libc=ctypes.CDLL(None,use_errno=True)
    if libc.prctl(1,int(signal.SIGKILL),0,0,0)!=0 or os.getppid()!=parent:os._exit(125)
if mode=='sentinel':
    time.sleep(45);raise SystemExit(0)
if mode=='grandchild':
    signal.signal(signal.SIGTERM,signal.SIG_IGN);time.sleep(3);raise SystemExit(0)
if mode in ('stubborn_tree','orphan_child'):
    signal.signal(signal.SIGTERM,signal.SIG_IGN)
    parent=os.getpid()
    cmd=[sys.executable,str(Path(__file__).resolve()),'grandchild',str(out)]
    child=subprocess.Popen(cmd,preexec_fn=(lambda:guard(parent)) if mode=='stubborn_tree' else None)
    with (out/'dummy_child.json').open('x') as f:json.dump({'pid':child.pid,'kind':'CPU_DUMMY_NO_MODEL'},f)
    if mode=='orphan_child':time.sleep(.15);raise SystemExit(0)
    time.sleep(3);raise SystemExit(0)
time.sleep(.15)
raise SystemExit(5 if mode=='fail' else 0)
