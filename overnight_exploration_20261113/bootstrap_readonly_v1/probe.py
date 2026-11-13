"""Four predeclared read-only children. Never creates/repairs a Python environment."""
import hashlib,json,os,subprocess,time
from pathlib import Path
B=Path(__file__).resolve().parent;ROOT=B.parents[1];START=time.monotonic()
old=ROOT/'.venv-round1/bin/python';failed=B.parent/'verifier_semantics_v1'
bad=failed/'.venv/bin/python';base=old.resolve(strict=True)
assert not (B/'RESULTS.json').exists()
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):h.update(b)
    return h.hexdigest()
anchors=[old,bad,base,ROOT/'.venv-round1/pyvenv.cfg',failed/'.venv/pyvenv.cfg',
         failed/'SETUP_FAILURE.json',failed/'setup.py',failed/'fixtures.json']
before={str(p):sha(p) for p in anchors}
guard=r'''
import json,sys,os
def readonly(event,args):
    if event in ('socket.connect','socket.getaddrinfo','subprocess.Popen','os.system'):
        raise RuntimeError('Forbidden diagnostic side effect: '+event)
    if event=='open':
        mode=args[1];flags=args[2]
        if (isinstance(mode,str) and any(x in mode for x in 'wax+')) or (isinstance(flags,int) and flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)):
            raise RuntimeError('Diagnostic write denied')
sys.addaudithook(readonly)
'''
common=r'''
import importlib,importlib.util
out={'executable':sys.executable,'base_executable':getattr(sys,'_base_executable',None),
     'prefix':sys.prefix,'base_prefix':sys.base_prefix,'path':sys.path,'imports':{}}
for name in ('encodings','ssl','zlib','ensurepip'):
    try:
        m=importlib.import_module(name);v={'ok':True,'file':getattr(m,'__file__',None)}
        if name=='ensurepip':v['bundled_pip_version']=m.version()
        out['imports'][name]=v
    except BaseException as e:out['imports'][name]={'ok':False,'error':repr(e)}
out['torch_imported']='torch' in sys.modules
print(json.dumps(out))
'''
wheel=r'''
import ensurepip,hashlib,zipfile
from pathlib import Path
folder=Path(ensurepip.__file__).parent/'_bundled';wheels=sorted(folder.glob('*.whl'))
out={'bundles':[{'name':p.name,'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in wheels]}
for p in wheels:
    with zipfile.ZipFile(p) as z:assert z.testzip() is None
pip_wheel=next(p for p in wheels if p.name.startswith('pip-'));sys.path.insert(0,str(pip_wheel))
import pip
out.update(pip_imported=True,pip_version=pip.__version__,pip_origin=pip.__file__,torch_imported='torch' in sys.modules)
print(json.dumps(out))
'''
env=os.environ.copy();env.update(PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',CUDA_VISIBLE_DEVICES='')
rows=[]
for label,executable,code in [('original_venv',old,common),('failed_copied_venv',bad,common),('physical_base',base,common),('bundled_pip_readonly_import',old,wheel)]:
    assert time.monotonic()-START<65
    start=time.monotonic()
    try:
        r=subprocess.run([str(executable),'-I','-B','-c',guard+code],capture_output=True,text=True,timeout=15,env=env,start_new_session=True)
        row={'probe':label,'executable':str(executable),'returncode':r.returncode,'stdout':r.stdout,'stderr':r.stderr}
    except subprocess.TimeoutExpired as e:
        row={'probe':label,'timeout':True,'stdout':str(e.stdout),'stderr':str(e.stderr)}
        rows.append(row)
        with (B/(label+'.json')).open('x') as f:json.dump(row,f,indent=2)
        raise
    row['elapsed_seconds']=time.monotonic()-start;rows.append(row)
    assert len(row['stdout'].encode())+len(row['stderr'].encode())<=256*1024
    with (B/(label+'.json')).open('x') as f:json.dump(row,f,indent=2)
    print(json.dumps(row),flush=True)
assert {str(p):sha(p) for p in anchors}==before
result={'status':'COMPLETE_READONLY_DIAGNOSTIC','probes':rows,'anchors_unchanged_sha256':before,
 'resolved_physical_base':str(base),'source_sha256':sha(Path(__file__)),'plan_sha256':sha(B/'PLAN.md'),
 'elapsed_seconds':time.monotonic()-START,'counts':{'CPU_children':4,'environment_creations':0,'ensurepip_bootstrap_calls':0,
 'pip_commands':0,'package_installs':0,'verifier_calls':0,'model_calls':0,'GPU_calls':0,'training_updates':0,'paid_API_calls':0}}
with (B/'RESULTS.json').open('x') as f:json.dump(result,f,indent=2)
