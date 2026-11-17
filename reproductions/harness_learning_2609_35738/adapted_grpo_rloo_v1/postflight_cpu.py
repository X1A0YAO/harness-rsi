import json,os,pathlib,subprocess
from common import B,ROOT,UP,read,dump,sha

seal=read(B/'IMPLEMENTATION_v2.json')
changed=[p for p,h in seal['source_sha256'].items() if sha(B/p)!=h]
changed += [p for p,h in seal['external_source_sha256'].items() if sha(ROOT/p)!=h]
live=[]
targets=('run_worker.py','harness_child.py','supervise.py')
for p in pathlib.Path('/proc').iterdir():
    if not p.name.isdigit():continue
    try:
        args=(p/'cmdline').read_bytes().split(b'\0')
        if any(a.decode(errors='replace').endswith('/'+name) for a in args for name in targets):live.append({'pid':int(p.name),'args':[a.decode(errors='replace') for a in args if a]})
    except (FileNotFoundError,PermissionError,ProcessLookupError):pass
state=subprocess.run(['git','-C',str(UP),'status','--porcelain'],text=True,capture_output=True,timeout=10)
snapshot={'status':'PASS' if not changed and not live and state.returncode==0 and not state.stdout.strip() else 'FAIL',
          'changed_frozen_files':changed,'live_owned_worker_paths':live,'upstream_git_dirty':state.stdout,
          'supervision':read(B/'SUPERVISION_RESULT.json'),'additional_model_loads':0,'additional_training_updates':0}
dump(B/'POSTFLIGHT.json',snapshot)
if snapshot['status']!='PASS':raise RuntimeError('Postflight inconsistency')
print('Frozen source hashes preserved; owned model and task worker processes exited; upstream unchanged.')
