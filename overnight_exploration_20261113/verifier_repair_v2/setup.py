"""Bounded, single-attempt dependency setup in an owned CPU environment."""
import hashlib,json,os,signal,subprocess,time,traceback
from pathlib import Path
B=Path(__file__).resolve().parent;ROOT=B.parents[1];START=time.monotonic();DEADLINE=START+600
assert not (B/'SETUP.json').exists() and not (B/'SETUP_FAILURE.json').exists()
def dump(name,data):
    with (B/name).open('x',encoding='utf-8') as f:json.dump(data,f,indent=2)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def size():return sum(p.stat().st_size for p in B.rglob('*') if p.is_file())
env=os.environ.copy();env.update(PYTHONNOUSERSITE='1',CUDA_VISIBLE_DEVICES='',PIP_CONFIG_FILE=os.devnull,
 PIP_DISABLE_PIP_VERSION_CHECK='1',PIP_CACHE_DIR=str(B/'cache'),TMPDIR=str(B/'tmp'),
 PIP_RETRIES='0',PIP_DEFAULT_TIMEOUT='30')
for d in ('wheelhouse','tmp','cache'):(B/d).mkdir(exist_ok=False)
def interrupted(s,f):raise InterruptedError('Owned setup interrupted')
signal.signal(signal.SIGTERM,interrupted)
signal.signal(signal.SIGINT,interrupted)
records=[]
def stage(name,args):
    assert time.monotonic()<DEADLINE and size()<256*1024**2
    with (B/(name+'.log')).open('x') as log:
        p=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
        row={'stage':name,'command':args,'pid':p.pid,'started_unix':time.time()}
        with (B/'setup_events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        try:
            while p.poll() is None:
                if time.monotonic()>=DEADLINE or size()>256*1024**2:raise RuntimeError('Setup time/artifact cap')
                time.sleep(.5)
            row['exit_code']=p.returncode;records.append(row)
            assert p.returncode==0,name+' failed'
        finally:
            try:os.killpg(p.pid,0)
            except ProcessLookupError:pass
            else:
                os.killpg(p.pid,signal.SIGTERM)
                try:p.wait(timeout=5)
                except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait(timeout=5)
    with (B/'setup_events.jsonl').open('a') as f:f.write(json.dumps({'completed_stage':row})+'\n')
try:
    stage('01_venv',[str((ROOT/'.venv-round1/bin/python').resolve(strict=True)),'-m','venv','--copies',str(B/'.venv')])
    py=str(B/'.venv/bin/python');pip=[py,'-m','pip','--disable-pip-version-check']
    stage('01b_stdlib_gate',[py,'-I','-B','-c',"import encodings,ssl,zlib,ensurepip,sys,json; from pathlib import Path; assert Path(sys.base_prefix).resolve()==Path('/home/lxy/.local/share/uv/python/cpython-3.10.22-linux-x86_64-gnu').resolve(); print(json.dumps({'base_prefix':sys.base_prefix,'prefix':sys.prefix,'pip_bundle':ensurepip.version()}))"])
    common=['--retries','0','--timeout','30']
    stage('02_build_download',pip+['download',*common,'--index-url','https://pypi.org/simple','--dest',str(B/'wheelhouse'),'setuptools==80.9.0'])
    stage('03_build_install',pip+['install','--no-index','--find-links',str(B/'wheelhouse'),'setuptools==80.9.0'])
    stage('04_runtime_download',pip+['download',*common,'--index-url','https://pypi.org/simple','--no-build-isolation','--dest',str(B/'wheelhouse'),'-r',str(B/'requirements.in')])
    files=list((B/'wheelhouse').iterdir());assert len(files)<=24 and sum(p.stat().st_size for p in files)<=128*1024**2
    stage('05_runtime_install',pip+['install','--no-index','--find-links',str(B/'wheelhouse'),'--no-build-isolation','--report',str(B/'install_report.json'),'-r',str(B/'requirements.in')])
    stage('06_pip_check',pip+['check']);stage('07_freeze',pip+['freeze','--all'])
    src=B.parent/'ifeval_metadata_v1';m=json.loads((src/'SOURCE_MANIFEST.json').read_text())
    assert m['revision']=='f8d6d14a1fc6eaef606d7d1e1fa4e96ee09afb81'
    out=B/'vendor/instruction_following_eval';out.mkdir(parents=True,exist_ok=False)
    for name in ('instructions.py','instructions_registry.py','instructions_util.py','evaluation_lib.py'):
        rel='instruction_following_eval/'+name;p=src/'sources'/rel
        assert sha(p)==next(x['sha256'] for x in m['files'] if x['upstream_path']==rel)
        with (out/name).open('xb') as f:f.write(p.read_bytes())
    with (out/'__init__.py').open('x') as f:f.write('# Local package marker; upstream modules unchanged.\n')
    with (B/'vendor/LICENSE').open('xb') as f:f.write((src/'sources/LICENSE').read_bytes())
    assert size()<256*1024**2
    dump('SETUP.json',{'status':'PASS_ISOLATED_CPU_SETUP','stages':records,'elapsed_seconds':time.monotonic()-START,
       'folder_bytes':size(),'wheelhouse':[{'file':p.name,'bytes':p.stat().st_size,'sha256':sha(p)} for p in files],
       'upstream_revision':m['revision'],'source_manifest_sha256':sha(src/'SOURCE_MANIFEST.json'),
       'source_sha256':sha(Path(__file__)),'plan_sha256':sha(B/'PLAN.md'),
       'model_operations':0,'training_environment_modified':False,'NLTK_resources_downloaded':False,
       'limitations':'Source-distribution build is recorded, not claimed hermetic. Exact runtime packages in07_freeze.log; no verifier calls yet.'})
    print('PASS_ISOLATED_CPU_SETUP',flush=True)
except BaseException:
    dump('SETUP_FAILURE.json',{'status':'STOP_NO_RETRY','stages':records,'traceback':traceback.format_exc(),'model_operations':0})
    raise
