"""Prepare one explicit correction; preserve every original artifact."""
import hashlib,json
from pathlib import Path
B=Path(__file__).resolve().parent;OLD=B.parent/'verifier_semantics_v1';ROOT=B.parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert not (B/'SETUP.json').exists() and not (B/'.venv').exists()
diagnostic=json.loads((B.parent/'bootstrap_readonly_v1/RESULTS.json').read_text())
assert diagnostic['status']=='COMPLETE_READONLY_DIAGNOSTIC'
physical=Path(diagnostic['resolved_physical_base']).resolve(strict=True)
assert physical==(ROOT/'.venv-round1/bin/python').resolve(strict=True)
assert diagnostic['probes'][1]['returncode']==1 and diagnostic['probes'][2]['returncode']==0
for p,h in diagnostic['anchors_unchanged_sha256'].items():assert sha(Path(p))==h
state=json.loads((B.parent/'STATE.json').read_text());assert state['effective_GPU_allowed'] is False
assert 2147483648-state['artifact_accounting']['conservative_reserved_bytes']>=256*1024**2
old=(OLD/'setup.py').read_text();needle="stage('01_venv',[str(ROOT/'.venv-round1/bin/python'),'-m','venv','--copies',str(B/'.venv')])"
assert old.count(needle)==1
new=old.replace(needle,"stage('01_venv',[str((ROOT/'.venv-round1/bin/python').resolve(strict=True)),'-m','venv','--copies',str(B/'.venv')])")
anchor="py=str(B/'.venv/bin/python');pip=[py,'-m','pip','--disable-pip-version-check']"
assert new.count(anchor)==1
check="import encodings,ssl,zlib,ensurepip,sys,json; from pathlib import Path; assert Path(sys.base_prefix).resolve()==Path("+repr(str(physical.parent.parent))+").resolve(); print(json.dumps({'base_prefix':sys.base_prefix,'prefix':sys.prefix,'pip_bundle':ensurepip.version()}))"
new=new.replace(anchor,anchor+"\n    stage('01b_stdlib_gate',[py,'-I','-B','-c',"+repr(check)+"])")
new=new.replace("records=[]\ndef stage", "def interrupted(s,f):raise InterruptedError('Owned setup interrupted')\nsignal.signal(signal.SIGTERM,interrupted)\nsignal.signal(signal.SIGINT,interrupted)\nrecords=[]\ndef stage")
assert new!=old
compile(new,str(B/'setup.py'),'exec')
with (B/'setup.py').open('x') as f:f.write(new)
for name in ('requirements.in','fixtures.json','run_cases.py'):
    with (B/name).open('xb') as f:f.write((OLD/name).read_bytes())
with (B/'setup.sh').open('x') as f:f.write((OLD/'setup.sh').read_text().replace('verifier_semantics_v1','verifier_repair_v2'))
manifest={'status':'PREPARED_CORRECTIVE_CPU_SCOPE_NOT_YET_EXECUTED','environment_attempt_number':2,
 'physical_creator':str(physical),'localization_sha256':sha(B.parent/'bootstrap_readonly_v1/RESULTS.json'),
 'original_failure_sha256':sha(OLD/'SETUP_FAILURE.json'),
 'original_sources':{n:sha(OLD/n) for n in ('setup.py','requirements.in','fixtures.json','run_cases.py')},
 'new_sources':{n:sha(B/n) for n in ('setup.py','requirements.in','fixtures.json','run_cases.py','setup.sh','PLAN.md')},
 'changes':['Physical creator path only for venv construction, same --copies','Extra pre-download stdlib-prefix gate','SIGTERM/SIGINT raise for owned-child cleanup','New output directory preserves old failure'],
 'model_calls':0,'GPU_calls':0,'training_updates':0}
with (B/'PREPARED.json').open('x') as f:json.dump(manifest,f,indent=2)
print('Prepared single corrective CPU scope, no environment creation yet')
