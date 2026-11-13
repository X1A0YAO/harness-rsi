"""Short dummy processes and one read-only host observation. No model packages."""
import datetime,hashlib,json,os,signal,subprocess,sys,time
from pathlib import Path
B=Path(__file__).resolve().parent;ROOT=B.parent.parent;START=time.monotonic()
assert not (B/'RESULTS.json').exists()
assert datetime.datetime.now(datetime.timezone.utc)<datetime.datetime(2026,11,14,tzinfo=datetime.timezone.utc)
assert hasattr(os,'pidfd_open') and hasattr(signal,'pidfd_send_signal')
def interrupted(signum,frame):raise InterruptedError('Verification received signal '+str(signum))
signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
from supervision import supervise,proc_identity,nonce_hash,owned_members,signal_verified,cleanup,load_once,headroom_gib,host_snapshot,child_parent_death_guard,OWNER_ENV,dump
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
anchors=json.loads((B/'OLD_SOURCE_ANCHORS.json').read_text())
assert all(sha(ROOT/path)==value for path,value in anchors.items())
controls=[];cases=[]
def check(name,value):
    assert value,name
    controls.append(name)
def reject(exc,fn,label):
    try:fn()
    except exc:check(label,True);return
    raise AssertionError(label)
def snapshot(headroom):return {'committed_bytes':(64-headroom)*1024**3,'commit_limit_bytes':64*1024**3,'fixture':True}
def high(timeout):return snapshot(32)
def unknown(timeout):raise OSError('SCRIPTED unavailable counters')
def sequence(second):
    state=[0]
    def get(timeout):
        state[0]+=1
        if state[0]==1:return snapshot(32)
        if second=='unknown':raise OSError('SCRIPTED runtime telemetry unavailable')
        return snapshot(second)
    return get
def command(mode,out):return [sys.executable,str(B/'fixture_worker.py'),mode,str(out)]

# Sentinel is created/owned by this verification, in a different session/nonce.
sentinel_out=B/'execution/sentinel';sentinel_out.mkdir(parents=True,exist_ok=False)
sentinel_nonce='CPU_SENTINEL_'+os.urandom(16).hex();parent=os.getpid()
sentinel=subprocess.Popen(command('sentinel',sentinel_out),start_new_session=True,
 env={**os.environ,OWNER_ENV:sentinel_nonce,'CUDA_VISIBLE_DEVICES':''},preexec_fn=lambda:child_parent_death_guard(parent))
identity=proc_identity(sentinel.pid);assert identity is not None
sentinel_owner={**identity,'nonce_sha256':hashlib.sha256(sentinel_nonce.encode()).hexdigest(),'root_start_exact':True}
dump(sentinel_out/'ownership.json',sentinel_owner)
fake_roots=0
try:
    definitions=[
      ('low_admission','ok',lambda t:snapshot(11),2,'STOP_ADMISSION_LOW'),
      ('unknown_admission','ok',unknown,2,'STOP_ADMISSION_UNKNOWN'),
      ('success','ok',high,2,'WORKER_EXITED_OK'),
      ('worker_exit5','fail',high,2,'STOP_WORKER_EXIT'),
      ('runtime_pressure','ok',sequence(1.5),2,'STOP_HOST_PRESSURE'),
      ('runtime_telemetry_unknown','ok',sequence('unknown'),2,'STOP_TELEMETRY_UNKNOWN'),
      ('stubborn_deadline','stubborn_tree',high,.8,'STOP_DEADLINE'),
      ('orphan_child','orphan_child',high,2,'STOP_DESCENDANTS_AFTER_EXIT')]
    for name,mode,memory,timeout,expected in definitions:
        assert time.monotonic()-START<70
        out=B/'execution'/name
        result=supervise(command(mode,out/'fixture'),out,memory,timeout_seconds=timeout,interval=.03,term_grace=.2,cleanup_cap=1.2)
        check(name+'_status',result['status']==expected)
        check(name+'_sentinel_untouched',sentinel.poll() is None)
        if result['worker_started']:
            fake_roots+=1;owner=json.loads((out/'ownership.json').read_text());members=owned_members(owner)
            check(name+'_no_live_owned_process',not members['live'] and not members['unconfirmed'] and result['cleanup']['confirmed_no_live_owned'])
        else:check(name+'_no_worker_created',not (out/'ownership.json').exists())
        if name in ('stubborn_deadline','orphan_child'):
            child=json.loads((out/'fixture/dummy_child.json').read_text())
            row=proc_identity(child['pid']);check(name+'_child_not_live',row is None or row['state']=='Z')
            signals=[json.loads(line) for line in (out/'cleanup_signals.jsonl').read_text().splitlines()]
            check(name+'_pidfd_signals_only',signals and all(x['pidfd'] for x in signals))
            check(name+'_SIGKILL_escalation',any(x['signal']=='SIGKILL' for x in signals))
        cases.append({'case':name,'expected':expected,'observed':result,'model_loads':0})

    calls={'success':0,'failure':0}
    scope=hashlib.sha256(b'CPU_FAKE_LOADER_ONLY_NOT_REAL_AUTHORIZATION').hexdigest()
    latch=B/'execution/loader_latch';latch.mkdir()
    def good():calls['success']+=1;return 'FAKE_NO_MODEL'
    def bad():calls['failure']+=1;raise RuntimeError('SCRIPTED loader failure with zero model')
    reject(PermissionError,lambda:load_once(latch/'denied.json',scope,False,good),'denied_load_before_callback')
    check('denied_load_no_marker_or_callback',not (latch/'denied.json').exists() and calls['success']==0)
    check('success_load_latch_consumed',load_once(latch/'success.json',scope,True,good)=='FAKE_NO_MODEL')
    reject(FileExistsError,lambda:load_once(latch/'success.json',scope,True,good),'success_second_callback_forbidden')
    reject(RuntimeError,lambda:load_once(latch/'failure.json',scope,True,bad),'failure_consumes_load_latch')
    reject(FileExistsError,lambda:load_once(latch/'failure.json',scope,True,bad),'failure_second_callback_forbidden')
    check('exactly_two_fake_callbacks_zero_models',calls=={'success':1,'failure':1})
    reject(ValueError,lambda:headroom_gib({'committed_bytes':True,'commit_limit_bytes':100}),'boolean_host_counter_rejected')

    # Exactly ONE real read-only Windows query; never starts any workload regardless of result.
    try:
        actual=host_snapshot(timeout=10);free=headroom_gib(actual)
        host={'status':'HEADROOM_GATE_PASS_OBSERVATION_ONLY' if free>=12 else 'STOP_ADMISSION_LOW_OBSERVATION_ONLY',
          'snapshot':actual,'headroom_gib':free,'GPU_permission':False,'model_loads':0,'query_attempts':1}
    except Exception as exc:
        host={'status':'HOST_OBSERVATION_UNAVAILABLE_NO_RETRY','error':repr(exc),'GPU_permission':False,'model_loads':0,'query_attempts':1}
    dump(B/'HOST_OBSERVATION.json',host)
    check('host_observation_never_authorizes_GPU',host['GPU_permission'] is False and host['model_loads']==0)
    check('no_model_or_tokenizer_framework_imports',not {'torch','transformers','tokenizers'}.intersection(sys.modules))
    prepared=json.loads((B/'PREPARED.json').read_text())
    check('frozen_sources_unchanged',all(sha(B/x['file'])==x['sha256'] for x in prepared['files']))
    check('old_resource_sources_unchanged',all(sha(ROOT/path)==value for path,value in anchors.items()))
    check('dummy_process_bound',fake_roots+2+1<=12)
finally:
    sentinel_cleanup=cleanup(sentinel,sentinel_owner,sentinel_out,term_grace=.2,cleanup_cap=1.2)
    dump(sentinel_out/'cleanup.json',sentinel_cleanup)
check('owned_sentinel_cleaned_after_tests',sentinel_cleanup['confirmed_no_live_owned'])
check('artifact_budget',sum(p.stat().st_size for p in B.rglob('*') if p.is_file())<16*1024**2)
result={'status':'PASS_CPU_PIDFD_SUPERVISION_ONLY','controls_passed':len(controls),'controls':controls,'cases':cases,
 'dummy_root_processes':fake_roots,'dummy_grandchildren':2,'owned_sentinel':1,'real_host_queries':1,
 'host_observation_status':host['status'],'fake_loader_callbacks':calls,
 'counts':{'model_loads':0,'tokenizer_loads':0,'GPU_calls':0,'actual_model_forwards':0,'updates':0,'paid_API_calls':0},
 'elapsed_seconds':time.monotonic()-START,'source_anchors':anchors,'prepared_sha256':sha(B/'PREPARED.json'),
 'source_sha256':{x['file']:x['sha256'] for x in prepared['files']},
 'limits':'Dummy processes/read-only host observation only; no real worker/model/loading/GPU/watchdog-kernel validation or benchmark/learning/transfer.'}
dump(B/'RESULTS.json',result)
print(json.dumps({k:v for k,v in result.items() if k not in ('controls','cases')},indent=2))
