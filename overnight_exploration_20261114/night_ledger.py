"""Persistent serial extra-model budget. No worker launch or model imports."""
import contextlib,datetime,hashlib,json,os,time
from pathlib import Path
N=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_text())
def frozen(v):return json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def digest(v):return hashlib.sha256(frozen(v)).hexdigest()
def save_new(p,v):
    with Path(p).open('x') as f:json.dump(v,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
def mutate(state,event):
    rows=(N/'RESOURCE_LEDGER.jsonl').read_bytes().splitlines();last=json.loads(rows[-1])
    event={'sequence':last['sequence']+1,'previous_line_sha256':hashlib.sha256(rows[-1]).hexdigest(),
      'observed_unix':time.time(),**event,'state_after':state}
    event['record_sha256']=digest(event)
    with (N/'RESOURCE_LEDGER.jsonl').open('ab') as f:f.write(frozen(event)+b'\n');f.flush();os.fsync(f.fileno())
    history=N/'STATE_history';history.mkdir(exist_ok=True);save_new(history/(str(event['sequence']).zfill(4)+'_previous.json'),read(N/'STATE.json'))
    tmp=N/'STATE.next.json'
    save_new(tmp,state);os.replace(tmp,N/'STATE.json')
def checked_state():
    state=read(N/'STATE.json');lines=(N/'RESOURCE_LEDGER.jsonl').read_bytes().splitlines()
    last=json.loads(lines[-1])
    if 'state_after' in last and last['state_after']!=state:raise RuntimeError('Journal/state divergence; fail closed')
    return state
@contextlib.contextmanager
def lock():
    p=N/'BUDGET_LOCK.json'
    save_new(p,{'pid':os.getpid(),'started_unix':time.time()})
    try:yield
    finally:p.unlink()
def reserve(run_id,caps,probe):
    with lock():
        auth=read(N/'AUTHORIZATION.json');s=checked_state();budget=auth['extra_model_budget_excludes_completed_main16'];usage=s['extra_usage']
        if auth['approved'] is not True or s['active_run'] is not None or s['model_resource_fault']:raise PermissionError('Night authority/active run/resource fault gate')
        if time.time()>=datetime.datetime.fromisoformat(auth['no_new_model_probe_after']).timestamp():raise PermissionError('Night model-start cutoff')
        if run_id in [r['run_id'] for r in s['runs']]:raise PermissionError('No duplicate probe/retry')
        if usage['probes_started']>=budget['probes'] or caps['wall_seconds']>budget['per_probe_wall_seconds']:raise PermissionError('Probe budget')
        for key,cap_key,used_key in [('wall_seconds','total_model_wall_seconds','model_wall_seconds'),('requests','high_level_model_requests','high_level_requests'),('new_tokens','new_generated_tokens_including_EOS','new_tokens'),('updates','parameter_updates','parameter_updates')]:
            if type(caps[key]) is not int or caps[key]<0 or usage[used_key]+caps[key]>budget[cap_key]:raise PermissionError('Night cumulative '+key)
        started=time.time();record={'run_id':run_id,'probe':str(Path(probe).relative_to(N)),'status':'RESERVED_ADMISSION_STARTED','started_unix':started,'caps':caps}
        s['active_run']=record;s['runs'].append(record);usage['probes_started']+=1;s['status']='ACTIVE_PROBE'
        mutate(s,{'event':'RESERVE_PROBE','run_id':run_id,'caps':caps});save_new(Path(probe)/'NIGHT_RESERVATION.json',record)
        return record
def settle(run_id,actual,*,resource_fault=False,cleanup_confirmed=False):
    with lock():
        s=checked_state();active=s['active_run']
        if active is None or active['run_id']!=run_id:raise RuntimeError('No matching active probe')
        if not cleanup_confirmed:raise RuntimeError('Cannot release budget ownership without confirmed cleanup')
        usage=s['extra_usage'];mapping={'model_wall_seconds':'wall_seconds','high_level_requests':'requests','new_tokens':'new_tokens','parameter_updates':'updates'}
        for k,v in mapping.items():
            amount=actual[v]
            if type(amount) not in (int,float) or amount<0 or amount>active['caps'][v]+.01:raise RuntimeError('Actual counter exceeds allocation: '+v)
            usage[k]+=amount
        active.update(status=actual['status'],actual=actual,completed_unix=time.time())
        s['runs'][-1]=active;s['active_run']=None;s['model_resource_fault']=bool(resource_fault);s['status']='CPU_ONLY_RESOURCE_STOP' if resource_fault else 'ACTIVE_ANALYSIS'
        mutate(s,{'event':'SETTLE_PROBE','run_id':run_id,'actual':actual,'resource_fault':bool(resource_fault)})
