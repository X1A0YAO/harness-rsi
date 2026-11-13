"""Stdlib ownership-checked supervision. No model loader or GPU CLI."""
import hashlib,json,os,secrets,signal,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
_anchors=json.loads((Path(__file__).resolve().parent/'OLD_SOURCE_ANCHORS.json').read_text())
if any(hashlib.sha256((ROOT/path).read_bytes()).hexdigest()!=value for path,value in _anchors.items()):raise RuntimeError('Old resource source identity changed')
sys.path.insert(0,str(ROOT))
from bottleneck_diagnostics.resource_load_v1.controller import host_snapshot,headroom_gib,child_parent_death_guard

OWNER_ENV='HARNESS_RSI_OWNERSHIP_NONCE'
def digest_bytes(value):return hashlib.sha256(value).hexdigest()
def dump(path,value):
    with Path(path).open('x') as f:json.dump(value,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
def event(path,value):
    with Path(path).open('a') as f:f.write(json.dumps(value,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
def proc_identity(pid):
    try:
        text=Path(f'/proc/{pid}/stat').read_text();fields=text.rsplit(')',1)[1].split()
        return {'pid':int(pid),'state':fields[0],'ppid':int(fields[1]),'pgid':int(fields[2]),'sid':int(fields[3]),'start_ticks':int(fields[19])}
    except (FileNotFoundError,ProcessLookupError):return None
def nonce_hash(pid):
    raw=Path(f'/proc/{pid}/environ').read_bytes()
    values=[x.split(b'=',1)[1] for x in raw.split(b'\0') if x.startswith(OWNER_ENV.encode()+b'=')]
    return digest_bytes(values[0]) if len(values)==1 else None
def owned_members(owner):
    live=[];zombies=[];unconfirmed=[]
    for path in Path('/proc').iterdir():
        if not path.name.isdigit():continue
        row=proc_identity(int(path.name))
        if row is None or row['pgid']!=owner['pgid'] or row['sid']!=owner['sid']:continue
        if row['state']=='Z':zombies.append(row);continue
        try:
            valid=row['start_ticks']>=owner['start_ticks'] and nonce_hash(row['pid'])==owner['nonce_sha256']
            if row['pid']==owner['pid'] and owner.get('root_start_exact',True):valid=valid and row['start_ticks']==owner['start_ticks']
        except (FileNotFoundError,ProcessLookupError):continue
        except PermissionError:valid=False
        (live if valid else unconfirmed).append(row)
    return {'live':live,'zombies':zombies,'unconfirmed':unconfirmed}
def signal_verified(owner,row,sig,log):
    try:fd=os.pidfd_open(row['pid'],0)
    except ProcessLookupError:return
    try:
        current=proc_identity(row['pid'])
        if current is None or current['state']=='Z':return
        if any(current[k]!=row[k] for k in ('pid','start_ticks','pgid','sid')) or nonce_hash(row['pid'])!=owner['nonce_sha256']:
            raise RuntimeError('Ownership changed; refuse signaling')
        signal.pidfd_send_signal(fd,sig,None,0)
        event(log,{'pid':row['pid'],'start_ticks':row['start_ticks'],'signal':signal.Signals(sig).name,'pidfd':True})
    except ProcessLookupError:pass
    finally:os.close(fd)
def cleanup(proc,owner,out,term_grace=2,cleanup_cap=10):
    started=time.monotonic();log=Path(out)/'cleanup_signals.jsonl'
    snapshot=owned_members(owner)
    if snapshot['unconfirmed']:raise RuntimeError('Unconfirmed session members; no broad signaling')
    for row in snapshot['live']:signal_verified(owner,row,signal.SIGTERM,log)
    sent_kill=set()
    while True:
        proc.poll();snapshot=owned_members(owner)
        if snapshot['unconfirmed']:raise RuntimeError('Unconfirmed members during cleanup')
        if not snapshot['live']:break
        elapsed=time.monotonic()-started
        if elapsed>=term_grace:
            for row in snapshot['live']:
                key=(row['pid'],row['start_ticks'])
                if key not in sent_kill:signal_verified(owner,row,signal.SIGKILL,log);sent_kill.add(key)
        if elapsed>=cleanup_cap:raise RuntimeError('Live owned processes remain after cleanup cap')
        time.sleep(.01)
    remaining=max(.01,cleanup_cap-(time.monotonic()-started));proc.wait(timeout=remaining)
    final=owned_members(owner)
    return {'confirmed_no_live_owned':not final['live'] and not final['unconfirmed'],
      'zombie_entries':final['zombies'],'root_returncode':proc.returncode,'elapsed_seconds':time.monotonic()-started}

def supervise(command,out,memory_fn,*,timeout_seconds=1800,interval=5,term_grace=2,cleanup_cap=10):
    """Injected telemetry is a CPU test seam; no CLI bypass or real worker exists."""
    out=Path(out);out.mkdir(parents=True,exist_ok=False);started=time.monotonic();deadline=started+timeout_seconds
    proc=None;owner=None;outcome={'status':'NOT_STARTED','worker_started':False,'start_monotonic':started,'deadline_monotonic':deadline}
    try:
        initial=memory_fn(min(10,max(.001,deadline-time.monotonic())))
        dump(out/'admission.json',initial)
        if headroom_gib(initial)<12:outcome['status']='STOP_ADMISSION_LOW';return outcome
        if time.monotonic()>=deadline:outcome['status']='STOP_DEADLINE_BEFORE_WORKER';return outcome
        nonce=secrets.token_hex(16);env={**os.environ,OWNER_ENV:nonce,'CUDA_VISIBLE_DEVICES':''}
        parent=os.getpid()
        lower_ticks=max(0,int(float(Path('/proc/uptime').read_text().split()[0])*os.sysconf('SC_CLK_TCK'))-2)
        with (out/'worker.log').open('x') as log:
            proc=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True,
              preexec_fn=lambda:child_parent_death_guard(parent),cwd=ROOT)
            outcome.update(worker_started=True,pid=proc.pid)
            owner={'pid':proc.pid,'pgid':proc.pid,'sid':proc.pid,'start_ticks':lower_ticks,'root_start_exact':False,
              'nonce_sha256':digest_bytes(nonce.encode()),'command':command}
            identity=proc_identity(proc.pid)
            if identity is not None:
                if identity['pgid']!=proc.pid or identity['sid']!=proc.pid:raise RuntimeError('Root session identity mismatch')
                owner.update(identity,root_start_exact=True)
                if identity['state']!='Z' and nonce_hash(proc.pid)!=owner['nonce_sha256']:raise RuntimeError('Root nonce mismatch')
            dump(out/'ownership.json',owner)
            while True:
                if time.monotonic()>=deadline:outcome['status']='STOP_DEADLINE';break
                code=proc.poll()
                if code is not None:
                    members=owned_members(owner)
                    outcome.update(status='WORKER_EXITED_OK' if code==0 else 'STOP_WORKER_EXIT',worker_returncode=code)
                    if members['live'] or members['unconfirmed']:outcome['status']='STOP_DESCENDANTS_AFTER_EXIT'
                    break
                try:
                    snapshot=memory_fn(min(10,max(.001,deadline-time.monotonic())))
                    available=headroom_gib(snapshot)
                    event(out/'telemetry.jsonl',{'observed_unix':time.time(),'snapshot':snapshot,'headroom_gib':available})
                except Exception as exc:outcome.update(status='STOP_TELEMETRY_UNKNOWN',error=repr(exc));break
                if time.monotonic()>=deadline:outcome['status']='STOP_DEADLINE';break
                if available<2:outcome['status']='STOP_HOST_PRESSURE';break
                try:proc.wait(timeout=min(interval,max(.001,deadline-time.monotonic())))
                except subprocess.TimeoutExpired:pass
    except BaseException as exc:outcome.update(status='STOP_ADMISSION_UNKNOWN' if proc is None else 'STOP_SUPERVISOR_ERROR',error=repr(exc))
    finally:
        if proc is not None:
            if owner is None:
                # No identity to verify: do not fall back to broad group signaling.
                outcome.update(status='STOP_OWNERSHIP_UNCONFIRMED',cleanup={'confirmed_no_live_owned':False})
            else:
                try:outcome['cleanup']=cleanup(proc,owner,out,term_grace,cleanup_cap)
                except BaseException as exc:outcome.update(status='STOP_CLEANUP_UNCONFIRMED',cleanup_error=repr(exc))
        outcome['elapsed_seconds']=time.monotonic()-started;dump(out/'supervisor.json',outcome)
    return outcome

def load_once(marker,scope_sha256,approved,loader):
    """One exclusive attempt. This latch is not an authority to approve GPU work."""
    if approved is not True:raise PermissionError('Explicit matching scope approval required')
    if not isinstance(scope_sha256,str) or len(scope_sha256)!=64:raise ValueError('Scope identity required')
    dump(marker,{'scope_sha256':scope_sha256,'pid':os.getpid(),'attempt_consumed':True})
    return loader()
