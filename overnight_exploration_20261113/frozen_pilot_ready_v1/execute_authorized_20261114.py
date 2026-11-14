"""One authorised REAL attempt; bookkeeping and outer global deadline only."""
import datetime,json,os,subprocess,sys,time,traceback
from pathlib import Path
from common import B,ROOT,check,digest,dump,sha

START=datetime.datetime(2026,11,14,4,27,29,tzinfo=datetime.timezone.utc).timestamp()
END=START+1800
RECORD=B/'real_authorization_20261114'
QUOTE='让主聊天继续做这个30分钟的真实任务能力探针，同一1.7B、最多64个模型请求、不训练，失败就停止。完成后告诉我能否进入真实Harness对照实验。'

def main():
    RECORD.mkdir(exist_ok=False)
    scope=json.loads((B/'REAL_SCOPE.json').read_text())
    expected='1832a221ee2427d87bc3638e644fda4bc12965fb75d573850d9bc77894479544'
    if digest(scope)!=expected:raise RuntimeError('Frozen scope digest changed')
    auth={'approved':True,'kind':'USER_EXPLICIT_NEW_GPU_SCOPE','scope_sha256':expected,
      'approval_reference':{'source_thread_id':'01a1d340-7fed-7a21-84ca-544dd438c3f7',
        'transport':'codex_delegation user quote supplied to main thread', 'user_verbatim':QUOTE,
        'received_date_Asia_Shanghai':'2026-11-14', 'review_sha256':sha(B/'IMPLEMENTATION_REVIEW.md')},
      'global_start_utc':'2026-11-14T04:27:29Z','global_deadline_utc':'2026-11-14T04:57:29Z',
      'cleanup_seconds':10,'updates':0,'backwards':0,'paid_API_calls':0,'no_retry':True,
      'does_not_authorize_original_long_training_or_large_harness_comparison':True}
    auth_path=RECORD/'AUTHORIZATION.json';dump(auth_path,auth)
    check(B/'REAL_SCOPE.json',auth_path,'REAL')
    prepared=json.loads((B/'PREPARED.json').read_text())
    for name,value in prepared['manifest_sha256'].items():
        if sha(B/name)!=value:raise RuntimeError('Prepared manifest changed: '+name)
    for name in ('gpu_execution','gpu_supervision'):
        if (B/name).exists():raise RuntimeError('Existing REAL output; no overwrite')
    if (B/'attempts'/('frozen-pilot-assembly-v1-real.json')).exists():raise RuntimeError('REAL attempt already consumed')
    processes=[]
    for p in Path('/proc').iterdir():
        if not p.name.isdigit() or int(p.name)==os.getpid():continue
        try:
            comm=(p/'comm').read_text().strip();cmd=(p/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace')
        except FileNotFoundError:continue
        if comm.startswith('python') or ('harness-rsi' in cmd and comm in ('timeout','bash')):
            # Our exact ancestry is an executor, not a second worker.
            parent_ids=set();pid=os.getppid()
            while pid>1 and pid not in parent_ids:
                parent_ids.add(pid)
                try:pid=int(Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[1])
                except FileNotFoundError:break
            if int(p.name) not in parent_ids:processes.append({'pid':int(p.name),'comm':comm,'command':cmd})
    dump(RECORD/'process_preflight.json',{'conflicting_workers':processes})
    if processes:raise RuntimeError('Conflicting worker; no launch')
    sys.path.insert(0,str(B.parent/'pilot_supervision_cpu_v1'))
    from supervision import host_snapshot,headroom_gib
    memory=host_snapshot(timeout=min(10,max(.01,END-time.time())))
    dump(RECORD/'host_preflight.json',memory)
    if headroom_gib(memory)<12:raise RuntimeError('Fresh host admission below12GiB')
    # Read-only GPU/process inventory was manually checked before this wrapper.
    dump(RECORD/'manual_gpu_preflight.json',{'observed_utc':'2026-11-14T04:28:25Z',
      'name':'NVIDIA GeForce RTX 4060 Ti','total_MiB':8188,'used_MiB':1314,'free_MiB':6636,
      'utilization_percent':18,'inventory':'Desktop apps; no project/Python model process',
      'per_process_memory':'N/A under WDDM; not claimed as measured per-process allocation',
      'windows_python_workers':0,'wsl_other_python_workers':0})
    remaining=END-time.time()
    if remaining<=0:raise RuntimeError('Global deadline before launch')
    dump(RECORD/'LAUNCH.json',{'scope_sha256':expected,'global_start_unix':START,'deadline_unix':END,
      'remaining_seconds':remaining,'wrapper_source_sha256':sha(Path(__file__)),
      'frozen_source_checks':len(scope['source_sha256']),'no_source_modifications':True})
    with (RECORD/'launcher.log').open('x') as log:
        result=subprocess.run(['timeout','--signal=TERM','--kill-after=10s',f'{remaining:.3f}s',
          'bash',str(B/'launch_real.sh'),'--mode','REAL','--scope',str(B/'REAL_SCOPE.json'),
          '--authorization',str(auth_path)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
          env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'},timeout=remaining+11)
    dump(RECORD/'EXIT.json',{'returncode':result.returncode,'completed_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
      'global_elapsed_seconds':time.time()-START,'retries':0})
    return result.returncode

if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception as exc:
        if RECORD.exists():dump(RECORD/'PRELAUNCH_OR_WRAPPER_FAILURE.json',{'status':'STOP_NO_RETRY',
          'error':repr(exc),'traceback':traceback.format_exc(),'global_elapsed_seconds':time.time()-START})
        raise
