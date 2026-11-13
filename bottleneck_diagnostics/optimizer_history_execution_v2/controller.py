import json,os,signal,subprocess,time,shutil
from pathlib import Path
from .common import *
from bottleneck_diagnostics.resource_load_v1.controller import supervise

def main():
    def interrupted(s,f):raise InterruptedError(str(s))
    signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
    OUT.mkdir(exist_ok=False);start=time.monotonic();done=[]
    try:
        plan=check()
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
        cmd=[str(ROOT/'.venv-round1/bin/python'),'-c',
             'import json;from bottleneck_diagnostics.optimizer_history_execution_v2.math_cpu import tests;print(json.dumps(tests(),indent=2))']
        with (OUT/'cpu.log').open('x') as log:r=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,env=env,cwd=ROOT,timeout=600)
        dump(OUT/'cpu_exit.json',{'exit_code':r.returncode});assert r.returncode==0,'CPU gate failed'
        assert shutil.disk_usage(OUT).free>=16*1024**3,'Initial free disk below 16 GiB'
        for seed in (42,43,44):
            check();sf=OUT/f'seed{seed}';sf.mkdir();seed_start=time.monotonic()
            deadline=min(start+21600,seed_start+7200)
            assert seed_start<deadline
            assert shutil.disk_usage(OUT).free>=8*1024**3
            matches=[]
            for p in Path('/proc').iterdir():
                if not p.name.isdigit() or int(p.name)==os.getpid():continue
                try:args=(p/'cmdline').read_bytes().decode(errors='replace').split('\0')
                except (FileNotFoundError,ProcessLookupError,PermissionError):continue
                if any(a in ('bottleneck_diagnostics.optimizer_history_execution_v2.worker','bottleneck_diagnostics.endpoint_geometry_v1.worker','bottleneck_diagnostics.resume_seed42_v1.worker') or Path(a).name in ('harness_rsi_4060_smoke.py','harness_rsi_bottleneck_diagnostics.py','worker.py') for a in args):matches.append(int(p.name))
            assert not matches,'Existing worker found'
            snap=host_snapshot();dump(sf/'admission.json',{'snapshot':snap,'seed':seed,'deadline':deadline,'global_deadline':start+21600})
            assert headroom_gib(snap)>=12,'Admission below 12 GiB'
            print('START seed',seed,'headroom',snap['headroom_gib'],flush=True)
            sup=supervise([str(ROOT/'.venv-round1/bin/python'),'-u','-m','bottleneck_diagnostics.optimizer_history_execution_v2.worker',str(seed)],sf,host_snapshot,deadline)
            assert sup['status']=='WORKER_EXITED_OK' and not sup['cleanup']['owned_group_present_after_cleanup'],'Worker failure or cleanup failure'
            result=json.loads((sf/'result.json').read_text());assert result['status']=='PASS_SEED'
            assert result['counts']['updates']==1024 and result['counts']['forwards']==10344 and result['counts']['backwards']==1072
            assert all(len((sf/arm/'steps.jsonl').read_text().splitlines())==512 for arm in ('EXACT_J','CE'))
            for line in (sf/'artifacts.jsonl').read_text().splitlines():
                x=json.loads(line);assert digest(OUT/x['path'])==x['sha256']
            check();done.append(seed);dump(sf/'TRANSITION_AUDIT.json',{'status':'PASS','completed_seed_ids':list(done),'counts':result['counts']})
            print('PASS seed',seed,flush=True)
        dump(OUT/'summary.json',{'status':'COMPLETE','completed_seeds':done,'updates':3072,'elapsed_seconds':time.monotonic()-start})
        return 0
    except BaseException as e:
        import traceback
        dump(OUT/'summary.json',{'status':'STOP_NO_RETRY','completed_seeds':done,'error':repr(e),'traceback':traceback.format_exc(),'elapsed_seconds':time.monotonic()-start})
        print(traceback.format_exc(),flush=True);return 1

if __name__=='__main__':raise SystemExit(main())
