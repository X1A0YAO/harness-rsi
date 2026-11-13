"""One new run, fail closed on admission, supervision failure or deadline."""
import json
import os
from pathlib import Path
import signal
import time
from bottleneck_diagnostics.contract import ROOT, PLAN, load_plan, sha
from bottleneck_diagnostics.resource_load_v1.controller import dump, host_snapshot, headroom_gib, supervise

BASE=Path(__file__).resolve().parent

def main():
    def interrupted(signum,frame): raise InterruptedError(str(signum))
    signal.signal(signal.SIGTERM,interrupted)
    signal.signal(signal.SIGINT,interrupted)
    out=BASE/'execution'; out.mkdir(exist_ok=False)
    started=time.monotonic()
    try:
        plan=load_plan()
        auth=json.loads((BASE/'AUTHORIZATION.json').read_text())
        assert auth['approved'] and auth['max_total_updates']==98 and auth['wall_timeout_seconds']==1800
        assert sha(PLAN)==auth['original_contract_sha256']
        assert all(sha(ROOT/p)==h for p,h in auth['source_sha256'].items())
        assert not (ROOT/'bottleneck_diagnostics/runs'/auth['run_id']).exists()
        matches=[]
        names={'worker.py','harness_rsi_bottleneck_diagnostics.py','harness_rsi_4060_smoke.py','run_load_probe.py'}
        for p in Path('/proc').iterdir():
            if not p.name.isdigit() or int(p.name)==os.getpid(): continue
            try: args=(p/'cmdline').read_bytes().decode(errors='replace').split('\0')
            except (FileNotFoundError,ProcessLookupError,PermissionError): continue
            if any(Path(a).name in names for a in args): matches.append(int(p.name))
        dump(out/'existing_worker_check.json',{'matches':matches})
        assert not matches, 'Existing worker found'
        snapshot=host_snapshot()
        dump(out/'admission.json',{'snapshot':snapshot,'authorization_sha256':sha(BASE/'AUTHORIZATION.json'),'started_unix':time.time()})
        assert headroom_gib(snapshot)>=12, 'Host commit headroom below 12 GiB'
    except BaseException as e:
        dump(out/'summary.json',{'status':'STOP_ADMISSION_OR_INTEGRITY','error':repr(e),'model_loads':0,'optimizer_updates':0})
        print(repr(e),flush=True)
        return 2
    print('PASS admission: '+str(snapshot['headroom_gib'])+' GiB; one 98-update maximum worker',flush=True)
    result=supervise([str(ROOT/'.venv-round1/bin/python'),'-u','-m','bottleneck_diagnostics.resume_seed42_v1.worker'],out,host_snapshot,started+1800)
    manifest_path=ROOT/'bottleneck_diagnostics/runs'/auth['run_id']/'manifest.json'
    manifest=json.loads(manifest_path.read_text()) if manifest_path.exists() else None
    success=(result['status']=='WORKER_EXITED_OK' and manifest is not None
             and manifest['state']=='COMPLETE_DIAGNOSTIC_NOT_ALGORITHM_COMPARISON'
             and manifest['total']['optimizer_updates']==98
             and not result.get('cleanup',{}).get('owned_group_present_after_cleanup',True))
    summary={'status':'PASS_COMPLETE_98_UPDATES' if success else 'STOP_NO_RETRY','supervisor':result,
             'elapsed_seconds':time.monotonic()-started,'manifest':manifest,
             'partial_accounting_note':'If interrupted inside an arm, inspect steps.jsonl; manifest is flushed at arm boundaries.'}
    dump(out/'summary.json',summary)
    print(json.dumps(summary,indent=2),flush=True)
    return 0 if success else 1

if __name__=='__main__': raise SystemExit(main())
