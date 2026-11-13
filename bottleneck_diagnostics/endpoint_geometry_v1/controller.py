"""One authorized bounded endpoint diagnostic. No retries."""
import json
import os
from pathlib import Path
import signal
import time
from .common import BASE,ROOT,OUT,check,dump,digest,host_snapshot,headroom_gib
from .geometry import cpu_test
from bottleneck_diagnostics.resource_load_v1.controller import supervise

def main():
    def interrupted(s,f): raise InterruptedError(str(s))
    signal.signal(signal.SIGTERM,interrupted)
    signal.signal(signal.SIGINT,interrupted)
    OUT.mkdir(exist_ok=False)
    started=time.monotonic()
    try:
        plan,old,auth=check()
        snap=host_snapshot()
        dump(OUT/'first_admission.json',snap)
        assert headroom_gib(snap)>=12, 'Admission below 12 GiB'
        matches=[]
        names={'worker.py','harness_rsi_bottleneck_diagnostics.py','harness_rsi_4060_smoke.py','run_load_probe.py',
               'bottleneck_diagnostics.resume_seed42_v1.worker','bottleneck_diagnostics.endpoint_geometry_v1.worker'}
        for p in Path('/proc').iterdir():
            if not p.name.isdigit() or int(p.name)==os.getpid(): continue
            try: args=(p/'cmdline').read_bytes().decode(errors='replace').split('\0')
            except (FileNotFoundError,ProcessLookupError,PermissionError): continue
            if any(Path(a).name in names for a in args): matches.append(int(p.name))
        dump(OUT/'existing_workers.json',{'matches':matches})
        assert not matches
        point=json.loads((ROOT/plan['adapter_path']).parent.joinpath('summary.json').read_text())['final']
        cpu=cpu_test([s[f'q{j}'] for s in point['states'] for j in (0,1)])
        dump(OUT/'CPU_GATE.json',cpu)
        dump(OUT/'admission.json',{'authorization_sha256':digest(BASE/'AUTHORIZATION.json'),
             'snapshot':snap,'deadline_monotonic':started+600,'started_unix':time.time()})
    except BaseException as e:
        dump(OUT/'summary.json',{'status':'STOP_PREFLIGHT_NO_RETRY','error':repr(e),'model_loads':0,'optimizer_updates':0})
        print(repr(e),flush=True); return 2
    print('CPU PASS; admission '+str(snap['headroom_gib'])+' GiB; starting only worker',flush=True)
    sup=supervise([str(ROOT/'.venv-round1/bin/python'),'-u','-m','bottleneck_diagnostics.endpoint_geometry_v1.worker'],OUT,host_snapshot,started+600)
    result=json.loads((OUT/'result.json').read_text()) if (OUT/'result.json').exists() else None
    ok=(sup['status']=='WORKER_EXITED_OK' and result is not None and result['status']=='PASS_ENDPOINT_GEOMETRY'
        and not sup.get('cleanup',{}).get('owned_group_present_after_cleanup',True))
    summary={'status':'PASS_ENDPOINT_DIAGNOSTIC' if ok else 'STOP_NO_RETRY','supervisor':sup,
             'elapsed_seconds':time.monotonic()-started,'optimizer_updates':0,
             'accounting':result['accounting'] if result else None}
    dump(OUT/'summary.json',summary);print(json.dumps(summary,indent=2),flush=True)
    return 0 if ok else 1

if __name__=='__main__': raise SystemExit(main())
