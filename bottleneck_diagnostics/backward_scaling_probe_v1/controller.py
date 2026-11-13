import argparse,json,os,signal,time
from pathlib import Path
from .common import *
from bottleneck_diagnostics.resource_load_v1.controller import supervise

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--check',action='store_true');ap.add_argument('--approval-file')
    args=ap.parse_args()
    if args.check:
        check_sources();print(json.dumps({'status':'READY_NOT_AUTHORIZED','torch_imported':False,'execution_started':False}));return 0
    if not args.approval_file:raise PermissionError('Approval file required; this is not an execution approval')
    authorize(args.approval_file)
    # No directory, Torch import or worker exists before this authorization gate.
    OUT.mkdir(exist_ok=False);started=time.monotonic()
    def interrupt(s,f):raise InterruptedError(str(s))
    signal.signal(signal.SIGTERM,interrupt);signal.signal(signal.SIGINT,interrupt)
    try:
        matches=[]
        for p in Path('/proc').iterdir():
            if not p.name.isdigit() or int(p.name)==os.getpid():continue
            try:aa=(p/'cmdline').read_bytes().decode(errors='replace').split('\0')
            except (FileNotFoundError,ProcessLookupError,PermissionError):continue
            if any(Path(x).name in ('worker.py','harness_rsi_4060_smoke.py','harness_rsi_bottleneck_diagnostics.py') or x.endswith(('.optimizer_history_execution_v2.worker','.backward_scaling_probe_v1.worker')) for x in aa):matches.append(p.name)
        dump(OUT/'existing_worker_check.json',{'matches':matches});assert not matches
        snapshot=host_snapshot();dump(OUT/'admission.json',{'snapshot':snapshot,'deadline':started+600,
            'approval_path':str(Path(args.approval_file).resolve()),'approval_sha256':digest(Path(args.approval_file)),
            'manifest_sha256':digest(BASE/'MANIFEST.json')})
        assert headroom_gib(snapshot)>=12
        sup=supervise([str(ROOT/'.venv-round1/bin/python'),'-u','-m','bottleneck_diagnostics.backward_scaling_probe_v1.worker'],OUT,host_snapshot,started+600)
        passed=sup['status']=='WORKER_EXITED_OK' and not sup.get('cleanup',{}).get('owned_group_present_after_cleanup',True)
        result=json.loads((OUT/'result.json').read_text()) if (OUT/'result.json').exists() else None
        passed=passed and result is not None and result['status']=='PASS_PATH_MEASUREMENT'
        dump(OUT/'summary.json',{'status':'PASS_DIAGNOSTIC' if passed else 'STOP_NO_RETRY','supervisor':sup,
              'elapsed_seconds':time.monotonic()-started,'optimizer_updates':0})
        return 0 if passed else 1
    except BaseException:
        import traceback
        dump(OUT/'preflight_failure.json',{'traceback':traceback.format_exc(),'no_retry':True});raise

if __name__=='__main__':raise SystemExit(main())
