"""Read-only confirmation after supervisor exit; no host/GPU query or model work."""
import json,os,time
from pathlib import Path
B=Path(__file__).resolve().parent;matches=[]
for p in Path('/proc').iterdir():
    if not p.name.isdigit() or int(p.name)==os.getpid():continue
    try:
        args=[s for s in (p/'cmdline').read_bytes().decode(errors='replace').split('\0') if s]
        if any(Path(s).name in ('factor_worker.py','factor_launch.py') for s in args):matches.append({'pid':int(p.name),'argument_basenames':[Path(s).name for s in args[:4]]})
    except (FileNotFoundError,ProcessLookupError,PermissionError):continue
with (B/'POSTFLIGHT_PROCESSES.json').open('x') as f:json.dump({'observed_unix':time.time(),'matching_worker_or_launcher_processes':matches},f,indent=2)
print({'matching_worker_or_launcher_processes':matches},flush=True)
if matches:raise SystemExit(1)
