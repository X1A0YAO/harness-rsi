"""Read-only WSL Python-worker interference check; never loads a model."""
import os,json,time
from pathlib import Path
B=Path(__file__).resolve().parent
rows=[]
for p in Path('/proc').iterdir():
    if not p.name.isdigit() or int(p.name)==os.getpid():continue
    try:
        comm=(p/'comm').read_text().strip()
        if not comm.lower().startswith('python'):continue
        args=[x for x in (p/'cmdline').read_bytes().decode(errors='replace').split('\0') if x]
        rows.append({'pid':int(p.name),'comm':comm,'argument_basenames':[Path(x).name for x in args[:4]]})
    except (FileNotFoundError,ProcessLookupError,PermissionError):continue
with (B/'process_preflight.json').open('x') as f:json.dump({'observed_unix':time.time(),'other_WSL_python_workers':rows,'status':'PASS' if not rows else 'STOP_INTERFERENCE'},f,indent=2)
print({'other_WSL_python_workers':rows},flush=True)
if rows:raise SystemExit(1)
