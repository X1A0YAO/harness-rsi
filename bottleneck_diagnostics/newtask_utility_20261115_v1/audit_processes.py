"""Read-only Python inventory; never kills or restarts a process."""
import os,time,argparse
from pathlib import Path
from utility_common import B,dump
def main(label):
    found=[]
    for p in Path('/proc').iterdir():
        if not p.name.isdigit() or int(p.name)==os.getpid():continue
        try:
            comm=(p/'comm').read_text().strip()
            if comm.lower().startswith('python'):found.append({'pid':int(p.name),'comm':comm,'argument_basenames':[Path(x).name for x in (p/'cmdline').read_bytes().decode(errors='replace').split('\0')[:4]]})
        except (FileNotFoundError,ProcessLookupError,PermissionError):continue
    dump(B/(label+'_processes.json'),{'observed_unix':time.time(),'other_python_workers':found});print({'phase':label,'other_python_workers':found},flush=True)
    if found:raise SystemExit(1)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('label',choices=('preflight','postflight'));main(p.parse_args().label)
