"""Read-only process observation after failed closeout; never rewrites cleanup history."""
import json,time
from pathlib import Path
B=Path(__file__).resolve().parent
rows=[]
for p in Path('/proc').iterdir():
    if not p.name.isdigit():continue
    try:
        raw=(p/'stat').read_text();fields=raw[raw.rfind(')')+2:].split()
        cmd=(p/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace')
        if fields[2]=='431' or fields[3]=='431' or (str(B/'fm_worker.py') in cmd):
            rows.append({'pid':p.name,'state':fields[0],'pgid':fields[2],'sid':fields[3],'cmd':cmd})
    except (OSError,ProcessLookupError):pass
with (B/'POSTFLIGHT_PROCESS_OBSERVATION.json').open('x') as f:json.dump({'observed_unix':time.time(),'matching_old_group_or_worker_commands':rows,'no_matching_process_observed':not rows,'system_uptime_seconds':float(Path('/proc/uptime').read_text().split()[0]),'boot_id':Path('/proc/sys/kernel/random/boot_id').read_text().strip(),'original_supervisor_cleanup_status':'STOP_CLEANUP_UNCONFIRMED','original_cleanup_grace_not_retroactively_confirmed':True,'new_GPU_operations':0},f,indent=2)
print('Read-only postflight matching process count',len(rows))
