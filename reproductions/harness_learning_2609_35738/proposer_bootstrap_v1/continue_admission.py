"""Use the remaining teacher-stage allowance after a pre-load denial."""
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'adapted_grpo_rloo_v1'))
from common import dump,read


def main():
    failed=read(HERE/'TEACHER_EXIT.json')
    detail=read(HERE/'teacher/FAILURE.json')['traceback']
    events=[json.loads(x) for x in (HERE/'teacher/COUNTERS.jsonl').read_text().splitlines()]
    if (failed['exit_code']!=1 or not failed['model_process_exited'] or
        'Load admission failed:' not in detail or len(events)!=1 or events[0]['counter']!='model_loads' or
        (HERE/'teacher/ADMISSION.json').exists() or (HERE/'REQUESTS.json').exists()):
        raise RuntimeError('Continuation requires a denial before any CUDA load')
    prior=HERE/'teacher_admission_denied'
    prior.mkdir()
    remain=math.floor(read(HERE/'FROZEN.json')['budgets']['teacher']['wall_seconds']-failed['elapsed_seconds'])
    for n in ('TEACHER_EXIT.json','TEACHER.log','teacher'):
        target=(HERE/n).resolve(strict=True)
        if target.parent!=HERE or target.name!=n:
            raise RuntimeError('Evidence path moved outside this experiment')
        target.rename(prior/n)
    start=time.monotonic()
    with (HERE/'TEACHER.log').open('x') as log:
        proc=subprocess.Popen([sys.executable,'-u',str(HERE/'experiment_bootstrap.py'),'teacher'],
                              stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            rc=proc.wait(timeout=remain)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid,signal.SIGTERM)
            try:
                proc.wait(timeout=25)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGKILL)
                proc.wait(timeout=5)
            rc=124
    dump(HERE/'TEACHER_EXIT.json',{'exit_code':rc,'elapsed_seconds':time.monotonic()-start,
                   'model_process_exited':proc.poll() is not None,
                   'prior_admission_wall_seconds':failed['elapsed_seconds'],'remaining_budget_seconds':remain})
    raise SystemExit(rc)


if __name__=='__main__':
    main()
