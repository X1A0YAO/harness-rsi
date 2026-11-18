"""Supervise each independently resource-bounded GPU stage."""
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'adapted_grpo_rloo_v1'))
from common import dump, read


def main():
    stage=sys.argv[1]
    limit=read(HERE/'FROZEN.json')['budgets'][stage]['wall_seconds']
    started=time.monotonic()
    with (HERE/(stage.upper()+'.log')).open('x') as log:
        proc=subprocess.Popen([sys.executable,'-u',str(HERE/'experiment_bootstrap.py'),stage],
                              stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            status=proc.wait(timeout=limit)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid,signal.SIGTERM)
            try:
                proc.wait(timeout=25)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGKILL)
                proc.wait(timeout=5)
            status=124
    dump(HERE/(stage.upper()+'_EXIT.json'),{'exit_code':status,'elapsed_seconds':time.monotonic()-started,
                                          'model_process_exited':proc.poll() is not None})
    raise SystemExit(status)


if __name__=='__main__':
    main()
