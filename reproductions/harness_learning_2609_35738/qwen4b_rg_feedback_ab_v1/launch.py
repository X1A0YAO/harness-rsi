"""Own one worker process and enforce a 25-minute wall limit."""
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "adapted_grpo_rloo_v1"))
from common import dump

def main():
    start = time.monotonic()
    with (HERE / "RUN.log").open("x") as log:
        proc = subprocess.Popen([sys.executable, "-u", str(HERE/"feedback_run.py"), "--gpu"],
                                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            status = proc.wait(timeout=1500)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=25)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=5)
            status = 124
    dump(HERE / "EXIT.json", {"exit_code": status, "elapsed_seconds": time.monotonic()-start,
                             "model_process_exited": proc.poll() is not None})
    raise SystemExit(status)

if __name__ == "__main__":
    main()
