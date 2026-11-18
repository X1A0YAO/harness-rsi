"""Own the worker and its hard wall limit. Prior data remain untouched."""
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "adapted_grpo_rloo_v1"))
from common import dump, read

def main():
    cap = read(HERE / "CONFIG.json")["caps"]["wall_seconds"]
    start = time.monotonic()
    dump(HERE / "LAUNCH.json", {"max_seconds": cap, "started_unixtime": time.time()})
    with (HERE / "RUN.log").open("x") as log:
        worker = subprocess.Popen([sys.executable, "-u", str(HERE / "run.py")],
                                  stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = worker.wait(timeout=cap)
        except subprocess.TimeoutExpired:
            os.killpg(worker.pid, signal.SIGTERM)
            try:
                worker.wait(timeout=25)
            except subprocess.TimeoutExpired:
                os.killpg(worker.pid, signal.SIGKILL)
                worker.wait(timeout=5)
            code = 124
    dump(HERE / "EXIT.json", {"code": code, "elapsed_seconds": time.monotonic()-start, "model_process_exited": True})
    raise SystemExit(code)

if __name__ == "__main__":
    main()

