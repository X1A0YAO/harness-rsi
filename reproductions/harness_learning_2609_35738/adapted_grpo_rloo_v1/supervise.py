"""60-minute external wall limit plus <=30s owned-process termination."""
import json,os,signal,subprocess,time
from common import B,PY,dump

def main():
    # Exclusive latch prevents retries, including when the child fails before loading.
    dump(B/'GPU_EXECUTION_LATCH.json',{'started':time.time(),'attempt':1,'max_wall_s':3600,'termination_grace_s':30})
    started=time.monotonic()
    with (B/'REAL_STDOUT.log').open('x') as out,(B/'REAL_STDERR.log').open('x') as err:
        p=subprocess.Popen([str(PY),str(B/'run_worker.py')],stdout=out,stderr=err,start_new_session=True)
        try:
            code=p.wait(timeout=3600)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid,signal.SIGTERM)
            try:p.wait(timeout=25)
            except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait(timeout=5)
            code=124
        finally:
            if p.poll() is None:
                os.killpg(p.pid,signal.SIGKILL);p.wait(timeout=5)
    dump(B/'SUPERVISION_RESULT.json',{'returncode':code,'elapsed_s':time.monotonic()-started,'owned_child_exit':p.poll() is not None,'retry':False})
    raise SystemExit(code)

if __name__=='__main__':main()
