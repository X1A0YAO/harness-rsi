"""One shared close deadline; owns only the subprocess session created by RPC."""
import os,signal,subprocess,time
from runner_base import RPC as BaseRPC
class RPC(BaseRPC):
    def close(self):
        started=time.monotonic();deadline=getattr(self,'cleanup_deadline',started+8)
        def remaining(reserve=0):return max(.02,deadline-time.monotonic()-reserve)
        if self.proc.poll() is None:
            try:self.proc.stdin.close()
            except OSError:pass
            try:self.proc.wait(timeout=min(3,remaining(.4)))
            except subprocess.TimeoutExpired:
                if self.proc.poll() is None:
                    try:os.killpg(self.proc.pid,signal.SIGTERM)
                    except ProcessLookupError:pass
                try:self.proc.wait(timeout=min(1,remaining(.2)))
                except subprocess.TimeoutExpired:
                    if self.proc.poll() is None:
                        try:os.killpg(self.proc.pid,signal.SIGKILL)
                        except ProcessLookupError:pass
                    try:self.proc.wait(timeout=remaining())
                    except subprocess.TimeoutExpired:pass
        result={'exit_code':self.proc.poll(),'cleanup_confirmed':self.proc.poll() is not None,'cleanup_seconds':time.monotonic()-started}
        self.sel.close();self.stderr.close();self.other.close();return result
