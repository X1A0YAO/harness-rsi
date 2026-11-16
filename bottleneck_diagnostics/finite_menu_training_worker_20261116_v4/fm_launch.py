"""One globally bounded attempt, fresh admission, owned cleanup, bounded closeout."""
import argparse
import os
import signal
import time
import traceback
from pathlib import Path

from fm_common import B, ROOT, CAPS, STATUS, authority, digest, read, save, setup


def run(scope_path, auth_path):
    scope = authority(scope_path, auth_path)
    reservation = read(B/'REAL_RESERVATION.json')
    if reservation['scope_sha256'] != digest(scope):
        raise PermissionError('One-attempt reservation binding')
    started = reservation['started_unix']
    remaining = started+CAPS['wall_seconds']-time.time()
    if remaining <= 15 or started > time.time()+1:
        raise RuntimeError('Expired/invalid global admission clock')
    deadline = time.monotonic()+remaining
    worker_deadline = deadline-15
    out, sup = Path(scope['out']), Path(scope['supervision_out'])
    if out.exists() or sup.exists():
        raise RuntimeError('Existing output; no retry')
    save(B/'REAL_LAUNCH_ATTEMPT.json', {'attempt': 1, 'pid': os.getpid(), 'scope_sha256': digest(scope)})
    setup()
    from supervision import supervise, host_snapshot
    from closeout import local_artifact_check, finalize
    def interrupted(sig, frame):
        raise RuntimeError('External launcher interruption')
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    def telemetry(timeout):
        local_artifact_check((out, sup), CAPS['artifact_bytes'])
        return host_snapshot(timeout=timeout)
    command = ['/usr/bin/env', 'CUDA_VISIBLE_DEVICES=0', str(ROOT/'.venv-round1/bin/python'), '-B', '-u', str(B/'fm_worker.py'),
               '--scope', str(scope_path), '--authorization', str(auth_path), '--deadline', str(worker_deadline)]
    status = supervise(command, sup, telemetry, timeout_seconds=max(.001, worker_deadline-time.monotonic()),
                       interval=5, cleanup_cap=10)
    final = finalize(supervisor=status, worker_path=out/'worker_summary.json', expected_status=STATUS,
      scope_sha256=digest(scope), mode='REAL', deadline=deadline, directories=(out, sup),
      artifact_limit=CAPS['artifact_bytes'], summary_path=sup/'controller_summary.json',
      snapshot_path=sup/'final_memory.json', host_query=host_snapshot)
    save(B/'REAL_EXIT.json', {'status': final['status'], 'global_elapsed_seconds': time.time()-started,
      'cleanup_cap_seconds': 10, 'maximum_authorized_cleanup_seconds': CAPS['cleanup_seconds'], 'retries': 0})
    return 0 if final['status'] == 'COMPLETE' else 1


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--scope', default=str(B/'DRAFT_SCOPE.json'))
    p.add_argument('--authorization', default=str(B/'AUTHORIZATION_PENDING.json'))
    a = p.parse_args()
    try:
        raise SystemExit(run(a.scope, a.authorization))
    except PermissionError:
        traceback.print_exc()
        raise SystemExit(1)  # Denied authorization creates no launch or model artifact.
    except Exception as exc:
        if not (B/'LAUNCH_FAILURE.json').exists():
            save(B/'LAUNCH_FAILURE.json', {'status': 'STOP_NO_RETRY', 'error': repr(exc), 'traceback': traceback.format_exc()})
        raise
