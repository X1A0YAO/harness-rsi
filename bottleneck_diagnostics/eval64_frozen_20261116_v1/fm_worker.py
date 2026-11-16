"""Explicitly approved REAL entry; CPU fixture seam is not exposed on its CLI."""
import argparse
import signal
import time
import traceback
from pathlib import Path

from fm_common import B, STATUS, authority, digest, fixture_scope, read, save


def run(scope_path, auth_path, deadline, *, context_factory=None, _cpu_fixture=False):
    scope = fixture_scope(read(scope_path)) if _cpu_fixture else authority(scope_path, auth_path)
    if context_factory is not None and not _cpu_fixture:
        raise PermissionError('No injected context in REAL entry')
    if time.monotonic() >= deadline:
        raise RuntimeError('Deadline expired before worker output/model import')
    out = Path(scope['out'])
    out.mkdir(exist_ok=False)
    save(out/'WORKER_ATTEMPT.json', {'mode': scope['mode'], 'scope_sha256': digest(scope), 'attempt': 1})
    ctx = None
    try:
        if context_factory is None:
            if _cpu_fixture:
                raise PermissionError('CPU fixture needs an explicit CPU-only factory')
            from fm_runtime import load_context
            context_factory = load_context
        ctx = context_factory(out, deadline)
        if ctx.kind != scope['mode']:
            raise PermissionError('Context mode mismatch')
        from fm_engine import execute
        result = execute(ctx, out, deadline)
        save(out/'worker_summary.json', {'status': STATUS, 'source_scope_sha256': digest(scope),
             'mode': ctx.kind, 'experiment': result, 'runtime_attempts': ctx.attempts,
             'actual_model_updates': result['updates'] if ctx.kind == 'REAL' else 0,
             'CPU_virtual_optimizer_callbacks': result['updates'] if ctx.kind == 'CPU_FIXTURE' else 0})
        return result
    except BaseException as exc:
        phase = None
        ledger = getattr(ctx, 'phase_ledger', None)
        if ledger is not None:
            phase = {'used': ledger.used, 'reserved': ledger.reserved, 'ticket': ledger.ticket}
            try:
                ledger.fail()
            except BaseException:
                pass
        checkpoint = None
        if ctx is not None:
            try:
                checkpoint = ctx.save_failure_checkpoint()
            except BaseException as checkpoint_error:
                checkpoint = {'saved': False, 'error': repr(checkpoint_error), 'no_retry': True}
        save(out/'worker_failure.json', {'status': 'STOP_NO_RETRY', 'error': repr(exc),
             'traceback': traceback.format_exc(), 'mode': scope['mode'],
             'failure_checkpoint': checkpoint,
             'phase_ledger': phase,
             'counters': None if ctx is None else ctx.counter.values,
             'runtime_attempts': None if ctx is None else ctx.attempts})
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--scope', default=str(B/'DRAFT_SCOPE.json'))
    parser.add_argument('--authorization', default=str(B/'AUTHORIZATION_PENDING.json'))
    parser.add_argument('--deadline', type=float, required=True)
    args = parser.parse_args()
    def interrupted(sig, frame):
        raise RuntimeError('External worker termination')
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    run(args.scope, args.authorization, args.deadline)


if __name__ == '__main__':
    main()
