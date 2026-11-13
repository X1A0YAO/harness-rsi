"""Approval-gated minimal allocation contrast. No model imports or training."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

BASE = Path(__file__).resolve().parent
PLAN = BASE / 'PLAN.json'
OUT = BASE / 'execution'
SIZES = (65536, 64 * 1024**2, 1640 * 1024**2)
MODES = ('False', 'True')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    with Path(path).open('x', encoding='utf-8') as f:
        json.dump(value, f, indent=2, allow_nan=False)


def validate(record):
    plan = json.loads(PLAN.read_text())
    assert plan['sizes_bytes'] == list(SIZES) and plan['modes'] == list(MODES)
    assert plan['model_loads'] == plan['training_updates'] == 0
    assert all(sha(BASE / p) == h for p, h in plan['source_sha256'].items())
    if record.get('approved') is not True or record.get('plan_sha256') != sha(PLAN):
        raise PermissionError('Separate explicit approval of this allocation-only plan required')
    if not record.get('human_message_reference'):
        raise PermissionError('Missing human approval reference')
    return plan


def worker(mode):
    expected = f'backend:native,expandable_segments:{mode}'
    assert os.environ.get('PYTORCH_CUDA_ALLOC_CONF') == expected
    assert 'PYTORCH_ALLOC_CONF' not in os.environ
    dump(OUT / (mode + '.started.json'), {'time': time.time(), 'pid': os.getpid(), 'config': expected})
    import faulthandler
    faulthandler.enable(all_threads=True)
    import torch
    assert torch.__version__ == '2.9.1+cu128' and torch.version.cuda == '12.8'
    assert torch.cuda.is_available()
    torch.cuda.init()
    assert torch.cuda.get_allocator_backend() == 'native'
    torch.cuda.reset_peak_memory_stats()
    def snapshot():
        return {'free_total_bytes': list(torch.cuda.mem_get_info()),
                'allocated_bytes': torch.cuda.memory_allocated(), 'reserved_bytes': torch.cuda.memory_reserved(),
                'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                'peak_reserved_bytes': torch.cuda.max_memory_reserved()}
    def event(value):
        with (OUT / (mode + '.jsonl')).open('a') as f:
            f.write(json.dumps(value, allow_nan=False) + '\n')
    event({'event': 'environment', 'torch': torch.__version__, 'cuda': torch.version.cuda,
           'gpu': torch.cuda.get_device_name(0), 'git_version': torch.version.git_version,
           'config': expected, 'allocator_backend': torch.cuda.get_allocator_backend(), 'snapshot': snapshot()})
    for size in SIZES:
        event({'event': 'before_allocation', 'requested_bytes': size, 'snapshot': snapshot()})
        started = time.monotonic()
        try:
            tensor = torch.empty(size, dtype=torch.uint8, device='cuda')
            tensor.zero_()
            torch.cuda.synchronize()
            assert tensor[0].item() == tensor[-1].item() == 0
            event({'event': 'allocation_write_pass', 'requested_bytes': size,
                   'seconds': time.monotonic() - started, 'snapshot': snapshot()})
            del tensor
            torch.cuda.empty_cache()
            event({'event': 'released', 'requested_bytes': size, 'snapshot': snapshot()})
        except Exception:
            event({'event': 'failure', 'requested_bytes': size, 'traceback': traceback.format_exc()})
            # Preserve first exception; do not run more sizes in this process.
            raise
    dump(OUT / (mode + '.summary.json'), {'status': 'PASS_ALLOCATION_ONLY', 'sizes_bytes': list(SIZES),
         'model_loads': 0, 'training_updates': 0, 'final_snapshot': snapshot()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--approval-file', required=True)
    parser.add_argument('--worker', choices=MODES)
    args = parser.parse_args()
    approval_path = Path(args.approval_file).resolve()
    validate(json.loads(approval_path.read_text()))
    if args.worker:
        assert (OUT / 'admission.json').exists()
        worker(args.worker)
        return 0
    OUT.mkdir(exist_ok=False)
    names = ('PYTORCH_ALLOC_CONF', 'PYTORCH_CUDA_ALLOC_CONF', 'CUDA_VISIBLE_DEVICES')
    dump(OUT / 'admission.json', {'plan_sha256': sha(PLAN), 'approval_sha256': sha(approval_path),
         'inherited_allocator_variables': {k: os.environ.get(k) for k in names}})
    results = []
    for mode in MODES:
        env = os.environ.copy()
        env.pop('PYTORCH_ALLOC_CONF', None)
        env['PYTORCH_CUDA_ALLOC_CONF'] = f'backend:native,expandable_segments:{mode}'
        env['TORCH_SHOW_CPP_STACKTRACES'] = '1'
        env['TORCH_DISABLE_ADDR2LINE'] = '1'
        with (OUT / (mode + '.log')).open('x') as f:
            try:
                result = subprocess.run([sys.executable, str(Path(__file__).resolve()), '--approval-file',
                    str(approval_path), '--worker', mode], env=env, stdout=f, stderr=subprocess.STDOUT, timeout=240)
                code = result.returncode
            except subprocess.TimeoutExpired:
                code = 'TIMEOUT'
        results.append({'expandable_segments': mode, 'exit_code': code})
        dump(OUT / (mode + '.exit.json'), results[-1])
        if code == 'TIMEOUT' or (isinstance(code, int) and code < 0):
            break
    dump(OUT / 'summary.json', {'status': 'ALLOCATION_DIAGNOSTIC_ENDED', 'arms': results,
         'model_loads': 0, 'training_updates': 0,
         'interpretation': 'Two fresh processes, fixed order, no repeated runs; not a model-fit or causal driver diagnosis.'})
    return 0 if len(results) == 2 and all(r['exit_code'] == 0 for r in results) else 1


if __name__ == '__main__':
    raise SystemExit(main())
