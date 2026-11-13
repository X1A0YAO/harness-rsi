"""Two exact-size first-allocation probes under verified standing small-run authorization."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

BASE = Path(__file__).resolve().parent
OUT = BASE / 'execution'
PLAN = BASE / 'PLAN.json'


def dump(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False)


def main():
    plan = json.loads(PLAN.read_text())
    assert plan['source_sha256'] == hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    assert plan['numel'] == 860287488 and plan['bytes'] == 1720574976
    assert plan['max_workers'] == 2 and plan['model_loads'] == plan['training_updates'] == 0
    if len(sys.argv) == 2:
        mode = sys.argv[1]
        assert mode in ('False', 'True') and (OUT / 'started.json').exists()
        assert os.environ['PYTORCH_CUDA_ALLOC_CONF'] == f'backend:native,expandable_segments:{mode}'
        assert 'PYTORCH_ALLOC_CONF' not in os.environ
        dump(OUT / (mode + '.started.json'), {'pid': os.getpid(), 'time': time.time(), 'mode': mode})
        import faulthandler
        faulthandler.enable(all_threads=True)
        import torch
        assert torch.__version__ == '2.9.1+cu128' and torch.version.cuda == '12.8'
        assert torch.cuda.is_available()
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats()
        def snapshot():
            return {'free_total': list(torch.cuda.mem_get_info()), 'allocated': torch.cuda.memory_allocated(),
                    'reserved': torch.cuda.memory_reserved(), 'peak_allocated': torch.cuda.max_memory_allocated(),
                    'peak_reserved': torch.cuda.max_memory_reserved()}
        dump(OUT / (mode + '.before.json'), {'numel': plan['numel'], 'bytes': plan['bytes'], 'dtype': 'float16',
             'first_explicit_tensor_allocation': True, 'gpu': torch.cuda.get_device_name(0),
             'backend': torch.cuda.get_allocator_backend(), 'snapshot': snapshot()})
        try:
            tensor = torch.empty(plan['numel'], dtype=torch.float16, device='cuda:0', requires_grad=False)
            tensor.zero_()
            torch.cuda.synchronize()
            assert tensor[0].item() == tensor[-1].item() == 0
            held = snapshot()
            del tensor
            torch.cuda.empty_cache()
            dump(OUT / (mode + '.result.json'), {'status': 'PASS', 'held': held, 'released': snapshot()})
        except BaseException:
            dump(OUT / (mode + '.result.json'), {'status': 'FAIL', 'traceback': traceback.format_exc()})
            raise
        return 0
    assert len(sys.argv) == 1
    OUT.mkdir(exist_ok=False)
    dump(OUT / 'started.json', {'plan_sha256': hashlib.sha256(PLAN.read_bytes()).hexdigest(), 'time': time.time(),
         'authorization': plan['authorization'], 'inherited_allocator_variables':
         {k: os.environ.get(k) for k in ('PYTORCH_ALLOC_CONF', 'PYTORCH_CUDA_ALLOC_CONF', 'CUDA_VISIBLE_DEVICES')}})
    rows = []
    for mode in ('False', 'True'):
        env = dict(os.environ)
        env.pop('PYTORCH_ALLOC_CONF', None)
        env.update(PYTORCH_CUDA_ALLOC_CONF=f'backend:native,expandable_segments:{mode}',
                   TORCH_SHOW_CPP_STACKTRACES='1', TORCH_DISABLE_ADDR2LINE='1')
        with (OUT / (mode + '.log')).open('x') as stream:
            try:
                result = subprocess.run([sys.executable, str(Path(__file__).resolve()), mode], env=env,
                     stdout=stream, stderr=subprocess.STDOUT, timeout=240)
                code = result.returncode
            except subprocess.TimeoutExpired:
                code = 'TIMEOUT'
        rows.append({'mode': mode, 'exit_code': code})
        dump(OUT / (mode + '.exit.json'), rows[-1])
        if code == 'TIMEOUT' or (isinstance(code, int) and code < 0):
            break
    dump(OUT / 'summary.json', {'rows': rows, 'model_loads': 0, 'training_updates': 0})
    return 0 if len(rows) == 2 and all(r['exit_code'] == 0 for r in rows) else 1


if __name__ == '__main__':
    raise SystemExit(main())
