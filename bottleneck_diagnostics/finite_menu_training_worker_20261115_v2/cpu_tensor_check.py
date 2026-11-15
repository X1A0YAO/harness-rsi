"""CPU runtime-byte utility checks, independent struct oracle, zero parameter updates."""
import hashlib
import json
import os
from pathlib import Path
import resource
import struct
import sys
import time

from fm_tensor import update_tensor_hash

B = Path(__file__).resolve().parent
START = time.monotonic()


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    import torch
    torch.set_num_threads(1)
    torch.cuda._lazy_init = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError('CUDA forbidden'))
    torch.optim.Optimizer.__init__ = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError('Optimizer forbidden'))
    torch.load = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError('Model weights forbidden'))
    from fm_common import save, sha
    check_results = []
    def check(name, value, expected, chunks):
        for chunk in chunks:
            h = hashlib.sha256()
            update_tensor_hash(h, value, chunk)
            assert h.hexdigest() == hashlib.sha256(expected).hexdigest(), name
        check_results.append({'name': name, 'chunk_sizes': chunks, 'sha256': hashlib.sha256(expected).hexdigest()})
    check('rank0_float32', torch.tensor(1.5, dtype=torch.float32), struct.pack('<f', 1.5), [1, 3, 4, 1024])
    check('rank0_float64', torch.tensor(-2.5, dtype=torch.float64), struct.pack('<d', -2.5), [1, 8, 1024])
    check('rank0_int64', torch.tensor(42, dtype=torch.int64), struct.pack('<q', 42), [1, 8])
    check('rank0_bool', torch.tensor(True), b'\x01', [1, 8])
    bf16 = struct.pack('<H', struct.unpack('<I', struct.pack('<f', 1.5))[0] >> 16)
    check('rank0_bfloat16', torch.tensor(1.5, dtype=torch.bfloat16), bf16, [1, 2, 8])
    check('rank0_float16', torch.tensor(-.5, dtype=torch.float16), struct.pack('<e', -.5), [1, 2, 8])
    matrix = torch.tensor([[1., 2.], [3., 4.]], dtype=torch.float32).t()
    assert not matrix.is_contiguous()
    check('noncontiguous_row_major_export', matrix, struct.pack('<4f', 1., 3., 2., 4.), [1, 5, 64])
    check('empty_tensor', torch.empty(0, dtype=torch.float32), b'', [1, 4])
    leaf = torch.tensor([1., 2.], dtype=torch.float32, requires_grad=True)
    check('detach_does_not_mutate_or_accumulate_grad', leaf, struct.pack('<2f', 1., 2.), [1, 8])
    assert leaf.grad is None and leaf.requires_grad and leaf.tolist() == [1., 2.]
    try:
        update_tensor_hash(hashlib.sha256(), leaf, 0)
    except ValueError:
        pass
    else:
        raise AssertionError('Invalid chunk size accepted')
    assert not torch.cuda.is_initialized()
    assert not any(x in sys.modules for x in ('transformers', 'peft', 'bitsandbytes'))
    elapsed, peak = time.monotonic()-START, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    assert elapsed <= 120 and peak <= 768*1024
    result = {'status': 'PASS_CPU_RUNTIME_TENSOR_BYTES_NOT_NF4', 'cases': check_results, 'case_count': len(check_results),
      'source_sha256': {'fm_tensor.py': sha(B/'fm_tensor.py'), 'cpu_tensor_check.py': sha(Path(__file__))},
      'Torch_version': torch.__version__, 'model_loads': 0, 'GPU_operations': 0, 'backwards': 0,
      'parameter_updates': 0, 'optimizers': 0, 'elapsed_seconds': elapsed, 'peak_RSS_KiB': peak}
    save(B/'CPU_TENSOR_RESULTS.json', result)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
