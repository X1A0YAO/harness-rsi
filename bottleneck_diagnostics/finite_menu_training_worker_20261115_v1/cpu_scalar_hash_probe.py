"""A CPU tensor-byte corner case found in source review, not a model diagnostic."""
import json
import os
from pathlib import Path
import resource
import time

start = time.monotonic()
assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
import torch
torch.set_num_threads(1)
torch.cuda._lazy_init = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError('CUDA forbidden'))
scalar = torch.tensor(1.5, dtype=torch.float32, device='cpu')
try:
    scalar.detach().contiguous().view(torch.uint8).flatten()
except RuntimeError as exc:
    result = {'status': 'CONFIRMED_CPU_SCALAR_DTYPE_VIEW_CORNER_CASE', 'error': str(exc),
              'model_loads': 0, 'GPU_operations': 0, 'updates': 0,
              'elapsed_seconds': time.monotonic()-start,
              'peak_RSS_KiB': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
else:
    result = {'status': 'NOT_REPRODUCED', 'model_loads': 0, 'GPU_operations': 0, 'updates': 0}
assert result.get('peak_RSS_KiB', 0) <= 768*1024 and time.monotonic()-start <= 120
with (Path(__file__).resolve().parent/'CPU_SCALAR_HASH_PROBE.json').open('x') as out:
    json.dump(result, out, indent=2)
print(json.dumps(result))
