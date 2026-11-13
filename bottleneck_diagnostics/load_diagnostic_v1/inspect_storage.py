"""Inspect checkpoint headers/index by ordinary reads; no tensor/GPU imports."""
import hashlib
import importlib.metadata
import json
import math
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = Path(__file__).resolve().parent
REVISION = '70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'
SNAPSHOT = ROOT / '.cache-round1/huggingface/hub/models--Qwen--Qwen3-1.7B/snapshots' / REVISION


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    index = json.loads((SNAPSHOT / 'model.safetensors.index.json').read_text())
    shard_names = sorted(set(index['weight_map'].values()))
    dtype_bytes = {'BF16': 2, 'F16': 2, 'F32': 4, 'F64': 8, 'I64': 8, 'I32': 4, 'I16': 2, 'I8': 1, 'U8': 1, 'BOOL': 1}
    records, actual_map, total_bytes = [], {}, 0
    for name in shard_names:
        path = SNAPSHOT / name
        with path.open('rb') as stream:
            size = struct.unpack('<Q', stream.read(8))[0]
            assert 0 < size < 100_000_000
            header = json.loads(stream.read(size))
        intervals = []
        for key, tensor in header.items():
            if key == '__metadata__':
                continue
            assert key not in actual_map
            actual_map[key] = name
            start, end = tensor['data_offsets']
            assert 0 <= start <= end
            assert end - start == math.prod(tensor['shape']) * dtype_bytes[tensor['dtype']]
            intervals.append((start, end))
        intervals.sort()
        assert intervals[0][0] == 0
        assert all(a[1] == b[0] for a, b in zip(intervals, intervals[1:]))
        assert path.stat().st_size == 8 + size + intervals[-1][1]
        total_bytes += intervals[-1][1]
        records.append({'name': name, 'target_blob': path.resolve().name,
                        'header_bytes': size, 'file_bytes': path.stat().st_size,
                        'tensor_count': len(intervals), 'data_bytes': intervals[-1][1],
                        'dtype_set': sorted({v['dtype'] for k, v in header.items() if k != '__metadata__'})})
    assert actual_map == index['weight_map']
    assert total_bytes == index['metadata']['total_size']
    packages = {name: importlib.metadata.version(name) for name in
                ('torch', 'transformers', 'safetensors', 'peft', 'bitsandbytes', 'accelerate')}
    source = ROOT / '.venv-round1/lib/python3.10/site-packages/transformers/modeling_utils.py'
    text = source.read_text()
    start = text.index('def load_state_dict(')
    excerpt = text[start:text.index('    # Fallback to torch.load', start)]
    with (BASE / 'local_loader_excerpt.txt').open('x') as stream:
        stream.write(excerpt)
    result = {'status': 'PASS_STRUCTURE_ONLY', 'revision': REVISION, 'python': sys.version,
              'packages': packages, 'tensor_count': len(actual_map), 'data_bytes': total_bytes,
              'shards': records, 'tensor_index_agrees': True, 'contiguous_data_and_bounds_agree': True,
              'torch_imported': 'torch' in sys.modules, 'model_load_attempts': 0,
              'mmap_attempts': 0, 'optimizer_updates': 0,
              'loader_source_sha256': sha(source), 'index_sha256': sha(SNAPSHOT / 'model.safetensors.index.json'),
              'limitation': 'Header/index checks and installed-version inspection only; not mmap or tensor loading validation.'}
    with (BASE / 'STORAGE_PREFLIGHT.json').open('x') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
