"""Proposed bounded load-only diagnostic. Execution requires separate human approval."""
import argparse
import faulthandler
import hashlib
import json
import mmap
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
PLAN = BASE / 'PLAN.json'
OUT = BASE / 'execution'
REVISION = '70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'
SOURCE = ROOT / '.cache-round1/huggingface/hub/models--Qwen--Qwen3-1.7B/snapshots' / REVISION
NATIVE = Path('/home/lxy/harness-rsi-load-probe-v1/model')
MODES = ('buffered_original', 'mmap_original', 'mmap_native', 'gpu_native')


def digest(path, mapped=False):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        if mapped:
            with mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as view:
                for offset in range(0, len(view), 4 * 1024 * 1024):
                    h.update(view[offset:offset + 4 * 1024 * 1024])
        else:
            for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
                h.update(block)
    return h.hexdigest()


def dump(path, data):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)


def check(approval_file):
    plan = json.loads(PLAN.read_text())
    assert plan['max_model_loads'] == 1 and plan['max_optimizer_updates'] == 0
    assert plan['max_model_forward_pairs'] == 8 and plan['timeout_seconds'] == 900
    assert all(digest(ROOT / p) == h for p, h in plan['sources'].items())
    record = json.loads(Path(approval_file).read_text())
    if record.get('approved') is not True or record.get('plan_sha256') != digest(PLAN):
        raise PermissionError('New load-only approval for this exact plan is required')
    if not record.get('human_message_reference'):
        raise PermissionError('Missing explicit human approval reference')
    return plan


def worker(mode, plan):
    # Exclusive marker prevents repeating any worker even after a native fatal signal.
    dump(OUT / (mode + '.started.json'), {'mode': mode, 'pid': os.getpid(), 'time': time.time()})
    faulthandler.enable(all_threads=True)
    if mode != 'gpu_native':
        snapshot = NATIVE if mode == 'mmap_native' else SOURCE
        result = []
        for item in plan['files']:
            path = snapshot / item['name']
            value = digest(path, mapped=mode.startswith('mmap'))
            assert path.stat().st_size == item['bytes'] and value == item['sha256']
            result.append({'name': item['name'], 'sha256': value})
        dump(OUT / (mode + '.json'), {'status': 'PASS', 'files': result, 'torch_imported': False})
        return
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
        HF_HUB_DISABLE_IMPLICIT_TOKEN='1', HF_HUB_DISABLE_TELEMETRY='1',
        TOKENIZERS_PARALLELISM='false', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
        CUBLAS_WORKSPACE_CONFIG=':4096:8')
    sys.path.insert(0, str(ROOT))
    import importlib.metadata
    versions = {p: importlib.metadata.version(p) for p in plan['versions']}
    assert versions == plan['versions']
    import torch
    import harness_rsi_4060_smoke as original
    from bottleneck_diagnostics.objectives import STATES, summarize
    assert torch.cuda.is_available()
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    dump(OUT / 'environment_before_load.json', {'versions': versions,
         'gpu': torch.cuda.get_device_name(0), 'cuda_runtime': torch.version.cuda,
         'gpu_free_total_bytes': torch.cuda.mem_get_info(), 'model_path': str(NATIVE),
         'kernel': os.uname().release, 'python': sys.version})
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    model, tokenizer = original.init_model(str(NATIVE), 8, None)
    assert getattr(model, 'is_loaded_in_4bit', False)
    assert all(p.is_cuda for p in model.parameters())
    ids = original.action_ids(tokenizer)
    assert ids == [15, 16]
    model.eval()
    with torch.no_grad():
        probs = [[original.choice_logits(model, tokenizer, s, j, ids).double().softmax(-1).cpu().tolist()
                  for j in (0, 1)] for s in STATES]
    result = summarize(probs)
    assert abs(result['J'] - .07467462021197377) <= 1e-5
    dump(OUT / 'gpu_native.json', {'status': 'PASS_LOAD_AND_INITIAL_POLICY_ONLY', 'result': result,
         'forward_pairs': 8, 'monitor_reward_enumerations': 16, 'optimizer_updates': 0,
         'model_loads': 1, 'seconds_load_and_monitor': time.monotonic() - started,
         'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
         'peak_reserved_bytes': torch.cuda.max_memory_reserved()})


def parent(plan, approval_file):
    OUT.mkdir(exist_ok=False)
    assert not NATIVE.parent.exists(), 'Native copy target already exists; no overwrite or reuse'
    fs = subprocess.check_output(['findmnt', '-T', str(NATIVE.parent.parent), '-n', '-o', 'FSTYPE'], text=True).strip()
    assert fs == 'ext4', fs
    assert shutil.disk_usage(NATIVE.parent.parent).free >= 8 * 1024**3
    dump(OUT / 'admission.json', {'plan_sha256': digest(PLAN), 'approval_sha256': digest(approval_file),
                                'native_filesystem': fs, 'time': time.time()})
    started = time.monotonic()
    statuses = []

    def execute(mode):
        remaining = min(420, max(1, 880 - (time.monotonic() - started)))
        with (OUT / (mode + '.log')).open('x') as stream:
            try:
                result = subprocess.run([sys.executable, str(Path(__file__).resolve()),
                    '--approval-file', str(Path(approval_file).resolve()), '--worker', mode],
                    stdout=stream, stderr=subprocess.STDOUT, timeout=remaining)
                status = result.returncode
            except subprocess.TimeoutExpired:
                status = 'TIMEOUT_KILLED'
        statuses.append({'mode': mode, 'exit_code': status, 'elapsed_total_seconds': time.monotonic() - started})
        dump(OUT / (mode + '.exit.json'), statuses[-1])
        return status == 0

    if not execute('buffered_original'):
        dump(OUT / 'summary.json', {'status': 'STOP_BUFFERED_FAILURE', 'workers': statuses})
        return 1
    original_mmap_ok = execute('mmap_original')
    # A failed original mmap is the deliberately isolated diagnostic contrast.
    # It never triggers a second original probe, but allows the one native-copy contrast.
    NATIVE.mkdir(parents=True, exist_ok=False)
    for item in plan['files']:
        shutil.copyfile(SOURCE / item['name'], NATIVE / item['name'])
        assert digest(NATIVE / item['name']) == item['sha256']
    dump(OUT / 'copy.json', {'status': 'VERIFIED', 'bytes': sum(f['bytes'] for f in plan['files']),
                            'files': plan['files'], 'target': str(NATIVE)})
    if not execute('mmap_native'):
        dump(OUT / 'summary.json', {'status': 'STOP_NATIVE_MMAP_FAILURE', 'workers': statuses})
        return 1
    gpu_ok = execute('gpu_native')
    dump(OUT / 'summary.json', {'status': 'PASS_LOAD_ONLY' if gpu_ok else 'STOP_GPU_LOAD_FAILURE',
         'original_mmap_passed': original_mmap_ok, 'workers': statuses, 'optimizer_updates': 0,
         'limitation': 'One sequence only; a successful native load does not establish the prior crash root cause.'})
    return 0 if gpu_ok else 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--approval-file', required=True)
    parser.add_argument('--worker', choices=MODES)
    args = parser.parse_args()
    plan = check(args.approval_file)
    if args.worker:
        assert (OUT / 'admission.json').exists()
        worker(args.worker, plan)
        return 0
    return parent(plan, args.approval_file)


if __name__ == '__main__':
    raise SystemExit(main())
