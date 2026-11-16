"""Archive this attempt's raw evidence and weights, verify all members, split transport."""
import hashlib
import json
from pathlib import Path
import zipfile

B = Path(__file__).resolve().parent
ROOT = B.parents[1]
W = B


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def main():
    pub = B/'publication'
    pub.mkdir(exist_ok=False)
    files = [p for folder in (W/'real_execution', W/'real_supervision') for p in folder.rglob('*') if p.is_file()]
    files += [p for p in W.iterdir() if p.is_file() and p.suffix in ('.py', '.json', '.md')]
    files += [p for p in B.iterdir() if p.is_file() and p.name != 'package.log']
    files += [p for folder in (B/'cpu_execution', B/'assets') for p in folder.rglob('*') if p.is_file()]
    files = sorted(set(files))
    assert any(p.name == 'initial_adapter.pt' for p in files)
    assert any(p.name in ('failure_adapter_optimizer.pt','terminal_adapter_optimizer.pt') for p in files)
    assert not any(p.suffix == '.safetensors' or p.name in ('.env', 'credentials') for p in files)
    records = []
    archive = pub/'COMPLETE_ATTEMPT_LOGS_AND_ADAPTERS.zip'
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in files:
            raw = p.read_bytes()
            name = p.relative_to(ROOT).as_posix()
            records.append({'path': name, 'bytes': len(raw), 'sha256': sha(raw)})
            z.writestr(name, raw)
    raw = archive.read_bytes()
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None and len(z.infolist()) == len(records)
        for r in records:
            assert sha(z.read(r['path'])) == r['sha256']
    parts = []
    for i, start in enumerate(range(0, len(raw), 262144)):
        block = raw[start:start+262144]
        p = pub/f'ATTEMPT.part{i:03d}.bin'
        with p.open('xb') as f:
            f.write(block)
        parts.append({'path': p.name, 'bytes': len(block), 'sha256': sha(block)})
    assert b''.join((pub/r['path']).read_bytes() for r in parts) == raw
    with (pub/'ARCHIVE.json').open('x') as f:
        json.dump({'archive_bytes': len(raw), 'archive_sha256': sha(raw), 'members': records, 'parts': parts,
                   'all_members_and_parts_verified': True, 'includes_initial_and_terminal_or_failure_adapter_optimizer': True,
                   'base_model_cache_credentials_excluded': True, 'original_files_preserved': True,
                   'worker_context_files_are_existing_CPU_evidence_not_new_experiments': True,
                   'restore': 'Use finite_menu_training_worker_20261115_v2/reassemble_cpu_logs.py publication --out NEW.zip'}, f, indent=2)
    total = sum(p.stat().st_size for p in B.rglob('*') if p.is_file())
    assert total <= 512*1024**2
    print(json.dumps({'archive_bytes': len(raw), 'members': len(records), 'parts': len(parts),
                      'total_attempt_artifact_bytes_including_archive_and_transport': total, 'verified': True}))


if __name__ == '__main__':
    main()
