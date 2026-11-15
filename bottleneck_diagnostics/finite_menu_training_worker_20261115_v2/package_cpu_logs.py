"""Archive immutable CPU logs into verified small GitHub transport parts."""
import hashlib
import json
from pathlib import Path
import zipfile

B = Path(__file__).resolve().parent


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def main():
    for version in (1, 2):
        folder = B.parent/f'finite_menu_training_worker_20261115_v{version}'
        output = folder/'publication'
        output.mkdir(exist_ok=False)
        files = sorted(p for p in (folder/'cpu_execution').rglob('*') if p.is_file())
        archive = output/'COMPLETE_CPU_LOGS.zip'
        records = []
        with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
            for p in files:
                raw, name = p.read_bytes(), str(p.relative_to(folder))
                records.append({'path': name, 'bytes': len(raw), 'sha256': sha(raw)})
                z.writestr(name, raw)
        raw = archive.read_bytes()
        with zipfile.ZipFile(archive) as z:
            assert z.testzip() is None
            assert len(z.infolist()) == len(records)
            for record in records:
                assert sha(z.read(record['path'])) == record['sha256']
        parts = []
        for index, start in enumerate(range(0, len(raw), 262144)):
            value = raw[start:start+262144]
            path = output/f'CPU_LOGS.part{index:03d}.bin'
            with path.open('xb') as f: f.write(value)
            parts.append({'path': path.name, 'bytes': len(value), 'sha256': sha(value)})
        assert b''.join((output/record['path']).read_bytes() for record in parts) == raw
        manifest = {'archive_sha256': sha(raw), 'archive_bytes': len(raw), 'members': records,
                    'parts': parts, 'original_CPU_files_preserved': True, 'all_members_and_parts_verified': True,
                    'note': 'Full local zip excluded from publication; concatenate parts to recover exactly'}
        with (output/'ARCHIVE.json').open('x') as f: json.dump(manifest, f, indent=2)
        print(json.dumps({'version': version, 'files': len(files), 'archive_bytes': len(raw), 'parts': len(parts), 'verified': True}))


if __name__ == '__main__':
    main()
