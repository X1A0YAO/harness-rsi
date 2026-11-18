"""Archive immutable raw evidence and emit a manifest for isolated GitHub sync."""
import gzip
import hashlib
import json
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PUB = HERE / 'publication'
CHUNK_BYTES = 192 * 1024


def identifiers(raw):
    return {'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest(),
            'git_sha': hashlib.sha1(f'blob {len(raw)}\0'.encode() + raw).hexdigest()}


def main():
    end = json.loads((HERE / 'EXIT.json').read_text())
    if not end['model_process_exited']:
        raise RuntimeError('Runtime evidence is still being written')
    PUB.mkdir()
    inputs = [p for p in HERE.rglob('*') if p.is_file() and
              not any(part in {'publication', '__pycache__'} for part in p.relative_to(HERE).parts)]
    members = {}
    archive = PUB / 'raw_evidence.tar.gz'
    with archive.open('xb') as file, gzip.GzipFile(filename='', mode='wb', fileobj=file, mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode='w|') as tar:
            for p in sorted(inputs):
                name = p.relative_to(HERE).as_posix()
                if '/' not in name and p.suffix in {'.py', '.md'}:
                    continue
                members[name] = identifiers(p.read_bytes())
                info = tar.gettarinfo(str(p), name)
                info.uid = info.gid = 0
                info.uname = info.gname = ''
                info.mtime = 0
                with p.open('rb') as source:
                    tar.addfile(info, source)
    parts = []
    with archive.open('rb') as source:
        for index, chunk in enumerate(iter(lambda: source.read(CHUNK_BYTES), b'')):
            p = PUB / f'raw_evidence.tar.gz.part{index:03d}'
            p.write_bytes(chunk)
            parts.append({'name': p.name, **identifiers(chunk)})
    with tarfile.open(archive) as tar:
        observed = {m.name: identifiers(tar.extractfile(m).read()) for m in tar}
    if observed != members or b''.join((PUB / p['name']).read_bytes() for p in parts) != archive.read_bytes():
        raise RuntimeError('Archive round-trip failed')
    index = PUB / 'EVIDENCE_MANIFEST.json'
    index.write_text(json.dumps({'archive': identifiers(archive.read_bytes()), 'parts': parts,
            'members': members, 'reconstruction': 'cat raw_evidence.tar.gz.part* > raw_evidence.tar.gz'}, indent=2)+'\n')
    direct_names = ('PLAN.md', 'REPORT.md', 'CONFIG_v4.json', 'DATA.json', 'CPU_CHECKS_v4.json',
                    'OFFICIAL_GRADER_CHECK.log', 'SUMMARY.json', 'CONTRACT_REPLAY.json', 'RUN.log', 'EXIT.json')
    direct = [HERE / n for n in direct_names if (HERE / n).is_file()] + sorted(HERE.glob('*.py'))
    direct += [index, *(PUB / p['name'] for p in parts)]
    # Deployment provenance and the loader are required by the published experiment.
    direct += [ROOT / 'deployments/ACTIVE_MODEL.json']
    direct += [ROOT / 'deployments/qwen3_4b_bnb_v1' / name for name in
               ('load_qwen4b.py', 'download_prequant.py', 'MODEL_FILES.json', 'HUB_TREE.json', 'SMOKE.json')]
    direct += [ROOT / 'deployments/qwen3_4b_nf4_v1' / name for name in ('download_model.py', 'HUB_TREE.json')]
    descriptors = [{'path': p.relative_to(ROOT).as_posix(), **identifiers(p.read_bytes())} for p in direct]
    (PUB / 'UPLOAD_MANIFEST.json').write_text(json.dumps(descriptors, indent=2)+'\n')
    print(f'{len(members)} raw files, {len(parts)} archive parts, {len(direct)} GitHub files')


if __name__ == '__main__':
    main()
