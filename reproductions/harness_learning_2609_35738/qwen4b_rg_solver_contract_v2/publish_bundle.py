"""Package all current-stage evidence without touching the previous release."""
import gzip
import json
import tarfile

from recheck import HERE
from common import ROOT, dump, read
from package import identifiers


def main():
    if not read(HERE/'EXIT.json')['model_process_exited']:
        raise RuntimeError('GPU logs are still being written')
    publication = HERE/'publication'
    publication.mkdir()
    archive = publication/'raw_evidence.tar.gz'
    top_level = {'REPORT.md', 'PLAN.md', 'CPU_GATE.json', 'SUMMARY.json', 'EXIT.json', 'RUN.log'}
    direct = sorted(p for p in HERE.iterdir() if p.is_file() and (p.name in top_level or p.suffix=='.py'))
    raw = sorted(p for p in HERE.rglob('*') if p.is_file() and
                 not any(x in ('publication','__pycache__') for x in p.relative_to(HERE).parts) and
                 p.suffix not in {'.py','.md'})
    members = {}
    with archive.open('xb') as bytes_handle, gzip.GzipFile(filename='', mode='wb', fileobj=bytes_handle, mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode='w|') as tar:
            for item in raw:
                name = item.relative_to(HERE).as_posix()
                members[name] = identifiers(item.read_bytes())
                meta = tar.gettarinfo(str(item), name)
                meta.uid = meta.gid = meta.mtime = 0
                meta.uname = meta.gname = ''
                with item.open('rb') as source:
                    tar.addfile(meta, source)
    with tarfile.open(archive) as tar:
        checked = {m.name: identifiers(tar.extractfile(m).read()) for m in tar}
    if checked != members:
        raise RuntimeError('Archive members differ from the raw files')
    snapshot = archive.read_bytes()
    parts = []
    for i, start in enumerate(range(0,len(snapshot),192*1024)):
        item = publication/f'raw_evidence.tar.gz.part{i:03d}'
        chunk = snapshot[start:start+192*1024]
        item.write_bytes(chunk)
        parts.append({'name':item.name, **identifiers(chunk)})
        direct.append(item)
    index = publication/'EVIDENCE_MANIFEST.json'
    dump(index, {'archive':identifiers(snapshot), 'parts':parts,'members':members,
                 'reconstruction':'cat raw_evidence.tar.gz.part* > raw_evidence.tar.gz'})
    direct.append(index)
    dump(publication/'UPLOAD_MANIFEST.json',
         [{'path':p.relative_to(ROOT).as_posix(), **identifiers(p.read_bytes())} for p in direct])
    print(json.dumps({'raw_evidence_files':len(members), 'direct_files':len(direct), 'parts':len(parts)}))


if __name__ == '__main__':
    main()
