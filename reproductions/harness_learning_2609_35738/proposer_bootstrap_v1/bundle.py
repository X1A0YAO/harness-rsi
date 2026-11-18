"""Archive report evidence while leaving the binary LoRA checkpoint in the workspace."""
import gzip
import json
import sys
import tarfile
from pathlib import Path

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'qwen4b_rg_feedback_ab_v1'))
from feedback_run import ROOT
from common import dump,read
from package import identifiers


def main():
    for exit in HERE.glob('*_EXIT.json'):
        if not read(exit)['model_process_exited']:
            raise RuntimeError('Evidence still changing: '+exit.name)
    out=HERE/'publication'
    out.mkdir()
    files=sorted(p for p in HERE.rglob('*') if p.is_file() and
       not any(x in ('publication','__pycache__') for x in p.relative_to(HERE).parts))
    private_suffixes={'.safetensors','.pt','.bin'}
    exact=[p for p in files if p.suffix in private_suffixes]
    index={p.relative_to(HERE).as_posix():identifiers(p.read_bytes()) for p in exact}
    archive=out/'raw_evidence.tar.gz'
    members={}
    with archive.open('xb') as file, gzip.GzipFile(filename='',fileobj=file,mode='wb',mtime=0) as gz:
        with tarfile.open(fileobj=gz,mode='w|') as tar:
            for p in files:
                if p.suffix in private_suffixes or (p.parent==HERE and p.suffix in ('.py','.mjs','.md')):
                    continue
                name=p.relative_to(HERE).as_posix()
                members[name]=identifiers(p.read_bytes())
                obj=tar.gettarinfo(str(p),name)
                obj.mtime=obj.uid=obj.gid=0
                obj.uname=obj.gname=''
                with p.open('rb') as handle:
                    tar.addfile(obj,handle)
    with tarfile.open(archive) as copied:
        if {m.name:identifiers(copied.extractfile(m).read()) for m in copied}!=members:
            raise RuntimeError('Archive round-trip failed')
    direct=[p for p in files if p.parent==HERE and (p.suffix in ('.py','.mjs','.md') or p.name in
            ('FROZEN.json','FEW_AUDIT.json','SCREEN_REVIEW.json','SELECTION.json','TRAIN_AUDIT.json','TRAIN_REVIEW.json',
             'SUMMARY.json'))]
    raw=archive.read_bytes()
    parts=[]
    chunk=192*1024
    for i,start in enumerate(range(0,len(raw),chunk)):
        part=out/f'raw_evidence.tar.gz.part{i:03d}'
        block=raw[start:start+chunk]
        part.write_bytes(block)
        parts.append({'name':part.name,**identifiers(block)})
        direct.append(part)
    manifest=out/'EVIDENCE_MANIFEST.json'
    dump(manifest,{'archive':identifiers(raw),'parts':parts,'members':members,'checkpoint_files_local':index,
                   'reconstruction':'cat raw_evidence.tar.gz.part* > raw_evidence.tar.gz'})
    direct.append(manifest)
    dump(out/'UPLOAD_MANIFEST.json',[{'path':p.relative_to(ROOT).as_posix(),**identifiers(p.read_bytes())} for p in direct])
    print(json.dumps({'archive_members':len(members),'files_to_sync':len(direct),'parts':len(parts),'weights_local':len(index)}))


if __name__=='__main__':
    main()
