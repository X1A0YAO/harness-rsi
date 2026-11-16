import hashlib,json,zipfile
from pathlib import Path
B=Path(__file__).resolve().parent;ROOT=B.parents[1]
def sha(b):return hashlib.sha256(b).hexdigest()
def main():
    pub=B/'publication';pub.mkdir()
    files=sorted(p for p in B.rglob('*') if p.is_file() and 'publication' not in p.parts and '__pycache__' not in p.parts and p.name!='package.log')
    archive=pub/'COMPLETE_EVALUATION.zip';members=[]
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in files:
            b=p.read_bytes();name=p.relative_to(ROOT).as_posix();members.append({'path':name,'bytes':len(b),'sha256':sha(b)});z.writestr(name,b)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for r in members:assert sha(z.read(r['path']))==r['sha256']
    b=archive.read_bytes();parts=[]
    for i,start in enumerate(range(0,len(b),262144)):
        p=pub/f'EVALUATION.part{i:03d}.bin';block=b[start:start+262144];p.write_bytes(block);parts.append({'path':p.name,'bytes':len(block),'sha256':sha(block)})
    assert b''.join((pub/r['path']).read_bytes() for r in parts)==b
    with (pub/'ARCHIVE.json').open('x') as f:json.dump({'archive_bytes':len(b),'archive_sha256':sha(b),'members':members,'parts':parts,'all_members_and_parts_verified':True,'source_adapters_referenced_by_hash_not_duplicated':True},f,indent=2)
    total=sum(p.stat().st_size for p in B.rglob('*') if p.is_file());assert total<512*1024**2
    print(json.dumps({'archive_bytes':len(b),'members':len(members),'parts':len(parts),'total_artifact_bytes':total}))
if __name__=='__main__':main()
