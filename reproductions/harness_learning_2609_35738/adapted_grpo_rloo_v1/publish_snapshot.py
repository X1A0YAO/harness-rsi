"""Package immutable evidence and explicit add-only GitHub inventory; no git index use."""
import gzip,hashlib,io,json,pathlib,tarfile
from common import B,ROOT,UP,read,dump,sha

def gitsha(b):return hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()

def main():
    if read(B/'POSTFLIGHT_v2.json')['status']!='PASS':raise RuntimeError('Postflight not qualified')
    pub=B/'publication_v2';pub.mkdir(exist_ok=False)
    sources=set()
    for base in (B,UP):
        for p in base.rglob('*'):
            if not p.is_file():continue
            rel=p.relative_to(base)
            if any(x in rel.parts for x in ('.git','__pycache__','recovery_blobs')) or any(x.startswith('publication') for x in rel.parts):continue
            if p.name.startswith('PACKAGE'):continue
            if p.suffix in ('.pt','.pyc','.tar','.gz','.zip','.bin','.safetensors'):continue
            sources.add(p)
    for name in read(B/'IMPLEMENTATION_v2.json')['external_source_sha256']:
        sources.add(ROOT/name)
    sources.add(B.parent/'REPRODUCTION_AUDIT.md');sources.add(B.parent/'STATUS_20261117.md')
    inventory=[];buffer=io.BytesIO()
    with gzip.GzipFile(fileobj=buffer,mode='wb',filename='',mtime=0) as gz:
        with tarfile.open(fileobj=gz,mode='w') as tf:
            for p in sorted(sources):
                payload=p.read_bytes();name=str(p.relative_to(ROOT));member=tarfile.TarInfo(name)
                member.size=len(payload);member.mtime=0;member.mode=0o644;member.uid=member.gid=0;member.uname=member.gname=''
                tf.addfile(member,io.BytesIO(payload));inventory.append({'path':name,'bytes':len(payload),'sha256':hashlib.sha256(payload).hexdigest()})
    archive=buffer.getvalue();parts=[]
    for i,start in enumerate(range(0,len(archive),500000)):
        data=archive[start:start+500000];path=pub/f'evidence.tar.gz.part{i:03d}'
        path.write_bytes(data);parts.append({'name':path.name,'bytes':len(data),'sha256':sha(path)})
    dump(pub/'ARCHIVE_PARTS.json',{'archive_bytes':len(archive),'archive_sha256':hashlib.sha256(archive).hexdigest(),'parts':parts,
                               'members':len(inventory),'excluded':'local .pt model/optimizer snapshots; envs/caches/credentials; large upstream corpus assets never acquired'})
    dump(pub/'EVIDENCE_INVENTORY.json',inventory)
    # Check every archived member and exact archive concatenation, not only gzip validity.
    if b''.join((pub/r['name']).read_bytes() for r in parts)!=archive:raise RuntimeError('Archive split corruption')
    with tarfile.open(fileobj=io.BytesIO(archive),mode='r:gz') as tf:
        if len(tf.getmembers())!=len(inventory):raise RuntimeError('Archive member count')
        for expected,member in zip(inventory,tf.getmembers()):
            if member.name!=expected['path'] or hashlib.sha256(tf.extractfile(member).read()).hexdigest()!=expected['sha256']:raise RuntimeError('Archive member mismatch')
    (pub/'REASSEMBLY.md').write_text('''# 完整文本证据归档

按ARCHIVE_PARTS.json的顺序以**二进制**拼接evidence.tar.gz.part*，校验各part与整体SHA256，
再打开tar.gz。EVIDENCE_INVENTORY.json逐文件列哈希；原始候选、请求/响应、评分、
CPU失败日志、源码快照和官方依赖源码均在归档中。不是只有最终成功样本。
三个.pt权重/optimizer快照只保留本地，见CHECKPOINT_MANIFEST.json，不在本归档。
不包含原生4GB基础模型、Python环境、凭据或未发布的官方SFT/固定评价数据。

```python
import hashlib,json,pathlib,tarfile
p=pathlib.Path(".")
m=json.loads((p/"ARCHIVE_PARTS.json").read_text())
blocks=[]
for row in m["parts"]:
    b=(p/row["name"]).read_bytes()
    assert len(b)==row["bytes"] and hashlib.sha256(b).hexdigest()==row["sha256"]
    blocks.append(b)
b=b"".join(blocks)
assert hashlib.sha256(b).hexdigest()==m["archive_sha256"]
(p/"evidence.tar.gz").write_bytes(b)
with tarfile.open(p/"evidence.tar.gz","r:gz") as t:
    print(len(t.getmembers()),"verified container members")
```
''')
    direct={p for p in B.iterdir() if p.is_file() and p.suffix not in ('.pt','.gz','.tar','.pyc') and not p.name.startswith('PACKAGE')}
    direct|={B.parent/'REPRODUCTION_AUDIT.md',B.parent/'STATUS_20261117.md'}
    out=B/'real_execution'
    for p in out.iterdir():
        if p.is_file() and (p.name.endswith(('_TRAINING.json','_ROLLOUT_CACHE.json','_candidate.json','_candidate.py')) or p.name in (
            'RESULTS.json','STATUS.json','FINAL_CHECKS.json','MODEL_IDENTITY.json','GPU_ADMISSION.json','admission_preimport.json','native_verified.json','preload_memory.json','model_metadata.json')):direct.add(p)
    direct|=set(pub.iterdir())
    rows=[]
    for p in sorted(direct):
        if p.stat().st_size>600000:raise RuntimeError('GitHub single-blob transfer cap '+str(p))
        data=p.read_bytes();rows.append({'path':str(p.relative_to(ROOT)),'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest(),'git_sha':gitsha(data)})
    dump(pub/'PUBLICATION_MANIFEST.json',{'files':rows,'mode':'add-only on parent tree; no old file changes','archive_verified_members':len(inventory)})
    print(json.dumps({'direct_files':len(rows),'archive_bytes':len(archive),'archive_parts':len(parts),'archive_members':len(inventory),'model_binaries_uploaded':False}))

if __name__=='__main__':main()
