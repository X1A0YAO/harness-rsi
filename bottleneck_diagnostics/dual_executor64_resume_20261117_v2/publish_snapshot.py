"""Deterministic text evidence bundle; byte-parts stay below connector payload limits."""
import gzip,hashlib,io,json,tarfile
from pathlib import Path
from fm_common import B,ROOT,read,save,sha
OLD=B.parent/'dual_executor64_20261117_v1'
def blob(p):
    b=p.read_bytes();return {'path':p.relative_to(ROOT).as_posix(),'bytes':len(b),'sha':hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest(),'sha256':hashlib.sha256(b).hexdigest()}
def main():
    assert read(B/'POSTFLIGHT.json')['status']=='PASS_RESUMED_RUN_AND_ZERO_SIGNAL_AUDIT'
    out=B/'publication';out.mkdir(exist_ok=False)
    with (B/'EXPERIMENT_RLOO_REPORT.md').open('a',encoding='utf8') as f:f.write('\n\n## 发布文件\n\n文本执行日志和CPU证据按publication/ARCHIVE_PARTS.json的原字节分片发布，拼接方法见publication/REASSEMBLY.md。checkpoint/人工梯度的完整本地.pt路径及SHA见publication/CHECKPOINT_MANIFEST.json；二进制本体未上传。第一轮阶段报告和全量逐题/训练CSV保留于round1_summary与final_summary。\n')
    evidence=[]
    for base in (OLD,B):
        for name in ('real_execution','qwen_execution','glm_execution'):
            evidence += [p for p in (base/name).rglob('*') if p.is_file() and p.suffix in ('.json','.jsonl','.md','.log','.csv','.txt')]
    evidence += [p for directory in B.iterdir() if directory.is_dir() and directory.name.startswith('cpu_') for p in directory.rglob('*') if p.is_file() and p.suffix in ('.json','.jsonl','.md','.log','.csv')]
    evidence += [p for folder in ('round1_summary','final_summary') for p in (B/folder).glob('*.jsonl')]
    archive=out/'EXECUTION_EVIDENCE.tar.gz'
    with archive.open('xb') as raw,gzip.GzipFile(fileobj=raw,mode='wb',mtime=0) as gz,tarfile.open(fileobj=gz,mode='w|') as tar:
        for p in sorted(set(evidence)):
            b=p.read_bytes();info=tarfile.TarInfo(p.relative_to(ROOT).as_posix());info.size=len(b);info.mtime=0;info.mode=0o644;tar.addfile(info,io.BytesIO(b))
    checked=0
    with tarfile.open(archive,'r:gz') as tar:
        for member in tar:
            data=tar.extractfile(member).read();assert hashlib.sha256(data).digest()==hashlib.sha256((ROOT/member.name).read_bytes()).digest();checked+=1
    raw=archive.read_bytes();parts=[]
    for i,start in enumerate(range(0,len(raw),500000),1):
        p=out/f'EXECUTION_EVIDENCE.tar.gz.part{i:03d}'
        with p.open('xb') as f:f.write(raw[start:start+500000])
        parts.append(blob(p))
    assert b''.join((ROOT/r['path']).read_bytes() for r in parts)==raw
    save(out/'ARCHIVE_PARTS.json',{'original_filename':archive.name,'original_bytes':len(raw),'original_sha256':hashlib.sha256(raw).hexdigest(),'members_verified':checked,'parts':parts,'byte_exact_reassembly_verified':True,'includes_old_and_resumed_execution_text':True,'new_model_or_API_calls':0})
    checkpoints=[]
    for base in (OLD,B):
        for p in sorted((base/'qwen_execution').glob('*.pt')):checkpoints.append({'path':p.relative_to(ROOT).as_posix(),'bytes':p.stat().st_size,'sha256':sha(p),'kind':'ARTIFICIAL_GATE_GRADIENT' if 'gradient' in p.name else 'MODEL_AND_OR_OPTIMIZER_STATE'})
    save(out/'CHECKPOINT_MANIFEST.json',{'binary_pt_files_uploaded':False,'files':checkpoints,'trained_P1_exists':False,'final_parameter_sha256':read(B/'qwen_execution/LAST_STATE_MANIFEST.json')['parameter_sha256'],'reason':'Complete original pt files retained locally; publish exact identities without large binary upload'})
    text='''# 完整证据包重组

本地已保留完整EXECUTION_EVIDENCE.tar.gz。远端按原字节分片发布，含旧失败运行、新恢复运行及CPU证据的全部文本日志；所有成员逐一与原文件SHA核验。权重/梯度.pt本体只在本地，身份见CHECKPOINT_MANIFEST.json。不把二进制未上传说成完整公开权重。

在GitHub克隆的仓库根目录，用Python标准库重组；本地已有完整包无需再次运行：

```python
from pathlib import Path
import hashlib, json
p = Path("bottleneck_diagnostics/dual_executor64_resume_20261117_v2/publication")
m = json.loads((p / "ARCHIVE_PARTS.json").read_text())
data = b"".join(Path(x["path"]).read_bytes() for x in m["parts"])
assert len(data) == m["original_bytes"]
assert hashlib.sha256(data).hexdigest() == m["original_sha256"]
with (p / m["original_filename"]).open("xb") as f:
    f.write(data)
```

归档成员路径相对仓库根目录；可在新目录解包检视，原工作目录数据无需覆盖。旧失败和本次零信用停止均保留，不代表训练产生了P1。
'''
    with (out/'REASSEMBLY.md').open('x',encoding='utf8') as f:f.write(text)
    files=[p for p in B.iterdir() if p.is_file() and p.suffix in ('.py','.mjs','.md','.json','.log','.patch')]
    files += [p for name in ('round1_summary','final_summary') for p in (B/name).iterdir() if p.is_file() and p.suffix!='.jsonl']
    files += [ROOT/r['path'] for r in parts]+[out/'ARCHIVE_PARTS.json',out/'CHECKPOINT_MANIFEST.json',out/'REASSEMBLY.md',B/'real_execution/RUN_STATUS.json',B/'qwen_execution/LAST_STATE_MANIFEST.json']
    manifest=[blob(p) for p in sorted(set(files))];save(out/'MANIFEST.json',{'experiment_status':'STOP_NO_EFFECTIVE_UPDATE','files':manifest,'old_experiment_changes':0,'task_updates':0,'complete_first_round_tasks':64,'second_round_executed':False})
    manifest.append(blob(out/'MANIFEST.json'));print(json.dumps(manifest))
if __name__=='__main__':main()
