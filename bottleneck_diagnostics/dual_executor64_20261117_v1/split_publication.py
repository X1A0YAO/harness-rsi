"""Lossless archive transfer fallback; no experiment retries or model calls."""
import hashlib,json
from fm_common import B,ROOT,read,save
from package_stage import blob
def main():
    out=B/'publication_final';source=out/'EXECUTION_EVIDENCE.tar.gz';raw=source.read_bytes();parts=[]
    for i,start in enumerate(range(0,len(raw),600000),1):
        p=out/f'EXECUTION_EVIDENCE.tar.gz.part{i:03d}'
        with p.open('xb') as f:f.write(raw[start:start+600000])
        parts.append(blob(p))
    rebuilt=b''.join((ROOT/p['path']).read_bytes() for p in parts);assert rebuilt==raw
    save(out/'ARCHIVE_PARTS.json',{'original_filename':source.name,'original_bytes':len(raw),'original_sha256':hashlib.sha256(raw).hexdigest(),'members_verified':585,'parts':parts,'byte_exact_reassembly_verified':True,'additional_model_or_API_calls':0})
    text='''# 完整执行日志的原字节分片

GitHub连接器上传1134266字节整包失败且blob查询404；没有改变实验或重启模型。现按原字节分成两份，完整文件在本地仍保留。ARCHIVE_PARTS.json记录每片和整包SHA256；拼接后与原包逐字节相同，585个归档成员已核验。

在GitHub克隆的仓库根目录用Python标准库重组（已有本地完整包无需运行）：

```python
from pathlib import Path
import hashlib
p = Path("bottleneck_diagnostics/dual_executor64_20261117_v1/publication_final")
data = b"".join((p / f"EXECUTION_EVIDENCE.tar.gz.part{i:03d}").read_bytes() for i in (1, 2))
assert len(data) == 1134266
assert hashlib.sha256(data).hexdigest() == "5569738746c70e6c89820b9154b158a4e9757b528f7602499d64957e2223bacd"
with (p / "EXECUTION_EVIDENCE.tar.gz").open("xb") as f:
    f.write(data)
```

有效最终清单是COMPLETE_MANIFEST_v2.json；未成功发布整包的初版清单保留本地，不当作有效远端清单。没有额外模型、GLM、训练或题目请求。原始.pt checkpoint及测试梯度仍仅本地保留，参见CHECKPOINT_MANIFEST.json。
'''
    with (out/'ARCHIVE_REASSEMBLY.md').open('x') as f:f.write(text)
    old=read(out/'COMPLETE_MANIFEST.json');files=[ROOT/r['path'] for r in old['files'] if not r['path'].endswith('/EXECUTION_EVIDENCE.tar.gz')]
    files += [ROOT/p['path'] for p in parts]+[out/'ARCHIVE_PARTS.json',out/'ARCHIVE_REASSEMBLY.md',B/'split_publication.py']
    records=[blob(p) for p in sorted(set(files))];save(out/'COMPLETE_MANIFEST_v2.json',{'stage':'FAILED_STOP_NETWORK','files':records,'all_prior_experiments_preserved':True,'updates':0,'second_round_executed':False,'archive':'Byte-exact parts; full archive retained locally;585 members verified','binary_pt_files':'Local only, identities in CHECKPOINT_MANIFEST.json'})
    records.append(blob(out/'COMPLETE_MANIFEST_v2.json'));print(json.dumps(records))
if __name__=='__main__':main()
