# 完整文本证据归档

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
