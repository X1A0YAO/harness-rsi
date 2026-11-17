# 完整证据包重组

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
