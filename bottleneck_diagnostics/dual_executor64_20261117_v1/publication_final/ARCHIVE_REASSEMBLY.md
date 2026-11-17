# 完整执行日志的原字节分片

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
