# 完整日志归档与GitHub分片

本地COMPLETE_DIAGNOSTIC_LOGS.zip包含2605个文件，原始SHA及每成员SHA见
EXECUTION_ARCHIVE.json。包括失败准备版、通过版全部CPU模拟、完整REAL生成/请求/
概率/RNG/资源/监督/收尾、A/B报告；没有模型缓存或大梯度数组。

GitHub连接器对单个4.26MB blob两次返回可重试HTTP500，且服务器确认该blob不存在。
不重复执行模型、不压缩掉日志。改将同一ZIP原字节分成17个≤256KiB文件，见
archive_parts/及MULTIPART_ARCHIVE.json；分片与完整ZIP分别有SHA256。

克隆/下载本目录及全部分片后，在本目录运行 `python reassemble_logs.py`。
脚本逐片及整包验证，不覆盖已有文件；重建结果与本地原ZIP完全相同。分片文件和
重组脚本是发布工件，生成于科学归档封存之后，因此自身不递归纳入原ZIP。
PUBLICATION_AUDIT.json、package.log和SYNC_RECEIPT.json也是独立发布/收尾记录。
