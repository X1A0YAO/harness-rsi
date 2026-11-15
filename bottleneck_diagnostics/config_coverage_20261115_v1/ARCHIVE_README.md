# 完整日志与可校验分片

本地COMPLETE_EXECUTION_LOGS.zip完整包含CPU/REAL输入与生成、token/RNG/资源/监督/
收尾、预算账本、报告/数学结果/CSV和代码。每成员SHA见EXECUTION_ARCHIVE.json。
package.log、归档manifest、GitHub收据是封存后的记录，不递归纳入ZIP。

为避免已知连接器大blob传输问题，GitHub同步同一ZIP的≤256KiB原字节分片，
archive_parts/与MULTIPART_ARCHIVE.json逐片与整包SHA256都已验证。
下载本目录及分片后运行 `python reassemble_logs.py`，无损重组并验证原ZIP，
不覆盖已有文件。模型缓存/旧adapter/大梯度数组不上传，没有新训练权重。
分片和发布收据不会额外调用模型、评分或训练。
