# GLM连接诊断v2：短时成功后正式请求仍重置

本报告由主聊天接手后整理旧证据，未重新执行或覆盖本目录请求。**原v2尝试STOP**，0完整pipeline，不能判定模型或Harness收益。

## 可核实的时间线（2026-11-17，上海时间）

- 14:41:48：tls_matrix.jsonl保存default/TLS1.2/TLS1.3/X25519/noSNI五次ECONNRESET，均在约32–59ms失败。
- 14:45:20–27：authenticated_probe_history.jsonl保存六次HTTP200，default三次/fresh三次，服务返回glm-5.3，答案5，共420 tokens。
- 14:48:21：正式串行第一个01330 BASE draft再次ECONNRESET，53ms；trace未记录TLS授权成功。原规则下立即停止，不重试。

交接记录还说明在六次成功之前有两批各6次鉴权探针失败，但没有这12次的完整逐次持久化history。不能将当前history的六条成功当作完整尝试史，也不编造缺失时间/usage。早期authenticated_probe.json为快照，现只能核验保存的六条成功。

## 连接与补丁

DNS为139.196.237.45，端点https://139.196.237.45.nip.io:9443/v1。证书/代理/TLS验证未修改，未关闭校验。
Node/curl/WSL曾失败；直连curl的Schannel吊销状态未知与Node ECONNRESET是不同错误，不能据此确定同一根因。
六连成功先于桥接补丁，不得声称补丁修复网关。成功与重置交替说明短时恢复不足以保证稳定。

本地补丁仅安全筛选网络错误码、接住response aborted/error；原文件server.before.mjs保留。
bridge_regression.json的request/tls/abort/response/success五项均PASS；node语法与原test曾通过（交接记录）。
没有自动重试或改模型/提示/输出上限。独立短进程加载补丁，未重启既有MCP服务。原调用记录和SHA保留。

## 原实验结果与限制

正式1次请求失败、0完整任务、0Qwen新推理/更新；六次成功仅连接探针，不是正式实验样本。
失败结果为缺失，不当0正确率。网络/网关/上游具体根因未确定，不能解释成模型能力不足。
管理员检查项见ADMIN_NETWORK_NOTE.md，无需用户提供SSH密码或API key。

用户随后授权网络失败可间隔重试。该授权不改写本v2历史停止事实；接手后的独立v3保留新批次结果，不能拼接旧draft与新review补成任务。
