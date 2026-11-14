# 收尾遥测修复与CPU检查

**修复版22项CPU检查通过；本次0次模型/Tokenizer加载、0次GPU调用、0次更新。**
旧失败执行仍为STOP_NO_RETRY；未修改原launch、scope、权重、日志或消耗过的attempt标记。

原`frozen_pilot_ready_v1/launch.py`的`telemetry(.01)`把本地工件检查和REAL宿主查询混在一起，
使收尾Windows查询只得到10毫秒。本轮在新目录保留替代实现，不改写原冻结程序。

`closeout.py`将本地大小检查与Windows查询分开；REAL最终查询使用10秒，并要求原总
deadline内仍有至少10秒，不把剩余10毫秒再当可用查询窗口。`launch_v2.py`在原总预算
内预留15秒收尾、相应缩短worker期限；没有添加到总时限外。工件预算内预留4KiB终态记录。
最后还检查工件大小与总deadline。过期、查询异常/未知、余量低于2GiB、worker/身份/
清理异常、写入失败都不能记成功；保存STOP控制器终态，持久化本身失败则stdout保留错误。
不会重试查询、复用旧遥测或因worker exit0跳过失败。

## 实际检查

[CPU_RESULTS.json](CPU_RESULTS.json)记录单次suite用时6.322秒，22项检查全通过；
其中一次真实只读Windows查询得到10秒限额，实际用时4.444秒，fresh snapshot已保存于
CPU用例目录。其余host结果/超时均为注入夹具。两次完整控制器分支检查使用注入的
worker结果，**未启动任何模型worker**；另一个独立Python进程只检查默认REAL拒绝。
未导入torch/transformers/NumPy等库，禁止读取权重后缀，未创建新环境或调用付费API。

检查包括：旧source身份保留、本地检查不查询宿主、10毫秒回归、成功收尾、超时不重试
并持久化失败、时间不足不启动查询、迟到结果不算通过、2GiB边界/低内存、非有限遥测、
失败worker/未知清理/错误scope不查询、工件超限/增长、快照与终态写入失败、CPU分支不
查询宿主、默认授权拒绝，以及完整controller的成功/超时两种路径。

完整控制器注入测试验证了返回码和controller_summary，避免只测孤立的timeout常量。
真实宿主查询检查了Windows互操作路径，但没有验证未来Qwen/CUDA worker或异常时的
所有跨系统进程行为。该次内存快照也不授予未来GPU准入；将来仍需新鲜检查。

## 使用边界与复现

`launch_v2.py`是旧controller的替代版本，仍使用旧默认拒绝授权和旧单次锁。它不会
让旧失败运行变成可重跑，也不提供下一诊断的新worker/scope。本次用户只授权CPU修复
与方案设计，故没有准备可直接运行的新GPU授权；未来实现需绑定新controller/helper哈希。

CPU套件源码：[cpu_checks.py](cpu_checks.py)，日志：[cpu.log](cpu.log)，预算：[CPU_SCOPE.md](CPU_SCOPE.md)。
完整用例与日志保存于`CPU_CHECK_LOGS.zip`，成员SHA在`PRESERVATION_AND_ARCHIVE.json`。
已有用例目录和结果文件使用排他创建；重放应在新副本目录进行，不能覆盖本次记录。
修复后的Qwen端到端流程尚未执行；本报告不把CPU通过改写成GPU通过。

下一项只读设计见[输出格式/Proposer最小诊断](../format_proposer_probe_v1/REVIEW.md)。
