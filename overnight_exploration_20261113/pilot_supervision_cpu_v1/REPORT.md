# 宿主准入、单次加载门闩与拥有进程监督：CPU检查

**一次检查通过45项控制，7.51秒；6个假worker、2个假子孙及1个独立哨兵均完成
清理。没有模型/tokenizer/框架导入、GPU、真实Executor或训练。**

本项补外部监督，未编写或启动真实模型worker。旧资源函数/旧失败日志未修改，
没有更改分页文件、系统设置或关闭用户应用。只有当前测试自己创建的进程被收尾。

## 实现与固定结果

监督器从准入之前启动全局monotonic计时；先检查Windows commit余量>=12GiB，
运行中<2GiB或遥测不可用则停止。snapshot函数的超时不得超过剩余时限。新worker
以独立session启动并设置直接父死亡保护；nonce与PID启动tick/PGID/SID形成拥有
记录，清理前再次核对，并通过pidfd向具体已验证PID发信号，没有killpg/pkill。

| 固定CPU场景 | 结果 | 创建假worker | 已确认无活跃拥有进程 |
| --- | --- | --- | --- |
| low_admission | STOP_ADMISSION_LOW | 否 | 未创建 |
| unknown_admission | STOP_ADMISSION_UNKNOWN | 否 | 未创建 |
| success | WORKER_EXITED_OK | 是 | 是 |
| worker_exit5 | STOP_WORKER_EXIT | 是 | 是 |
| runtime_pressure | STOP_HOST_PRESSURE | 是 | 是 |
| runtime_telemetry_unknown | STOP_TELEMETRY_UNKNOWN | 是 | 是 |
| stubborn_deadline | STOP_DEADLINE | 是 | 是 |
| orphan_child | STOP_DESCENDANTS_AFTER_EXIT | 是 | 是 |

TERM-resistant根/子孙及根exit0遗留子孙的固定场景均触发SIGKILL升级，清理后没有
活跃拥有进程。独立哨兵在每项清理后poll检查存活，信号日志没有把它列为目标；
测试结束后才由创建它的测试单独清理。zombie条目单列，不当作仍在执行的worker。
没有把退出0但留有活跃子孙当成任务成功。

## 一次加载与资源观测

`load_once`在callback之前独占创建attempt marker。两项fake callback分别测试成功/
失败；两种情况后再次调用均在callback之前拒绝。未批准时不调用callback也不建
marker。**这些callback是纯Python计数/抛异常，不是模型加载**。门闩只是防重入的
工程约束，不是用户批准真实性或密码学授权；未来仍须绑定明确审批范围/源码SHA。

保存的Windows观测提交余量为 **57.30GiB**，通过12GiB工程门槛；GPU_permission仍为false、model_loads0。
这是截至snapshot时间的一次只读观测，不是物理RAM可用量、模型容量证明或运行
许可，也没有为分析重查。完整字节计数与UTC时间见HOST_OBSERVATION.json。
未来模型加载前必须重新准入，不能把现在这次通过沿用到下次实际工作。

## 审计与局限

只读审计逐项核对8个保存终态、拥有身份/信号目标、fake加载marker及原始内存
字节算式。43个执行文件无损打包，逐成员SHA通过；没有重新运行进程网格
或第二次Windows查询。信号检查只对本次有记录的进程及继承nonce的同session成员
有效，不声称主动逃逸session或任意外部子孙已覆盖。

pidfd避免针对已经复用的PID发信号；权限/身份无法确认或仍有活跃成员则报告
STOP_CLEANUP_UNCONFIRMED，不能换成全局杀进程。父死亡保护仅直接子进程自动成立，
不承诺监督器被SIGKILL后任意子孙都会自动退出。CPU夹具自行有限时，不是实际
CUDA挂死/驱动故障或不可中断D-state的验证。真实Windows interop遥测挂起路径也
尚未验证；还需要最外层owned watchdog、模型worker授权/资源/计数与结果检查。

**GO：CPU准入/监督合同。MODIFY：实际单次模型worker和最外层硬超时仍需实现/
验证。STOP：今夜模型/GPU/训练与所有旧失败恢复。**

当前只是为28episode/60生成/0更新的真实任务候选准备基础。没有GSM8K模型分数、
RL、等成本多臂比较或Proposer迁移结果；大规模试验仍需审核，ACL目标尚未完成。

[计划](PLAN.md)、[监督代码](supervision.py)、[CPU结果](RESULTS.json)、
[只读内存观测](HOST_OBSERVATION.json)、[审计](AUDIT.json)、
[完整日志](execution.tar.gz)、[成员hash](LOG_ARCHIVE_MANIFEST.json)、[原始stdout](cpu.log)。
