# 本次获准加载诊断：内存准入失败，未启动模型

**STOP：2026-11-13 19:06:38（北京时间）的新预检仅有11.012 GiB提交余量，
低于冻结方案12 GiB门槛。本次在加载前停止，没有重试。**

研究者明确授权重新检查内存，最多一次模型加载、八个无梯度前向，暂不训练，
失败即停止并同步GitHub。原文保存在 [EXECUTION_AUTHORIZATION.md](EXECUTION_AUTHORIZATION.md)。
本次没有把该授权扩展为重复轮询直到通过、下调门槛或修改资源设置。

## 实际结果与预算

| 项目 | 本次实际 |
|---|---:|
| 新的资源准入预检 | 1次 |
| 模型加载尝试 | 0次 |
| GPU模型前向 | 0次（上限8次未使用） |
| 反向/优化器更新 | 0次 |
| 新增模型副本、下载、付费API | 0 |
| 应用关闭、分页文件修改、重启 | 0 |

`controller.py --preflight` 原始子进程退出码为2，状态为 `STOP_ADMISSION`。
计划及所引用源码哈希检查通过；启动前未发现所筛查的项目加载/训练worker。
`execution/`、`launcher.log`、`launcher.exit_code` 均未产生：实际加载入口未被调用。
这是一项**准入失败**，不是一次新的CUDA OOM或模型加载能力测试。

## 内存证据

| 项目 | 19:05:37关闭Chrome后检查 | 19:06:38本次WSL预检 |
|---|---:|---:|
| 系统提交量（GiB） | 54.15284 | 54.98972 |
| 系统提交上限（GiB） | 67.90802 | 66.00171 |
| 提交余量（GiB） | 13.75518 | 11.01199 |

本次原始计数：提交量59,044,765,696 bytes，提交上限70,868,799,488 bytes；
可用物理内存14,054 MiB。之前的关闭Chrome后快照来自本聊天的只读Windows检查；
本次机器可读数据见 [PREFLIGHT_AUTHORIZED.json](PREFLIGHT_AUTHORIZED.json)。
此前13.76 GiB余量不能作为后续启动时的准入证明。两个时点间提交量和提交上限均变化；
本次没有收集足以把差异精确归因于WSL启动、其他应用或自动分页文件调整的干预证据。
剩余约0.988 GiB才达到门槛，但还需考虑运行时波动，不能保证达到门槛后加载一定成功。

## 日志与验证

- [PREFLIGHT_AUTHORIZED.json](PREFLIGHT_AUTHORIZED.json)：新预检完整stdout及计划哈希。
- [PREFLIGHT_AUTHORIZED.exit.json](PREFLIGHT_AUTHORIZED.exit.json)：原始退出码2及worker筛查结果。
- `PREFLIGHT_AUTHORIZED.stderr.log`：空文件；没有stderr异常。
- [EXECUTION_AUDIT.json](EXECUTION_AUDIT.json)：冻结源哈希、记录完整性和未启动加载的检查。
- 原 [CPU验证结果](CPU_VALIDATION.json)、历史失败和原始预检文件均保留不覆盖。

## 结论

本次按既定停止条件结束。没有新的模型概率、期望收益、熵、梯度或训练结果。
不声称加载恢复成功，也不把0次前向写成8次完成。后续需先改善或稳定资源条件，
再由研究者决定是否另行授权一次新的尝试；本次不自动重试、不恢复正对照训练。
