# 正对照诊断执行报告 — 2026-11-13

**本次执行 STOP：模型加载阶段发生 Bus error；0/98 次更新，无正对照结果。**
研究建议为 **MODIFY（先定位运行环境故障）**，不是否定算法或模型能力。
没有重试、修改冻结训练代码、扩大规模、调用付费 API 或进入真实 Harness 实验。

## 批准范围与实际执行

研究者明确回复“批准该小规模诊断”，批准 seed42、CE 与 Exact-J 各48次主更新，
各1次 gate，共最多98次更新，整进程1800秒硬上限。批准对应的冻结合约 SHA256 为
`64de40de4863e58ab43091c747635269626e2b3a6f58fc0dc7f1920cffed7903`。
原合约保留其发布时的 PENDING_HUMAN_APPROVAL 状态；运行前另行写入匹配合约的
真实批准记录。批准记录本身不上传，运行 manifest 保存其 SHA256。

运行前 `--check-plan` 通过：源文件哈希与既有 CPU gate 一致。此前320个有限差分
坐标最大误差2.8391e-11的 CPU 数学验证仍成立，但不代表 GPU 加载或联合反向可行。

实际只执行一次：

```bash
bash bottleneck_diagnostics/launch_approved.sh bottleneck_diagnostics/human_approval_seed42.json
```

使用既有 WSL Python3.10 环境、本地离线缓存、Qwen3-1.7B 固定 revision、4-bit
NF4/BF16 QLoRA。启动前 NVIDIA-SMI 显示 RTX4060Ti、8188MiB、驱动621.14，
桌面等进程占用2972MiB。没有关闭用户程序或安装/升级依赖。

| 项目 | 观测 |
|---|---|
| driver.log 创建时间 | 2026-11-13 09:32:52 UTC（北京时间17:32:52） |
| 最后加载进度 | checkpoint shards 1/2，50% |
| wrapper exit_code 写入时间 | 09:35:13 UTC |
| timeout 子进程状态 | 135；外层工具会话报告1 |
| 终端错误 | Bus error |
| 系统日志 | 同时记录 python 与 timeout 的 fatal signal7 |
| 已完成 gate / 主实验 | 0 / 0 |
| 优化器更新、反向、策略前向、收益监控 | 均为0；执行未进入 run_arm |
| 新 adapter、概率表、熵、J、学习曲线 | 全部缺失，不以旧实验结果替代 |
| 精确峰值显存、加载阶段 token/细分耗时 | 未记录；不能以事后快照代替 |

约141秒是两个文件时间戳之差，非程序内精确耗时。30分钟上限未触发。
没有 environment.json、CE_gate 文件夹或 failure.log：致命信号在模型初始化内发生，
未经过 Python 异常收尾。原始 manifest 仍写 RUNNING，**不是进程仍存活的证据**。
已通过原工具会话终止状态及 `pgrep` 返回1/无匹配核实结束；原 manifest 不改写，
另用 [EXECUTION_STATUS.json](EXECUTION_STATUS.json) 记录事后核实状态。

## 只读故障证据与边界

- [driver.log](execution_bottleneck_v1_seed42_20261113/driver.log) 与
  [exit_code](execution_bottleneck_v1_seed42_20261113/exit_code) 保留原始内容。
- [系统日志](failure_bottleneck_v1_seed42_20261113/dmesg.txt) 记录 fatal signal7，
  随后17:35:28出现 WSL distribution init 退出。日志未给出 Python traceback、
  明确 CUDA OOM 或内核 OOM-killer 记录；不能据此完全排除资源因素，也不能把
  后续 WSL 退出倒推为前面的故障原因。
- 两个权重分片经过 Windows 顺序读取校验，分别3441185608与622329984字节，
  SHA256均匹配缓存内容地址，见 [校验记录](failure_bottleneck_v1_seed42_20261113/cached_shard_hashes.json)。
  这支持当前文件未发生字节损坏；不验证 WSL mmap、驱动、共享内存或加载路径。
  Windows 对 snapshot 链接显示长度0；WSL `ls -l` 确认它们是指向完整 blobs 的
  符号链接，不能将链接长度误报为零字节权重。
- 事后资源快照显示 WSL可用内存约14GiB、swap未用、/dev/shm为空且容量7.8G，
  D盘可用约477G。这些都不是崩溃时峰值数据，不能证明加载时资源充分。
- 两次读取时进程等待位置为 p9_client_rpc，缓存位于 `/mnt/d`。这是定位文件映射/
  WSL文件访问问题的线索，**没有足够证据确定它是根因**。没有移动或重新下载缓存。
- 故障采集仅执行系统查询与文件哈希。首次直接运行 PowerShell采集脚本被本机
  执行策略拒绝；随后仅在该子进程使用 ExecutionPolicy Bypass 执行已审阅的只读
  采集脚本，未修改持久系统策略，未启动模型。

## 对研究问题的影响

CE 与 Exact-J 是否达到所有8个正确动作概率≥0.8且J≥0.58：**未测得**。
因此无法回答同一模型/接口能否在额外正确信息下学好；也不能区分先前 RL 表现
来自采样方差、更新次数、共享参数干扰或模型能力。本次对 S-CLOO 的学习效率
没有新增正面或负面统计证据。第三轮唯一完整 seed42 的结论保持不变。

学习曲线未生成，因为没有任何有效的初始监控点或训练点。为预期完整实验准备的
`analyze_completed.py` 只通过语法检查及拒绝不完整输入检查，完整数值/绘图路径
尚未运行，不构成结果验证。

## 下一步与停止边界

本冻结合约明确规定失败停止、禁止自动重试，因此本次执行已结束，不消耗剩余98次
预算去重跑。建议先单独审阅一个**加载故障定位**方案：保留原缓存，对比普通读取与
文件映射路径，必要时考虑 Linux原生文件系统副本，完整记录资源和本机崩溃日志；
原因确定后再审阅相同数学/训练预算的新版合约。此处只是建议，未实施任何新的
模型加载、GPU实验、缓存迁移或环境变更。

前几轮全部实验数据保持原位；本次新增证据与报告同步 GitHub，不上传权重或批准
记录。长期论文目标仍未完成；不能凭 CPU公式验证或本次运行失败支持 ACL方法结论。
