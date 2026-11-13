# 加载故障定位 v1：已实现，等待单独批准

**只定位加载与文件访问问题，不重试98步正对照训练。** 当前只执行了权重头/索引
读取、依赖版本检查和65,536字节临时文件测试。未映射真实权重、创建原生文件系统
权重副本、重新加载模型或进行 GPU 前向。

## 新的只读证据

[STORAGE_PREFLIGHT.json](STORAGE_PREFLIGHT.json) 记录两个分片共311个张量，全部BF16。
索引中的张量名及分片归属与头信息完全一致；各形状推算字节数与数据偏移一致，
数据区连续无重叠/空洞，最大偏移与实际文件长度相符，总数据字节数4063479808。
这加强了文件结构正常的证据，不能证明运行时文件映射或GPU加载正常。
头格式核验依据 [Safetensors格式说明](https://github.com/safetensors/safetensors/blob/main/README.md#format)。

当前safetensors=0.8.0，与round1_results/DEPENDENCIES.txt及
round3_credit_assignment/TRAINING_DEPENDENCIES.txt一致。其余五项训练依赖仍与冻结
合约一致。没有发现可据以归因的版本变化；没有升级/降级软件。
本机transformers4.57.1的实际加载入口调用safe_open和get_tensor，摘录与完整文件
SHA256已保存。它说明实际加载入口，但没有崩溃堆栈，不能定位到具体函数或库。

原文件在/mnt/d；本机/home/lxy查询结果为ext4，约990GB可用（虚拟文件系统报告）。
[Microsoft官方文档](https://learn.microsoft.com/en-us/windows/wsl/filesystems#file-storage-and-performance-across-file-systems)
建议Linux工作负载使用Linux文件系统以改善性能；**该文档没有证明本次SIGBUS来自
跨文件系统访问**。原生副本是待检验的工程路径，不是已验证修复。

## 可执行范围和预算

| 顺序 | 操作 | 次数及分支 |
|---|---|---|
| 1 | WSL普通顺序读取原snapshot所有9个文件，核对固定SHA256 | 1个CPU子进程；失败立即停止 |
| 2 | Python只读mmap原snapshot所有文件，分块读取并核对SHA256 | 1个CPU子进程；信号/超时记为失败，不重试 |
| 3 | 新建/home/lxy/harness-rsi-load-probe-v1/model，复制固定9个文件并校验 | 4079423234字节，约4.08GB/3.80GiB；保留原缓存；目标存在即拒绝 |
| 4 | 同样的只读mmap检查原生副本 | 1个CPU子进程；失败停止，不加载模型 |
| 5 | 原生副本加载同一Qwen3-1.7B+4-bit QLoRA，seed42 | 最多1次模型初始化，失败停止 |
| 6 | eval/no_grad读取四状态两组件的初始概率，核对初始J | 最多8个前向、16次廉价toy监控收益枚举，无反向/优化器/adapter保存 |

步骤2失败时允许继续步骤3–4，是**预先声明的一次路径对照**，不是自动重复原失败
操作。顺序读取失败或副本校验失败则停止。各CPU探针最多一次，GPU最多一次；
运行目录和worker开始标记均独占创建，保留失败痕迹。原生副本只复制文件，不移动
或删除旧缓存，不安装依赖，不关闭用户程序，不修改驱动/WSL设置。

全部阶段共享900秒外层timeout，SIGTERM后最多30秒强制终止宽限；单个worker
最多420秒且受剩余总时间限制。原生目录创建前要求ext4且可用空间至少8GiB。
禁止网络模型下载、付费API、生成任务、训练、补跑第三轮或开始新研究阶段。
原代码直接传入经过内容校验的本地模型路径，替代远程模型ID解析；数学、量化、
LoRA设置、动作token和随机seed保持原配置。

结果解释：原mmap失败而副本成功，只支持在该次顺序执行中观察到路径差异；若两次
mmap都成功而GPU失败，则这个CPU探针未复现故障；若GPU加载成功，只支持该次
本地加载/初始策略成功。任一结果都不证明上次根因，也不证明8图联合反向显存
可行，更不授权恢复98步训练。成功后仍需审阅训练恢复方案。

## 验证、批准与执行

[PROPOSAL_VALIDATION.json](PROPOSAL_VALIDATION.json) 已验证脚本语法、shell语法、
小型临时文件普通读取与mmap哈希一致，并验证approved:false在任何实际探针/副本/
模型初始化前被拒绝。**实际GPU路径未测试**，不得把该验证当作加载通过。

冻结 [PLAN.json](PLAN.json) SHA256：
`9966c794c6565673bddb7283db7a9fe9c3244304968392be7635c4f4aa6acea6`。
原训练代码、监控公式与本次runner/launcher/preparer的源哈希均记录在计划中。
大权重哈希来自上一轮Windows顺序读取验证；获批后的首个worker再次用WSL核验全部字节。

批准后，操作员才可创建被git忽略的human_approval*.json：

```json
{
  "approved": true,
  "plan_sha256": "9966c794c6565673bddb7283db7a9fe9c3244304968392be7635c4f4aa6acea6",
  "human_message_reference": "填写真实明确批准消息的引用"
}
```

尚未执行的唯一启动命令：

```bash
bash bottleneck_diagnostics/load_diagnostic_v1/launch.sh bottleneck_diagnostics/load_diagnostic_v1/human_approval.json
```

需要单独批准的原因来自上一版已审阅的
[IMPLEMENTATION_REVIEW.md](../IMPLEMENTATION_REVIEW.md)：
“No rerun is permitted by this contract. Source changes require a new validation and review.”
此前98次更新的批准不自动授权这个新加载路径及额外副本。本方案不改写旧合约，
也未创建新的approved:true记录。相关研究结论保持未决，论文目标继续保留。
