# 加载诊断执行结果 — 2026-11-13

**三个CPU读取探针通过；单次GPU加载失败，已停止。前向0次、训练更新0次。**
本轮定位到一个明确的CUDA分配失败位置，但没有证明之前SIGBUS的根因。
执行建议为STOP（本次已结束），研究建议为MODIFY（定位CUDA分配问题后再审阅恢复方案）。

## 授权与实际范围

研究者明确回复“批准该加载诊断，不训练”。按PLAN.json冻结范围执行一次，计划
SHA256为`9966c794c6565673bddb7283db7a9fe9c3244304968392be7635c4f4aa6acea6`。
原计划中的pending字样保留为发布时状态；本次真实批准记录哈希在execution/admission.json。
批准文件不上传。没有修改冻结执行代码、依赖、量化或模型参数，也未重试或补跑训练。

| 阶段 | 结果/退出码 | 从执行主体开始的累计秒数 |
|---|---|---:|
| 原snapshot普通读取 | PASS / 0 | 22.506 |
| 原snapshot只读mmap | PASS / 0 | 51.686 |
| 原生副本只读mmap | PASS / 0 | 87.281 |
| 原生副本GPU加载尝试 | FAIL / 1 | 190.558 |

全部9个文件在三个CPU探针中均与冻结SHA256一致。副本复制后的额外校验也通过。
新增4079423234字节（约4.08GB/3.80GiB）副本保留在
`/home/lxy/harness-rsi-load-probe-v1/model`，原缓存未移动、删除或覆盖。表中累计时间
包含进程启动、导入、复制与校验，不是独立GPU内核运算时间。

外层wrapper与工具会话均返回1，summary状态为STOP_GPU_LOAD_FAILURE；pgrep返回1、
无匹配进程，确认已终止。15分钟timeout和30秒强制终止宽限均未触发。
模型初始化尝试1次、成功完成0次；策略前向、收益枚举、反向、优化器更新、生成token
均为0；没有新adapter。没有付费API、模型下载或后续GPU诊断。

## 本次失败位置

[完整GPU日志](execution/gpu_native.log) 的调用链为：

```text
original.init_model
→ AutoModelForCausalLM.from_pretrained
→ _load_pretrained_model
→ caching_allocator_warmup
→ torch.empty(..., dtype=torch.float16, device=device)
→ torch.OutOfMemoryError
```

本机transformers4.57.1的modeling_utils.py第6105行发生异常。该函数按将要驻留设备的
模型参数估算预分配量，尝试提前预热缓存分配器；对应本机源码摘录及文件SHA256
保存在[postmortem](postmortem/metadata.json)。这与先前加载分片时的SIGBUS表现不同。

异常报告请求分配1.60GiB、总容量8.00GiB、可用6.90GiB；同时报告进程含非PyTorch
占用17179869184.00GiB，且PyTorch allocated/reserved均为0。
**这个异常占用数值不能当作实际显存用量。** 因而目前能确认“CUDA分配返回失败”，
不能仅凭异常名称断言模型物理容量超过8GB，也不能断言是碎片、驱动或分配器某一
配置造成的。原生文件副本未使此次模型加载成功。

加载前记录为RTX4060Ti、CUDA runtime12.8、总显存8585216000字节、可用7406092288
字节；六个包版本与计划一致。失败后NVIDIA-SMI、内存与内核日志另存于postmortem。
前后快照来源及时间不同，不可当作分配瞬间的可用显存或完整峰值轨迹。GPU worker
没有写出成功结果，因此峰值显存、初始概率和精确J均标记缺失，不拿历史值代填。

运行已使用冻结的`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`。
日志附带该变量名弃用提示，但没有证据证明提示本身导致失败，也未擅自替换配置、
关闭预热或第二次加载。没有修改用户桌面进程、驱动或WSL系统设置。

## 对原假设和研究的影响

原路径普通读取和CPU mmap均通过，不能继续把“原文件损坏”或“所有mmap必然失败”
作为已证实原因。CPU mmap并不覆盖safetensors张量创建、CUDA拷贝与分配的全过程。
本次只有原生路径一次GPU加载，没有同期原路径GPU对照；无法把不同错误归因于路径
迁移。此前SIGBUS与本次CUDA OOM的关系尚未确定。

本轮没有策略数据，不能回答正对照是否可学、S-CLOO是否提升效率或是否存在模型
能力限制。也没有验证8图联合反向所需显存。第三轮的数学及学习结论不变；学习曲线
不生成，原98步正对照仍是0次实际更新。

下一项值得审阅的是**CUDA最小分配与预热路径定位**：先于任何模型或训练重试，
检查分配器/设备接口的基础行为，再决定是否有依据改变加载配置。该步骤尚未实现或
执行，不属于本次“批准加载，不训练”的追加授权。无需再重复已通过的权重结构检查。

## 审计与保留

[EXECUTION_AUDIT.json](EXECUTION_AUDIT.json) 的PASS仅表示失败过程记录自洽：
冻结源哈希未变，三项CPU探针各一次且哈希匹配，复制记录与预算一致，GPU仅尝试
一次且有明确堆栈，退出状态与summary相符。它**不表示GPU加载通过**。
审计脚本不导入Torch，不新增模型或收益调用。

execution/与launcher/保留原始日志、启动标记、退出码、环境和summary；postmortem/
保留进程终止检查与事后快照。历史训练、原SIGBUS失败和原计划全部保留。同步GitHub
只包含代码、报告和日志，不上传原生模型副本或批准记录。长期ACL论文目标仍未完成。
