# 重启后单次加载诊断：通过

2026-11-13，Asia/Shanghai。结论：**GO，仅限本次加载与无梯度前向验证；未启动训练。**

用户明确授权重新检查准入，通过后按原方案最多加载一次、做八个无梯度前向，失败即停止。本次执行冻结的 [REVIEW](../REVIEW.md) 和 [PLAN](../PLAN.json)，没有修改原模型初始化、依赖、allocator 设置或 warmup，没有下载或复制新权重，也没有调用付费 API。

## 准入、执行和资源

| 项目 | 实测结果 |
| --- | --- |
| 新鲜准入检查时间 | 19:40:46，提交余量 62.475502 GiB，超过 12 GiB 门槛 |
| 文件验证后、模型导入前再次检查 | 19:40:53，提交余量 58.545166 GiB |
| 模型加载 / 无梯度前向 / 训练更新 | 1 / 8 / 0 |
| 监测收益枚举 | 16 次 CPU toy reward 计算 |
| 监督器执行时间 | 158.379738 秒，低于 600 秒上限 |
| helper 记录的加载与监测时间 | 123.728876 秒；包含该 helper 内的导入、初始化及前向，不能当成纯权重读取时间 |
| 宿主机提交余量采样 | 24 条；最低 54.287815 GiB，高于 2 GiB 停止线 |
| PyTorch 峰值已分配 / 保留显存 | 2.416467 / 2.490234 GiB |
| 退出与清理 | launcher 和 worker 均 exit 0，所属进程组已不存在，未发送终止信号 |
| Windows event 2004 | 从 worker 启动 11:40:47 UTC 到事后查询 11:46:43 UTC 为 0 条；查询成功 |

显存数值是 PyTorch 分配器统计，不是整卡所有进程总占用。提交余量是 commit limit 减 committed bytes，不是物理 RAM 空闲量；采样不能排除两次采样之间的瞬时变化。

设备实际识别为 NVIDIA GeForce RTX 4060 Ti，CUDA runtime 12.8。Qwen3-1.7B 使用既有 WSL ext4 快照、4-bit NF4/double-quant、BF16、LoRA r=8，seed 42。九个模型文件及冻结源代码的 SHA-256 全部匹配。版本：torch 2.9.1+cu128、transformers 4.57.1、peft 0.17.1、bitsandbytes 0.48.2、accelerate 1.11.0、safetensors 0.8.0。原 helper 的 4-bit、全部参数位于 CUDA、动作 token ID [15,16] 断言均通过。

## 初始策略复现

这里是两个受限二值动作的策略概率，非自由文本生成准确率。每个状态的正确动作是 `(x XOR y, 1-y)`。

| 状态 | 组件 0 正确动作概率 | 组件 1 正确动作概率 | 精确期望收益 |
| --- | ---: | ---: | ---: |
| (0,0) | 0.444857264125 | 0.784568995003 | 0.247853685548 |
| (0,1) | 0.525205209824 | 0.306649907887 | -0.077437885299 |
| (1,0) | 0.483668893294 | 0.498878480885 | 0.048106162610 |
| (1,1) | 0.516473051265 | 0.504928429246 | 0.080176517989 |

四状态平均 **J = 0.07467462021197377**，平均组件熵 **0.9535941184681548 bits**。保存的全部 16 个动作概率与历史 `round3_credit_assignment/policy_points.json` 中 initial 完全相同，最大绝对差为 0；历史初始配置文件的来源哈希也已核对。事后仅用保存的概率按 `J_s = 0.7(q0+q1)-0.7+0.25*q0*q1` 重新计算，与枚举结果一致，没有新增模型前向。

## 解释与限制

此次成功发生在用户重启、D 盘固定 16 GiB 分页文件生效且 C 盘仍系统管理之后。此前的 Bus error、模型加载 OOM、两次准入拒绝记录全部保留。此次结果说明原加载代码在当前资源状态下能够运行；不能单凭一次成功证明分页文件是此前所有失败的唯一原因，重启、进程负载和缓存状态也发生了变化。

本次没有学习过程，初始策略没有改善，也无法据此比较 Outcome-RLOO、Full-LOO 或 Sparse-LOO。没有测试反向传播、优化器状态、训练时显存峰值或长期稳定性；本次通过不等于训练通过。没有恢复此前的 98 次更新计划，也没有启动第二次加载或真实 Harness 实验。

worker 日志有两项非致命弃用提示：`torch_dtype` 参数和 `PYTORCH_CUDA_ALLOC_CONF` 环境变量。为保持冻结协议，本次不改动它们。日志中的 `trainable params` 是 LoRA 初始化打印，实际调用处为 `model.eval()` 和 `torch.no_grad()`，优化器更新为零。

## 可审计记录

- [授权及方案哈希](authorization.json)、[新鲜准入](preflight.stdout.json)、[driver 终态](driver_summary.json)。
- [GPU 结果及完整概率](../execution/gpu_native.json)、[运行环境](../execution/environment_before_load.json)、[worker 日志](../execution/worker.log)。
- [监督器终态](../execution/supervisor.json)、[宿主机采样](../execution/host_telemetry.jsonl)、[事件查询](windows_event2004.json)。
- [独立结果审计](AUDIT.json)、[只读审计脚本](../audit_attempt3.py)、[launcher 日志](../launcher.log)。审计验证冻结源代码、旧准备记录及前两次拒绝记录未被修改。

该 execution 目录已使用，不得复用或自动重试。后续若安排训练，应按当时资源重新检查准入并使用独立目录；本报告不授权或启动下一项实验。
