# 实际命令与执行边界

Windows 仓库 D:\Proj\harness-rsi；WSL路径 /mnt/d/Proj/harness-rsi。
原版源码必须固定到13946cdeb24057cb3fcdb95c62c6faec642679c7，未修改。
独立新环境 /home/lxy/harness-learning-adapted-v1-py310-uv-env 通过.pth只读共享
历史Python3.10的Torch/Transformers/PEFT/bnb；新依赖只安装到新环境。
bootstrap/source获取的失败与修复详见CPU_PREPARATION_FAILURES.md及日志，不重复执行
已完成的bootstrap或重新获取已修改grader文件。

```bash
cd /mnt/d/Proj/harness-rsi
P=/home/lxy/harness-learning-adapted-v1-py310-uv-env/bin/python
B=reproductions/harness_learning_2609_35738/adapted_grpo_rloo_v1
# CPU（实际执行过完整57通过+单独修复1通过+缓存接口2通过；失败日志均保留）
CUDA_VISIBLE_DEVICES= "$P" -m pytest "$B/test_objectives.py" "$B/test_integration.py" -q
CUDA_VISIBLE_DEVICES= "$P" -m pytest "$B/test_runtime_surface.py" -q
# 冻结检查/实现清单：文件已存在时拒绝覆盖
CUDA_VISIBLE_DEVICES= "$P" "$B/finalize_cpu.py"
# 一次性模型阶段：入口带exclusive latch，禁止自动重试
"$P" "$B/supervise.py"
```

supervise内部执行run_worker→runtime.Engine→experiment.run。
两算法均在train_group.GroupTrainer.update实现，算法差异在objectives.py和PLAN.md。
没有独立无限训练命令；本轮总共2臂、每臂最多1组K4/1更新。
Proposer和Solver模型调用全在本机；GLM只做独立开发审查，不替代任务模型。
模型阶段若失败，不重新运行supervise；保留日志，报告并停止。

本命令复现本地资源适配流程；它依赖已固定的历史环境、原生模型缓存、Windows/WSL
内存查询helper，不是任意机器上的原版论文一键复现。
checkpoint .pt保存在本地，上传报告时单独列哈希，不将未上传权重称为已在GitHub发布。
