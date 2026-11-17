# 实际运行命令与输入条件

命令从D:/Proj/harness-rsi执行，WSL Ubuntu Python为.venv-round1/bin/python。代码默认原生模型目录/home/lxy/harness-rsi-load-probe-v1/model，revision与依赖在MODEL_SPEC.json；P0权重路径/hash在INITIAL_CHECKPOINT.json。GLM使用现有C:/Users/64313/codex-glm-bridge及本机CA/凭据解析器，不在仓库保存key。

本目录已经使用完毕，输出均排他创建。**以下是本次执行的命令记录，不能在已有输出上直接重跑**；重新实验应复制最终源码与配置到同层新目录，保留旧证据，重新做CPU检查和封存，并明确新的执行授权/预算。prepare.py记录最初派生，后续最终改动在DIFF_FROM_STOPPED_RUN.patch；复现应使用最终源码，不把最初派生文件当最终worker。

```powershell
wsl -d Ubuntu --exec /mnt/d/Proj/harness-rsi/.venv-round1/bin/python /mnt/d/Proj/harness-rsi/bottleneck_diagnostics/dual_executor64_resume_20261117_v2/cpu_recovery.py
wsl -d Ubuntu --exec /mnt/d/Proj/harness-rsi/.venv-round1/bin/python /mnt/d/Proj/harness-rsi/bottleneck_diagnostics/dual_executor64_resume_20261117_v2/cpu_cleanup.py
wsl -d Ubuntu --exec /mnt/d/Proj/harness-rsi/.venv-round1/bin/python /mnt/d/Proj/harness-rsi/bottleneck_diagnostics/dual_executor64_resume_20261117_v2/seal_resume.py
wsl -d Ubuntu --exec /mnt/d/Proj/harness-rsi/.venv-round1/bin/python /mnt/d/Proj/harness-rsi/bottleneck_diagnostics/dual_executor64_resume_20261117_v2/resume_runner.py
```

实际入口是resume_runner.py，runner_base.py只是依赖。恢复先执行原缺失GLM pipeline，成功后才启动一次GPU；封存旧完成项包含错答案，不补采。失败退出码非0；STOP_NO_EFFECTIVE_UPDATE表示按原规则没有可执行任务更新，并非生成了P1。

只读报告命令依次为Python summarize.py --stage round1、运行结束后summarize.py --stage final、policy_attribution.py、cost_audit.py、postflight.py、publish_snapshot.py；均在本目录且用同一WSL Python。progress.py只读取完整JSONL前缀。

复现需要旧dual_executor64_20261117_v1的原始断点日志与封存P0选择；可从证据包恢复文本，原生模型及.pt权重仍需本地原文件。公开仓库只发布了它们的身份与日志，不宣称从公开仓库单独克隆即可获得全部大权重。GLM不提供可控seed，重复执行不保证逐字相同；本地固定模型和模板跨两批的hash核对已通过。
